//! PackBits, the run-length coding of PSD files (and Apple's before it): a byte n of 0..127 says that n + 1 bytes
//! follow as they are, one of 129..255 that the next byte stands 257 - n times, and 128 says nothing.

use crate::filters::par_for;
use crate::{raise, Damage, Res};
use numpy::{PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyBytes;
use std::sync::Mutex;

/// A row's items at the end of `out`: 3 equal bytes or more are a run, what lies between runs goes as it is.
fn pack_row(row: &[u8], out: &mut Vec<u8>) {
    let literal = |from: usize, to: usize, out: &mut Vec<u8>| {
        for part in row[from..to].chunks(128) {
            out.push((part.len() - 1) as u8);
            out.extend_from_slice(part);
        }
    };
    let (mut at, mut kept) = (0, 0); // kept: where what goes as it is began
    while at < row.len() {
        let v = row[at];
        let n = row[at..].iter().position(|b| *b != v).unwrap_or(row.len() - at);
        if n >= 3 {
            literal(kept, at, out);
            let mut left = n;
            while left > 0 {
                let k = left.min(128);
                out.extend_from_slice(&[(257 - k) as u8, v]); // 1 byte left over: 0, one byte as it is
                left -= k;
            }
            kept = at + n;
        }
        at += n;
    }
    literal(kept, row.len(), out);
}

fn unpack_row(mut d: &[u8], row: &mut [u8]) -> Res<()> {
    let short = || Damage::new("a compressed row is damaged");
    let mut at = 0;
    while at < row.len() {
        let (&n, rest) = d.split_first().ok_or_else(short)?;
        match n {
            0..=127 => {
                let n = n as usize + 1;
                if n > rest.len() || n > row.len() - at {
                    return Err(short());
                }
                row[at..at + n].copy_from_slice(&rest[..n]);
                (d, at) = (&rest[n..], at + n);
            }
            128 => d = rest,
            _ => {
                let n = 257 - n as usize;
                let (&v, rest) = rest.split_first().ok_or_else(short)?;
                row.get_mut(at..at + n).ok_or_else(short)?.fill(v);
                (d, at) = (rest, at + n);
            }
        }
    }
    Ok(())
}

/// What a band of rows becomes: how long each is, the packed rows, whether one is too long to say.
type Band = (Vec<u8>, Vec<u8>, bool);

/// Rows of `stride` bytes packed as a PSD keeps a plane: how many bytes each takes (2 each, or 4 with `wide`), then
/// the packed rows. None when one takes more than 2 bytes can say.
#[pyfunction]
pub fn packbits_pack<'py>(py: Python<'py>, rows: PyBackedBytes, stride: usize, wide: bool) -> PyResult<Option<Bound<'py, PyBytes>>> {
    if stride == 0 || !rows.len().is_multiple_of(stride) {
        return Err(raise(py, Damage::new("the rows don't fit their size")));
    }
    let band = (1usize << 18).div_ceil(stride);
    let count = (rows.len() / stride).div_ceil(band);
    let packed = py.detach(|| {
        let done: Vec<Mutex<Band>> = (0..count).map(|_| Mutex::default()).collect();
        par_for(count, |i| {
            let part = &rows[i * band * stride..((i + 1) * band * stride).min(rows.len())];
            let (mut sizes, mut out, mut over) = (vec![], Vec::with_capacity(part.len() + part.len() / 64 + 16), false);
            for row in part.chunks_exact(stride) {
                let from = out.len();
                pack_row(row, &mut out);
                let n = out.len() - from;
                if wide {
                    sizes.extend_from_slice(&(n as u32).to_be_bytes());
                } else {
                    over |= n > 0xFFFF;
                    sizes.extend_from_slice(&(n as u16).to_be_bytes());
                }
            }
            *done[i].lock().unwrap() = (sizes, out, over);
        });
        done.into_iter().map(|m| m.into_inner().unwrap()).collect::<Vec<_>>()
    });
    if packed.iter().any(|p| p.2) {
        return Ok(None);
    }
    let total = packed.iter().map(|p| p.0.len() + p.1.len()).sum();
    PyBytes::new_with(py, total, |out| {
        let parts = packed.iter().map(|p| &p.0).chain(packed.iter().map(|p| &p.1));
        let mut at = 0;
        for p in parts {
            out[at..at + p.len()].copy_from_slice(p);
            at += p.len();
        }
        Ok(())
    })
    .map(Some)
}

/// A plane of `rows` rows of `stride` bytes from what `packbits_pack` writes, each row read from its own bytes only.
#[pyfunction]
pub fn packbits_unpack<'py>(py: Python<'py>, data: PyBackedBytes, stride: usize, rows: usize, wide: bool) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let w = if wide { 4 } else { 2 };
    let damaged = |s: &str| raise(py, Damage::new(s));
    let table = rows.checked_mul(w).filter(|n| *n <= data.len()).ok_or_else(|| damaged("the row byte counts run past the end of their data"))?;
    let (table, packed) = data.split_at(table);
    let sizes = || table.chunks_exact(w).map(|b| b.iter().fold(0usize, |v, b| v << 8 | *b as usize));
    if sizes().sum::<usize>() > packed.len() {
        return Err(damaged("the compressed rows run past the end of their data"));
    }
    if sizes().any(|n| n * 64 < stride) {
        return Err(damaged("a compressed row is too short for its width")); // before any room is made for it
    }
    let a = PyArray2::<u8>::zeros(py, [rows, stride], false);
    if stride == 0 {
        return Ok(a);
    }
    // Safety: the array was just made and nobody else has it
    let out = unsafe { a.as_slice_mut() }.map_err(|_| damaged("no room for the plane"))?;
    py.detach(|| {
        let mut at = 0;
        out.chunks_exact_mut(stride).zip(sizes()).try_for_each(|(row, n)| {
            at += n;
            unpack_row(&packed[at - n..at], row)
        })
    })
    .map_err(|d| raise(py, d))?;
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_comes_back_from_its_own_bytes() {
        let mut seed = 7u32;
        for n in 1..700usize {
            let most = [1, 2, 3, 40][n % 4];
            let row: Vec<u8> = (0..n)
                .map(|i| {
                    if i % (1 + n % 9) == 0 {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    }
                    ((seed >> 16) % most) as u8
                })
                .collect();
            let (mut p, mut back) = (vec![], vec![9u8; n]);
            pack_row(&row, &mut p);
            unpack_row(&p, &mut back).unwrap();
            assert_eq!(row, back);
            assert!(p.len() <= n + n.div_ceil(128) + n / 3, "{n}: {}", p.len());
            assert!(unpack_row(&p[..p.len() - 1], &mut back).is_err());
        }
    }
}
