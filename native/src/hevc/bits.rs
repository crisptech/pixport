//! NAL units and RBSP bit reading (H.265 clauses 7.2, 7.3.1, 9.2): start codes, emulation prevention
//! bytes, fixed-length and Exp-Golomb codes.

use super::{bad, Res};

/// Where the NAL units of a byte stream (Annex B) start and end.
pub fn annexb_units(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let n = data.len();
    let mut i = 0;
    let mut start: Option<usize> = None;
    while i + 2 < n {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            if let Some(s) = start {
                let mut e = i;
                while e > s && data[e - 1] == 0 {
                    e -= 1; // trailing_zero_8bits and the zero_byte of a 4-byte start code
                }
                if e > s {
                    out.push(&data[s..e]);
                }
            }
            i += 3;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        let mut e = n;
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        if e > s {
            out.push(&data[s..e]);
        }
    }
    out
}

/// The NAL units of a length-prefixed sample (ISO/IEC 14496-15, as HEIF items carry them).
pub fn length_units(data: &[u8], size_len: usize) -> Res<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < data.len() {
        if i + size_len > data.len() {
            return Err(bad("an HEVC sample is cut short (a NAL unit length)"));
        }
        let mut len = 0usize;
        for k in 0..size_len {
            len = (len << 8) | data[i + k] as usize;
        }
        i += size_len;
        if len > data.len() - i {
            return Err(bad("an HEVC sample is cut short (a NAL unit runs past its end)"));
        }
        if len > 0 {
            out.push(&data[i..i + len]);
        }
        i += len;
    }
    Ok(out)
}

/// A NAL unit's payload without its emulation prevention bytes, and where those bytes were (their
/// offsets in the escaped payload), which the entry points of slice data count.
pub fn unescape(payload: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let mut out = Vec::with_capacity(payload.len());
    let mut removed = Vec::new();
    let mut zeros = 0;
    for (i, &b) in payload.iter().enumerate() {
        if zeros >= 2 && b == 3 {
            removed.push(i);
            zeros = 0;
            continue;
        }
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
        out.push(b);
    }
    (out, removed)
}

/// Bit reader over an RBSP, most significant bit first. Reading past the end is an error.
pub struct Bits<'a> {
    data: &'a [u8],
    pos: usize, // in bits
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Bits { data, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    pub fn u(&mut self, n: u32) -> Res<u32> {
        debug_assert!(n <= 32);
        if n == 0 {
            return Ok(0);
        }
        if self.pos + n as usize > self.data.len() * 8 {
            return Err(bad("a parameter set or header is cut short"));
        }
        let mut v: u64 = 0;
        let mut p = self.pos;
        let end = p + n as usize;
        while p < end {
            let byte = self.data[p >> 3] as u64;
            let off = p & 7;
            let take = (8 - off).min(end - p);
            let bits = (byte >> (8 - off - take)) & ((1u64 << take) - 1);
            v = (v << take) | bits;
            p += take;
        }
        self.pos = end;
        Ok(v as u32)
    }

    pub fn flag(&mut self) -> Res<bool> {
        Ok(self.u(1)? == 1)
    }

    pub fn skip(&mut self, n: usize) -> Res<()> {
        if self.pos + n > self.data.len() * 8 {
            return Err(bad("a parameter set or header is cut short"));
        }
        self.pos += n;
        Ok(())
    }

    /// ue(v) (9.2), up to 2^32 - 2.
    pub fn ue(&mut self) -> Res<u32> {
        let mut zeros = 0;
        while self.u(1)? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err(bad("a parameter set holds an impossible number (Exp-Golomb code too long)"));
            }
        }
        let rest = self.u(zeros)? as u64;
        Ok(((1u64 << zeros) - 1 + rest).min(u32::MAX as u64) as u32)
    }

    /// ue(v) that must not exceed max.
    pub fn ue_max(&mut self, max: u32, what: &str) -> Res<u32> {
        let v = self.ue()?;
        if v > max {
            return Err(bad(&format!("{what} is out of range ({v})")));
        }
        Ok(v)
    }

    /// se(v) (9.2.2).
    pub fn se(&mut self) -> Res<i32> {
        let k = self.ue()? as i64;
        Ok(if k & 1 == 1 { (k + 1) / 2 } else { -(k / 2) } as i32)
    }

    pub fn se_range(&mut self, lo: i32, hi: i32, what: &str) -> Res<i32> {
        let v = self.se()?;
        if v < lo || v > hi {
            return Err(bad(&format!("{what} is out of range ({v})")));
        }
        Ok(v)
    }

    pub fn byte_aligned(&self) -> bool {
        self.pos & 7 == 0
    }

    /// more_rbsp_data(): anything left before the rbsp_stop_one_bit.
    pub fn more_rbsp_data(&self) -> bool {
        let total = self.data.len() * 8;
        if self.pos >= total {
            return false;
        }
        // find the last 1 bit in the data: that is the stop bit
        let mut last = self.data.len();
        while last > 0 && self.data[last - 1] == 0 {
            last -= 1;
        }
        if last == 0 {
            return false;
        }
        let b = self.data[last - 1];
        let stop = (last - 1) * 8 + (7 - b.trailing_zeros() as usize);
        self.pos < stop
    }

    /// The byte position after alignment (the slice data start after byte_alignment()).
    pub fn byte_pos(&self) -> usize {
        self.pos.div_ceil(8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_golomb() {
        // 1 | 010 | 011 | 00100 | 00101 -> 0, 1, 2, 3, 4
        let data = [0b1010_0110, 0b0100_0010, 0b1000_0000];
        let mut b = Bits::new(&data);
        assert_eq!(b.ue().unwrap(), 0);
        assert_eq!(b.ue().unwrap(), 1);
        assert_eq!(b.ue().unwrap(), 2);
        assert_eq!(b.ue().unwrap(), 3);
        assert_eq!(b.ue().unwrap(), 4);
        let data = [0b0100_1100, 0b1000_0000];
        let mut b = Bits::new(&data);
        assert_eq!(b.se().unwrap(), 1); // 010
        assert_eq!(b.se().unwrap(), -1); // 011
        assert!(b.u(16).is_err());
    }

    #[test]
    fn emulation_prevention() {
        let (out, removed) = unescape(&[1, 0, 0, 3, 1, 0, 0, 3, 0, 3]);
        assert_eq!(out, vec![1, 0, 0, 1, 0, 0, 0, 3]);
        assert_eq!(removed, vec![3, 7]);
        let units = annexb_units(&[0, 0, 0, 1, 0x40, 1, 0, 0, 1, 0x42, 1, 0, 0]);
        assert_eq!(units, vec![&[0x40u8, 1][..], &[0x42u8, 1][..]]);
    }
}
