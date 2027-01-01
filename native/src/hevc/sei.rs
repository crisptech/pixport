//! Decoded picture hash SEI messages (H.265 D.2.20, D.3.20): MD5 (RFC 1321), CRC and checksum of
//! each decoded plane.

#[derive(Clone, Debug, PartialEq)]
pub enum Hash {
    Md5([[u8; 16]; 3]),
    Crc([u16; 3]),
    Checksum([u32; 3]),
}

/// The decoded picture hash in an SEI RBSP, if it holds one.
pub fn picture_hash(rbsp: &[u8], comps: usize) -> Option<Hash> {
    let mut i = 0;
    while i + 2 <= rbsp.len() {
        let mut ptype = 0usize;
        while i < rbsp.len() && rbsp[i] == 0xff {
            ptype += 255;
            i += 1;
        }
        ptype += *rbsp.get(i)? as usize;
        i += 1;
        let mut size = 0usize;
        while i < rbsp.len() && rbsp[i] == 0xff {
            size += 255;
            i += 1;
        }
        size += *rbsp.get(i)? as usize;
        i += 1;
        let body = rbsp.get(i..i + size)?;
        if ptype == 132 && !body.is_empty() {
            let kind = body[0];
            let d = &body[1..];
            return match kind {
                0 if d.len() >= 16 * comps => {
                    let mut m = [[0u8; 16]; 3];
                    for (c, slot) in m.iter_mut().enumerate().take(comps) {
                        slot.copy_from_slice(&d[16 * c..16 * c + 16]);
                    }
                    Some(Hash::Md5(m))
                }
                1 if d.len() >= 2 * comps => {
                    let mut v = [0u16; 3];
                    for (c, slot) in v.iter_mut().enumerate().take(comps) {
                        *slot = u16::from_be_bytes([d[2 * c], d[2 * c + 1]]);
                    }
                    Some(Hash::Crc(v))
                }
                2 if d.len() >= 4 * comps => {
                    let mut v = [0u32; 3];
                    for (c, slot) in v.iter_mut().enumerate().take(comps) {
                        *slot = u32::from_be_bytes([d[4 * c], d[4 * c + 1], d[4 * c + 2], d[4 * c + 3]]);
                    }
                    Some(Hash::Checksum(v))
                }
                _ => None,
            };
        }
        i += size;
        if i < rbsp.len() && rbsp[i] == 0x80 && i + 1 == rbsp.len() {
            break; // rbsp_trailing_bits
        }
    }
    None
}

/// pictureData of D-22: the plane's samples as bytes, low byte first when deeper than 8 bits.
fn bytes_of(plane: &[u16], stride: usize, w: usize, h: usize, deep: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * if deep { 2 } else { 1 });
    for y in 0..h {
        for &v in &plane[y * stride..y * stride + w] {
            out.push(v as u8);
            if deep {
                out.push((v >> 8) as u8);
            }
        }
    }
    out
}

/// The hash of one plane, of the kind `like` is.
pub fn plane_hash(kind: &Hash, plane: &[u16], stride: usize, w: usize, h: usize, deep: bool) -> Hash {
    match kind {
        Hash::Md5(_) => {
            let mut m = [[0u8; 16]; 3];
            m[0] = md5(&bytes_of(plane, stride, w, h, deep));
            Hash::Md5(m)
        }
        Hash::Crc(_) => {
            let data = bytes_of(plane, stride, w, h, deep);
            let mut crc: u32 = 0xffff;
            for &byte in data.iter().chain([0u8, 0u8].iter()) {
                for bit in (0..8).rev() {
                    let msb = (crc >> 15) & 1;
                    let b = ((byte >> bit) & 1) as u32;
                    crc = (((crc << 1) + b) & 0xffff) ^ (msb * 0x1021);
                }
            }
            Hash::Crc([crc as u16, 0, 0])
        }
        Hash::Checksum(_) => {
            let mut sum: u32 = 0;
            for y in 0..h {
                for x in 0..w {
                    let mask = ((x & 0xff) ^ (y & 0xff) ^ (x >> 8) ^ (y >> 8)) as u32;
                    let v = plane[y * stride + x] as u32;
                    sum = sum.wrapping_add((v & 0xff) ^ mask);
                    if deep {
                        sum = sum.wrapping_add((v >> 8) ^ mask);
                    }
                }
            }
            Hash::Checksum([sum, 0, 0])
        }
    }
}

/// Whether component c of the hash equals `mine` (from plane_hash).
pub fn matches(sei: &Hash, c: usize, mine: &Hash) -> bool {
    match (sei, mine) {
        (Hash::Md5(a), Hash::Md5(b)) => a[c] == b[0],
        (Hash::Crc(a), Hash::Crc(b)) => a[c] == b[0],
        (Hash::Checksum(a), Hash::Checksum(b)) => a[c] == b[0],
        _ => false,
    }
}

/// MD5 (RFC 1321).
pub fn md5(data: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15,
        21,
    ];
    let k: Vec<u32> = (0..64).map(|i| ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32).collect();
    let mut st: [u32; 4] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_le_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        let [mut a, mut b, mut c, mut d] = st;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let t = d;
            d = c;
            c = b;
            b = b.wrapping_add(a.wrapping_add(f).wrapping_add(k[i]).wrapping_add(m[g]).rotate_left(S[i]));
            a = t;
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
    }
    let mut out = [0u8; 16];
    for i in 0..4 {
        out[4 * i..4 * i + 4].copy_from_slice(&st[i].to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::md5;

    #[test]
    fn md5_known_values() {
        // RFC 1321's test suite
        let hex = |d: [u8; 16]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(md5(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(md5(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(hex(md5(b"12345678901234567890123456789012345678901234567890123456789012345678901234567890")), "57edf4a22be3c955ac49da2e2107b67a");
    }
}
