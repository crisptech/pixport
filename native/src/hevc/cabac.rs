//! The arithmetic decoding engine (H.265 9.3.2.2, 9.3.2.6, 9.3.4.3).
//!
//! ivlOffset is kept together with the next `n` bits of the stream already read: `value` =
//! ivlOffset * 2^n + those bits, so comparisons against ivlCurrRange shift the range instead of
//! reading bit by bit. Reading past the end of the data supplies zero bits (a damaged slice then
//! decodes as garbage and is caught by `overrun`, never by a panic).

use super::tables::{INIT_VALUES, RANGE_TAB_LPS, TRANS_IDX_LPS};

#[derive(Clone)]
pub struct Contexts(pub [u8; super::tables::ctx::COUNT]);

impl Contexts {
    /// 9.3.2.2 for initType 0 at SliceQpY. Each state is (pStateIdx << 1) | valMps.
    pub fn init(slice_qp: i32) -> Contexts {
        let qp = slice_qp.clamp(0, 51);
        let mut c = [0u8; super::tables::ctx::COUNT];
        for (s, &iv) in c.iter_mut().zip(INIT_VALUES.iter()) {
            let slope = (iv >> 4) as i32;
            let offset = (iv & 15) as i32;
            let m = slope * 5 - 45;
            let n = (offset << 3) - 16;
            let pre = (((m * qp) >> 4) + n).clamp(1, 126);
            let mps = (pre > 63) as u8;
            let state = if mps == 1 { pre - 64 } else { 63 - pre } as u8;
            *s = (state << 1) | mps;
        }
        Contexts(c)
    }
}

pub struct Cabac<'a> {
    data: &'a [u8],
    next: usize, // next byte to read
    value: u64,
    n: u32, // bits of look-ahead in value
    range: u32,
}

impl<'a> Cabac<'a> {
    /// 9.3.2.6: starts decoding at data[0].
    pub fn new(data: &'a [u8]) -> Cabac<'a> {
        let mut c = Cabac { data, next: 0, value: 0, n: 0, range: 510 };
        c.refill();
        // ivlOffset = the first 9 bits
        c.n -= 9;
        c
    }

    #[inline(always)]
    fn refill(&mut self) {
        // keep 9 + n <= 64 bits; refill to at least 48 bits of look-ahead
        if self.next + 8 <= self.data.len() && self.n <= 16 {
            let mut w = [0u8; 8];
            w.copy_from_slice(&self.data[self.next..self.next + 8]);
            let take = (55 - self.n) / 8; // bytes that fit: 9 + n + 8 * take <= 64
            let word = u64::from_be_bytes(w);
            self.value = (self.value << (8 * take)) | (word >> (64 - 8 * take));
            self.next += take as usize;
            self.n += 8 * take;
            return;
        }
        while self.n <= 47 {
            let byte = self.data.get(self.next).copied().unwrap_or(0);
            self.next += 1;
            self.value = (self.value << 8) | byte as u64;
            self.n += 8;
        }
    }

    /// Whether decoding consumed bits well past the end of the data (a damaged or cut slice). The
    /// look-ahead itself may run past the end harmlessly.
    pub fn overrun(&self) -> bool {
        self.next * 8 - self.n as usize > self.data.len() * 8 + 16
    }

    /// DecodeDecision (9.3.4.3.2) with renormalization (9.3.4.3.3).
    #[inline(always)]
    pub fn bin(&mut self, ctx: &mut u8) -> u32 {
        let s = *ctx;
        let state = (s >> 1) as usize;
        let mps = (s & 1) as u32;
        let lps = RANGE_TAB_LPS[state][((self.range >> 6) & 3) as usize] as u32;
        self.range -= lps;
        let scaled = (self.range as u64) << self.n;
        let bin;
        if self.value < scaled {
            bin = mps;
            if state < 62 {
                *ctx = s + 2;
            }
            if self.range < 256 {
                self.range <<= 1;
                self.n -= 1;
            }
        } else {
            self.value -= scaled;
            bin = 1 - mps;
            let ns = TRANS_IDX_LPS[state];
            *ctx = (ns << 1) | if state == 0 { 1 - mps as u8 } else { mps as u8 };
            let shift = lps.leading_zeros() - 23; // lps << shift lands in 256..511
            self.range = lps << shift;
            self.n -= shift;
        }
        if self.n < 16 {
            self.refill();
        }
        bin
    }

    /// DecodeBypass (9.3.4.3.4).
    #[inline(always)]
    pub fn bypass(&mut self) -> u32 {
        self.n -= 1;
        let scaled = (self.range as u64) << self.n;
        let bin = if self.value >= scaled {
            self.value -= scaled;
            1
        } else {
            0
        };
        if self.n < 16 {
            self.refill();
        }
        bin
    }

    /// `count` bypass bins (at most 16), most significant first: all at once, as the quotient of
    /// the offset by the range shifted to the last of them (the bins are its binary digits).
    #[inline(always)]
    pub fn bypass_bits(&mut self, count: u32) -> u32 {
        if count <= 1 {
            return if count == 1 { self.bypass() } else { 0 };
        }
        self.n -= count;
        let scaled = (self.range as u64) << self.n;
        let q = self.value / scaled;
        self.value -= q * scaled;
        if self.n < 16 {
            self.refill();
        }
        q as u32
    }

    /// The next 16 bypass bins without reading them (most significant first): between calls at
    /// least 16 bits of look-ahead are always there.
    #[inline(always)]
    pub fn bypass_peek16(&self) -> u32 {
        let scaled = (self.range as u64) << (self.n - 16);
        (self.value / scaled) as u32
    }

    /// Reads the first k (at most 16) of the bins `bypass_peek16` gave.
    #[inline(always)]
    pub fn bypass_skip(&mut self, peek: u32, k: u32) {
        if k == 0 {
            return;
        }
        self.n -= k;
        self.value -= ((peek >> (16 - k)) as u64) * ((self.range as u64) << self.n);
        if self.n < 16 {
            self.refill();
        }
    }

    /// DecodeTerminate (9.3.4.3.5).
    pub fn terminate(&mut self) -> u32 {
        self.range -= 2;
        let scaled = (self.range as u64) << self.n;
        if self.value >= scaled {
            1
        } else {
            if self.range < 256 {
                self.range <<= 1;
                self.n -= 1;
            }
            if self.n < 16 {
                self.refill();
            }
            0
        }
    }

    /// After a terminate bin equal to 1: the byte position following the last bit read into
    /// ivlOffset, rounded up to a byte boundary (where PCM samples or the next substream start).
    pub fn aligned_position(&self) -> usize {
        let bits = self.next * 8 - self.n as usize;
        bits.div_ceil(8)
    }

    /// The unconsumed data from an aligned position on.
    pub fn data(&self) -> &'a [u8] {
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bit-by-bit decoder written straight from 9.3.4.3, the reference for the fast one.
    struct Slow<'a> {
        d: &'a [u8],
        pos: usize,
        range: u32,
        off: u32,
    }

    impl<'a> Slow<'a> {
        fn bit(&mut self) -> u32 {
            let b = if self.pos / 8 < self.d.len() { (self.d[self.pos / 8] >> (7 - self.pos % 8)) & 1 } else { 0 };
            self.pos += 1;
            b as u32
        }
        fn new(d: &'a [u8]) -> Self {
            let mut s = Slow { d, pos: 0, range: 510, off: 0 };
            for _ in 0..9 {
                s.off = (s.off << 1) | s.bit();
            }
            s
        }
        fn bin(&mut self, ctx: &mut u8) -> u32 {
            let state = (*ctx >> 1) as usize;
            let mps = (*ctx & 1) as u32;
            let lps = RANGE_TAB_LPS[state][((self.range >> 6) & 3) as usize] as u32;
            self.range -= lps;
            let bin;
            if self.off >= self.range {
                bin = 1 - mps;
                self.off -= self.range;
                self.range = lps;
                let m = if state == 0 { 1 - mps } else { mps };
                *ctx = (TRANS_IDX_LPS[state] << 1) | m as u8;
            } else {
                bin = mps;
                if state < 62 {
                    *ctx += 2;
                }
            }
            while self.range < 256 {
                self.range <<= 1;
                self.off = (self.off << 1) | self.bit();
            }
            bin
        }
        fn bypass(&mut self) -> u32 {
            self.off = (self.off << 1) | self.bit();
            if self.off >= self.range {
                self.off -= self.range;
                1
            } else {
                0
            }
        }
    }

    #[test]
    fn fast_engine_matches_the_bitwise_one() {
        let mut seed = 12345u32;
        let mut data = vec![0u8; 4000];
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            *b = (seed >> 16) as u8;
        }
        let mut fast = Cabac::new(&data);
        let mut slow = Slow::new(&data);
        let mut c1 = Contexts::init(30).0;
        let mut c2 = c1;
        for i in 0..20000usize {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            let k = (seed >> 20) as usize % c1.len();
            if i % 7 == 0 {
                // a run of bypass bins at once against the same bins one by one
                let k = 2 + (seed >> 8) % 15;
                let mut want = 0;
                for _ in 0..k {
                    want = (want << 1) | slow.bypass();
                }
                assert_eq!(fast.bypass_bits(k), want, "{k} bypass bins at {i}");
            } else if i % 3 == 0 {
                assert_eq!(fast.bypass(), slow.bypass(), "bypass bin {i}");
            } else {
                assert_eq!(fast.bin(&mut c1[k]), slow.bin(&mut c2[k]), "bin {i}");
            }
            assert_eq!(c1, c2);
        }
    }
}
