//! Which vector instructions the hot loops may use, picked once at run time. The loops are
//! written once in plain Rust (the reference, built for the baseline SSE2 every x86-64 has) and
//! built a second time for AVX2 where that pays; both give the same numbers. PIXPORT_SIMD=0
//! keeps the baseline build (to compare the two).

use std::sync::OnceLock;

pub fn avx2() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var("PIXPORT_SIMD").is_ok_and(|v| v == "0") {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}
