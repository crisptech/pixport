//! A layered picture that is painted on live: sparse tiles, blend modes, groups, masks, adjustments and undo.
//!
//! Everything is mixed on the processor in floats from the same tiles that are saved, so what is on screen is what a
//! file gets, at 8, 16 and 32 bits a channel. Tiles are 256 pixels square, shared by reference between the layers and
//! the undo steps and copied when written to; where a layer holds nothing it has no tile.
//!
//! - `tiles`: a layer's pixels (or a mask) and its smaller levels for zoomed-out views.
//! - `blend`: the blend modes and how a row of a layer goes over what is below it.
//! - `stack`: layers, groups, clipping and adjustments, mixed row by row.
//! - `view`: the part on screen, kept, with only what changed mixed again.
//! - `brush`: a stroke's dabs.
//! - `pool`: threads kept ready, as starting them takes longer than a dab.
//! - `canvas`: the document with its undo steps.
//! - `py`: the Python class.
use std::sync::OnceLock;

/// Whether this processor has AVX2 (PIXPORT_SIMD=0 says no, for the tests: the results are the same).
pub(crate) fn avx2() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        return std::env::var("PIXPORT_SIMD").as_deref() != Ok("0") && std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        false
    })
}

/// A function compiled twice, plain and for AVX2, the right one picked when it is called.
macro_rules! simd {
    ($(#[$m:meta])* $v:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $body:block) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $v fn $name($($a: $t),*) {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn body($($a: $t),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn fast($($a: $t),*) {
                    body($($a),*)
                }
                if $crate::paint::avx2() {
                    return unsafe { fast($($a),*) };
                }
            }
            body($($a),*)
        }
    };
}

mod blend;
mod brush;
mod canvas;
mod pool;
pub mod py;
mod stack;
mod tiles;
mod view;
