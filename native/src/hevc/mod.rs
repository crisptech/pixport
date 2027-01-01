//! An HEVC (H.265) decoder for intra pictures, written from Rec. ITU-T H.265 (01/2026): Main,
//! Main 10 and Main Still Picture streams, 4:2:0 and monochrome, as HEIF stores its pictures. P and
//! B slices are refused (`Unsupported`), as are 4:2:2, 4:4:4 and the range, screen content,
//! multilayer and 3D extensions in use. Nothing here panics on bad input: every failure is an Error.

pub mod bits;
pub mod cabac;
pub mod ctu;
pub mod decoder;
pub mod filter;
pub mod intra;
pub mod params;
pub mod picture;
pub mod sei;
pub mod simd;
pub mod slice;
pub mod tables;
pub mod transform;

#[derive(Debug, Clone)]
pub enum Error {
    /// the data is damaged, cut short or impossible
    Bad(String),
    /// valid, but uses something this decoder doesn't do
    Unsupported(String),
    /// larger than the pixel budget
    TooLarge(String),
}

pub type Res<T> = Result<T, Error>;

pub fn bad(msg: &str) -> Error {
    Error::Bad(msg.to_string())
}

pub fn unsupported(msg: &str) -> Error {
    Error::Unsupported(msg.to_string())
}

pub fn too_large(w: u32, h: u32, budget: u64) -> Error {
    Error::TooLarge(format!("The picture ({w} x {h} pixels) is larger than pixport decodes ({budget} pixels; pass max_pixels= to allow more)"))
}

impl Error {
    pub fn message(&self) -> &str {
        match self {
            Error::Bad(m) | Error::Unsupported(m) | Error::TooLarge(m) => m,
        }
    }
}

/// Decodes every NAL unit of `units` in order.
pub fn decode_units(units: &[&[u8]], opts: decoder::Options) -> Res<decoder::Decoder> {
    let mut d = decoder::Decoder::new(opts);
    for u in units {
        d.nal(u)?;
    }
    d.finish()?;
    Ok(d)
}
