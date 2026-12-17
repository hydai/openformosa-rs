use crate::sha256;
use anyhow::{Result, ensure};
use std::{fs::File, io::Read, path::Path};

unsafe extern "C" {
    fn of_ocr_decode(src: *const u8, len: i32, dims: *mut i32) -> *mut u8;
    fn of_ocr_drop(ptr: *mut u8);
    fn of_ocr_resize(
        src: *const u8,
        h: i32,
        w: i32,
        out: *mut u8,
        oh: i32,
        ow: i32,
        smaller: bool,
    ) -> i32;
}

#[derive(Clone)]
pub struct Image {
    pub(super) h: usize,
    pub(super) w: usize,
    pub(super) rgb: Vec<u8>,
}

#[derive(Debug, serde::Serialize)]
pub struct Geometry {
    pub original: [usize; 2],
    pub fitted: [usize; 2],
    pub padded: [usize; 2],
    pub grid: [usize; 2],
    pub visual_tokens: usize,
}

pub(super) struct Prepared {
    pub size: Geometry,
    pub pixels: Vec<f32>,
    #[cfg(test)]
    pub resized: String,
}

fn fitted(h: usize, w: usize) -> (usize, usize, bool) {
    let long = h.max(w);
    let short = h.min(w);
    let bound = 1280. / long as f64;
    let scale = if long > 1280 {
        bound
    } else if short < 48 {
        (48. / short as f64).min(bound)
    } else {
        1.
    };
    if scale == 1. {
        return (h, w, false);
    }
    let size = |v: usize| ((v as f64 * scale).round_ties_even() as usize).max(8);
    (size(h), size(w), scale < 1.)
}

// Reject oversized frames before OpenCV allocates a complete image. JPEG
// lengths include their two-byte length field, but exclude the marker itself.
fn dimensions(data: &[u8]) -> Option<(usize, usize)> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") {
        let word =
            |a: usize| Some(u32::from_be_bytes(data.get(a..a + 4)?.try_into().ok()?) as usize);
        return Some((word(20)?, word(16)?));
    }
    let mut rest = data.strip_prefix(&[255, 216])?;
    while rest.first() == Some(&255) {
        while rest.first() == Some(&255) {
            rest = &rest[1..];
        }
        let (&marker, chunk) = rest.split_first()?;
        if matches!(marker, 0xda | 0xd9) {
            return None;
        }
        let n = u16::from_be_bytes(chunk.get(..2)?.try_into().ok()?) as usize;
        if n < 2 {
            return None;
        }
        let segment = chunk.get(..n)?;
        if matches!(marker,0xc0..=0xc3|0xc5..=0xc7|0xc9..=0xcb|0xcd..=0xcf) {
            let word = |a: usize| {
                Some(u16::from_be_bytes(segment.get(a..a + 2)?.try_into().ok()?) as usize)
            };
            return Some((word(3)?, word(5)?));
        }
        rest = &chunk[n..];
    }
    None
}

impl Image {
    pub fn rgb(h: usize, w: usize, rgb: Vec<u8>) -> Result<Self> {
        ensure!(
            h > 0 && w > 0 && h.saturating_mul(w) <= 24_000_000 && rgb.len() == h * w * 3,
            "invalid RGB shape or size"
        );
        Ok(Self { h, w, rgb })
    }
    pub fn open(path: &Path) -> Result<Self> {
        Self::from_reader(File::open(path)?)
    }
    /// Decode a bounded image from an already opened file or another input stream.
    pub fn from_reader(input: impl Read) -> Result<Self> {
        let mut data = Vec::new();
        const LIMIT: usize = 32 << 20;
        input.take((LIMIT + 1) as u64).read_to_end(&mut data)?;
        ensure!(data.len() <= LIMIT, "expected JPEG or PNG up to 32 MiB");
        Self::decode(&data)
    }
    pub(super) fn decode(data: &[u8]) -> Result<Self> {
        ensure!(
            dimensions(data)
                .is_some_and(|(h, w)| h > 0 && w > 0 && h.saturating_mul(w) <= 24_000_000),
            "expected JPEG or PNG up to 24 MP"
        );
        let mut dims = [0; 2];
        // SAFETY: the encoded slice and two dimension slots live across the call.
        // A successful decoder returns an owned h*w*3 byte buffer, capped at 24 MP.
        unsafe {
            let ptr = of_ocr_decode(data.as_ptr(), data.len() as i32, dims.as_mut_ptr());
            ensure!(!ptr.is_null(), "cannot decode image or image exceeds 24 MP");
            let [h, w] = dims.map(|v| v as usize);
            let rgb = std::slice::from_raw_parts(ptr, h * w * 3).to_vec();
            of_ocr_drop(ptr);
            Self::rgb(h, w, rgb)
        }
    }
    pub fn geometry(&self) -> Geometry {
        let (h, w, _) = fitted(self.h, self.w);
        let (ph, pw) = (h.next_multiple_of(32), w.next_multiple_of(32));
        Geometry {
            original: [self.h, self.w],
            fitted: [h, w],
            padded: [ph, pw],
            grid: [ph / 16, pw / 16],
            visual_tokens: ph / 32 * (pw / 32 + 1),
        }
    }
    pub fn rgb_sha256(&self) -> String {
        sha256(&self.rgb)
    }
    pub(super) fn prepare(&self) -> Result<Prepared> {
        let size = self.geometry();
        let [h, w] = size.fitted;
        let [ph, pw] = size.padded;
        let mut resized = Vec::new();
        let src = if [h, w] == size.original {
            &self.rgb
        } else {
            resized.resize(h * w * 3, 0);
            // SAFETY: constructors check the input length, fitted sides are at most
            // 1280 and the independent output vector has exactly three bytes per pixel.
            let ok = unsafe {
                of_ocr_resize(
                    self.rgb.as_ptr(),
                    self.h as i32,
                    self.w as i32,
                    resized.as_mut_ptr(),
                    h as i32,
                    w as i32,
                    fitted(self.h, self.w).2,
                )
            };
            ensure!(ok != 0, "OpenCV resize failed");
            &resized
        };
        let mut pixels = vec![1.; ph * pw * 3];
        for (dst, row) in pixels.chunks_exact_mut(pw * 3).zip(src.chunks_exact(w * 3)) {
            for (d, &v) in dst.iter_mut().zip(row) {
                *d = v as f32 / 127.5 - 1.;
            }
        }
        Ok(Prepared {
            size,
            pixels,
            #[cfg(test)]
            resized: sha256(src),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_invalid_headers() {
        for bytes in [
            &[255u8, 216, 255, 255][..],
            &[255, 216, 255, 225, 0, 0],
            &[255, 216, 255, 192, 0, 7, 8, 255, 255, 255, 255],
            b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\xff\xff\xff\xff\xff\xff\xff\xff",
        ] {
            assert!(Image::decode(bytes).is_err());
        }
    }
    #[test]
    fn dimensions() {
        assert!(Image::rgb(usize::MAX, 2, vec![]).is_err());
        assert!(Image::rgb(2, 2, vec![0; 11]).is_err());
        assert_eq!(fitted(48, 1280), (48, 1280, false));
        assert_eq!(fitted(1, 1280), (1, 1280, false));
        assert_eq!(fitted(19, 4096), (8, 1280, true));
        assert_eq!(fitted(32, 97), (48, 146, false));
        assert_eq!(fitted(32, 95), (48, 142, false));
    }
}
