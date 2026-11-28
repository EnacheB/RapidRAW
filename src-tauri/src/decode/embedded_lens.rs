//! Lens corrections the camera writes into its own raw files, applied at decode.
//!
//! Each vendor reader turns its maker-specific tags into one neutral form, a
//! `CameraLens`; `correct` knows nothing about vendors. To support another brand,
//! add a reader to `READERS`.
//!
//! Only distortion is applied: bodies that also embed vignetting and lateral CA data
//! (Sony) bake those into the raw pixels already when their in-camera compensation
//! is on, so applying them again would over-correct. Settings can switch the
//! distortion correction off; Lensfun then may correct distortion instead, never
//! both (`lens_correction::LensProfile::without`).

use std::path::Path;

use image::{DynamicImage, Rgb32FImage};
use rawler::formats::tiff::{GenericTiffReader, reader::TiffReader};
use rawler::tags::ExifTag;
use rayon::prelude::*;

use crate::app::settings::AppSettings;
use crate::decode::formats::is_raw_file;
use crate::library::file_ops::read_file_mapped;

/// Where to sample the uncorrected image: at radius `r` (a fraction of the
/// half-diagonal, 0 = centre, 1 = corner) the source point is `r * scale(r)`,
/// with `scale` linearly interpolated between knots.
struct Distortion {
    radii: Vec<f32>,
    scales: Vec<f32>,
}

impl Distortion {
    fn scale_at(&self, r: f32) -> f32 {
        let i = self.radii.partition_point(|&k| k <= r);
        if i == 0 {
            return self.scales[0];
        }
        if i == self.radii.len() {
            return self.scales[i - 1];
        }
        let t = (r - self.radii[i - 1]) / (self.radii[i] - self.radii[i - 1]);
        self.scales[i - 1] + (self.scales[i] - self.scales[i - 1]) * t
    }
}

/// What the camera recorded about one shot's lens.
struct CameraLens {
    distortion: Option<Distortion>,
    /// The camera already corrected these in the raw pixels.
    vignetting_in_raw: bool,
    ca_in_raw: bool,
}

const READERS: &[fn(&[u8]) -> Option<CameraLens>] = &[sony];

fn read(file_bytes: &[u8]) -> Option<CameraLens> {
    READERS.iter().find_map(|read| read(file_bytes))
}

/// Whether the camera-data distortion correction is on in Settings.
pub fn enabled(settings: &AppSettings) -> bool {
    settings.camera_lens_correction.unwrap_or(true)
}

/// `image` with the distortion the camera recorded in `file_bytes` corrected, if it
/// recorded any. Before or after the photo's orientation alike: the curve is
/// radial, in fractions of the half-diagonal, and the zoom fits both axes the same.
pub fn apply(image: DynamicImage, file_bytes: &[u8]) -> DynamicImage {
    let DynamicImage::ImageRgb32F(image) = image else {
        return image;
    };
    let Some(distortion) = read(file_bytes).and_then(|lens| lens.distortion) else {
        return DynamicImage::ImageRgb32F(image);
    };
    let (width, height) = image.dimensions();
    let corrected = correct(image.as_raw(), width as usize, height as usize, &distortion);
    DynamicImage::ImageRgb32F(
        Rgb32FImage::from_raw(width, height, corrected).expect("correct keeps the image size"),
    )
}

/// The lens corrections that are already taken care of for a file, so Lensfun
/// leaves them out.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CameraCorrections {
    /// Corrected at decode: the file carries a distortion curve and the setting is on.
    pub distortion: bool,
    /// The camera already corrected these in the raw pixels.
    pub vignetting: bool,
    pub ca: bool,
}

/// `CameraCorrections` for the RAW at `source`; none for any other file.
pub fn camera_corrections(source: &Path, settings: &AppSettings) -> CameraCorrections {
    if !is_raw_file(source) {
        return CameraCorrections::default();
    }
    let Some(lens) = read_file_mapped(source).ok().and_then(|bytes| read(&bytes)) else {
        return CameraCorrections::default();
    };
    CameraCorrections {
        distortion: lens.distortion.is_some() && enabled(settings),
        vignetting: lens.vignetting_in_raw,
        ca: lens.ca_in_raw,
    }
}

/// Sony: SubIFD tag DistortionCorrParams (0x7037), n values at radii i/(n-1),
/// scale 1 + v/2^14. Reproduces the camera's distortion-corrected JPEGs to ~0.05 px.
/// VignettingCorrection (0x7031) and ChromaticAberrationCorrection (0x7034) are
/// non-zero when the camera compensated those in the raw: on an A7 III its corners
/// then match the camera JPEG's brightness within 2% (CA showed no fringes either,
/// but on too few sharp corners to be sure).
fn sony(file_bytes: &[u8]) -> Option<CameraLens> {
    let tiff = GenericTiffReader::new_with_buffer(file_bytes, 0, 0, None).ok()?;
    let ifd = tiff.find_first_ifd_with_tag(ExifTag::DistortionCorrParams)?;
    let entry = ifd.get_entry(ExifTag::DistortionCorrParams)?;
    let n = entry.force_i16(0) as usize;
    if !(2..=16).contains(&n) || entry.value.count() != n + 1 {
        return None;
    }
    let scales: Vec<f32> = (1..=n)
        .map(|i| 1.0 + entry.force_i16(i) as f32 / 16384.0)
        .collect();
    let distortion = scales.iter().any(|&s| s != 1.0).then(|| Distortion {
        radii: (0..n).map(|i| i as f32 / (n - 1) as f32).collect(),
        scales,
    });
    let flag = |tag| ifd.get_entry(tag).is_some_and(|e| e.force_u16(0) != 0);
    Some(CameraLens {
        distortion,
        vignetting_in_raw: flag(ExifTag::VignettingCorrection),
        ca_in_raw: flag(ExifTag::ChromaticAberrationCorrection),
    })
}

/// The camera's crop: the widest view whose border still samples inside the frame.
/// Pincushion binds at the corners, barrel at the midpoints of the short edges.
fn fit_zoom(cx: f32, cy: f32, inv_half_diagonal: f32, distortion: &Distortion) -> f32 {
    let limit = |dx: f32, dy: f32| {
        let scale = distortion.scale_at(dx.hypot(dy) * inv_half_diagonal);
        (cx / (dx * scale)).min(cy / (dy * scale))
    };
    let top = (0..=cx as u32).map(|x| limit(x as f32, cy));
    let side = (0..=cy as u32).map(|y| limit(cx, y as f32));
    top.chain(side).fold(f32::MAX, f32::min)
}

/// Resamples an interleaved RGB image so that straight lines are straight, zoomed
/// just enough that no empty border shows (as the camera's own JPEG does).
fn correct(pixels: &[f32], width: usize, height: usize, distortion: &Distortion) -> Vec<f32> {
    let (cx, cy) = (width as f32 / 2.0, height as f32 / 2.0);
    let inv_half_diagonal = 1.0 / cx.hypot(cy);
    let zoom = fit_zoom(cx, cy, inv_half_diagonal, distortion);
    let (max_x, max_y) = (width as f32 - 1.0, height as f32 - 1.0);
    let taps = lanczos3_taps();

    let mut out = vec![0.0f32; pixels.len()];
    out.par_chunks_exact_mut(width * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let dy = y as f32 + 0.5 - cy;
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                let dx = x as f32 + 0.5 - cx;
                let scale = zoom * distortion.scale_at(dx.hypot(dy) * inv_half_diagonal);
                lanczos3(
                    pixels,
                    width,
                    height,
                    &taps,
                    (cx + dx * scale - 0.5).clamp(0.0, max_x),
                    (cy + dy * scale - 0.5).clamp(0.0, max_y),
                    pixel,
                );
            }
        });
    out
}

/// The pixel at (`x`, `y`) by Lanczos-3. Every pixel moves by a fraction, so the
/// kernel decides how much fine detail survives: bilinear kept about half the
/// energy at 1/4-3/8 cycles/px, Lanczos-3 all of it (RawTherapee's cubic too,
/// with a slight halo). Its ringing can dip below zero next to bright edges;
/// that is kept, as decode keeps negative light too.
fn lanczos3(
    pixels: &[f32],
    width: usize,
    height: usize,
    taps: &[[f32; 6]],
    x: f32,
    y: f32,
    out: &mut [f32],
) {
    let tap = |pos: f32| {
        let first = pos.floor();
        let phase = ((pos - first) * PHASES as f32).round() as usize;
        (first as isize - 2, &taps[phase])
    };
    let (x0, wx) = tap(x);
    let (y0, wy) = tap(y);
    let mut sum = [0.0f32; 3];
    for (j, wy) in wy.iter().enumerate() {
        let row = (y0 + j as isize).clamp(0, height as isize - 1) as usize * width;
        let mut row_sum = [0.0f32; 3];
        for (i, wx) in wx.iter().enumerate() {
            let col = (x0 + i as isize).clamp(0, width as isize - 1) as usize;
            let p = &pixels[(row + col) * 3..][..3];
            for c in 0..3 {
                row_sum[c] += wx * p[c];
            }
        }
        for c in 0..3 {
            sum[c] += wy * row_sum[c];
        }
    }
    for c in 0..3 {
        out[c] = sum[c];
    }
}

/// Sub-pixel steps of the weight table: positions round by at most 1/512 px.
const PHASES: usize = 256;

/// Lanczos-3 weights of the six source pixels from `floor(pos) - 2`, summing to 1,
/// for each fraction `pos - floor(pos)` = phase / PHASES.
fn lanczos3_taps() -> Vec<[f32; 6]> {
    let sinc = |t: f32| {
        if t.abs() < 1e-6 {
            1.0
        } else {
            let p = std::f32::consts::PI * t;
            p.sin() / p
        }
    };
    (0..=PHASES)
        .map(|phase| {
            let fraction = phase as f32 / PHASES as f32;
            let mut weights: [f32; 6] = std::array::from_fn(|i| {
                let t = fraction + 2.0 - i as f32;
                sinc(t) * sinc(t / 3.0)
            });
            let total: f32 = weights.iter().sum();
            weights.iter_mut().for_each(|w| *w /= total);
            weights
        })
        .collect()
}
