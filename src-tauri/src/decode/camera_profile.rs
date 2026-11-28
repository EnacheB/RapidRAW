//! DNG camera profiles (.dcp): the per-camera colour and look that Lightroom/ACR,
//! RawTherapee and ART give a RAW before any edit.
//!
//! A profile does two jobs, and they sit at different points of the pipeline:
//!
//! - **Colour**: the ForwardMatrix (or ColorMatrix) and the HueSatMap, both blended for
//!   the white the user chose. The table assumes grey is already grey, which only holds
//!   at that white, so it runs in the render's white balance stage, not at decode
//!   (see [`ProfileColour`]). Decode stays on the generic matrix as shot, and the stage
//!   goes back to camera RGB from there. "Camera profiles" in the settings switches
//!   it on; off, the stage uses the generic matrices.
//! - **Look**: BaselineExposureOffset, the LookTable and the hue-preserving
//!   ProfileToneCurve, a rendering offered as the "Profile" tone mapper next to Basic
//!   and AgX (`render/camera_profile.rs`).
//!
//! Both follow the DNG SDK's order, with the user's edits between them:
//!
//! ```text
//! decode: camera RGB -> balanced as shot -> generic matrix -> working space
//! colour: working space -> balanced camera RGB for the chosen white
//!           -> blended ForwardMatrix -> ProPhoto -> HueSatMap -> working space
//! look:   working space -> ProPhoto -> BaselineExposureOffset -> LookTable
//!           -> ProfileToneCurve (RGBTone) -> display
//! ```
//!
//! Profiles are found by camera model in `<app data>/camera_profiles`, then in the
//! RawTherapee and ART profile folders.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use glam::{DMat3, DVec2, DVec3, Mat3, Vec3};
use image::DynamicImage;
use rawler::formats::tiff::{GenericTiffReader, Value, reader::TiffReader};
use rayon::prelude::*;

use crate::app::settings::{AppSettings, load_settings};
use crate::decode::as_shot::AsShot;
use crate::decode::camera_colour::{CameraColour, CameraMatrices};
use crate::decode::white_balance::WhiteBalance;
use crate::render::color_space::{
    PRO_PHOTO_RGB, WHITE_D50, chromatic_adaptation, chromaticity_to_xyz, prophoto_to_working,
    srgb_decode, srgb_encode, xyz_to_chromaticity,
};

/// The `toneMapper` adjustment value that selects the profile's look.
pub const TONE_MAPPER_ID: &str = "profile";
/// The shader's `tonemapper_mode` for it.
pub const TONE_MAPPER_MODE: u32 = 2;

/// Tone curve samples on [0, 1], linearly interpolated by both renderers.
pub const TONE_SAMPLES: usize = 4096;

/// Folders searched for `<Make> <Model>*.dcp`, after the user's own folder.
const SYSTEM_PROFILE_DIRS: &[&str] = &[
    "/usr/share/rawtherapee/dcpprofiles",
    "/usr/share/ART/dcpprofiles",
    "/usr/local/share/rawtherapee/dcpprofiles",
];

fn d50_xyz() -> DVec3 {
    chromaticity_to_xyz(WHITE_D50)
}

/// DNG SDK `IlluminantToTemperature`.
fn illuminant_temperature(illuminant: u16) -> f64 {
    match illuminant {
        3 | 17 => 2850.0,
        24 => 3200.0,
        23 => 5000.0,
        1 | 4 | 9 | 18 | 20 => 5500.0,
        10 | 19 | 21 => 6500.0,
        11 | 22 => 7500.0,
        12 => 6400.0,
        13 => 5050.0,
        2 | 14 => 4150.0,
        15 => 3525.0,
        16 => 2925.0,
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------
// HueSatMap and LookTable

/// A HueSatMap or LookTable: (hue shift in degrees, saturation scale, value scale)
/// per (value, hue, saturation) division, the DNG storage order.
#[derive(Clone, Debug)]
pub struct HsvTable {
    pub hue: u32,
    pub sat: u32,
    pub val: u32,
    /// The value axis is sRGB-encoded. The encoding belongs to the value divisions, so a
    /// table without them (2.5D) has none, as in the DNG SDK.
    pub srgb: bool,
    pub data: Vec<[f32; 3]>,
}

impl HsvTable {
    fn new(dims: &[u32], data: &[f32], srgb: bool) -> Option<Self> {
        let (hue, sat, val) = (*dims.first()?, *dims.get(1)?, *dims.get(2)?.max(&1));
        let n = (hue * sat * val) as usize;
        if hue < 2 || sat < 2 || data.len() < n * 3 {
            return None;
        }
        Some(Self {
            hue,
            sat,
            val,
            srgb: srgb && val >= 2,
            data: data.as_chunks::<3>().0[..n].to_vec(),
        })
    }

    fn same_shape(&self, other: &Self) -> bool {
        (self.hue, self.sat, self.val, self.srgb) == (other.hue, other.sat, other.val, other.srgb)
    }

    fn entry(&self, h: u32, s: u32, v: u32) -> [f32; 3] {
        self.data[((v * self.hue + h) * self.sat + s) as usize]
    }

    /// The table's entry for an HSV colour (hue in [0, 6)): hue shift in degrees,
    /// saturation scale and value scale, interpolated as the DNG SDK's
    /// `RefBaselineHueSatMap` does.
    fn modifier(&self, [h, s, v]: [f32; 3]) -> [f32; 3] {
        let h_scaled = h * self.hue as f32 / 6.0;
        let s_scaled = s * (self.sat - 1) as f32;
        let mut h0 = h_scaled as u32;
        let s0 = (s_scaled as u32).min(self.sat - 2);
        let mut h1 = h0 + 1;
        if h0 >= self.hue - 1 {
            h0 = self.hue - 1;
            h1 = 0;
        }
        let hf = h_scaled - h0 as f32;
        let sf = s_scaled - s0 as f32;
        let bilinear = |v: u32| -> [f32; 3] {
            let (e00, e01) = (self.entry(h0, s0, v), self.entry(h1, s0, v));
            let (e10, e11) = (self.entry(h0, s0 + 1, v), self.entry(h1, s0 + 1, v));
            [0, 1, 2].map(|i| {
                let lo = e00[i] + (e01[i] - e00[i]) * hf;
                let hi = e10[i] + (e11[i] - e10[i]) * hf;
                lo + (hi - lo) * sf
            })
        };
        if self.val < 2 {
            return bilinear(0);
        }
        let v = v.min(1.0);
        let v_encoded = if self.srgb { srgb_encode(v) } else { v };
        let v_scaled = v_encoded * (self.val - 1) as f32;
        let v0 = (v_scaled as u32).min(self.val - 2);
        let vf = v_scaled - v0 as f32;
        let (a, b) = (bilinear(v0), bilinear(v0 + 1));
        [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * vf)
    }
}

/// A HueSatMap or LookTable applied to a linear colour in the table's space (ProPhoto).
/// Tables cover values up to 1.0, as the DNG SDK feeds them; [`CameraProfile::apply_hue_sat_map`]
/// is the caller with brighter scene light. With a second table, `weight` is the first
/// one's share. The CPU reference for `cp_apply_tables` in
/// `shaders/camera_profile_tables.wgsl`.
pub fn apply_tables(a: &HsvTable, b: Option<&HsvTable>, weight: f32, c: [f32; 3]) -> [f32; 3] {
    let [mut h, mut s, mut v] = rgb_to_hsv(c.map(|x| x.max(0.0)));
    let mut m = a.modifier([h, s, v]);
    if let Some(b) = b {
        let mb = b.modifier([h, s, v]);
        m = [0, 1, 2].map(|i| mb[i] + (m[i] - mb[i]) * weight);
    }
    h += m[0] * (6.0 / 360.0);
    s = (s * m[1]).min(1.0);
    v = if a.srgb {
        srgb_decode((srgb_encode(v.min(1.0)) * m[2]).clamp(0.0, 1.0))
    } else {
        v * m[2]
    };
    hsv_to_rgb([h, s, v])
}

/// DNG SDK `DNG_RGBtoHSV`: hue in [0, 6).
pub fn rgb_to_hsv([r, g, b]: [f32; 3]) -> [f32; 3] {
    let v = r.max(g).max(b);
    let gap = v - r.min(g).min(b);
    if gap <= 0.0 {
        return [0.0, 0.0, v];
    }
    let h = if r == v {
        let h = (g - b) / gap;
        if h < 0.0 { h + 6.0 } else { h }
    } else if g == v {
        2.0 + (b - r) / gap
    } else {
        4.0 + (r - g) / gap
    };
    [h, gap / v, v]
}

/// DNG SDK `DNG_HSVtoRGB`.
fn hsv_to_rgb([mut h, s, v]: [f32; 3]) -> [f32; 3] {
    if s <= 0.0 {
        return [v, v, v];
    }
    if h < 0.0 {
        h += 6.0;
    }
    if h >= 6.0 {
        h -= 6.0;
    }
    let i = (h as u32).min(5);
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

// ---------------------------------------------------------------------------
// Profile file

/// A parsed .dcp file.
#[derive(Debug, Clone)]
pub struct CameraProfile {
    /// ProfileName, else the file name.
    pub name: String,
    illuminants: [u16; 2],
    color_matrix: [Option<DMat3>; 2],
    forward_matrix: [Option<DMat3>; 2],
    /// The two calibrations' HueSatMaps; the second is None when the file has one, or
    /// when the two differ in shape (the first then stands alone).
    pub(crate) hue_sat_map: Option<(HsvTable, Option<HsvTable>)>,
    pub(crate) look_table: Option<HsvTable>,
    /// ProfileToneCurve resampled to `TONE_SAMPLES` points, or None.
    pub(crate) tone_curve: Option<Vec<f32>>,
    /// Linear gain of BaselineExposureOffset.
    pub(crate) baseline_gain: f32,
}

/// A DCP's tags: a TIFF-structured file with one IFD.
struct Ifd(GenericTiffReader);

impl Ifd {
    fn parse(buf: &[u8]) -> Result<Self, String> {
        if !matches!(buf.get(..2), Some(b"II" | b"MM")) {
            return Err("not a DCP/TIFF file".into());
        }
        GenericTiffReader::new_with_buffer(buf, 0, 0, Some(1))
            .map(Self)
            .map_err(|e| format!("not a DCP/TIFF file: {e}"))
    }

    fn value(&self, tag: u16) -> Option<&Value> {
        Some(&self.0.chains().first()?.get_entry(tag)?.value)
    }

    /// Any numeric tag as f64s.
    fn numbers(&self, tag: u16) -> Option<Vec<f64>> {
        fn all<T: Copy>(v: &[T], f: impl Fn(T) -> f64) -> Vec<f64> {
            v.iter().map(|&x| f(x)).collect()
        }
        Some(match self.value(tag)? {
            Value::Short(v) => all(v, f64::from),
            Value::Long(v) => all(v, f64::from),
            Value::Rational(v) => all(v, |r| r.n as f64 / r.d.max(1) as f64),
            Value::SLong(v) => all(v, f64::from),
            Value::SRational(v) => all(v, |r| r.n as f64 / if r.d == 0 { 1.0 } else { r.d as f64 }),
            Value::Float(v) => all(v, f64::from),
            Value::Double(v) => v.clone(),
            _ => return None,
        })
    }

    fn floats(&self, tag: u16) -> Option<Vec<f32>> {
        Some(self.numbers(tag)?.into_iter().map(|v| v as f32).collect())
    }

    fn u32s(&self, tag: u16) -> Option<Vec<u32>> {
        Some(self.numbers(tag)?.into_iter().map(|v| v as u32).collect())
    }

    /// A 3x3 matrix tag, rows in file order.
    fn matrix(&self, tag: u16) -> Option<DMat3> {
        let v = self.numbers(tag)?;
        (v.len() == 9).then(|| DMat3::from_cols_array(&v.try_into().unwrap()).transpose())
    }

    fn string(&self, tag: u16) -> Option<String> {
        let text = match self.value(tag)? {
            Value::Ascii(text) => text.strings().join(" "),
            Value::Byte(bytes) => String::from_utf8_lossy(bytes).into_owned(),
            _ => return None,
        };
        Some(text.trim_end_matches('\0').trim().to_string())
    }
}

fn invert(m: DMat3) -> Option<DMat3> {
    (m.determinant().abs() >= 1e-12).then(|| m.inverse())
}

impl CameraProfile {
    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        let ifd = Ifd::parse(buf)?;
        // DNG SDK `NormalizeColorMatrix`: PCS white just saturates the camera.
        let color_matrix = [50721, 50722].map(|tag| {
            ifd.matrix(tag).map(|m| {
                let max = (m * d50_xyz()).max_element();
                if max > 0.0 { m * (1.0 / max) } else { m }
            })
        });
        if color_matrix[0].is_none() {
            return Err("profile has no ColorMatrix1".into());
        }
        // DNG SDK `NormalizeForwardMatrix`: camera (1,1,1) maps to the D50 white.
        let forward_matrix = [50964, 50965].map(|tag| {
            ifd.matrix(tag).map(|m| {
                let xyz = m * DVec3::ONE;
                let scale = d50_xyz() / xyz;
                DMat3::from_diagonal(DVec3::select(xyz.cmpne(DVec3::ZERO), scale, DVec3::ONE)) * m
            })
        });
        let hsm_dims = ifd.u32s(50937).unwrap_or_default();
        let hsm_srgb = ifd.u32s(51107).and_then(|v| v.first().copied()) == Some(1);
        let [map1, map2] = [50938, 50939].map(|tag| {
            ifd.floats(tag)
                .and_then(|d| HsvTable::new(&hsm_dims, &d, hsm_srgb))
        });
        let hue_sat_map = match (map1, map2) {
            (Some(a), Some(b)) => Some(if a.same_shape(&b) {
                (a, Some(b))
            } else {
                (a, None)
            }),
            (Some(a), None) | (None, Some(a)) => Some((a, None)),
            (None, None) => None,
        };
        let look_srgb = ifd.u32s(51108).and_then(|v| v.first().copied()) == Some(1);
        let look_table = ifd
            .u32s(50981)
            .zip(ifd.floats(50982))
            .and_then(|(dims, data)| HsvTable::new(&dims, &data, look_srgb));
        let tone_curve = ifd.numbers(50940).and_then(|v| resample_tone_curve(&v));
        let illuminant = |tag| ifd.u32s(tag).and_then(|v| v.first().copied()).unwrap_or(0) as u16;
        let baseline_exposure_offset = ifd
            .numbers(51109)
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0);
        Ok(Self {
            name: ifd.string(50936).unwrap_or_default(),
            illuminants: [illuminant(50778), illuminant(50779)],
            color_matrix,
            forward_matrix,
            hue_sat_map,
            look_table,
            tone_curve,
            baseline_gain: baseline_exposure_offset.exp2() as f32,
        })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let mut profile = Self::parse(&std::fs::read(path).map_err(|e| e.to_string())?)?;
        if profile.name.is_empty() {
            profile.name = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
        }
        Ok(profile)
    }

    /// Weight of the first calibration set at colour temperature `t` (inverse-temperature
    /// interpolation between the two calibration illuminants, as in the DNG SDK).
    pub(crate) fn weight1(&self, t: f64) -> f64 {
        let (t1, t2) = (
            illuminant_temperature(self.illuminants[0]),
            illuminant_temperature(self.illuminants[1]),
        );
        if self.color_matrix[1].is_none() || t1 <= 0.0 || t2 <= 0.0 || t1 == t2 {
            return 1.0;
        }
        let (lo, hi) = (t1.min(t2), t1.max(t2));
        let w_lo = if t <= lo {
            1.0
        } else if t >= hi {
            0.0
        } else {
            (1.0 / t - 1.0 / hi) / (1.0 / lo - 1.0 / hi)
        };
        if t1 < t2 { w_lo } else { 1.0 - w_lo }
    }

    fn blended(pair: &[Option<DMat3>; 2], w: f64) -> Option<DMat3> {
        match pair {
            [Some(a), Some(b)] => Some(*a * w + *b * (1.0 - w)),
            [Some(a), None] | [None, Some(a)] => Some(*a),
            [None, None] => None,
        }
    }

    fn temperature(white: DVec2) -> f64 {
        WhiteBalance::from_xy(white.x, white.y).temperature
    }

    /// The profile's XYZ to camera matrix for light of chromaticity `white`.
    pub(crate) fn xyz_to_camera(&self, white: DVec2) -> DMat3 {
        Self::blended(&self.color_matrix, self.weight1(Self::temperature(white))).unwrap()
    }

    /// DNG SDK `NeutralToXY`: the white point whose camera response is `neutral`.
    pub(crate) fn neutral_to_xy(&self, neutral: DVec3) -> DVec2 {
        let mut last = WHITE_D50;
        for pass in 0..30 {
            let Some(inverse) = invert(self.xyz_to_camera(last)) else {
                return last;
            };
            let mut next = xyz_to_chromaticity(inverse * neutral);
            if (next - last).abs().element_sum() < 1e-7 {
                return next;
            }
            if pass == 29 {
                next = (last + next) * 0.5;
            }
            last = next;
        }
        last
    }

    /// DNG SDK `dng_color_spec`: camera RGB to XYZ D50 for a shot whose camera
    /// neutral is `neutral`, plus the weight of calibration set 1.
    fn camera_to_xyz(&self, neutral: DVec3) -> Option<(DMat3, f64)> {
        let white = self.neutral_to_xy(neutral);
        let w = self.weight1(Self::temperature(white));
        let color_matrix = self.xyz_to_camera(white);
        let m = if let Some(forward) = Self::blended(&self.forward_matrix, w) {
            let max = (color_matrix * chromaticity_to_xyz(white)).max_element();
            if max <= 0.0 {
                return None;
            }
            let cw = ((color_matrix * chromaticity_to_xyz(white)) / max)
                .clamp(DVec3::splat(0.001), DVec3::ONE);
            forward * DMat3::from_diagonal(DVec3::ONE / cw)
        } else {
            let adapt = chromatic_adaptation(d50_xyz(), chromaticity_to_xyz(white));
            let pcs_to_camera = color_matrix * adapt;
            let max = (pcs_to_camera * d50_xyz()).max_element();
            invert(pcs_to_camera * (1.0 / max.max(1e-6)))?
        };
        Some((m, w))
    }

    /// Balanced camera RGB to ProPhoto for a shot that rawler balances with camera
    /// multipliers `multipliers`, plus the weight of calibration set 1 for that white.
    /// The DNG SDK scales white to clip with its brightest camera channel, rawler just
    /// multiplies by the multipliers. Keep rawler's scale: a profile changes colour,
    /// not exposure.
    fn balanced_to_prophoto(&self, multipliers: [f32; 3]) -> Option<(DMat3, f64)> {
        let neutral = DVec3::from_array(multipliers.map(|m| 1.0 / m as f64));
        let max = neutral.max_element();
        let (camera_to_xyz, w) = self.camera_to_xyz(neutral / max)?;
        let matrix = invert(PRO_PHOTO_RGB.to_xyz())? * camera_to_xyz * (1.0 / max);
        Some((matrix * DMat3::from_diagonal(neutral), w))
    }
}

/// Natural cubic spline through the (x, y) pairs, sampled at `TONE_SAMPLES` points.
fn resample_tone_curve(pairs: &[f64]) -> Option<Vec<f32>> {
    let pts: Vec<(f64, f64)> = pairs
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[x, y]| (x, y))
        .collect();
    let n = pts.len();
    if n < 2 || pts.windows(2).any(|w| w[1].0 <= w[0].0) {
        return None;
    }
    // Second derivatives, zero at both ends.
    let mut m = vec![0.0; n];
    if n > 2 {
        let (mut c, mut d) = (vec![0.0; n], vec![0.0; n]);
        for i in 1..n - 1 {
            let (h0, h1) = (pts[i].0 - pts[i - 1].0, pts[i + 1].0 - pts[i].0);
            let rhs = 6.0 * ((pts[i + 1].1 - pts[i].1) / h1 - (pts[i].1 - pts[i - 1].1) / h0);
            let denom = 2.0 * (h0 + h1) - h0 * c[i - 1];
            c[i] = h1 / denom;
            d[i] = (rhs - h0 * d[i - 1]) / denom;
        }
        for i in (1..n - 1).rev() {
            m[i] = d[i] - c[i] * m[i + 1];
        }
    }
    let mut seg = 0;
    Some(
        (0..TONE_SAMPLES)
            .map(|i| {
                let x = (i as f64 / (TONE_SAMPLES - 1) as f64).clamp(pts[0].0, pts[n - 1].0);
                while seg < n - 2 && x > pts[seg + 1].0 {
                    seg += 1;
                }
                let (x0, y0, x1, y1) = (pts[seg].0, pts[seg].1, pts[seg + 1].0, pts[seg + 1].1);
                let h = x1 - x0;
                let (a, b) = ((x1 - x) / h, (x - x0) / h);
                let y = a * y0
                    + b * y1
                    + ((a * a * a - a) * m[seg] + (b * b * b - b) * m[seg + 1]) * h * h / 6.0;
                y.clamp(0.0, 1.0) as f32
            })
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// Colour, applied by the white balance stage

/// A camera's colour through its DNG profile: the profile's matrices for the white,
/// and its HueSatMap (which the stage applies after the matrix, on the GPU). The
/// camera's generic matrices stay what decode did, so the stage goes back to camera
/// RGB from them.
pub struct ProfileColour<'a> {
    pub camera: &'a CameraMatrices,
    pub profile: &'a CameraProfile,
}

impl CameraColour for ProfileColour<'_> {
    fn shot_multipliers(&self) -> [f32; 3] {
        self.camera.shot_multipliers()
    }

    fn light(&self, white: WhiteBalance) -> DVec3 {
        let (x, y) = white.to_xy();
        let xy = DVec2::new(x, y);
        self.profile.xyz_to_camera(xy) * chromaticity_to_xyz(xy)
    }

    fn decoded(&self, multipliers: [f32; 3]) -> Option<DMat3> {
        self.camera.decoded(multipliers)
    }

    fn balanced_to_working(&self, multipliers: [f32; 3]) -> Option<DMat3> {
        let (to_prophoto, _) = self.profile.balanced_to_prophoto(multipliers)?;
        Some(prophoto_to_working() * to_prophoto)
    }

    fn white_of(&self, light: DVec3) -> Option<WhiteBalance> {
        let xy = self.profile.neutral_to_xy(light);
        (xy.is_finite()).then(|| WhiteBalance::from_xy(xy.x, xy.y))
    }

    fn hue_sat_weight(&self, multipliers: [f32; 3]) -> Option<f32> {
        self.profile.hue_sat_map.as_ref()?;
        let (_, weight) = self.profile.balanced_to_prophoto(multipliers)?;
        Some(weight as f32)
    }
}

pub(crate) static PROPHOTO_TO_WORKING: LazyLock<Mat3> =
    LazyLock::new(|| prophoto_to_working().as_mat3());
pub(crate) static WORKING_TO_PROPHOTO: LazyLock<Mat3> =
    LazyLock::new(|| prophoto_to_working().inverse().as_mat3());

impl CameraProfile {
    /// The HueSatMap of the white balance stage on a linear working-space colour already
    /// balanced for its white; `weight` is the first calibration's share
    /// (`WhiteMove::hue_sat_weight`). The table ends at 1.0 and scene light does not, so a
    /// brighter colour takes the entry of the same colour at 1.0 and keeps its
    /// brightness. The CPU reference for `wb_apply` in `shaders/white_balance.wgsl`.
    pub fn apply_hue_sat_map(&self, weight: f32, working: [f32; 3]) -> [f32; 3] {
        let Some((a, b)) = &self.hue_sat_map else {
            return working;
        };
        let c = *WORKING_TO_PROPHOTO * Vec3::from_array(working);
        let peak = c.max_element().max(1.0);
        let c = apply_tables(a, b.as_ref(), weight, (c / peak).to_array());
        (*PROPHOTO_TO_WORKING * (Vec3::from_array(c) * peak)).to_array()
    }
}

/// Bakes a decoded RAW's as-shot camera colour into its pixels for CPU code that merges
/// RAWs (panorama, HDR, focus stacks, burst): the merge is no longer camera RGB, so the
/// render's white balance stage can't give it the profile's colour later. A no-op without
/// a profile in use.
pub fn bake_as_shot_colour(image: &mut DynamicImage, as_shot: &AsShot, settings: &AppSettings) {
    let (Some(profile), Some(camera)) = (&as_shot.profile, &as_shot.camera) else {
        return;
    };
    if !settings.use_camera_profiles.unwrap_or(false) {
        return;
    }
    let colour = ProfileColour {
        camera,
        profile: profile.as_ref(),
    };
    let Some(shot) = colour.white_balance(as_shot.white_balance, as_shot.white_balance) else {
        return;
    };
    let matrix = shot.matrix.as_mat3();
    let weight = shot.hue_sat_weight.unwrap_or(1.0);
    let mut pixels = std::mem::take(image).into_rgb32f();
    pixels.as_chunks_mut::<3>().0.par_iter_mut().for_each(|p| {
        let balanced = (matrix * Vec3::from_array(*p)).to_array();
        *p = profile.apply_hue_sat_map(weight, balanced);
    });
    *image = DynamicImage::ImageRgb32F(pixels);
}

// ---------------------------------------------------------------------------
// Finding the profile for an image

static USER_PROFILE_DIR: OnceLock<PathBuf> = OnceLock::new();
static PROFILE_CACHE: LazyLock<Mutex<HashMap<PathBuf, Option<Arc<CameraProfile>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The app's own profile folder (`<app data>/camera_profiles`), searched first.
pub fn set_user_profile_dir(dir: PathBuf) {
    let _ = std::fs::create_dir_all(&dir);
    let _ = USER_PROFILE_DIR.set(dir);
}

fn search_dirs() -> Vec<PathBuf> {
    USER_PROFILE_DIR
        .get()
        .cloned()
        .into_iter()
        .chain(SYSTEM_PROFILE_DIRS.iter().map(PathBuf::from))
        .collect()
}

/// First `<make> <model>.dcp` or `<make> <model> <anything>.dcp` (case-insensitive).
fn find_profile_file(make_model: &str) -> Option<PathBuf> {
    let key = make_model.to_lowercase();
    for dir in search_dirs() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        files.sort();
        for path in files {
            if !path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("dcp"))
            {
                continue;
            }
            let stem = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            if stem == key || stem.starts_with(&format!("{key} ")) {
                return Some(path);
            }
        }
    }
    None
}

/// The profile for a camera, read once per camera model for the life of the app.
pub fn for_camera(make: &str, model: &str) -> Option<Arc<CameraProfile>> {
    let make_model = format!("{make} {model}");
    let path = find_profile_file(&make_model)?;
    let mut cache = PROFILE_CACHE.lock().unwrap();
    cache
        .entry(path.clone())
        .or_insert_with(|| match CameraProfile::load(&path) {
            Ok(profile) => Some(Arc::new(profile)),
            Err(e) => {
                log::warn!("Camera profile '{}' unreadable: {}", path.display(), e);
                None
            }
        })
        .clone()
}

/// Name of the camera profile this image is rendered with, if any. The editor
/// only offers the "Profile" tone mapper when there is one.
#[tauri::command]
pub async fn get_camera_profile_name(path: String, app_handle: tauri::AppHandle) -> Option<String> {
    tauri::async_runtime::spawn_blocking(move || {
        let settings = load_settings(app_handle).unwrap_or_default();
        if !settings.use_camera_profiles.unwrap_or(false) {
            return None;
        }
        crate::decode::as_shot::as_shot(&path)
            .profile
            .map(|p| p.name.clone())
    })
    .await
    .ok()
    .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::white_balance::WhiteBalance;

    const RT_A7III: &str = "/usr/share/rawtherapee/dcpprofiles/SONY ILCE-7M3.dcp";

    fn rt_profile() -> Option<CameraProfile> {
        Path::new(RT_A7III)
            .exists()
            .then(|| CameraProfile::load(Path::new(RT_A7III)).unwrap())
    }

    /// A made-up camera whose generic matrices have nothing to do with the profile's.
    fn generic_camera(multipliers: [f32; 3]) -> CameraMatrices {
        let d65 = [
            0.80, -0.20, -0.10, //
            -0.45, 1.20, 0.25, //
            -0.05, 0.15, 0.62,
        ];
        let a = [
            0.95, -0.30, -0.12, //
            -0.40, 1.15, 0.28, //
            -0.02, 0.10, 0.50,
        ];
        CameraMatrices::new(multipliers, &d65, Some(&a)).unwrap()
    }

    /// Camera multipliers (green = 1) for a shot lit by `white`, from the profile's own
    /// colour matrices.
    fn multipliers_under(profile: &CameraProfile, white: DVec2) -> [f32; 3] {
        let neutral = profile.xyz_to_camera(white) * chromaticity_to_xyz(white);
        neutral.to_array().map(|n| (neutral.y / n) as f32)
    }

    fn assert_grey(c: [f32; 3], tolerance: f32, what: impl std::fmt::Debug) {
        assert!(
            (c[0] - c[1]).abs() < tolerance * c[1] && (c[2] - c[1]).abs() < tolerance * c[1],
            "{what:?}: {c:?}"
        );
    }

    #[test]
    fn hsv_round_trip() {
        for c in [
            [0.2, 0.5, 0.9],
            [0.9, 0.1, 0.4],
            [0.3, 0.3, 0.3],
            [0.0, 1.0, 0.0],
        ] {
            let back = hsv_to_rgb(rgb_to_hsv(c));
            for i in 0..3 {
                assert!((back[i] - c[i]).abs() < 1e-6, "{c:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn tone_curve_spline_reproduces_a_line() {
        let curve = resample_tone_curve(&[0.0, 0.0, 0.5, 0.5, 1.0, 1.0]).unwrap();
        for (i, y) in curve.iter().enumerate() {
            assert!((y - i as f32 / (TONE_SAMPLES - 1) as f32).abs() < 1e-5);
        }
    }

    #[test]
    fn parses_rawtherapee_a7iii() {
        let Some(profile) = rt_profile() else { return };
        assert_eq!(profile.illuminants, [17, 21]);
        assert!(profile.forward_matrix[0].is_some() && profile.forward_matrix[1].is_some());
        let (a, b) = profile.hue_sat_map.as_ref().unwrap();
        assert_eq!((a.hue, a.sat, a.val), (90, 30, 1));
        assert!(b.is_some());
        let look = profile.look_table.as_ref().unwrap();
        assert_eq!(
            (look.hue, look.sat, look.val, look.srgb),
            (90, 30, 30, true)
        );
        let curve = profile.tone_curve.as_ref().unwrap();
        assert!(
            curve.windows(2).all(|w| w[1] >= w[0]),
            "tone curve not monotonic"
        );
    }

    #[test]
    fn weights_follow_the_shot_white() {
        let Some(profile) = rt_profile() else { return };
        assert!((profile.weight1(2850.0) - 1.0).abs() < 1e-9);
        assert!(profile.weight1(6500.0).abs() < 1e-9);
        let mid = profile.weight1(4000.0);
        assert!(mid > 0.0 && mid < 1.0);
    }

    /// Whatever the light, a grey the camera saw keeps the level decode gave it, and
    /// the profile's colour keeps it grey: a profile changes colour, not brightness.
    #[test]
    fn as_shot_grey_keeps_its_level() {
        let Some(profile) = rt_profile() else { return };
        for white in [(0.44757, 0.40745), (0.3457, 0.3585), (0.31271, 0.32902)] {
            let white = DVec2::new(white.0, white.1);
            let camera = generic_camera(multipliers_under(&profile, white));
            let colour = ProfileColour {
                camera: &camera,
                profile: &profile,
            };
            let as_shot = WhiteBalance::from_xy(white.x, white.y);
            let shot = colour.white_balance(as_shot, as_shot).unwrap();
            let balanced = (shot.matrix.as_mat3() * Vec3::splat(0.18)).to_array();
            let grey = profile.apply_hue_sat_map(shot.hue_sat_weight.unwrap(), balanced);
            for c in grey {
                assert!((c - 0.18).abs() < 0.002, "{white:?}: {grey:?}");
            }
        }
    }

    /// A grey card lit by the target white comes out grey after the whole stage,
    /// HueSatMap included, however far the target is from the as-shot white. The table
    /// assumes grey is grey, so run before the balance it would turn such a card
    /// yellow-green, which no later matrix could undo.
    #[test]
    fn target_white_turns_grey() {
        let Some(profile) = rt_profile() else { return };
        let shot_xy = DVec2::new(0.31271, 0.32902);
        let camera = generic_camera(multipliers_under(&profile, shot_xy));
        let colour = ProfileColour {
            camera: &camera,
            profile: &profile,
        };
        let as_shot = WhiteBalance::from_xy(shot_xy.x, shot_xy.y);
        let shot = camera.shot_multipliers();
        let decoded = camera.decoded(shot).unwrap();
        for (temperature, tint) in [(3000.0, 0.0), (4500.0, 10.0), (9000.0, -15.0)] {
            let target = WhiteBalance { temperature, tint };
            let moved = colour.white_balance(as_shot, target).unwrap();
            let light = colour.light(target);
            // The camera's response to the card, balanced as shot and decoded.
            let card =
                decoded * DVec3::from_array(std::array::from_fn(|c| light[c] * shot[c] as f64));
            let balanced = (moved.matrix.as_mat3() * card.as_vec3()).to_array();
            let out = profile.apply_hue_sat_map(moved.hue_sat_weight.unwrap(), balanced);
            assert_grey(out, 1e-2, (temperature, tint));
        }
    }

    /// The HueSatMap follows the white: the target's weight, not the as-shot one.
    #[test]
    fn hue_sat_map_is_blended_for_the_target_white() {
        let Some(profile) = rt_profile() else { return };
        let shot_xy = DVec2::new(0.31271, 0.32902);
        let camera = generic_camera(multipliers_under(&profile, shot_xy));
        let colour = ProfileColour {
            camera: &camera,
            profile: &profile,
        };
        let as_shot = WhiteBalance::from_xy(shot_xy.x, shot_xy.y);
        let weight = |target| {
            colour
                .white_balance(as_shot, target)
                .unwrap()
                .hue_sat_weight
        };
        let warm = WhiteBalance {
            temperature: 3000.0,
            tint: 0.0,
        };
        assert_ne!(weight(as_shot), weight(warm));
    }
}
