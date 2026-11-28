//! A RAW's colour at a given white: the part of the render that goes back to camera RGB.
//!
//! Decode turns balanced camera RGB into the working space with the camera's matrix for
//! the shot's own white. Moving the white (Temperature, Tint) is done where a camera
//! does it, in camera RGB: back to balanced camera RGB, the channel gains that turn
//! light of the target white grey, and out again through the matrix blended for that
//! white, as Lightroom, RawTherapee and the DNG SDK do. [`CameraColour::white_balance`]
//! returns the whole move as one working-space matrix.
//!
//! The camera's colour is the trait, so a camera profile can replace the generic
//! matrices ([`CameraMatrices`]) without touching the stage.

use crate::decode::white_balance::{WhiteBalance, camera_to_working, illuminant_a_weight};
use crate::render::color_space::{chromaticity_to_xyz, working_luma};
use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};

/// A camera model of how a white looks in camera RGB and how camera RGB becomes colour.
pub trait CameraColour {
    /// Camera-channel multipliers that balance the shot as shot (rawler's `wb_coeffs`).
    fn shot_multipliers(&self) -> [f32; 3];

    /// The camera's response to light of `white`, in camera RGB, at any scale.
    fn light(&self, white: WhiteBalance) -> DVec3;

    /// Camera RGB balanced with `multipliers` to the working space, for the white those
    /// multipliers make grey. Grey stays grey. With the shot's own multipliers this is
    /// decode's colour.
    fn balanced_to_working(&self, multipliers: [f32; 3]) -> Option<DMat3>;

    /// The white whose camera response is `light`.
    fn white_of(&self, light: DVec3) -> Option<WhiteBalance>;

    /// Camera-channel gains, green kept, that turn light of `target` grey in a shot
    /// balanced for light of `as_shot`.
    fn gains(&self, as_shot: WhiteBalance, target: WhiteBalance) -> DVec3 {
        let shot_light = self.light(as_shot);
        let new_light = self.light(target);
        // A tint far off the locus can ask for a light the camera can't see in some
        // channel; keep every gain finite.
        let floor = new_light.max_element() * 1e-3;
        let gains = shot_light / new_light.max(DVec3::splat(floor));
        gains / gains.y
    }

    /// The move from a decode balanced as shot to one balanced for `target`, working
    /// space to working space. None when `target` is the as-shot white (the identity,
    /// kept exact) or the camera can't make it grey.
    fn white_balance(&self, as_shot: WhiteBalance, target: WhiteBalance) -> Option<DMat3> {
        if target == as_shot {
            return None;
        }
        let multipliers = self.shot_multipliers();
        let gains = self.gains(as_shot, target);
        let new_multipliers: [f32; 3] =
            std::array::from_fn(|c| (multipliers[c] as f64 * gains[c]) as f32);
        let decoded_to_balanced = self.balanced_to_working(multipliers)?.inverse();
        let matrix = self.balanced_to_working(new_multipliers)?
            * DMat3::from_diagonal(gains)
            * decoded_to_balanced;
        // Moving the white moves colour, not brightness: the as-shot white (1, 1, 1) keeps
        // its luminance, as upstream's LMS adaptation does.
        let luma = DVec3::from_array(working_luma().map(f64::from));
        let white_luma = luma.dot(matrix * DVec3::ONE);
        let matrix = matrix * (1.0 / white_luma);
        matrix.is_finite().then_some(matrix)
    }

    /// The white a decoded pixel of the shot is neutral for.
    fn pick_white(&self, decoded: [f64; 3]) -> Option<WhiteBalance> {
        let multipliers = self.shot_multipliers().map(f64::from);
        let balanced = self.balanced_to_working(self.shot_multipliers())?.inverse()
            * DVec3::from_array(decoded);
        let light = balanced / DVec3::from_array(multipliers);
        (light.min_element() > 0.0)
            .then(|| self.white_of(light))
            .flatten()
    }
}

/// The camera's own colour matrices, from the file: XYZ to camera for illuminant D65
/// (or the only one) and, when the file has both, for illuminant A, blended by the
/// white's temperature.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CameraMatrices {
    multipliers: [f32; 3],
    d65: [f32; 9],
    a: Option<[f32; 9]>,
}

impl CameraMatrices {
    pub fn new(multipliers: [f32; 3], d65: &[f32], a: Option<&[f32]>) -> Option<Self> {
        let colour = Self {
            multipliers: multipliers.map(|m| if m.is_finite() && m > 0.0 { m } else { 1.0 }),
            d65: d65.try_into().ok()?,
            a: a.and_then(|a| a.try_into().ok()),
        };
        colour.balanced_to_working(colour.multipliers)?;
        Some(colour)
    }

    fn blended(&self, a_weight: f64) -> [f32; 9] {
        match &self.a {
            Some(a) => std::array::from_fn(|i| {
                (a_weight * a[i] as f64 + (1.0 - a_weight) * self.d65[i] as f64) as f32
            }),
            None => self.d65,
        }
    }
}

impl CameraColour for CameraMatrices {
    fn shot_multipliers(&self) -> [f32; 3] {
        self.multipliers
    }

    fn light(&self, white: WhiteBalance) -> DVec3 {
        let (x, y) = white.to_xy();
        let m = self.blended(illuminant_a_weight(white.temperature));
        let rows = |i: usize| DVec3::new(m[i * 3] as f64, m[i * 3 + 1] as f64, m[i * 3 + 2] as f64);
        let xyz = chromaticity_to_xyz(glam::DVec2::new(x, y));
        DVec3::new(rows(0).dot(xyz), rows(1).dot(xyz), rows(2).dot(xyz))
    }

    fn balanced_to_working(&self, multipliers: [f32; 3]) -> Option<DMat3> {
        let neutral = multipliers.map(|m| 1.0 / m);
        // The same calls, in the same order, as decode's `CameraToWorking`.
        let xyz_to_camera = match &self.a {
            Some(a) => WhiteBalance::from_dual_illuminant_camera_neutral(a, &self.d65, &neutral)?.1,
            None => self.d65.to_vec(),
        };
        let columns = camera_to_working(&xyz_to_camera, &neutral)?;
        Some(DMat3::from_cols(
            DVec3::from_array(columns[0].map(f64::from)) * neutral[0] as f64,
            DVec3::from_array(columns[1].map(f64::from)) * neutral[1] as f64,
            DVec3::from_array(columns[2].map(f64::from)) * neutral[2] as f64,
        ))
    }

    fn white_of(&self, light: DVec3) -> Option<WhiteBalance> {
        let neutral = light.to_array().map(|c| c as f32);
        match &self.a {
            Some(a) => WhiteBalance::from_dual_illuminant_camera_neutral(a, &self.d65, &neutral)
                .map(|(white, _)| white),
            None => WhiteBalance::from_camera_neutral(&self.d65, &neutral),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up camera: XYZ to camera matrices for illuminants A and D65 whose channels
    /// overlap like a real sensor's.
    fn camera() -> CameraMatrices {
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
        CameraMatrices::new([2.1, 1.0, 1.6], &d65, Some(&a)).unwrap()
    }

    /// The shot's white, as `read_as_shot` finds it from the multipliers.
    fn as_shot(camera: &CameraMatrices) -> WhiteBalance {
        let neutral = camera.shot_multipliers().map(|m| 1.0 / m as f64);
        camera.white_of(DVec3::from_array(neutral)).unwrap()
    }

    fn mul(m: &DMat3, v: [f32; 3]) -> [f32; 3] {
        (*m * DVec3::from_array(v.map(f64::from)))
            .to_array()
            .map(|c| c as f32)
    }

    /// The shot's own white is the identity, exactly.
    #[test]
    fn as_shot_white_is_no_move() {
        let camera = camera();
        let white = as_shot(&camera);
        assert!(camera.white_balance(white, white).is_none());
    }

    /// A grey card lit by the target white, as decode delivers it, comes out grey.
    #[test]
    fn target_white_turns_grey() {
        let camera = camera();
        let as_shot = as_shot(&camera);
        let shot = camera.shot_multipliers();
        let to_working = camera.balanced_to_working(shot).unwrap();
        for (temperature, tint) in [(3000.0, 0.0), (4500.0, 10.0), (9000.0, -15.0)] {
            let target = WhiteBalance { temperature, tint };
            let m = camera.white_balance(as_shot, target).unwrap();
            let light = camera.light(target);
            // The camera's response to the card, balanced as shot and decoded.
            let decoded = mul(
                &to_working,
                std::array::from_fn(|c| light[c] as f32 * shot[c]),
            );
            let out = mul(&m, decoded);
            assert!(
                (out[0] - out[1]).abs() < 1e-3 * out[1] && (out[2] - out[1]).abs() < 1e-3 * out[1],
                "{temperature}/{tint}: {out:?}"
            );
        }
    }

    /// Moving the white keeps the luminance of the as-shot white.
    #[test]
    fn white_balance_keeps_the_luminance_of_white() {
        let camera = camera();
        let as_shot = as_shot(&camera);
        let luma = working_luma().map(f64::from);
        for (temperature, tint) in [(2500.0, 0.0), (4500.0, 10.0), (9000.0, -15.0)] {
            let m = camera
                .white_balance(as_shot, WhiteBalance { temperature, tint })
                .unwrap();
            let out = (m * DVec3::ONE).to_array();
            let y: f64 = out.iter().zip(luma).map(|(c, l)| c * l).sum();
            assert!((y - 1.0).abs() < 1e-9, "{temperature}/{tint}: {y}");
        }
    }

    /// Grey of the working space is a fixed point of the matrix for any white, so the
    /// stage never moves exposure through a neutral.
    #[test]
    fn balanced_matrix_keeps_working_grey() {
        let camera = camera();
        let shot = camera.shot_multipliers();
        for scale in [[1.0, 1.0, 1.0], [0.8, 1.0, 1.3], [1.4, 1.0, 0.7]] {
            let wb = std::array::from_fn(|c| shot[c] * scale[c]);
            let m = camera.balanced_to_working(wb).unwrap();
            let grey = mul(&m, [1.0; 3]);
            for c in grey {
                assert!((c - 1.0).abs() < 1e-4, "{scale:?}: {grey:?}");
            }
        }
    }

    /// The white a decoded pixel is neutral for goes through the same model: balancing
    /// to it turns that pixel grey.
    #[test]
    fn picked_white_turns_the_pixel_grey() {
        let camera = camera();
        let as_shot = as_shot(&camera);
        let decoded = [0.30, 0.26, 0.18];
        let picked = camera.pick_white(decoded).unwrap();
        let m = camera.white_balance(as_shot, picked).unwrap();
        let out = mul(&m, decoded.map(|c| c as f32));
        assert!(
            (out[0] - out[1]).abs() < 2e-3 && (out[2] - out[1]).abs() < 2e-3,
            "{out:?}"
        );
    }
}
