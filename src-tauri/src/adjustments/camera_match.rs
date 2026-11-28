//! Match camera: sets Exposure and Shadows so the photo's rendering has the same
//! tones as the camera's own JPEG preview embedded in the RAW.
//!
//! The camera profile is the camera's fixed look; what the camera JPEG adds on top is
//! per shot (its metering and shadow lift), so it becomes slider values here.
//! Brightness histograms are compared rather than pixels, so orientation and lens
//! correction don't matter (RawTherapee's auto-matched curve works the same way). The
//! JPEG is the whole frame, so the candidates render the whole frame too, whatever the
//! photo's crop. Where the JPEG clipped there is nothing to match, so that part is
//! left out.
//!
//! Each candidate is a small render through the editor's own GPU pipeline, so the fit
//! sees exactly what the sliders do, with whatever else the photo has applied.

use image::DynamicImage;
use serde_json::{Value, json};
use tauri::Manager;

use crate::app::state::AppState;
use crate::decode::camera_profile::TONE_MAPPER_ID;
use crate::library::presets::render_small_preview;
use crate::render::color_space::srgb_decode;
use crate::render::gpu::context::get_or_init_gpu_context;
use crate::render::options::resolve_render_options_from_handle;

/// Slider ranges searched.
const EXPOSURE_RANGE: (f32, f32) = (-4.0, 4.0);
const SHADOWS_RANGE: (f32, f32) = (-60.0, 100.0);
/// Percentiles compared, skipping the noisy deepest blacks.
const Q_LO: f32 = 0.02;
const QUANTILES: usize = 96;

/// CIE L* of an sRGB-encoded pixel.
fn lightness(srgb: [u8; 3]) -> f32 {
    let [r, g, b] = srgb.map(|v| srgb_decode(v as f32 / 255.0));
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let f = if y > 0.008856 {
        y.cbrt()
    } else {
        7.787 * y + 16.0 / 116.0
    };
    116.0 * f - 16.0
}

/// L* at `QUANTILES` evenly spaced percentiles of `image` from `Q_LO` up.
fn percentiles(image: &DynamicImage) -> Vec<f32> {
    let mut l: Vec<f32> = image.to_rgb8().pixels().map(|p| lightness(p.0)).collect();
    l.sort_by(f32::total_cmp);
    let n = l.len() - 1;
    (0..QUANTILES)
        .map(|i| {
            let q = Q_LO + (1.0 - Q_LO) * i as f32 / QUANTILES as f32;
            l[(q * n as f32) as usize]
        })
        .collect()
}

/// The Exposure and Shadows slider values whose render (`render(exposure, shadows)`)
/// has tones closest to `reference`, and the mean L* difference left over.
fn fit(
    reference: &DynamicImage,
    render: impl Fn(f32, f32) -> Result<DynamicImage, String>,
) -> Result<(f32, f32, f32), String> {
    let reference = reference.thumbnail(400, 400).to_rgb8();
    let clipped = reference
        .pixels()
        .filter(|p| p.0.iter().any(|&v| v >= 250))
        .count() as f32
        / reference.pixels().len() as f32;
    let target = percentiles(&DynamicImage::ImageRgb8(reference));
    // Percentiles the JPEG clipped carry no information about the exposure.
    let usable = QUANTILES
        .min(((1.0 - clipped - 0.01 - Q_LO) / (1.0 - Q_LO) * QUANTILES as f32).max(8.0) as usize);

    let loss = |exposure: f32, shadows: f32| -> Result<f32, String> {
        let got = percentiles(&render(exposure, shadows)?);
        Ok(got[..usable]
            .iter()
            .zip(&target[..usable])
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / usable as f32)
    };

    // A grid around the best point so far, three times, each five times finer.
    let mut best = (0.0f32, 20.0f32, f32::MAX);
    let (mut exposure_step, mut shadows_step) = (0.5f32, 40.0f32);
    for pass in 0..3 {
        let (centre_exposure, centre_shadows) = (best.0, best.1);
        let reach = if pass == 0 { 8 } else { 4 };
        for i in -reach..=reach {
            let exposure = centre_exposure + i as f32 * exposure_step;
            if exposure < EXPOSURE_RANGE.0 || exposure > EXPOSURE_RANGE.1 {
                continue;
            }
            for j in -2..=2 {
                let shadows = centre_shadows + j as f32 * shadows_step;
                if shadows < SHADOWS_RANGE.0 || shadows > SHADOWS_RANGE.1 {
                    continue;
                }
                let residual = loss(exposure, shadows)?;
                if residual < best.2 {
                    best = (exposure, shadows, residual);
                }
            }
        }
        exposure_step /= 5.0;
        shadows_step /= 4.0;
    }
    Ok(best)
}

#[tauri::command]
pub async fn match_camera(
    js_adjustments: Value,
    app_handle: tauri::AppHandle,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app_handle.state::<AppState>();
        let loaded = state
            .original_image
            .lock()
            .unwrap()
            .clone()
            .ok_or("No image loaded")?;
        if !loaded.is_raw {
            return Err("Match camera needs a RAW file".to_string());
        }
        let (source, _) = crate::library::sidecars::parse_virtual_path(&loaded.path);
        let bytes = crate::library::file_ops::read_file_mapped(&source).map_err(|e| e.to_string())?;
        let reference = crate::decode::image_loader::tiff_embedded_preview(&bytes)
            .ok_or("This RAW has no embedded camera JPEG to match")?;
        let context = get_or_init_gpu_context(&state, &app_handle)?;

        // The fit assumes the other tone sliders are neutral, and the camera's look as
        // the rendering where the photo has a camera profile.
        let mut matched = json!({
            "brightness": 0.0,
            "contrast": 0.0,
            "highlights": 0.0,
            "whites": 0.0,
            "blacks": 0.0,
        });
        let render = resolve_render_options_from_handle(&app_handle, true);
        if loaded.as_shot.render_profile(&render).is_some() {
            matched["toneMapper"] = json!(TONE_MAPPER_ID);
        }
        let mut candidate = js_adjustments;
        let merge = |into: &mut Value, from: &Value| {
            if let (Some(into), Some(from)) = (into.as_object_mut(), from.as_object()) {
                into.extend(from.clone());
            }
        };
        merge(&mut candidate, &matched);
        // The whole frame, as the crop tool renders it.
        merge(&mut candidate, &json!({ "crop": null, "rotation": 0.0 }));

        let (exposure, shadows, residual) = fit(&reference, |exposure, shadows| {
            let mut adjustments = candidate.clone();
            adjustments["exposure"] = json!(exposure);
            adjustments["shadows"] = json!(shadows);
            render_small_preview(
                &app_handle,
                &state,
                &context,
                &loaded,
                &adjustments,
                "match_camera",
            )
        })?;
        log::info!(
            "Match camera {}: exposure {exposure:.2}, shadows {shadows:.0}, mean L* difference {residual:.2}",
            loaded.path
        );
        merge(
            &mut matched,
            &json!({
                "exposure": (exposure * 100.0).round() / 100.0,
                "shadows": shadows.round(),
            }),
        );
        Ok(matched)
    })
    .await
    .map_err(|e| e.to_string())?
}
