//! Render harness (examples/render.rs): the export's own render path, run on one
//! file and an adjustments JSON without an app, a window or a sidecar.

use std::sync::OnceLock;

use serde_json::{Value, json};

use crate::app::settings::AppSettings;
use crate::app::state::AppState;
use crate::decode::formats::is_raw_file;
use crate::decode::image_loader::prepare_base_image;
use crate::export::encode::encode_image_to_bytes;
use crate::export::original::load_export_source_image;
use crate::export::process_image_for_export;
use crate::export::settings::ExportSettings;
use crate::masks::generation::{
    MaskDefinition, build_warped_image_for_masks, generate_sub_mask_bitmap,
};
use crate::render::gpu::context::headless_gpu_context;

/// Renders `path` with `adjustments` (the editor's JSON, used as given like the CLI's
/// `--adjustments`) exactly as an export to `format` does: the same load, patches,
/// GPU render, output colour space and encoder, on a GPU device of its own.
/// `long_edge` is an export resize (long edge, never enlarging); `camera_profiles`
/// is the "Camera profiles" setting. Unlike the
/// export, which drops a mask it cannot build, this fails with the reason.
#[doc(hidden)]
pub fn dev_render(
    path: &str,
    adjustments: &Value,
    format: &str,
    long_edge: Option<u32>,
    jpeg_quality: u8,
    camera_profiles: bool,
) -> Result<Vec<u8>, String> {
    static STATE: OnceLock<AppState> = OnceLock::new();
    let state = STATE.get_or_init(AppState::new);
    crate::adjustments::lens_correction::dev_init_lensfun_db();
    let context = headless_gpu_context()?;
    let settings = AppSettings {
        use_camera_profiles: Some(camera_profiles),
        ..AppSettings::default()
    };
    let export_settings: ExportSettings = serde_json::from_value(json!({
        "jpegQuality": jpeg_quality,
        "keepMetadata": false,
        "stripGps": false,
        "resize": long_edge.map(|value| json!({
            "mode": "longEdge", "value": value, "dontEnlarge": true,
        })),
    }))
    .map_err(|e| e.to_string())?;

    let is_raw = is_raw_file(path);
    let source = load_export_source_image(path, &settings)?;
    let base = prepare_base_image(&source, path, adjustments)
        .map_err(|e| format!("Failed to composite AI patches: {}", e))?;
    let base_scale = crate::ai::upscale::scale_between(&source, &base);
    check_masks(&base, base_scale, is_raw, path, adjustments)?;

    let rendered = process_image_for_export(
        path,
        &base,
        base_scale,
        adjustments,
        &export_settings,
        &context,
        state,
        is_raw,
        &settings,
        format,
    )?;
    encode_image_to_bytes(&rendered.image, format, &export_settings, None)
}

fn check_masks(
    base: &image::DynamicImage,
    base_scale: f32,
    is_raw: bool,
    path: &str,
    adjustments: &Value,
) -> Result<(), String> {
    let Some(masks) = adjustments.get("masks") else {
        return Ok(());
    };
    let definitions: Vec<MaskDefinition> =
        serde_json::from_value(masks.clone()).map_err(|e| format!("masks: {e}"))?;
    let warped =
        build_warped_image_for_masks(base, base_scale, is_raw, path, adjustments, &definitions);
    for definition in definitions.iter().filter(|d| d.visible) {
        for sub_mask in definition.sub_masks.iter().filter(|s| s.visible) {
            // Whether a sub-mask can be built does not depend on the size it is built at.
            if generate_sub_mask_bitmap(sub_mask, 16, 16, 1.0, (0.0, 0.0), warped.as_deref())
                .is_none()
            {
                return Err(format!(
                    "mask '{}', {} sub-mask: cannot be built (missing or invalid data)",
                    definition.name, sub_mask.mask_type
                ));
            }
        }
    }
    Ok(())
}
