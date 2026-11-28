use crate::app::settings::{AppSettings, load_settings};
use crate::decode::baseline_exposure::BaselineOptions;
use crate::decode::camera_profile::{TONE_MAPPER_ID, TONE_MAPPER_MODE};
use crate::render::color_space::OutputColorSpace;
use crate::render::hdr::Headroom;

pub fn resolve_tonemapper_override(settings: &AppSettings, is_raw: bool) -> Option<u32> {
    if !settings.tonemapper_override_enabled.unwrap_or(false) {
        return None;
    }
    let tm = if is_raw {
        settings.default_raw_tonemapper.as_deref().unwrap_or("agx")
    } else {
        settings
            .default_non_raw_tonemapper
            .as_deref()
            .unwrap_or("basic")
    };
    Some(tonemapper_mode(tm))
}

/// The shader's `tonemapper_mode` for a "toneMapper" name.
pub fn tonemapper_mode(name: &str) -> u32 {
    match name {
        "agx" => 1,
        TONE_MAPPER_ID => TONE_MAPPER_MODE,
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderOptions {
    pub tonemapper_override: Option<u32>,
    pub non_raw_tonemapper_override: Option<u32>,
    pub baseline: BaselineOptions,
    pub output_space: OutputColorSpace,
    pub headroom: Headroom,
    /// Render RAWs with their DNG camera profile's colour, where there is one.
    pub camera_profiles: bool,
}

pub fn resolve_render_options(settings: &AppSettings, is_raw: bool) -> RenderOptions {
    RenderOptions {
        tonemapper_override: resolve_tonemapper_override(settings, is_raw),
        non_raw_tonemapper_override: resolve_tonemapper_override(settings, false),
        baseline: BaselineOptions::from_settings(settings),
        output_space: OutputColorSpace::default(),
        headroom: Headroom::SDR,
        camera_profiles: settings.use_camera_profiles.unwrap_or(false),
    }
}

pub fn resolve_render_options_from_handle(
    app_handle: &tauri::AppHandle,
    is_raw: bool,
) -> RenderOptions {
    let settings = load_settings(app_handle.clone()).unwrap_or_default();
    resolve_render_options(&settings, is_raw)
}
