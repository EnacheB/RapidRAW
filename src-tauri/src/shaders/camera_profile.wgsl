// DNG camera profile: the look, the "profile" tone mapper. Mirrors
// `CameraProfile::render` (render/camera_profile.rs); the parity tests there run these
// functions on their own. The profile's HueSatMap belongs to the white balance pass
// (white_balance.wgsl); both read the tables with camera_profile_tables.wgsl.
// WORKING_TO_PROPHOTO and PROPHOTO_TO_WORKING come from the working space
// (`shader_constants`).

struct CameraProfile {
    // Each table: hue, saturation and value divisions (hue 0 = no table), first entry
    // in `data`. The HueSatMap has two calibrations, blended by the render's weight.
    hue_sat_map_a: vec4<u32>,
    hue_sat_map_b: vec4<u32>,
    look_table: vec4<u32>,
    // Sample count (0 = no curve), first vec4 in `data` (4 samples per vec4).
    tone_curve: vec4<u32>,
    // Enabled, look table sRGB-encoded, HueSatMap sRGB-encoded.
    flags: vec4<u32>,
    // Gain of BaselineExposureOffset, in x.
    baseline_gain: vec4<f32>,
    data: array<vec4<f32>>,
}

@group(0) @binding(16) var<storage, read> camera_profile: CameraProfile;

fn cp_data(i: u32) -> vec4<f32> {
    return camera_profile.data[i];
}

fn cp_tone_sample(i: u32) -> f32 {
    let v = cp_data(camera_profile.tone_curve.y + i / 4u);
    return v[i % 4u];
}

fn cp_tone(x: f32) -> f32 {
    let n = camera_profile.tone_curve.x;
    let pos = clamp(x, 0.0, 1.0) * f32(n - 1u);
    let i = min(u32(pos), n - 2u);
    return mix(cp_tone_sample(i), cp_tone_sample(i + 1u), pos - f32(i));
}

// DNG SDK RefBaselineRGBTone: hue-preserving tone curve.
fn cp_rgb_tone(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let hi = max(c.r, max(c.g, c.b));
    let lo = min(c.r, min(c.g, c.b));
    let hi_t = cp_tone(hi);
    let lo_t = cp_tone(lo);
    if (hi - lo <= 0.0) { return vec3<f32>(hi_t); }
    return lo_t + (hi_t - lo_t) * (c - lo) / (hi - lo);
}

fn camera_profile_enabled() -> bool {
    return camera_profile.flags.x == 1u;
}

// Linear working-space scene light to display values (working primaries, sRGB-encoded),
// as the other tone mappers return them.
fn camera_profile_render(scene: vec3<f32>) -> vec3<f32> {
    var c = WORKING_TO_PROPHOTO * (scene * camera_profile.baseline_gain.x);
    if (camera_profile.look_table.x > 0u) {
        c = cp_apply_tables(c, camera_profile.look_table, vec4<u32>(0u), 1.0, camera_profile.flags.y == 1u);
    }
    if (camera_profile.tone_curve.x > 0u) {
        c = cp_rgb_tone(c);
    } else {
        c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let out = clamp(PROPHOTO_TO_WORKING * c, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec3<f32>(cp_srgb_encode(out.r), cp_srgb_encode(out.g), cp_srgb_encode(out.b));
}
