// The white balance pass: the photo's white, applied to the render's input before
// anything else reads it. `balance` is the whole move as one matrix: back to camera RGB,
// the channel gains for the target white and out through the camera's matrix for that
// white (LMS gains for an image without camera RGB). A camera profile's HueSatMap follows
// it, on a picture whose greys are grey for the white, in the tables' space (ProPhoto):
// `balance` then ends there and `to_working` returns. Mirrors `bake_as_shot_colour`
// (decode/camera_profile.rs).

struct Params {
    grid: Grid,
    balance: mat3x3<f32>,
    to_working: mat3x3<f32>,
    // The HueSatMap's two calibrations in `data` (hue 0 = none), as
    // camera_profile_tables.wgsl reads them.
    hue_sat_map_a: vec4<u32>,
    hue_sat_map_b: vec4<u32>,
    // x: the first calibration's share; y: 1 when the value axis is sRGB-encoded.
    hue_sat: vec4<f32>,
}

@group(0) @binding(7) var<uniform> params: Params;

fn cp_data(i: u32) -> vec4<f32> {
    return data[i];
}

@compute @workgroup_size(8, 8, 1)
fn wb_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id)) { return; }
    let source = textureLoad(t0, id.xy, 0);
    var c = params.balance * source.rgb;
    if (params.hue_sat_map_a.x != 0u) {
        c = cp_apply_scene_tables(
            c, params.hue_sat_map_a, params.hue_sat_map_b, params.hue_sat.x, params.hue_sat.y == 1.0
        );
    }
    textureStore(out_f16, id.xy, vec4<f32>(params.to_working * c, source.a));
}
