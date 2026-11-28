// The white balance pass: the photo's white, applied to the render's input before
// anything else reads it. `balance` is the whole move as one matrix: back to camera RGB,
// the channel gains for the target white and out through the camera's matrix for that
// white (LMS gains for an image without camera RGB).

struct Params {
    grid: Grid,
    balance: mat3x3<f32>,
}

@group(0) @binding(7) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn wb_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id)) { return; }
    let source = textureLoad(t0, id.xy, 0);
    textureStore(out_f16, id.xy, vec4<f32>(params.balance * source.rgb, source.a));
}
