// A DNG camera profile's HueSatMap or LookTable on a colour. Mirrors `apply_tables`
// (decode/camera_profile.rs); the parity tests in render/camera_profile.rs run these
// functions on their own. A table is hue, saturation and value divisions (hue 0 = no
// table) and its first entry; the shader that includes this file says where the entries
// are, with `cp_data(index)`.

fn cp_srgb_encode(v: f32) -> f32 {
    if (v <= 0.0031308) { return v * 12.92; }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn cp_srgb_decode(v: f32) -> f32 {
    if (v <= 0.04045) { return v / 12.92; }
    return pow((v + 0.055) / 1.055, 2.4);
}

// DNG SDK DNG_RGBtoHSV: hue in [0, 6).
fn cp_rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let v = max(c.r, max(c.g, c.b));
    let gap = v - min(c.r, min(c.g, c.b));
    if (gap <= 0.0) { return vec3<f32>(0.0, 0.0, v); }
    var h: f32;
    if (c.r == v) {
        h = (c.g - c.b) / gap;
        if (h < 0.0) { h += 6.0; }
    } else if (c.g == v) {
        h = 2.0 + (c.b - c.r) / gap;
    } else {
        h = 4.0 + (c.r - c.g) / gap;
    }
    return vec3<f32>(h, gap / v, v);
}

fn cp_hsv_to_rgb(hsv: vec3<f32>) -> vec3<f32> {
    var h = hsv.x;
    let s = hsv.y;
    let v = hsv.z;
    if (s <= 0.0) { return vec3<f32>(v); }
    if (h < 0.0) { h += 6.0; }
    if (h >= 6.0) { h -= 6.0; }
    let i = min(u32(h), 5u);
    let f = h - f32(i);
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    switch i {
        case 0u: { return vec3<f32>(v, t, p); }
        case 1u: { return vec3<f32>(q, v, p); }
        case 2u: { return vec3<f32>(p, v, t); }
        case 3u: { return vec3<f32>(p, q, v); }
        case 4u: { return vec3<f32>(t, p, v); }
        default: { return vec3<f32>(v, p, q); }
    }
}

fn cp_entry(t: vec4<u32>, h: u32, s: u32, v: u32) -> vec3<f32> {
    return cp_data(t.w + (v * t.x + h) * t.y + s).xyz;
}

fn cp_bilinear(t: vec4<u32>, h0: u32, h1: u32, s0: u32, v: u32, hf: f32, sf: f32) -> vec3<f32> {
    let lo = mix(cp_entry(t, h0, s0, v), cp_entry(t, h1, s0, v), hf);
    let hi = mix(cp_entry(t, h0, s0 + 1u, v), cp_entry(t, h1, s0 + 1u, v), hf);
    return mix(lo, hi, sf);
}

// The table's entry for an HSV colour: hue shift in degrees, saturation and value scale
// (DNG SDK RefBaselineHueSatMap).
fn cp_modifier(t: vec4<u32>, srgb: bool, hsv: vec3<f32>) -> vec3<f32> {
    let h_scaled = hsv.x * f32(t.x) / 6.0;
    let s_scaled = hsv.y * f32(t.y - 1u);
    var h0 = u32(h_scaled);
    let s0 = min(u32(s_scaled), t.y - 2u);
    var h1 = h0 + 1u;
    if (h0 >= t.x - 1u) {
        h0 = t.x - 1u;
        h1 = 0u;
    }
    let hf = h_scaled - f32(h0);
    let sf = s_scaled - f32(s0);
    if (t.z < 2u) {
        return cp_bilinear(t, h0, h1, s0, 0u, hf, sf);
    }
    var v_encoded = min(hsv.z, 1.0);
    if (srgb) { v_encoded = cp_srgb_encode(v_encoded); }
    let v_scaled = v_encoded * f32(t.z - 1u);
    let v0 = min(u32(v_scaled), t.z - 2u);
    let vf = v_scaled - f32(v0);
    return mix(cp_bilinear(t, h0, h1, s0, v0, hf, sf), cp_bilinear(t, h0, h1, s0, v0 + 1u, hf, sf), vf);
}

// A HueSatMap or LookTable on a linear colour. Tables cover values up to 1.0, as the DNG
// SDK feeds them. `b` (hue 0 = none) is a second calibration; `w` is the first one's share.
fn cp_apply_tables(c: vec3<f32>, a: vec4<u32>, b: vec4<u32>, w: f32, srgb: bool) -> vec3<f32> {
    let hsv = cp_rgb_to_hsv(max(c, vec3<f32>(0.0)));
    var m = cp_modifier(a, srgb, hsv);
    if (b.x != 0u) {
        m = mix(cp_modifier(b, srgb, hsv), m, w);
    }
    let h = hsv.x + m.x * (6.0 / 360.0);
    let s = min(hsv.y * m.y, 1.0);
    var v = hsv.z * m.z;
    if (srgb) {
        v = cp_srgb_decode(clamp(cp_srgb_encode(min(hsv.z, 1.0)) * m.z, 0.0, 1.0));
    }
    return cp_hsv_to_rgb(vec3<f32>(h, s, v));
}

// The same on scene light, which does not end at 1.0: a brighter colour takes the entry
// of the same colour at 1.0 and keeps its brightness.
fn cp_apply_scene_tables(c: vec3<f32>, a: vec4<u32>, b: vec4<u32>, w: f32, srgb: bool) -> vec3<f32> {
    let peak = max(max(c.r, max(c.g, c.b)), 1.0);
    return cp_apply_tables(c / peak, a, b, w, srgb) * peak;
}
