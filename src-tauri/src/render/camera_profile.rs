//! A DNG camera profile on the GPU: its tables and curve in one storage buffer, the
//! working-space constants for `shaders/camera_profile.wgsl`, and the CPU reference
//! for the "Profile" tone mapper (the profile's look). The profile's colour, its
//! matrices and HueSatMap, is in `decode/camera_profile.rs`; the white balance pass
//! (`render/white_balance.rs`) applies it, reading the HueSatMap from the same buffer.

use crate::decode::camera_profile::{
    CameraProfile, HsvTable, PROPHOTO_TO_WORKING, WORKING_TO_PROPHOTO, apply_tables,
};
use crate::render::color_space::{prophoto_to_working, srgb_encode, wgsl_mat3};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use image::DynamicImage;
use rayon::prelude::*;

/// The shader's header, laid out as `CameraProfile` in `shaders/camera_profile.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuHeader {
    hue_sat_map_a: [u32; 4],
    hue_sat_map_b: [u32; 4],
    look_table: [u32; 4],
    tone_curve: [u32; 4],
    flags: [u32; 4],
    baseline_gain: [f32; 4],
}

/// The profile's colour space, ProPhoto, against the working space.
pub fn shader_constants() -> String {
    format!(
        "const WORKING_TO_PROPHOTO = {};\nconst PROPHOTO_TO_WORKING = {};\n",
        wgsl_mat3(prophoto_to_working().inverse().as_mat3()),
        wgsl_mat3(prophoto_to_working().as_mat3()),
    )
}

/// The HueSatMap in a profile's buffer, for a shader that binds the buffer as plain
/// entries (`shaders/white_balance.wgsl`): the two calibrations' tables (hue 0 = none),
/// first entry counted from the start of the buffer, and whether their value axis is
/// sRGB-encoded.
#[derive(Clone, Copy)]
pub struct HueSatTables {
    pub tables: [[u32; 4]; 2],
    pub srgb: bool,
}

impl HueSatTables {
    /// From `CameraProfile::gpu_bytes`; None when the profile has no HueSatMap.
    pub fn of(gpu_bytes: &[u8]) -> Option<Self> {
        const HEADER: usize = std::mem::size_of::<GpuHeader>();
        let header: GpuHeader = bytemuck::pod_read_unaligned(&gpu_bytes[..HEADER]);
        let table =
            |[hue, sat, val, first]: [u32; 4]| [hue, sat, val, first + (HEADER / 16) as u32];
        (header.hue_sat_map_a[0] != 0).then(|| Self {
            tables: [table(header.hue_sat_map_a), table(header.hue_sat_map_b)],
            srgb: header.flags[2] == 1,
        })
    }
}

/// What the shader reads when no profile is in use: nothing enabled, so the HueSatMap
/// is skipped and "Profile" falls back to Basic.
pub fn disabled_gpu_bytes() -> Vec<u8> {
    let mut bytes = bytemuck::bytes_of(&GpuHeader::zeroed()).to_vec();
    bytes.extend_from_slice(&[0u8; 16]);
    bytes
}

fn push_table(data: &mut Vec<[f32; 4]>, table: Option<&HsvTable>) -> [u32; 4] {
    match table {
        Some(t) => {
            let offset = data.len() as u32;
            data.extend(t.data.iter().map(|e| [e[0], e[1], e[2], 0.0]));
            [t.hue, t.sat, t.val, offset]
        }
        None => [0; 4],
    }
}

impl CameraProfile {
    /// Storage-buffer contents for `shaders/camera_profile.wgsl`.
    pub fn gpu_bytes(&self) -> Vec<u8> {
        let mut data: Vec<[f32; 4]> = Vec::new();
        let hue_sat_map = self.hue_sat_map.as_ref();
        let hue_sat_map_a = push_table(&mut data, hue_sat_map.map(|(a, _)| a));
        let hue_sat_map_b = push_table(&mut data, hue_sat_map.and_then(|(_, b)| b.as_ref()));
        let look_table = push_table(&mut data, self.look_table.as_ref());
        let tone_curve = match &self.tone_curve {
            Some(curve) => {
                let offset = data.len() as u32;
                data.extend(
                    curve
                        .chunks(4)
                        .map(|c| [0, 1, 2, 3].map(|i| c.get(i).copied().unwrap_or(0.0))),
                );
                [curve.len() as u32, offset, 0, 0]
            }
            None => [0; 4],
        };
        if data.is_empty() {
            data.push([0.0; 4]);
        }
        let srgb = |t: Option<&HsvTable>| t.is_some_and(|t| t.srgb) as u32;
        let header = GpuHeader {
            hue_sat_map_a,
            hue_sat_map_b,
            look_table,
            tone_curve,
            flags: [
                1,
                srgb(self.look_table.as_ref()),
                srgb(hue_sat_map.map(|(a, _)| a)),
                0,
            ],
            baseline_gain: [self.baseline_gain; 4],
        };
        let mut bytes = bytemuck::bytes_of(&header).to_vec();
        bytes.extend_from_slice(bytemuck::cast_slice(&data));
        bytes
    }

    /// Linear working-space scene light to display values (working primaries,
    /// sRGB-encoded). The CPU reference for the shader's `camera_profile_render`.
    pub fn render(&self, working: [f32; 3]) -> [f32; 3] {
        let exposed = Vec3::from_array(working) * self.baseline_gain;
        let mut c = (*WORKING_TO_PROPHOTO * exposed).to_array();
        if let Some(table) = &self.look_table {
            c = apply_tables(table, None, 1.0, c);
        }
        c = match &self.tone_curve {
            Some(curve) => rgb_tone(curve, c),
            None => c.map(|x| x.clamp(0.0, 1.0)),
        };
        (*PROPHOTO_TO_WORKING * Vec3::from_array(c))
            .to_array()
            .map(|v| srgb_encode(v.clamp(0.0, 1.0)))
    }
}

fn tone_lookup(curve: &[f32], x: f32) -> f32 {
    let pos = x.clamp(0.0, 1.0) * (curve.len() - 1) as f32;
    let i = (pos as usize).min(curve.len() - 2);
    let f = pos - i as f32;
    curve[i] + (curve[i + 1] - curve[i]) * f
}

/// DNG SDK `RefBaselineRGBTone`: the curve on the largest and smallest channel,
/// the middle one keeps its relative position, so hue is preserved.
fn rgb_tone(curve: &[f32], c: [f32; 3]) -> [f32; 3] {
    let c = c.map(|x| x.clamp(0.0, 1.0));
    let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
    let (hi_t, lo_t) = (tone_lookup(curve, hi), tone_lookup(curve, lo));
    if hi - lo <= 0.0 {
        return [hi_t; 3];
    }
    c.map(|x| lo_t + (hi_t - lo_t) * (x - lo) / (hi - lo))
}

/// The look on a decoded image, for CPU paths that don't go through the GPU.
pub fn apply_cpu_look(image: &mut DynamicImage, profile: &CameraProfile) {
    let mut pixels = std::mem::take(image).into_rgb32f();
    pixels
        .as_chunks_mut::<3>()
        .0
        .par_iter_mut()
        .for_each(|p| *p = profile.render(*p));
    *image = DynamicImage::ImageRgb32F(pixels);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::color_space::with_shader_prelude;
    use crate::render::gpu::context::headless_gpu_context;
    use std::path::Path;
    use wgpu::util::DeviceExt;

    const RT_A7III: &str = "/usr/share/rawtherapee/dcpprofiles/SONY ILCE-7M3.dcp";

    fn rt_profile() -> Option<CameraProfile> {
        Path::new(RT_A7III)
            .exists()
            .then(|| CameraProfile::load(Path::new(RT_A7III)).unwrap())
    }

    fn colour_samples() -> Vec<[f32; 4]> {
        let levels = [0.0, 0.004, 0.02, 0.07, 0.18, 0.4, 0.75, 1.0, 1.6];
        let mut inputs = Vec::new();
        for r in levels {
            for g in levels {
                for b in levels {
                    inputs.push([r, g, b, 0.0]);
                }
            }
        }
        inputs
    }

    /// Runs `expression` (WGSL, on `c`: vec3<f32>) on `inputs` with the shader's profile
    /// buffer set to `profile`; None without a GPU adapter.
    fn run_gpu(
        profile: &CameraProfile,
        expression: &str,
        inputs: &[[f32; 4]],
    ) -> Option<Vec<[f32; 4]>> {
        let context = headless_gpu_context().ok()?;
        let (device, queue) = (&context.device, &context.queue);
        let source = with_shader_prelude(&format!(
            "{}\n{}\n{}\n{}",
            shader_constants(),
            include_str!("../shaders/camera_profile.wgsl"),
            include_str!("../shaders/camera_profile_tables.wgsl"),
            r#"
@group(0) @binding(0) var<storage, read> test_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> test_out: array<vec4<f32>>;
@compute @workgroup_size(64)
fn test_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&test_in)) { return; }
    let c = test_in[id.x].rgb;
    test_out[id.x] = vec4<f32>(EXPRESSION, 1.0);
}
"#
        ))
        .replace("EXPRESSION", expression)
        .replace("@binding(16)", "@binding(2)");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("test_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let input = buffer(bytemuck::cast_slice(inputs), wgpu::BufferUsages::STORAGE);
        let output = buffer(
            &vec![0u8; inputs.len() * 16],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let profile_buffer = buffer(&profile.gpu_bytes(), wgpu::BufferUsages::STORAGE);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (inputs.len() * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: profile_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((inputs.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (inputs.len() * 16) as u64);
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .ok()?;
        let data = readback.slice(..).get_mapped_range();
        Some(bytemuck::cast_slice(&data).to_vec())
    }

    fn worst_difference(
        inputs: &[[f32; 4]],
        gpu: &[[f32; 4]],
        cpu: impl Fn([f32; 3]) -> [f32; 3],
    ) -> f32 {
        inputs
            .iter()
            .zip(gpu)
            .flat_map(|(c, out)| {
                let expected = cpu([c[0], c[1], c[2]]);
                (0..3).map(move |k| (expected[k] - out[k]).abs())
            })
            .fold(0.0, f32::max)
    }

    /// The shader and the CPU reference render the same colours with the look.
    #[test]
    fn gpu_look_matches_cpu() {
        let Some(profile) = rt_profile() else { return };
        let inputs = colour_samples();
        let Some(gpu) = run_gpu(&profile, "camera_profile_render(c)", &inputs) else {
            eprintln!("no GPU adapter, skipping parity test");
            return;
        };
        let worst = worst_difference(&inputs, &gpu, |c| profile.render(c));
        eprintln!("look, GPU vs CPU worst difference: {worst}");
        assert!(worst < 2.0 / 255.0, "GPU and CPU differ by {worst}");
    }

    /// The same for the HueSatMap as the white balance pass applies it
    /// (`shaders/white_balance.wgsl`), in linear light, at a weight between the two
    /// calibrations.
    #[test]
    fn gpu_hue_sat_map_matches_cpu() {
        let Some(profile) = rt_profile() else { return };
        let inputs = colour_samples();
        let map = "PROPHOTO_TO_WORKING * cp_apply_scene_tables(WORKING_TO_PROPHOTO * c, \
            camera_profile.hue_sat_map_a, camera_profile.hue_sat_map_b, 0.37, \
            camera_profile.flags.z == 1u)";
        let Some(gpu) = run_gpu(&profile, map, &inputs) else {
            eprintln!("no GPU adapter, skipping parity test");
            return;
        };
        let worst = worst_difference(&inputs, &gpu, |c| profile.apply_hue_sat_map(0.37, c));
        eprintln!("HueSatMap, GPU vs CPU worst difference: {worst}");
        assert!(worst < 1e-3, "GPU and CPU differ by {worst}");
    }

    #[test]
    fn rgb_tone_keeps_hue() {
        use crate::decode::camera_profile::{TONE_SAMPLES, rgb_to_hsv};
        let curve: Vec<f32> = (0..TONE_SAMPLES)
            .map(|i| ((i as f32) / (TONE_SAMPLES - 1) as f32).sqrt())
            .collect();
        let [r, g, b] = rgb_tone(&curve, [0.6, 0.3, 0.1]);
        let before = rgb_to_hsv([0.6, 0.3, 0.1])[0];
        assert!((rgb_to_hsv([r, g, b])[0] - before).abs() < 1e-3);
        assert!((r - 0.6f32.sqrt()).abs() < 1e-3);
    }
}
