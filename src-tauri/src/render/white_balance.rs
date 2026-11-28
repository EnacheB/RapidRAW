//! The white balance pass: the photo's white, and a camera profile's HueSatMap, applied
//! to the render's input on the GPU before anything else reads it
//! (`shaders/white_balance.wgsl`). The main shader and the maps its stages compare a
//! pixel with (guided filter, tone base, haze, glow, flare) are all made from the
//! balanced image, so they are at the same point of the pipeline by construction.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use glam::Mat3;

use crate::decode::camera_profile::{PROPHOTO_TO_WORKING, WORKING_TO_PROPHOTO};
use crate::render::camera_profile::HueSatTables;
use crate::render::gpu::compute::{Bind, ComputeEncoder, Grid, Group, IMAGE_FORMAT, Out, Slot};
use crate::render::uniforms::{GlobalAdjustments, GpuMat3};

/// `Params` in `shaders/white_balance.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    grid: Grid,
    balance: GpuMat3,
    to_working: GpuMat3,
    hue_sat_map_a: [u32; 4],
    hue_sat_map_b: [u32; 4],
    hue_sat: [f32; 4],
}

pub struct WhiteBalancePass {
    params: Params,
}

impl WhiteBalancePass {
    /// The pass for a render's white (`wb_matrix`, `wb_hue_sat_weight`) and its camera
    /// profile's HueSatMap; None when the input is balanced as it is.
    pub fn new(global: &GlobalAdjustments, hue_sat_map: Option<HueSatTables>) -> Option<Self> {
        let matrix = global.wb_matrix.to_mat3();
        let weight = global.wb_hue_sat_weight;
        let params = match hue_sat_map.filter(|_| weight >= 0.0) {
            Some(map) => Params {
                grid: Grid::default(),
                balance: (*WORKING_TO_PROPHOTO * matrix).into(),
                to_working: (*PROPHOTO_TO_WORKING).into(),
                hue_sat_map_a: map.tables[0],
                hue_sat_map_b: map.tables[1],
                hue_sat: [weight, map.srgb as u32 as f32, 0.0, 0.0],
            },
            None if matrix == Mat3::IDENTITY => return None,
            None => Params {
                grid: Grid::default(),
                balance: matrix.into(),
                to_working: Mat3::IDENTITY.into(),
                hue_sat_map_a: [0; 4],
                hue_sat_map_b: [0; 4],
                hue_sat: [0.0; 4],
            },
        };
        Some(Self { params })
    }

    pub fn cache_key(&self, input_id: u64) -> u64 {
        let mut hasher = DefaultHasher::new();
        (input_id, bytemuck::bytes_of(&self.params)).hash(&mut hasher);
        hasher.finish()
    }

    /// `tables` is the camera profile's buffer when the pass has a HueSatMap.
    pub fn encode(
        &self,
        enc: &mut ComputeEncoder,
        source: &wgpu::TextureView,
        size: (u32, u32),
        tables: Option<&wgpu::Buffer>,
    ) -> Slot {
        let params = Params {
            grid: Grid::new(size),
            ..self.params
        };
        let output = enc.texture("White Balance", size, IMAGE_FORMAT);
        enc.run(
            Group::WhiteBalance,
            "wb_apply",
            &params,
            size,
            &[source],
            Out::F16(&output.view),
            Bind {
                data: tables,
                ..Default::default()
            },
        );
        output.detach()
    }
}
