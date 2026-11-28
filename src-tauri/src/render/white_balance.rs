//! The white balance pass: the photo's white, applied to the render's input on the GPU
//! before anything else reads it (`shaders/white_balance.wgsl`). The main shader and the
//! maps its stages compare a pixel with (guided filter, tone base, haze, glow, flare)
//! are all made from the balanced image, so they are at the same point of the pipeline
//! by construction.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use glam::Mat3;

use crate::render::gpu::compute::{Bind, ComputeEncoder, Grid, Group, IMAGE_FORMAT, Out, Slot};
use crate::render::uniforms::{GlobalAdjustments, GpuMat3};

/// `Params` in `shaders/white_balance.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    grid: Grid,
    balance: GpuMat3,
}

pub struct WhiteBalancePass {
    params: Params,
}

impl WhiteBalancePass {
    /// The pass for a render's white (`wb_matrix`); None when the input is balanced as
    /// it is.
    pub fn new(global: &GlobalAdjustments) -> Option<Self> {
        let matrix = global.wb_matrix.to_mat3();
        (matrix != Mat3::IDENTITY).then(|| Self {
            params: Params {
                grid: Grid::default(),
                balance: matrix.into(),
            },
        })
    }

    pub fn cache_key(&self, input_id: u64) -> u64 {
        let mut hasher = DefaultHasher::new();
        (input_id, bytemuck::bytes_of(&self.params)).hash(&mut hasher);
        hasher.finish()
    }

    pub fn encode(
        &self,
        enc: &mut ComputeEncoder,
        source: &wgpu::TextureView,
        size: (u32, u32),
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
            Bind::default(),
        );
        output.detach()
    }
}
