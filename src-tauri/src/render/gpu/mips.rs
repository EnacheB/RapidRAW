//! Mip chains for full-size pictures on the direct display (the Cull view's photos):
//! the display shader reads the mip that fits the size on screen, so zooming and
//! panning only redraw the display.

use std::collections::HashMap;
use std::num::NonZero;
use std::sync::{Arc, Mutex};

use crate::render::gpu::context::GpuContext;

pub struct MipPipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// One pipeline per texture format, built when first needed.
pub type MipPipelines = Arc<Mutex<HashMap<wgpu::TextureFormat, Arc<MipPipeline>>>>;

/// Usages a texture needs for `generate_mips`, besides its own.
pub const MIP_USAGES: wgpu::TextureUsages =
    wgpu::TextureUsages::TEXTURE_BINDING.union(wgpu::TextureUsages::RENDER_ATTACHMENT);

/// The length of a full mip chain, down to 1 px on the long edge.
pub fn mip_level_count(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

fn pipeline(context: &GpuContext, format: wgpu::TextureFormat) -> Arc<MipPipeline> {
    let mut pipelines = context.mips.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = pipelines.get(&format) {
        return Arc::clone(existing);
    }
    let device = &context.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Mipmap Shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/mipmap.wgsl").into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Mipmap BGL"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                count: None,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                count: None,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Mipmap Pipeline Layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Mipmap Pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: NonZero::new(0),
        cache: None,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Mipmap Sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let created = Arc::new(MipPipeline {
        pipeline,
        layout,
        sampler,
    });
    pipelines.insert(format, Arc::clone(&created));
    created
}

/// Fills every mip of `texture` below the first from the one above it. The texture
/// needs `MIP_USAGES`.
pub fn generate_mips(
    context: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
) {
    if texture.mip_level_count() < 2 {
        return;
    }
    let mips = pipeline(context, texture.format());
    let level_view = |level: u32| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: level,
            mip_level_count: Some(1),
            ..Default::default()
        })
    };
    let mut source = level_view(0);
    for level in 1..texture.mip_level_count() {
        let target = level_view(level);
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Mipmap Bind Group"),
                layout: &mips.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&mips.sampler),
                    },
                ],
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Mipmap Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: NonZero::new(0),
            });
            pass.set_pipeline(&mips.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        source = target;
    }
}

/// Builds the mips of a small texture in each display format, for the shader check.
#[cfg(test)]
pub(crate) fn warm(context: &GpuContext) {
    let mut encoder = context.device.create_command_encoder(&Default::default());
    for format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgba16Float,
    ] {
        let texture = context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Mipmap Check Texture"),
            size: wgpu::Extent3d {
                width: 67,
                height: 40,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_level_count(67, 40),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: MIP_USAGES,
            view_formats: &[],
        });
        generate_mips(context, &mut encoder, &texture);
    }
    context.queue.submit(Some(encoder.finish()));
}
