//! The Cull view's photos: each one's camera picture shown as it is on the direct display.
//! The photos next to the shown one are decoded and uploaded ahead, so stepping between
//! photos only switches which texture the display draws.
//!
//! Pictures are shown as sRGB, the camera JPEG's encoding, so they are only exact while
//! the display's frames are sRGB (wide gamut preview off).

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use image::{DynamicImage, ImageReader, RgbaImage};
use rayon::prelude::*;
use tauri::AppHandle;

use crate::app::state::AppState;
use crate::decode::formats::is_raw_file;
use crate::decode::image_loader::{orient_by_exif, safe_embedded_preview_fallback};
use crate::library::file_ops::read_file_mapped;
use crate::library::sidecars::parse_virtual_path;
use crate::render::gpu::context::{GpuContext, current_gpu_context, get_or_init_gpu_context};
use crate::render::gpu::display::display_content_key;
use crate::render::gpu::mips::{MIP_USAGES, generate_mips, mip_level_count};

struct Picture {
    // Kept so the view below stays valid.
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

/// The pictures kept on the GPU: the shown photo's and its neighbours', nothing else.
#[derive(Default)]
struct Pictures {
    /// The shown photo first, then its neighbours.
    wanted: Vec<String>,
    loaded: HashMap<String, Picture>,
    prefetching: bool,
}

static PICTURES: LazyLock<Mutex<Pictures>> = LazyLock::new(Default::default);

fn pictures() -> std::sync::MutexGuard<'static, Pictures> {
    PICTURES.lock().unwrap_or_else(|e| e.into_inner())
}

const JPEG_EXTENSIONS: [&str; 4] = ["JPG", "jpg", "JPEG", "jpeg"];

/// The camera JPEG of a RAW+JPEG pair: the JPEG with the RAW's name next to it.
fn camera_jpeg(raw: &Path) -> Option<PathBuf> {
    JPEG_EXTENSIONS
        .iter()
        .map(|ext| raw.with_extension(ext))
        .find(|jpeg| jpeg.is_file())
}

fn decode_oriented(bytes: &[u8]) -> Result<DynamicImage, String> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    reader.no_limits();
    Ok(orient_by_exif(
        reader.decode().map_err(|e| e.to_string())?,
        bytes,
    ))
}

/// What Cull shows for `path`: the camera JPEG of a RAW+JPEG pair, or the file itself if
/// it isn't a RAW. A RAW without a JPEG shows its embedded preview, a shortcut: that is
/// smaller than the sensor, so 100% shows the preview's pixels, not the RAW's.
fn load_picture(path: &str, max_dimension: u32) -> Result<DynamicImage, String> {
    let (source, _) = parse_virtual_path(path);
    let file = match is_raw_file(&source) {
        true => camera_jpeg(&source),
        false => Some(source.clone()),
    };
    let image = match file {
        Some(file) => {
            let bytes =
                read_file_mapped(&file).map_err(|e| format!("{}: {:?}", file.display(), e))?;
            decode_oriented(&bytes).map_err(|e| format!("{}: {}", file.display(), e))?
        }
        None => {
            let bytes =
                read_file_mapped(&source).map_err(|e| format!("{}: {:?}", source.display(), e))?;
            safe_embedded_preview_fallback(&bytes, path)
                .ok_or_else(|| format!("{}: no JPEG and no embedded preview", source.display()))?
        }
    };
    Ok(if image.width().max(image.height()) > max_dimension {
        image.resize(
            max_dimension,
            max_dimension,
            image::imageops::FilterType::Triangle,
        )
    } else {
        image
    })
}

/// `image` as RGBA, converted on all cores: `to_rgba8` takes ~50 ms for 24 MP on one.
fn to_rgba8(image: &DynamicImage) -> RgbaImage {
    let DynamicImage::ImageRgb8(rgb) = image else {
        return image.to_rgba8();
    };
    let mut rgba = vec![255; rgb.as_raw().len() / 3 * 4];
    rgba.par_chunks_exact_mut(4)
        .zip(rgb.as_raw().par_chunks_exact(3))
        .for_each(|(rgba, rgb)| rgba[..3].copy_from_slice(rgb));
    RgbaImage::from_raw(rgb.width(), rgb.height(), rgba).unwrap()
}

/// Decodes `path`'s picture and uploads it with its mips, which serve every zoom level
/// as they do for the editor's photo.
fn upload(context: &GpuContext, path: &str) -> Result<Picture, String> {
    let start = Instant::now();
    let rgba = to_rgba8(&load_picture(
        path,
        context.limits.max_texture_dimension_2d,
    )?);
    let decoded = start.elapsed();
    let (width, height) = rgba.dimensions();
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Cull Picture"),
        size,
        mip_level_count: mip_level_count(width, height),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: MIP_USAGES | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    context.queue.write_texture(
        texture.as_image_copy(),
        rgba.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    let mut encoder = context.device.create_command_encoder(&Default::default());
    generate_mips(context, &mut encoder, &texture);
    let submission = context.queue.submit(Some(encoder.finish()));
    // Wait, so a picture that is loaded is one the display can draw at once.
    context
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(5)),
        })
        .map_err(|e| format!("{path}: upload did not finish: {e}"))?;
    log::info!(
        "[cull] {}x{} decoded in {:?}, uploaded in {:?}: {}",
        width,
        height,
        decoded,
        start.elapsed() - decoded,
        path
    );
    Ok(Picture {
        view: texture.create_view(&Default::default()),
        _texture: texture,
        width,
        height,
    })
}

/// Loads the wanted pictures that are missing, one at a time, until none are.
fn prefetch(context: GpuContext) {
    loop {
        let next = {
            let mut pictures = pictures();
            // The first is the shown photo, which `cull_show` loads itself.
            let missing = pictures
                .wanted
                .iter()
                .skip(1)
                .find(|p| !pictures.loaded.contains_key(*p))
                .cloned();
            if missing.is_none() {
                pictures.prefetching = false;
            }
            missing
        };
        let Some(path) = next else { return };
        match upload(&context, &path) {
            Ok(picture) => {
                let mut pictures = pictures();
                if pictures.wanted.contains(&path) {
                    pictures.loaded.insert(path, picture);
                }
            }
            Err(e) => {
                log::warn!("[cull] prefetch failed: {}", e);
                // Stop wanting it, or the loop would retry it forever.
                pictures().wanted.retain(|p| *p != path);
            }
        }
    }
}

/// Shows `path`'s picture on the direct display, drawn once the page places
/// `cull:<path>`, and keeps the `neighbours`' pictures loaded, dropping all others.
/// Returns the picture's size, or None without a direct display.
#[tauri::command]
pub async fn cull_show(
    path: String,
    neighbours: Vec<String>,
    state: tauri::State<'_, AppState>,
    app: AppHandle,
) -> Result<Option<(u32, u32)>, String> {
    let context = get_or_init_gpu_context(&state, &app)?;
    let has_display = || {
        context
            .display
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    };
    if !has_display() {
        return Ok(None);
    }

    let is_loaded = {
        let mut pictures = pictures();
        pictures.wanted = std::iter::once(path.clone()).chain(neighbours).collect();
        let Pictures { wanted, loaded, .. } = &mut *pictures;
        loaded.retain(|p, _| wanted.contains(p));
        loaded.contains_key(&path)
    };
    let fresh = if is_loaded {
        None
    } else {
        let (context, loading) = (context.clone(), path.clone());
        Some(
            tokio::task::spawn_blocking(move || upload(&context, &loading))
                .await
                .map_err(|e| e.to_string())??,
        )
    };

    let mut pictures = pictures();
    // The Cull view may have closed or moved on while the picture loaded.
    if pictures.wanted.first() != Some(&path) {
        return Err(format!("[cull] no longer shown: {}", path));
    }
    if let Some(picture) = fresh {
        pictures.loaded.insert(path.clone(), picture);
    }
    if !std::mem::replace(&mut pictures.prefetching, true) {
        let context = context.clone();
        tokio::task::spawn_blocking(move || prefetch(context));
    }
    let picture = &pictures.loaded[&path];
    let mut display = context.display.lock().unwrap_or_else(|e| e.into_inner());
    let Some(display) = display.as_mut() else {
        return Ok(None);
    };
    display.show_owned_texture(
        &context.device,
        &context.queue,
        &picture.view,
        [picture.width as f32, picture.height as f32],
        // Named apart from the editor's render of the same photo.
        display_content_key(&format!("cull:{path}")),
    );
    Ok(Some((picture.width, picture.height)))
}

/// Frees every picture, when the Cull view closes. The editor shows its own photo again
/// with its next render.
#[tauri::command]
pub fn cull_close(state: tauri::State<'_, AppState>) {
    let mut pictures = pictures();
    pictures.wanted.clear();
    pictures.loaded.clear();
    if let Some(context) = current_gpu_context(&state)
        && let Some(display) = context
            .display
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
    {
        display.drop_pending_frame();
    }
}
