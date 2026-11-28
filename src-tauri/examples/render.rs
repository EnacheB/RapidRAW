// cargo run --profile fast --example render -- OUTDIR 'ADJUSTMENTS_JSON' IMAGE...
// Renders each image through the export's own render path to OUTDIR/<name>.<format>,
// e.g. render out '{"exposure":1}' a.ARW
// ADJUSTMENTS_JSON may be @FILE, for adjustments too big for the command line.
// It is used as given, like the CLI export's --adjustments: no sidecar, no develop defaults.
// Env: LONG_EDGE (resize the long edge to at most this; default full size),
// FORMAT (an export format: png (default), jpg, tif (16-bit), webp, ...),
// JPEG_QUALITY (default 95), CAMERA_PROFILES=1 (the "Camera profiles" setting). The exit status is non-zero if any image fails.
fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(out_dir), Some(adjustments)) = (args.next(), args.next()) else {
        eprintln!("usage: render OUTDIR ADJUSTMENTS_JSON IMAGE...");
        std::process::exit(2);
    };
    let adjustments = match adjustments.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(file).expect("adjustments file"),
        None => adjustments,
    };
    let adjustments: serde_json::Value =
        serde_json::from_str(&adjustments).expect("adjustments JSON");
    let env = |k: &str| std::env::var(k).ok();
    let long_edge = env("LONG_EDGE").map(|v| v.parse().expect("LONG_EDGE"));
    let jpeg_quality = env("JPEG_QUALITY").map_or(95, |v| v.parse().expect("JPEG_QUALITY"));
    let camera_profiles = env("CAMERA_PROFILES").is_some_and(|v| v == "1");
    let format = env("FORMAT").unwrap_or_else(|| "png".to_string());
    std::fs::create_dir_all(&out_dir).unwrap();
    let mut failed = false;
    for path in args {
        let name = std::path::Path::new(&path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        match rapidraw_lib::dev_render(
            &path,
            &adjustments,
            &format,
            long_edge,
            jpeg_quality,
            camera_profiles,
        ) {
            Ok(bytes) => std::fs::write(format!("{out_dir}/{name}.{format}"), bytes).unwrap(),
            Err(e) => {
                eprintln!("{path}: {e}");
                failed = true;
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
}
