//! Offline ChArUco camera calibration from synchronized JPEG groups.
//!
//! Layout: `--samples DIR/000001/<camera id>.jpg ...` (`group.json` ignored).
//! Intrinsics are calibrated per camera from many board views; the world frame is
//! the ChArUco board frame (origin at its board corner, metres) as seen in the
//! stationary `--reference` group, so all cameras share one world-to-camera pose set.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use nalgebra::{Rotation3, Vector3};

use super::{
    geometry::{Calibration, Camera},
    valid_camera_id,
};
use opencv::{
    core, imgcodecs,
    objdetect::{self, CharucoBoard, CharucoDetector},
    prelude::*,
};
use serde::Serialize;

// OpenCV 5 moved calibrate_camera from `calib3d` to `calib`.
opencv::opencv_branch_5! { use opencv::calib as cal; }
opencv::not_opencv_branch_5! { use opencv::calib3d as cal; }

const MIN_VIEWS: usize = 8;
const MIN_CORNERS: usize = 6;
const MAX_RMS_PX: f64 = 2.0;

#[derive(clap::Args, Debug)]
pub(crate) struct CalibrateArgs {
    /// Capture directory containing group dirs (000001, ...) with <camera id>.jpg views.
    #[arg(long)]
    samples: Option<PathBuf>,
    /// Group directory name of the stationary board view shared by all cameras.
    #[arg(long)]
    reference: Option<String>,
    /// Calibration JSON output file.
    #[arg(long, default_value = "calibration.json")]
    output: PathBuf,
    /// ChArUco squares along x.
    #[arg(long, default_value_t = 7)]
    squares_x: i32,
    /// ChArUco squares along y.
    #[arg(long, default_value_t = 5)]
    squares_y: i32,
    /// Chessboard square side in metres.
    #[arg(long, default_value_t = 0.04)]
    square_m: f32,
    /// ArUco marker side in metres.
    #[arg(long, default_value_t = 0.03)]
    marker_m: f32,
    /// Use the pre OpenCV 4.6 board layout (for boards printed by old tools).
    #[arg(long)]
    legacy_pattern: bool,
    /// Write a printable SVG of the board here and exit (no samples needed).
    #[arg(long)]
    board_svg: Option<PathBuf>,
}

#[derive(Serialize)]
struct BoardJson {
    dictionary: &'static str,
    squares_x: i32,
    squares_y: i32,
    square_m: f32,
    marker_m: f32,
    legacy_pattern: bool,
}

#[derive(Serialize)]
struct CalibrationJson {
    version: u32,
    board: BoardJson,
    reference_group: String,
    cameras: BTreeMap<String, Camera>,
}

pub(super) fn run(args: CalibrateArgs) -> Result<()> {
    ensure!(
        (3..=20).contains(&args.squares_x)
            && (3..=20).contains(&args.squares_y)
            && args.squares_x * args.squares_y <= 100
            && args.square_m.is_finite()
            && args.marker_m.is_finite()
            && args.marker_m > 0.0
            && args.marker_m < args.square_m,
        "Use at least 3 squares per side, at most 100 squares, and 0 < marker-m < square-m"
    );
    let dict =
        objdetect::get_predefined_dictionary(objdetect::PredefinedDictionaryType::DICT_4X4_50)?;
    let mut board = CharucoBoard::new_def(
        core::Size::new(args.squares_x, args.squares_y),
        args.square_m,
        args.marker_m,
        &dict,
    )?;
    if args.legacy_pattern {
        board.set_legacy_pattern(true)?;
    }
    if let Some(svg) = &args.board_svg {
        write_new(svg, |file| {
            file.write_all(board_svg(&board, &args)?.as_bytes())?;
            Ok(())
        })?;
        println!("wrote {}", svg.display());
        if args.samples.is_none() {
            return Ok(());
        }
    }
    let samples = args.samples.as_ref().context("--samples is required")?;
    let reference = args.reference.as_ref().context("--reference is required")?;
    let detector = CharucoDetector::new_def(&board)?;
    let board_pts = board.get_chessboard_corners()?;

    let mut views: BTreeMap<String, Vec<BoardView>> = BTreeMap::new();
    let mut groups: Vec<PathBuf> = std::fs::read_dir(samples)
        .with_context(|| format!("read {}", samples.display()))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<_>>()?;
    groups.retain(|p| {
        p.is_dir()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()))
    });
    groups.sort();
    ensure!(
        groups
            .iter()
            .any(|g| g.file_name().and_then(|n| n.to_str()) == Some(reference)),
        "Reference group {reference} not found in {}",
        samples.display()
    );
    for group in &groups {
        let group_name = group.file_name().unwrap().to_str().unwrap();
        for file in std::fs::read_dir(group)? {
            let file = file?.path();
            if file
                .extension()
                .is_none_or(|ext| !ext.eq_ignore_ascii_case("jpg"))
            {
                continue;
            }
            let id = file
                .file_stem()
                .and_then(|id| id.to_str())
                .context("Invalid camera filename")?;
            ensure!(valid_camera_id(id), "Invalid camera ID {id:?}");
            let camera_views = views.entry(id.to_owned()).or_default();
            let Some((size, ids, pixels)) = detect(&detector, &file)? else {
                continue;
            };
            camera_views.push(BoardView {
                group: group_name.to_owned(),
                size,
                ids,
                pixels,
            });
        }
    }
    ensure!(
        (2..=8).contains(&views.len()),
        "Calibration needs 2–8 cameras"
    );

    let mut cameras = BTreeMap::new();
    for (id, samples) in &views {
        let reference_view = samples.iter().find(|v| &v.group == reference).with_context(|| {
            format!("camera {id}: board not detected in reference group {reference} (>= {MIN_CORNERS} corners)")
        })?;
        let size = reference_view.size;
        ensure!(
            samples.iter().all(|v| v.size == size),
            "Camera {id}: image size changed between groups"
        );
        // Keep the common reference first and avoid fitting repeated stationary captures.
        let mut vs = vec![reference_view];
        for view in samples {
            if vs.iter().all(|other| !view.nearly_same_board_pose(other)) {
                vs.push(view);
            }
        }
        ensure!(
            vs.len() >= MIN_VIEWS,
            "Camera {id}: only {} distinct board views (need {MIN_VIEWS}, >= {MIN_CORNERS} corners each)",
            vs.len()
        );
        let coverage = coverage(vs.iter().flat_map(|v| v.pixels.iter()), size);
        if coverage < 0.25 {
            bail!(
                "camera {id}: board views cover only {:.0}% of the image; move the board around more",
                coverage * 100.0
            );
        }
        let mut obj = core::Vector::<Mat>::new();
        let mut img = core::Vector::<Mat>::new();
        for v in &vs {
            let o: Vec<core::Point3f> = v
                .ids
                .iter()
                .map(|&i| board_pts.get(i as usize))
                .collect::<Result<_, _>>()?;
            obj.push(Mat::from_slice(&o)?.try_clone()?);
            img.push(Mat::from_slice(&v.pixels)?.try_clone()?);
        }
        let mut k = Mat::default();
        let mut dist = Mat::default();
        let mut rv = core::Vector::<Mat>::new();
        let mut tv = core::Vector::<Mat>::new();
        let (mut sd_in, mut sd_ex, mut per_view) = (Mat::default(), Mat::default(), Mat::default());
        let crit =
            core::TermCriteria::new(core::TermCriteria_COUNT + core::TermCriteria_EPS, 100, 1e-7)?;
        let rms = cal::calibrate_camera_extended(
            &obj,
            &img,
            size,
            &mut k,
            &mut dist,
            &mut rv,
            &mut tv,
            &mut sd_in,
            &mut sd_ex,
            &mut per_view,
            0,
            crit,
        )?;
        if !rms.is_finite() || rms > MAX_RMS_PX {
            bail!("camera {id}: intrinsic RMS {rms:.2}px exceeds {MAX_RMS_PX}px; recapture");
        }
        let kv: Vec<f64> = k.data_typed::<f64>()?.to_vec();
        if kv.len() != 9 || kv[0] <= 0.0 || kv[4] <= 0.0 || !kv.iter().all(|x| x.is_finite()) {
            bail!("camera {id}: invalid intrinsic matrix {kv:?}");
        }
        let distortion: [f64; 5] = dist
            .data_typed::<f64>()?
            .try_into()
            .context("Expected five Brown–Conrady coefficients")?;

        let reference_index = 0;
        let ref_rms = *per_view
            .data_typed::<f64>()?
            .get(reference_index)
            .context("missing reference reprojection error")?;
        ensure!(
            ref_rms.is_finite() && ref_rms <= MAX_RMS_PX,
            "Camera {id}: reference pose reprojection {ref_rms:.2}px too large"
        );
        let rvec: [f64; 3] = rv
            .get(reference_index)?
            .data_typed::<f64>()?
            .try_into()
            .context("Expected a three-value rotation vector")?;
        let translation: [f64; 3] = tv
            .get(reference_index)?
            .data_typed::<f64>()?
            .try_into()
            .context("Expected a three-value translation")?;
        ensure!(
            translation[2] > 0.0,
            "Camera {id}: reference board is behind the camera"
        );
        let r = Rotation3::new(Vector3::from(rvec));
        let rotation = std::array::from_fn(|i| std::array::from_fn(|j| r[(i, j)]));
        println!(
            "camera {id}: {} views, rms {rms:.3}px, reference rms {ref_rms:.3}px",
            vs.len()
        );
        cameras.insert(
            id.clone(),
            Camera {
                width: size.width as u32,
                height: size.height as u32,
                fx: kv[0],
                fy: kv[4],
                cx: kv[2],
                cy: kv[5],
                distortion,
                rotation,
                translation,
                time_offset_ms: 0.0,
            },
        );
    }
    let out = CalibrationJson {
        version: 1,
        board: BoardJson {
            dictionary: "DICT_4X4_50",
            squares_x: args.squares_x,
            squares_y: args.squares_y,
            square_m: args.square_m,
            marker_m: args.marker_m,
            legacy_pattern: args.legacy_pattern,
        },
        reference_group: reference.clone(),
        cameras,
    };
    Calibration::validate_cameras(&out.cameras)?;
    write_new(&args.output, |file| {
        serde_json::to_writer_pretty(&mut *file, &out)?;
        file.write_all(b"\n")?;
        Ok(())
    })?;
    println!("wrote {}", args.output.display());
    Ok(())
}

fn write_new(path: &Path, write: impl FnOnce(&mut std::fs::File) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut staging = tempfile::NamedTempFile::new_in(parent)?;
    write(staging.as_file_mut())?;
    staging
        .persist_noclobber(path)
        .with_context(|| format!("Create {}", path.display()))?;
    Ok(())
}

struct BoardView {
    group: String,
    size: core::Size,
    ids: Vec<i32>,
    pixels: Vec<core::Point2f>,
}

impl BoardView {
    fn nearly_same_board_pose(&self, other: &Self) -> bool {
        let mut shared = 0;
        let mut displacement = 0.0;
        for (&id, point) in self.ids.iter().zip(&self.pixels) {
            if let Some(index) = other.ids.iter().position(|&candidate| candidate == id) {
                let other_point = other.pixels[index];
                displacement += (point.x - other_point.x).hypot(point.y - other_point.y);
                shared += 1;
            }
        }
        let threshold = (self.size.width.min(self.size.height) as f32 * 0.005).max(2.0);
        shared >= MIN_CORNERS && displacement < threshold * shared as f32
    }
}

type Detection = (core::Size, Vec<i32>, Vec<core::Point2f>);

/// Detect ChArUco corners; `None` if too few. IMREAD_IGNORE_ORIENTATION ignores EXIF.
fn detect(detector: &CharucoDetector, path: &Path) -> Result<Option<Detection>> {
    let img = imgcodecs::imread(
        path.to_str().context("non-UTF-8 path")?,
        imgcodecs::IMREAD_GRAYSCALE | imgcodecs::IMREAD_IGNORE_ORIENTATION,
    )?;
    if img.empty() {
        return Ok(None);
    }
    let (mut corners, mut ids) = (Mat::default(), Mat::default());
    detector.detect_board_def(&img, &mut corners, &mut ids)?;
    if ids.total() < MIN_CORNERS {
        return Ok(None);
    }
    let id_v: Vec<i32> = ids.data_typed::<i32>()?.to_vec();
    let pts: Vec<core::Point2f> = corners.data_typed::<core::Point2f>()?.to_vec();
    if pts.len() != id_v.len() {
        return Ok(None);
    }
    Ok(Some((img.size()?, id_v, pts)))
}

/// Fraction of a 4x4 grid over the image touched by detected corners.
fn coverage<'a>(pts: impl Iterator<Item = &'a core::Point2f>, size: core::Size) -> f64 {
    let mut cells = [false; 16];
    for p in pts {
        let x = ((p.x / size.width as f32) * 4.0).clamp(0.0, 3.0) as usize;
        let y = ((p.y / size.height as f32) * 4.0).clamp(0.0, 3.0) as usize;
        cells[y * 4 + x] = true;
    }
    cells.iter().filter(|c| **c).count() as f64 / 16.0
}

/// Render the OpenCV board with a white margin and physical print dimensions.
fn board_svg(board: &CharucoBoard, args: &CalibrateArgs) -> Result<String> {
    let width = args.squares_x * 100;
    let height = args.squares_y * 100;
    let mut image = Mat::default();
    board.generate_image_def(core::Size::new(width, height), &mut image)?;
    let pixels = image.data_typed::<u8>()?;
    let margin = 25;
    let total_width = width + 2 * margin;
    let total_height = height + 2 * margin;
    let mm_per_pixel = f64::from(args.square_m) * 10.0;
    let width_mm = f64::from(total_width) * mm_per_pixel;
    let height_mm = f64::from(total_height) * mm_per_pixel;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width_mm:.4}mm\" height=\"{height_mm:.4}mm\" viewBox=\"0 0 {total_width} {total_height}\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n<path d=\""
    );
    for (y, row) in pixels.chunks_exact(width as usize).enumerate() {
        let mut x = 0;
        while x < row.len() {
            if row[x] >= 128 {
                x += 1;
                continue;
            }
            let start = x;
            while x < row.len() && row[x] < 128 {
                x += 1;
            }
            let span = x - start;
            write!(
                svg,
                "M{} {}h{span}v1h-{span}z",
                start + margin as usize,
                y + margin as usize
            )?;
        }
    }
    svg.push_str("\"/>\n</svg>\n");
    Ok(svg)
}
