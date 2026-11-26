//! Calibrated multi-view triangulation for the LAN wireless receiver.
//!
//! Calibration JSON: `{"cameras": {"<id>": {width, height, fx, fy, cx, cy,
//! distortion?: [k1,k2,p1,p2,k3], rotation: [[f64;3];3], translation: [f64;3],
//! time_offset_ms?}}}`. `rotation` and `translation` map world points into
//! OpenCV camera axes (x right, y down, z forward); translation is in metres.
//!
//! Observations are pixels on the original distorted image. `time_offset_ms`
//! is validated here but not applied; the caller aligns frames in time.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use nalgebra::{Matrix3, Matrix4, Vector3, Vector4};
use serde::{Deserialize, Serialize};

const MIN_CAMERAS: usize = 2;
const MAX_CAMERAS: usize = 8;
const MAX_DIMENSION: u32 = 1920;
const MAX_PIXELS: u64 = 2_073_600;
const MAX_TIME_OFFSET_MS: f64 = 250.0;
const ORTHO_TOLERANCE: f64 = 1e-5;
const MIN_PARALLAX_DEG: f64 = 1.0;
const MAX_REFINE_ITERATIONS: usize = 20;
const MAX_CONSENSUS_ROUNDS: usize = 4;
const UNDISTORT_ITERATIONS: usize = 20;
const CHEIRALITY_EPS: f64 = 1e-9;

#[derive(Debug, Clone, Deserialize)]
pub(super) struct Calibration {
    pub(super) cameras: BTreeMap<String, Camera>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(super) struct Camera {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) fx: f64,
    pub(super) fy: f64,
    pub(super) cx: f64,
    pub(super) cy: f64,
    #[serde(default)]
    pub(super) distortion: [f64; 5],
    pub(super) rotation: [[f64; 3]; 3],
    pub(super) translation: [f64; 3],
    #[serde(default)]
    pub(super) time_offset_ms: f64,
}

/// One 2D detection of a joint in one camera's distorted image.
#[derive(Debug, Clone, Copy)]
pub(super) struct Observation<'a> {
    pub(super) camera_id: &'a str,
    pub(super) camera: &'a Camera,
    pub(super) pixel: [f64; 2],
    pub(super) score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct Joint3d {
    pub(super) position_m: [f64; 3],
    pub(super) cameras: Vec<String>,
    pub(super) reprojection_rms_px: f64,
    pub(super) parallax_deg: f64,
}

impl Calibration {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading calibration {}", path.display()))?;
        Self::parse(&text)
    }

    fn parse(text: &str) -> Result<Self> {
        let calib: Calibration = serde_json::from_str(text).context("parsing calibration JSON")?;
        Self::validate_cameras(&calib.cameras)?;
        Ok(calib)
    }

    pub(super) fn validate_cameras(cameras: &BTreeMap<String, Camera>) -> Result<()> {
        let n = cameras.len();
        ensure!(
            (MIN_CAMERAS..=MAX_CAMERAS).contains(&n),
            "calibration needs 2..=8 cameras, found {n}"
        );
        for (id, cam) in cameras {
            ensure!(super::valid_camera_id(id), "invalid camera id {id:?}");
            cam.validate().with_context(|| format!("camera {id:?}"))?;
        }
        Ok(())
    }
}

impl Camera {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.width > 0 && self.height > 0,
            "dimensions must be positive"
        );
        ensure!(
            self.width <= MAX_DIMENSION && self.height <= MAX_DIMENSION,
            "each dimension must be at most {MAX_DIMENSION}"
        );
        ensure!(
            u64::from(self.width) * u64::from(self.height) <= MAX_PIXELS,
            "frame must be at most {MAX_PIXELS} pixels"
        );
        ensure!(
            self.fx.is_finite() && self.fy.is_finite() && self.fx > 0.0 && self.fy > 0.0,
            "focal lengths must be finite and positive"
        );
        ensure!(
            self.cx.is_finite() && self.cy.is_finite(),
            "principal point must be finite"
        );
        ensure!(
            self.distortion.iter().all(|v| v.is_finite()),
            "distortion must be finite"
        );
        ensure!(
            self.translation.iter().all(|v| v.is_finite()),
            "translation must be finite"
        );
        ensure!(
            self.rotation.iter().flatten().all(|v| v.is_finite()),
            "rotation must be finite"
        );
        let r = self.rot();
        let ortho_err = (r.transpose() * r - Matrix3::identity())
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        ensure!(ortho_err < ORTHO_TOLERANCE, "rotation is not orthonormal");
        ensure!(
            (r.determinant() - 1.0).abs() < ORTHO_TOLERANCE,
            "rotation must be proper (determinant +1)"
        );
        ensure!(
            self.time_offset_ms.is_finite() && self.time_offset_ms.abs() <= MAX_TIME_OFFSET_MS,
            "time offset must be within ±{MAX_TIME_OFFSET_MS} ms"
        );
        Ok(())
    }

    fn rot(&self) -> Matrix3<f64> {
        let r = &self.rotation;
        Matrix3::new(
            r[0][0], r[0][1], r[0][2], //
            r[1][0], r[1][1], r[1][2], //
            r[2][0], r[2][1], r[2][2],
        )
    }

    fn translation(&self) -> Vector3<f64> {
        let t = &self.translation;
        Vector3::new(t[0], t[1], t[2])
    }

    /// Camera centre in world coordinates: C = -Rᵀt.
    fn centre(&self) -> Vector3<f64> {
        -(self.rot().transpose() * self.translation())
    }

    fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        let [k1, k2, p1, p2, k3] = self.distortion;
        let r2 = x * x + y * y;
        let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
        let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        (xd, yd)
    }

    /// Pixel → undistorted normalized image coordinates (fixed-point iteration).
    fn undistort_normalized(&self, u: f64, v: f64) -> (f64, f64) {
        let [k1, k2, p1, p2, k3] = self.distortion;
        let xd = (u - self.cx) / self.fx;
        let yd = (v - self.cy) / self.fy;
        let (mut x, mut y) = (xd, yd);
        for _ in 0..UNDISTORT_ITERATIONS {
            let r2 = x * x + y * y;
            let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
            if radial.abs() < 1e-9 {
                break;
            }
            let dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            let dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            x = (xd - dx) / radial;
            y = (yd - dy) / radial;
        }
        (x, y)
    }

    /// World point → distorted pixel. `None` when the point is not in front.
    fn project(&self, world: &Vector3<f64>) -> Option<[f64; 2]> {
        let xc = self.rot() * world + self.translation();
        if !(xc.z > CHEIRALITY_EPS) {
            return None;
        }
        let (xd, yd) = self.distort(xc.x / xc.z, xc.y / xc.z);
        let u = self.fx * xd + self.cx;
        let v = self.fy * yd + self.cy;
        (u.is_finite() && v.is_finite()).then_some([u, v])
    }
}

/// Keeps finite, positive-score observations; for each camera, keeps the best-scored one.
fn usable_observations<'a>(observations: &[Observation<'a>]) -> Vec<Observation<'a>> {
    let mut out: Vec<Observation<'a>> = Vec::new();
    for o in observations {
        let ok = o.score.is_finite() && o.score > 0.0 && o.pixel.iter().all(|v| v.is_finite());
        if !ok {
            continue;
        }
        match out.iter().position(|e| e.camera_id == o.camera_id) {
            Some(i) => {
                if o.score > out[i].score {
                    out[i] = *o;
                }
            }
            None => out.push(*o),
        }
    }
    out
}

fn pose_row(cam: &Camera, row: usize) -> Vector4<f64> {
    let r = cam.rot();
    let t = cam.translation();
    Vector4::new(r[(row, 0)], r[(row, 1)], r[(row, 2)], t[row])
}

/// Weighted linear (DLT) triangulation on undistorted rays.
fn linear_triangulation(obs: &[Observation]) -> Option<Vector3<f64>> {
    if obs.len() < 2 {
        return None;
    }
    let mut ata = Matrix4::<f64>::zeros();
    for o in obs {
        let (x, y) = o.camera.undistort_normalized(o.pixel[0], o.pixel[1]);
        let p1 = pose_row(o.camera, 0);
        let p2 = pose_row(o.camera, 1);
        let p3 = pose_row(o.camera, 2);
        let a = p3 * x - p1;
        let b = p3 * y - p2;
        ata += (a * a.transpose() + b * b.transpose()) * o.score;
    }
    if !ata.iter().all(|v| v.is_finite()) {
        return None;
    }
    let eig = ata.symmetric_eigen();
    let (idx, _) = eig
        .eigenvalues
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))?;
    let v: Vector4<f64> = eig.eigenvectors.column(idx).into_owned();
    if v[3].abs() < 1e-12 {
        return None;
    }
    let p = Vector3::new(v[0], v[1], v[2]) / v[3];
    p.iter().all(|c| c.is_finite()).then_some(p)
}

/// Pixel distance between the observation and the projection of `x`.
fn reprojection_error(o: &Observation, x: &Vector3<f64>) -> Option<f64> {
    let p = o.camera.project(x)?;
    let e = ((p[0] - o.pixel[0]).powi(2) + (p[1] - o.pixel[1]).powi(2)).sqrt();
    e.is_finite().then_some(e)
}

/// Indices of observations whose distorted reprojection error is within `max_err`.
fn inlier_set(obs: &[Observation], x: &Vector3<f64>, max_err: f64) -> Vec<usize> {
    (0..obs.len())
        .filter(|&i| reprojection_error(&obs[i], x).is_some_and(|e| e <= max_err))
        .collect()
}

fn select<'a>(obs: &[Observation<'a>], set: &[usize]) -> Vec<Observation<'a>> {
    set.iter().map(|&i| obs[i]).collect()
}

/// Score-weighted Gauss-Newton on distorted reprojection error.
fn refine(obs: &[Observation], mut x: Vector3<f64>) -> Option<Vector3<f64>> {
    for _ in 0..MAX_REFINE_ITERATIONS {
        let mut h = Matrix3::<f64>::zeros();
        let mut g = Vector3::<f64>::zeros();
        for o in obs {
            let p = o.camera.project(&x)?;
            let e = [o.pixel[0] - p[0], o.pixel[1] - p[1]];
            // Central-difference Jacobian of the projection w.r.t. x (2x3).
            let mut jac = [[0.0_f64; 2]; 3];
            for k in 0..3 {
                let step = 1e-6 * (1.0 + x[k].abs());
                let mut xp = x;
                let mut xm = x;
                xp[k] += step;
                xm[k] -= step;
                let pp = o.camera.project(&xp)?;
                let pm = o.camera.project(&xm)?;
                jac[k] = [
                    (pp[0] - pm[0]) / (2.0 * step),
                    (pp[1] - pm[1]) / (2.0 * step),
                ];
            }
            for k in 0..3 {
                for l in 0..3 {
                    h[(k, l)] += o.score * (jac[k][0] * jac[l][0] + jac[k][1] * jac[l][1]);
                }
                g[k] += o.score * (jac[k][0] * e[0] + jac[k][1] * e[1]);
            }
        }
        for k in 0..3 {
            h[(k, k)] += 1e-12;
        }
        let dx = h.try_inverse()? * g;
        x += dx;
        if !x.iter().all(|c| c.is_finite()) {
            return None;
        }
        if dx.norm() < 1e-10 {
            break;
        }
    }
    Some(x)
}

/// Largest acute angle (degrees) between viewing lines through `x`.
fn max_parallax_deg(centres: &[Vector3<f64>], x: &Vector3<f64>) -> f64 {
    let mut best = 0.0_f64;
    for i in 0..centres.len() {
        for j in (i + 1)..centres.len() {
            let a = x - centres[i];
            let b = x - centres[j];
            let (na, nb) = (a.norm(), b.norm());
            if na <= CHEIRALITY_EPS || nb <= CHEIRALITY_EPS {
                continue;
            }
            let cos = (a.dot(&b) / (na * nb)).abs().min(1.0);
            best = best.max(cos.acos().to_degrees());
        }
    }
    best
}

/// Robustly triangulates one joint from calibrated views.
///
/// Seeds come from every pair of distinct cameras plus all views together.
/// The seed with the most inliers (ties: total score) defines the consensus;
/// it is re-estimated and refined on inliers until stable. Rejects results
/// with fewer than 2 cameras, points behind any inlier camera, parallax
/// below 1°, non-finite output, or RMS above `max_error_px`.
pub(super) fn triangulate(observations: &[Observation<'_>], max_error_px: f64) -> Option<Joint3d> {
    if !(max_error_px.is_finite() && max_error_px > 0.0) {
        return None;
    }
    let obs = usable_observations(observations);
    if obs.len() < MIN_CAMERAS {
        return None;
    }

    let mut seeds: Vec<Vector3<f64>> = Vec::new();
    for i in 0..obs.len() {
        for j in (i + 1)..obs.len() {
            if let Some(p) = linear_triangulation(&[obs[i], obs[j]]) {
                seeds.push(p);
            }
        }
    }
    if let Some(p) = linear_triangulation(&obs) {
        seeds.push(p);
    }

    // Best consensus: most inliers, then highest total score.
    let mut best: Option<(Vec<usize>, Vector3<f64>, f64)> = None;
    for seed in &seeds {
        let set = inlier_set(&obs, seed, max_error_px);
        if set.len() < MIN_CAMERAS {
            continue;
        }
        let total: f64 = set.iter().map(|&i| obs[i].score).sum();
        let better = match &best {
            None => true,
            Some((b, _, bt)) => set.len() > b.len() || (set.len() == b.len() && total > *bt),
        };
        if better {
            best = Some((set, *seed, total));
        }
    }
    let (mut set, seed, _) = best?;

    let mut x = seed;
    for _ in 0..MAX_CONSENSUS_ROUNDS {
        let sel = select(&obs, &set);
        let x0 = linear_triangulation(&sel).unwrap_or(x);
        x = refine(&sel, x0)?;
        let next = inlier_set(&obs, &x, max_error_px);
        if next == set {
            break;
        }
        if next.len() < MIN_CAMERAS {
            return None;
        }
        set = next;
    }

    let sel = select(&obs, &set);
    let mut sq = 0.0_f64;
    for o in &sel {
        let e = reprojection_error(o, &x)?;
        if e > max_error_px {
            return None;
        }
        sq += e * e;
    }
    let rms = (sq / sel.len() as f64).sqrt();

    let centres: Vec<Vector3<f64>> = sel.iter().map(|o| o.camera.centre()).collect();
    let parallax = max_parallax_deg(&centres, &x);
    if parallax < MIN_PARALLAX_DEG {
        return None;
    }

    let mut cameras: Vec<String> = sel.iter().map(|o| o.camera_id.to_string()).collect();
    cameras.sort();

    Some(Joint3d {
        position_m: [x[0], x[1], x[2]],
        cameras,
        reprojection_rms_px: rms,
        parallax_deg: parallax,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 1280;
    const H: u32 = 720;
    const DIST: [f64; 5] = [-0.12, 0.03, 0.001, -0.0007, 0.0];

    fn v3(a: [f64; 3]) -> Vector3<f64> {
        Vector3::new(a[0], a[1], a[2])
    }

    /// World-to-camera pose looking from `centre` at `target`, z-up world.
    fn look_at(centre: [f64; 3], target: [f64; 3]) -> ([[f64; 3]; 3], [f64; 3]) {
        let c = v3(centre);
        let f = (v3(target) - c).normalize();
        let up = Vector3::new(0.0, 0.0, 1.0);
        let y = (-up - f * (-up.dot(&f))).normalize();
        let x = y.cross(&f);
        let t = [-(x.dot(&c)), -(y.dot(&c)), -(f.dot(&c))];
        (
            [[x[0], x[1], x[2]], [y[0], y[1], y[2]], [f[0], f[1], f[2]]],
            t,
        )
    }

    fn camera(centre: [f64; 3], distortion: [f64; 5]) -> Camera {
        let (rotation, translation) = look_at(centre, [0.0, 0.0, 1.0]);
        Camera {
            width: W,
            height: H,
            fx: 900.0,
            fy: 900.0,
            cx: f64::from(W) / 2.0,
            cy: f64::from(H) / 2.0,
            distortion,
            rotation,
            translation,
            time_offset_ms: 0.0,
        }
    }

    fn ring(angles_deg: &[f64], distortion: [f64; 5]) -> Vec<(String, Camera)> {
        angles_deg
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let r = a.to_radians();
                let c = [3.0 * r.cos(), 3.0 * r.sin(), 1.5];
                (format!("cam{i}"), camera(c, distortion))
            })
            .collect()
    }

    fn observe(rig: &[(String, Camera)], x: [f64; 3]) -> Vec<[f64; 2]> {
        rig.iter()
            .map(|(_, c)| c.project(&v3(x)).expect("point in front of every camera"))
            .collect()
    }

    fn observations<'a>(rig: &'a [(String, Camera)], px: &[[f64; 2]]) -> Vec<Observation<'a>> {
        rig.iter()
            .zip(px)
            .map(|((id, cam), p)| Observation {
                camera_id: id.as_str(),
                camera: cam,
                pixel: *p,
                score: 1.0,
            })
            .collect()
    }

    #[test]
    fn recovers_point_with_distortion() {
        let rig = ring(&[0.0, 70.0, 140.0, 210.0, 280.0], DIST);
        let truth = [0.2, -0.1, 1.1];
        let px = observe(&rig, truth);
        let obs = observations(&rig, &px);
        let j = triangulate(&obs, 2.0).expect("triangulates");
        assert!((v3(j.position_m) - v3(truth)).norm() < 1e-4, "{j:?}");
        assert_eq!(j.cameras.len(), 5);
        assert!(j.reprojection_rms_px < 1e-3, "{j:?}");
        assert!(j.parallax_deg > 10.0, "{j:?}");
    }

    #[test]
    fn rejects_outlier_view() {
        let rig = ring(&[0.0, 70.0, 140.0, 210.0, 280.0], DIST);
        let truth = [-0.3, 0.25, 0.9];
        let mut px = observe(&rig, truth);
        px[2][0] += 60.0;
        let obs = observations(&rig, &px);
        let j = triangulate(&obs, 2.0).expect("triangulates without the outlier");
        assert!((v3(j.position_m) - v3(truth)).norm() < 1e-4, "{j:?}");
        assert_eq!(j.cameras.len(), 4);
        assert!(!j.cameras.iter().any(|c| c == "cam2"), "{j:?}");
    }

    #[test]
    fn rejects_degenerate_geometry() {
        // Two identical cameras: zero parallax, no depth information.
        let a = camera([3.0, 0.0, 1.5], DIST);
        let rig = vec![("a".to_string(), a.clone()), ("b".to_string(), a)];
        let px = observe(&rig, [0.0, 0.0, 1.0]);
        let obs = observations(&rig, &px);
        assert!(triangulate(&obs, 2.0).is_none());
    }

    #[test]
    fn rejects_single_camera_and_bad_threshold() {
        let rig = ring(&[0.0, 90.0], DIST);
        let px = observe(&rig, [0.0, 0.0, 1.0]);
        let one = observations(&rig[..1], &px[..1]);
        assert!(triangulate(&one, 2.0).is_none());
        let two = observations(&rig, &px);
        assert!(triangulate(&two, 0.0).is_none());
        assert!(triangulate(&two, f64::NAN).is_none());
        assert!(triangulate(&two, 2.0).is_some());
    }

    #[test]
    fn points_behind_camera_do_not_project() {
        let c = camera([2.0, 0.0, 2.0], DIST);
        assert!(c.project(&v3([4.0, 0.0, 3.0])).is_none());
        assert!(c.project(&v3([0.0, 0.0, 1.0])).is_some());
        let centres = [v3([-1.0, 0.0, 0.0]), v3([1.0, 0.0, 0.0])];
        assert_eq!(max_parallax_deg(&centres, &Vector3::zeros()), 0.0);
    }

    fn calib_text(ids: &[&str], width: u32, scale: f64, offset_ms: f64) -> String {
        let cams: Vec<String> = ids
            .iter()
            .map(|id| {
                format!(
                    r#""{id}":{{"width":{width},"height":720,"fx":900.0,"fy":900.0,"cx":640.0,"cy":360.0,"rotation":[[{scale},0.0,0.0],[0.0,{scale},0.0],[0.0,0.0,{scale}]],"translation":[0.0,0.0,0.0],"time_offset_ms":{offset_ms}}}"#
                )
            })
            .collect();
        format!(r#"{{"cameras":{{{}}}}}"#, cams.join(","))
    }

    #[test]
    fn calibration_parses_and_validates() {
        let ok = Calibration::parse(&calib_text(&["a", "b"], 1280, 1.0, 0.0)).expect("valid");
        assert_eq!(ok.cameras.len(), 2);
        assert_eq!(ok.cameras["a"].distortion, [0.0; 5]);

        assert!(Calibration::parse(&calib_text(&["a"], 1280, 1.0, 0.0)).is_err());
        assert!(Calibration::parse(&calib_text(&["bad id", "b"], 1280, 1.0, 0.0)).is_err());
        assert!(Calibration::parse(&calib_text(&["a", "b"], 2000, 1.0, 0.0)).is_err());
        assert!(Calibration::parse(&calib_text(&["a", "b"], 1280, 2.0, 0.0)).is_err());
        assert!(Calibration::parse(&calib_text(&["a", "b"], 1280, 1.0, 300.0)).is_err());
        let nine: Vec<String> = (0..9).map(|i| format!("c{i}")).collect();
        let refs: Vec<&str> = nine.iter().map(String::as_str).collect();
        assert!(Calibration::parse(&calib_text(&refs, 1280, 1.0, 0.0)).is_err());
    }
}
