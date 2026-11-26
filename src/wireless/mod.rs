mod calibrate;
mod geometry;
mod sync;

use crate::{
    detector::PersonDetector,
    pose::{Bbox, Keypoint, PoseEstimator},
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{Path, Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use axum_server::{Handle, tls_rustls::RustlsConfig};
use clap::Subcommand;
use geometry::{Calibration, Joint3d, Observation, triangulate};
use opencv::{core::Mat, imgcodecs, prelude::*};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufWriter, Write},
    net::{IpAddr, SocketAddr, TcpListener},
    path::{Path as FsPath, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;
use sync::{Frame, Group, Rejection, Synchronizer, TimestampSource};
use tokio::sync::{Semaphore, watch};

const MAX_JPEG_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Subcommand)]
pub(super) enum Command {
    /// Receive and reconstruct pose from multiple wireless cameras.
    #[command(subcommand)]
    Wireless(WirelessCommand),
}

#[derive(Debug, Subcommand)]
pub(super) enum WirelessCommand {
    /// Capture synchronized JPEG snapshots for camera calibration.
    Capture {
        #[command(flatten)]
        network: NetworkArgs,
        /// Camera labels to wait for, for example front,side,rear.
        #[arg(long, value_delimiter = ',', required = true)]
        cameras: Vec<String>,
        /// New directory for synced JPEG groups.
        #[arg(long)]
        samples: PathBuf,
        /// Minimum interval between saved groups.
        #[arg(long, default_value_t = 1200, value_parser = clap::value_parser!(u64).range(100..=60_000))]
        interval_ms: u64,
    },
    /// Fit a ChArUco calibration from saved, synchronized JPEG groups.
    Calibrate(calibrate::CalibrateArgs),
    /// Triangulate calibrated full-body landmarks, streaming metric NDJSON.
    Pose {
        #[command(flatten)]
        network: NetworkArgs,
        #[arg(long)]
        calibration: PathBuf,
        #[arg(long, default_value = "models/mediapipe-pose.onnx")]
        model: PathBuf,
        #[arg(long, default_value = "models/yolox-s.onnx")]
        detector: PathBuf,
        /// Use full-frame pose inference, without the person detector.
        #[arg(long)]
        no_detection: bool,
        /// New NDJSON file. Defaults to stdout.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Minimum per-joint 2D score.
        #[arg(long, default_value = "0.3", value_parser = crate::parse_probability)]
        min_score: f32,
        /// Inlier reprojection threshold, in image pixels.
        #[arg(long, default_value = "5", value_parser = crate::parse_positive)]
        max_error_px: f64,
        /// Minimum number of synchronized cameras per group.
        #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(2..=8))]
        min_views: u8,
    },
}

#[derive(Debug, clap::Args)]
pub(super) struct NetworkArgs {
    /// HTTPS listening endpoint. For phone access, specify the laptop's LAN address.
    #[arg(long, default_value = "127.0.0.1:8443")]
    bind: SocketAddr,
    /// Certificate hostname or IP in the shared link if different from --bind.
    #[arg(long)]
    advertise_host: Option<String>,
    /// Device-trusted TLS server certificate chain (PEM).
    #[arg(long)]
    cert: PathBuf,
    /// TLS private key (PEM).
    #[arg(long)]
    key: PathBuf,
    /// Maximum group span including estimated network clock uncertainty.
    #[arg(long, default_value_t = 25, value_parser = clap::value_parser!(u32).range(2..=150))]
    sync_ms: u32,
    /// Wait this long after capture to give other views time to arrive.
    #[arg(long, default_value_t = 65, value_parser = clap::value_parser!(u32).range(10..=250))]
    hold_ms: u32,
}

#[derive(Clone, Copy)]
struct CameraInput {
    dimensions: Option<(u16, u16)>,
    time_offset_ms: f64,
}

struct Receiver {
    start: Instant,
    bearers: BTreeMap<String, String>,
    cameras: BTreeMap<String, CameraInput>,
    sync: Mutex<Synchronizer>,
    uploads: Semaphore,
}

impl Receiver {
    fn now_ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1000.0
    }
}

pub(super) fn run(command: Command) -> Result<()> {
    let Command::Wireless(command) = command;
    match command {
        WirelessCommand::Calibrate(args) => calibrate::run(args),
        WirelessCommand::Capture {
            network,
            cameras,
            samples,
            interval_ms,
        } => {
            ensure!(
                (2..=8).contains(&cameras.len())
                    && cameras.iter().all(|id| valid_camera_id(id))
                    && cameras.iter().collect::<BTreeSet<_>>().len() == cameras.len(),
                "Provide 2–8 distinct camera labels containing 1–32 ASCII letters, digits, _ or -"
            );
            let inputs = cameras
                .into_iter()
                .map(|id| {
                    (
                        id,
                        CameraInput {
                            dimensions: None,
                            time_offset_ms: 0.0,
                        },
                    )
                })
                .collect::<BTreeMap<_, _>>();
            let views = inputs.len();
            start_receiver(
                network,
                inputs,
                views,
                Sink::Capture {
                    directory: samples,
                    interval_ms: interval_ms as f64,
                    next_sample_ms: 0.0,
                    count: 0,
                },
            )
        }
        WirelessCommand::Pose {
            network,
            calibration,
            model,
            detector,
            no_detection,
            output,
            min_score,
            max_error_px,
            min_views,
        } => {
            let calibration = Calibration::load(&calibration)?;
            let views = usize::from(min_views);
            ensure!(
                views <= calibration.cameras.len(),
                "--min-views exceeds calibrated cameras"
            );
            let inputs = calibration
                .cameras
                .iter()
                .map(|(id, camera)| {
                    (
                        id.clone(),
                        CameraInput {
                            dimensions: Some((camera.width as u16, camera.height as u16)),
                            time_offset_ms: camera.time_offset_ms,
                        },
                    )
                })
                .collect();
            let mut pose = PoseEstimator::new(&model)?;
            pose.enable_acceleration();
            let detector = if no_detection {
                None
            } else {
                let mut detector = PersonDetector::new(&detector)?;
                detector.enable_acceleration();
                Some(detector)
            };
            start_receiver(
                network,
                inputs,
                views,
                Sink::Pose(Box::new(PoseSink {
                    calibration,
                    pose,
                    detector,
                    output_path: output,
                    output: None,
                    min_score,
                    max_error_px,
                })),
            )
        }
    }
}

fn valid_camera_id(id: &str) -> bool {
    (1..=32).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn advertised_host(network: &NetworkArgs) -> Result<String> {
    let ip = network.bind.ip();
    let host = match &network.advertise_host {
        Some(host) => host,
        None => {
            ensure!(
                !ip.is_unspecified(),
                "Specify --advertise-host with a wildcard bind address"
            );
            return Ok(match ip {
                IpAddr::V4(ip) => ip.to_string(),
                IpAddr::V6(ip) => format!("[{ip}]"),
            });
        }
    };
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(match ip {
            IpAddr::V4(ip) => ip.to_string(),
            IpAddr::V6(ip) => format!("[{ip}]"),
        });
    }
    ensure!(
        host.len() <= 253
            && host.split('.').all(|label| {
                (1..=63).contains(&label.len())
                    && !label.starts_with('-')
                    && !label.ends_with('-')
                    && label
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            }),
        "--advertise-host must be a hostname or IP without a port"
    );
    Ok(host.clone())
}

#[tokio::main]
async fn start_receiver(
    network: NetworkArgs,
    cameras: BTreeMap<String, CameraInput>,
    minimum_views: usize,
    mut sink: Sink,
) -> Result<()> {
    let host = advertised_host(&network)?;
    let tls = RustlsConfig::from_pem_file(&network.cert, &network.key)
        .await
        .context("Load HTTPS certificate and key")?;
    let listener = TcpListener::bind(network.bind).context("Bind wireless camera listener")?;
    let port = listener.local_addr()?.port();
    let bearers = cameras
        .keys()
        .map(|id| {
            let mut secret = [0u8; 32];
            getrandom::fill(&mut secret)
                .map_err(|err| anyhow::anyhow!("Generate pairing token: {err}"))?;
            let token: String = secret.iter().map(|byte| format!("{byte:02x}")).collect();
            Ok((id.clone(), format!("Bearer {token}")))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let sync = Synchronizer::new(
        cameras.keys().cloned(),
        network.sync_ms.into(),
        network.hold_ms.into(),
        minimum_views,
    );
    let state = Arc::new(Receiver {
        start: Instant::now(),
        bearers,
        cameras,
        sync: Mutex::new(sync),
        uploads: Semaphore::new(16),
    });
    let handle = Handle::new();
    let mut server =
        axum_server::tls_rustls::from_tcp_rustls(listener, tls)?.handle(handle.clone());
    server
        .http_builder()
        .http1()
        .header_read_timeout(Duration::from_secs(5));
    sink.prepare()?;
    eprintln!("Open a different link on each device. These links grant camera upload access.");
    for (camera, bearer) in &state.bearers {
        let token = bearer.strip_prefix("Bearer ").expect("bearer prefix");
        eprintln!("  {camera}  https://{host}:{port}/#token={token}&camera={camera}");
    }
    let (stop, stopped) = watch::channel(false);
    let worker_state = state.clone();
    let mut worker = tokio::task::spawn_blocking(move || process(worker_state, sink, stopped));
    let serve = server.serve(router(state).into_make_service());
    tokio::pin!(serve);
    let result = tokio::select! {
        result = &mut serve => result.context("Wireless HTTPS server"),
        result = &mut worker => {
            handle.shutdown();
            return result.context("Wireless processing worker stopped")?;
        }
        signal = tokio::signal::ctrl_c() => {
            let _ = stop.send(true);
            handle.graceful_shutdown(Some(Duration::from_secs(2)));
            signal.context("Wait for Ctrl-C")?;
            serve.await.context("Shut down wireless HTTPS server")
        }
    };
    let _ = stop.send(true);
    worker.await.context("Join wireless processing worker")??;
    result
}

fn router(state: Arc<Receiver>) -> Router {
    let api = Router::new()
        .route("/api/v1/clock", get(clock))
        .route("/api/v1/cameras/{camera}/frames", post(upload))
        .route_layer(middleware::from_fn_with_state(state.clone(), authenticate));
    Router::new()
        .route("/", get(|| async { Html(include_str!("camera.html")) }))
        .route(
            "/camera.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("camera.js"),
                )
            }),
        )
        .merge(api)
        .with_state(state)
        .layer(middleware::from_fn(response_headers))
}

async fn response_headers(request: Request, next: Next) -> Response {
    let mut response = next.run(request).await;
    for (name, value) in [
        ("cache-control", "no-store"),
        ("referrer-policy", "no-referrer"),
        ("x-content-type-options", "nosniff"),
        ("permissions-policy", "camera=(self), microphone=()"),
        (
            "content-security-policy",
            "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        ),
    ] {
        response
            .headers_mut()
            .insert(name, value.parse().expect("static header"));
    }
    response
}

async fn authenticate(
    State(state): State<Arc<Receiver>>,
    request: Request,
    next: Next,
) -> Response {
    let authorized = request
        .headers()
        .get(header::AUTHORIZATION)
        .is_some_and(|value| {
            state.bearers.values().fold(false, |matched, bearer| {
                matched | bool::from(value.as_bytes().ct_eq(bearer.as_bytes()))
            })
        });
    if !authorized {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    next.run(request).await
}

#[derive(Serialize)]
struct ClockSample {
    receive_ms: f64,
    send_ms: f64,
}

async fn clock(State(state): State<Arc<Receiver>>) -> Json<ClockSample> {
    let receive_ms = state.now_ms();
    Json(ClockSample {
        receive_ms,
        send_ms: state.now_ms(),
    })
}

async fn upload(
    State(state): State<Arc<Receiver>>,
    Path(camera): Path<String>,
    request: Request,
) -> StatusCode {
    let Some(input) = state.cameras.get(&camera) else {
        return StatusCode::NOT_FOUND;
    };
    let authorized_for_camera = request
        .headers()
        .get(header::AUTHORIZATION)
        .is_some_and(|value| bool::from(value.as_bytes().ct_eq(state.bearers[&camera].as_bytes())));
    if !authorized_for_camera {
        return StatusCode::FORBIDDEN;
    }
    if request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        != Some("image/jpeg")
    {
        return StatusCode::UNSUPPORTED_MEDIA_TYPE;
    }
    let Some(mut frame) = metadata(request.headers()) else {
        return StatusCode::BAD_REQUEST;
    };
    let Ok(_permit) = state.uploads.try_acquire() else {
        return StatusCode::TOO_MANY_REQUESTS;
    };
    frame.jpeg = match tokio::time::timeout(
        Duration::from_secs(2),
        to_bytes(request.into_body(), MAX_JPEG_BYTES),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(_)) => return StatusCode::PAYLOAD_TOO_LARGE,
        Err(_) => return StatusCode::REQUEST_TIMEOUT,
    };
    let Some(dimensions) = jpeg_dimensions(&frame.jpeg) else {
        return StatusCode::UNSUPPORTED_MEDIA_TYPE;
    };
    if input
        .dimensions
        .is_some_and(|expected| expected != dimensions)
    {
        return StatusCode::UNPROCESSABLE_ENTITY;
    }
    let now_ms = state.now_ms();
    match state.sync.lock().expect("synchronizer lock").push(
        &camera,
        frame,
        now_ms,
        input.time_offset_ms,
    ) {
        Ok(()) => StatusCode::NO_CONTENT,
        Err(Rejection::TooLate) => StatusCode::TOO_MANY_REQUESTS,
        Err(Rejection::Duplicate | Rejection::StreamBusy) => StatusCode::CONFLICT,
    }
}

fn metadata(headers: &HeaderMap) -> Option<Frame> {
    let header = |key: &str| headers.get(key)?.to_str().ok();
    let stream = header("x-stream-id")?;
    let capture_ms = header("x-capture-ms")?.parse::<f64>().ok()?;
    let uncertainty_ms = header("x-clock-uncertainty-ms")?.parse::<f64>().ok()?;
    if stream.len() != 32
        || !stream
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        || !capture_ms.is_finite()
        || !(0.0..=75.0).contains(&uncertainty_ms)
    {
        return None;
    }
    let source = match header("x-timestamp-source")? {
        "capture" => TimestampSource::Capture,
        "callback" => TimestampSource::Callback,
        _ => return None,
    };
    Some(Frame {
        stream: stream.into(),
        sequence: header("x-frame-sequence")?.parse().ok()?,
        capture_ms,
        uncertainty_ms,
        source,
        jpeg: Default::default(),
    })
}

fn jpeg_dimensions(jpeg: &[u8]) -> Option<(u16, u16)> {
    let mut decoder = jpeg_decoder::Decoder::new(jpeg);
    decoder.read_info().ok()?;
    let info = decoder.info()?;
    (info.width > 0
        && info.height > 0
        && info.width.max(info.height) <= 1920
        && u32::from(info.width) * u32::from(info.height) <= 1920 * 1080)
        .then_some((info.width, info.height))
}

fn process(state: Arc<Receiver>, mut sink: Sink, stopped: watch::Receiver<bool>) -> Result<()> {
    while !*stopped.borrow() {
        let group = state
            .sync
            .lock()
            .expect("synchronizer lock")
            .take_group(state.now_ms());
        if let Some(group) = group {
            sink.consume(group)?;
        } else {
            std::thread::sleep(Duration::from_millis(8));
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct GroupMetadata<'a> {
    version: u8,
    timestamp_ms: f64,
    skew_ms: f64,
    estimated_span_ms: f64,
    views: Vec<ViewMetadata<'a>>,
}

#[derive(Serialize)]
struct ViewMetadata<'a> {
    camera: &'a str,
    sequence: u64,
    capture_ms: f64,
    clock_uncertainty_ms: f64,
    timestamp_source: TimestampSource,
}

impl<'a> From<&'a Group> for GroupMetadata<'a> {
    fn from(group: &'a Group) -> Self {
        Self {
            version: 1,
            timestamp_ms: group.timestamp_ms,
            skew_ms: group.skew_ms,
            estimated_span_ms: group.estimated_span_ms,
            views: group
                .views
                .iter()
                .map(|(id, frame)| ViewMetadata {
                    camera: id,
                    sequence: frame.sequence,
                    capture_ms: frame.capture_ms,
                    clock_uncertainty_ms: frame.uncertainty_ms,
                    timestamp_source: frame.source,
                })
                .collect(),
        }
    }
}

enum Sink {
    Capture {
        directory: PathBuf,
        interval_ms: f64,
        next_sample_ms: f64,
        count: u64,
    },
    Pose(Box<PoseSink>),
}

impl Sink {
    fn prepare(&mut self) -> Result<()> {
        match self {
            Self::Capture { directory, .. } => fs::create_dir(&*directory)
                .with_context(|| format!("Create new sample directory {}", directory.display())),
            Self::Pose(pose) => pose.prepare(),
        }
    }

    fn consume(&mut self, group: Group) -> Result<()> {
        match self {
            Self::Capture {
                directory,
                interval_ms,
                next_sample_ms,
                count,
            } => {
                if group.timestamp_ms >= *next_sample_ms {
                    *count += 1;
                    save_sample(directory, *count, &group)?;
                    *next_sample_ms = group.timestamp_ms + *interval_ms;
                    eprintln!("Saved synchronized calibration group {count:06}");
                }
                Ok(())
            }
            Self::Pose(pose) => pose.consume(group),
        }
    }
}

fn save_sample(directory: &FsPath, count: u64, group: &Group) -> Result<()> {
    // Publish only complete groups. Both paths are on the same filesystem.
    let staging = tempfile::Builder::new()
        .prefix(".sample-")
        .tempdir_in(directory)?;
    for (camera, frame) in &group.views {
        fs::write(staging.path().join(format!("{camera}.jpg")), &frame.jpeg)?;
    }
    let mut manifest = File::create(staging.path().join("group.json"))?;
    serde_json::to_writer(&mut manifest, &GroupMetadata::from(group))?;
    fs::rename(staging.path(), directory.join(format!("{count:06}")))?;
    Ok(())
}

struct PoseSink {
    calibration: Calibration,
    pose: PoseEstimator,
    detector: Option<PersonDetector>,
    output_path: Option<PathBuf>,
    output: Option<Box<dyn Write + Send>>,
    min_score: f32,
    max_error_px: f64,
}

#[derive(Serialize)]
struct PoseRecord<'a> {
    #[serde(flatten)]
    group: GroupMetadata<'a>,
    joints: BTreeMap<&'static str, Joint3d>,
}

impl PoseSink {
    fn prepare(&mut self) -> Result<()> {
        self.output = Some(match &self.output_path {
            Some(path) => Box::new(BufWriter::new(
                File::create_new(path)
                    .with_context(|| format!("Create new NDJSON file {}", path.display()))?,
            )),
            None => Box::new(std::io::stdout()),
        });
        Ok(())
    }

    fn consume(&mut self, group: Group) -> Result<()> {
        let mut observations: BTreeMap<&'static str, Vec<Observation<'_>>> = BTreeMap::new();
        for (id, frame) in &group.views {
            let camera = &self.calibration.cameras[id];
            let image = match Mat::from_slice(&frame.jpeg).and_then(|bytes| {
                imgcodecs::imdecode(
                    &bytes,
                    imgcodecs::IMREAD_COLOR | imgcodecs::IMREAD_IGNORE_ORIENTATION,
                )
            }) {
                Ok(image)
                    if image.cols() == camera.width as i32
                        && image.rows() == camera.height as i32 =>
                {
                    image
                }
                _ => continue,
            };
            for point in estimate(&mut self.pose, self.detector.as_mut(), &image)? {
                if point.score >= self.min_score
                    && (0.0..camera.width as f32).contains(&point.x)
                    && (0.0..camera.height as f32).contains(&point.y)
                {
                    observations
                        .entry(point.name)
                        .or_default()
                        .push(Observation {
                            camera_id: id,
                            camera,
                            pixel: [point.x.into(), point.y.into()],
                            score: point.score.into(),
                        });
                }
            }
        }
        let joints = observations
            .into_iter()
            .filter_map(|(name, views)| {
                triangulate(&views, self.max_error_px).map(|joint| (name, joint))
            })
            .collect();
        let record = PoseRecord {
            group: GroupMetadata::from(&group),
            joints,
        };
        let output = self.output.as_mut().expect("pose sink was prepared");
        serde_json::to_writer(&mut *output, &record)?;
        output.write_all(b"\n")?;
        output.flush()?;
        Ok(())
    }
}

fn estimate(
    pose: &mut PoseEstimator,
    detector: Option<&mut PersonDetector>,
    image: &Mat,
) -> Result<Vec<Keypoint>> {
    let bbox = if let Some(detector) = detector {
        let detections = detector.detect(image, 0.4, 0.45)?;
        let Some(person) = detections.first() else {
            return Ok(Vec::new());
        };
        person.bbox
    } else {
        Bbox {
            x: 0.0,
            y: 0.0,
            width: image.cols() as f32,
            height: image.rows() as f32,
        }
    };
    pose.infer_multiview(image, bbox)
}
