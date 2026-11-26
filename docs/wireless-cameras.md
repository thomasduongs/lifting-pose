# Wireless cameras and calibrated 3D pose

Use two to eight camera-equipped devices on the same Wi-Fi network. Each device
opens a pairing link in its browser and sends video frames to the Rust process
on the laptop. The laptop runs the existing 2D pose model per view and
triangulates landmarks in metres. The workflow assumes one person in the
capture area.

## 1. Set up trusted HTTPS

Use a current browser with camera permission and a trusted certificate for the
laptop's LAN IP or hostname. The browser requires a secure context for camera
access. On a private network, you can issue a local certificate with
[mkcert](https://github.com/FiloSottile/mkcert). This example uses the laptop's
IPv4 address, which you should replace with your own.

```sh
LAPTOP_IP=192.168.1.24
mkdir -p output/wireless
(
  umask 077
  mkcert -cert-file output/wireless/cert.pem \
    -key-file output/wireless/key.pem "$LAPTOP_IP"
)
```

Install and trust the CA certificate `rootCA.pem` from `mkcert -CAROOT` on
each device. Keep both the CA private key and the server private key on the
laptop. On iOS, install the downloaded profile and enable full trust in
Settings → General → About → Certificate Trust Settings. On Android, install
the CA certificate in the device's credential settings and verify the browser
accepts it. A certificate already trusted by the devices also works.
[mkcert mobile instructions](https://github.com/FiloSottile/mkcert#mobile-devices) ·
[Apple certificate trust instructions](https://support.apple.com/en-us/102390)

## 2. Capture calibration images

Mount the devices and keep the same lens, resolution, orientation and
positions throughout calibration and pose capture. Give each camera a full-body
view. Two cameras with a substantial angle between them give better geometry
than two nearly co-located views. A third camera helps when a joint is occluded.

Generate a printable ChArUco target. The dimensions below fit A4 or US Letter
in landscape. Print at actual size, measure the squares, and mount the target
flat on a rigid surface. Use the measured square and marker lengths when
fitting the calibration. [OpenCV ChArUco detection](https://docs.opencv.org/4.12.0/df/d4a/tutorial_charuco_detection.html)

```sh
cargo run --release -- wireless calibrate \
  --board-svg output/wireless/board.svg --square-m 0.035 --marker-m 0.025

cargo run --release -- wireless capture \
  --bind "$LAPTOP_IP:8443" \
  --cert output/wireless/cert.pem --key output/wireless/key.pem \
  --cameras front,side --samples output/wireless/samples
```

Open one printed pairing link per device, tap **Start**, and keep the page
visible. A link authorizes its camera label for the current receiver run.
Reopen the pairing link after a reload or receiver restart. If the phone cannot
reach HTTPS at all, check the laptop firewall and whether the Wi-Fi network
allows device-to-device traffic.

The laptop prints each saved group number. Hold the board still for each
sample. Collect at least eight distinct usable views per camera, ideally 15–25, at
different tilts, distances and positions across each image. Choose one group
where all cameras see the same stationary board clearly. Its position and
orientation set the world coordinate system. Stop the receiver with Ctrl-C.

```sh
cargo run --release -- wireless calibrate \
  --samples output/wireless/samples --reference 000001 \
  --square-m 0.035 --marker-m 0.025 \
  --output output/wireless/calibration.json
```

Replace `000001` with the selected group number. The command reports intrinsic
and reference reprojection RMS per camera. Refit after any camera moves or
changes lens or orientation. Calibration footage remains in the chosen sample
directory.

## 3. Stream 3D pose

```sh
cargo run --release -- wireless pose \
  --bind "$LAPTOP_IP:8443" \
  --cert output/wireless/cert.pem --key output/wireless/key.pem \
  --calibration output/wireless/calibration.json \
  --output output/wireless/pose.ndjson
```

Open the new pairing links. Output is one JSON record per synchronized group,
with a receiver-relative `timestamp_ms`, camera timing diagnostics, and a
`joints` map. Each recovered joint reports `position_m`, inlier camera IDs,
`reprojection_rms_px` and `parallax_deg`. Joints with insufficient observations
or poor geometry are omitted. An empty map indicates the group produced no
reliable 3D joints. Omit `--output` to stream NDJSON to stdout. Live pose mode
keeps camera JPEGs in memory. Specify a new path for every capture, calibration
or pose output.

The default frame time tolerance is 25 ms, including estimated network clock
uncertainty. `--sync-ms` adjusts that tolerance and `--hold-ms` controls how
long the receiver waits for additional views. A smaller time tolerance can
reduce motion mismatch and yield fewer usable groups. When available, the
browser uses the video capture timestamp. A `callback` timestamp is based on
the browser's frame callback and can include device-specific camera and
compositor delay. The receiver's timing diagnostics describe clock alignment
and frame matching. They do not measure exposure synchronization. To quantify
accuracy for fast motion, measure inter-camera alignment with a visible timing
reference and check reconstructed distances against known ground truth.
[Video frame callbacks](https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback) ·
[NTP clock offset and delay](https://datatracker.ietf.org/doc/html/rfc5905#section-8)

Existing calibrations can also be supplied directly. The JSON has a top-level
`cameras` object keyed by camera label. Each entry has `width`, `height`,
`fx`, `fy`, `cx`, `cy`, `rotation` (three rows of three values),
`translation` (three values in metres), and optional `distortion`
(`[k1,k2,p1,p2,k3]`) and `time_offset_ms` (added to that camera's clock-aligned
timestamp). Rotation and translation map the world frame to OpenCV camera axes
(x right, y down, z forward).
