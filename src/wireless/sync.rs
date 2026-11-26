use axum::body::Bytes;
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};

const BUFFERED_FRAMES: usize = 12;
const MAX_AGE_MS: f64 = 400.0;
const STREAM_IDLE_MS: f64 = 800.0;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum TimestampSource {
    Capture,
    Callback,
}

pub(super) struct Frame {
    pub stream: String,
    pub sequence: u64,
    pub capture_ms: f64,
    pub uncertainty_ms: f64,
    pub source: TimestampSource,
    pub jpeg: Bytes,
}

impl Frame {
    fn earliest(&self) -> f64 {
        self.capture_ms - self.uncertainty_ms
    }

    fn latest(&self) -> f64 {
        self.capture_ms + self.uncertainty_ms
    }
}

#[derive(Default)]
struct CameraQueue {
    stream: String,
    sequence: u64,
    last_receive_ms: f64,
    frames: VecDeque<Frame>,
}

pub(super) struct Synchronizer {
    cameras: BTreeMap<String, CameraQueue>,
    last_group_ms: f64,
    tolerance_ms: f64,
    hold_ms: f64,
    minimum_views: usize,
}

pub(super) struct Group {
    pub timestamp_ms: f64,
    pub skew_ms: f64,
    pub estimated_span_ms: f64,
    pub views: Vec<(String, Frame)>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Rejection {
    TooLate,
    StreamBusy,
    Duplicate,
}

impl Synchronizer {
    pub fn new(
        ids: impl IntoIterator<Item = String>,
        tolerance_ms: f64,
        hold_ms: f64,
        minimum_views: usize,
    ) -> Self {
        Self {
            cameras: ids
                .into_iter()
                .map(|id| (id, CameraQueue::default()))
                .collect(),
            last_group_ms: f64::NEG_INFINITY,
            tolerance_ms,
            hold_ms,
            minimum_views,
        }
    }

    pub fn push(
        &mut self,
        camera: &str,
        mut frame: Frame,
        now_ms: f64,
        time_offset_ms: f64,
    ) -> Result<(), Rejection> {
        if frame.capture_ms < now_ms - MAX_AGE_MS
            || frame.earliest() > now_ms + 10.0
            || 2.0 * frame.uncertainty_ms > self.tolerance_ms
        {
            return Err(Rejection::TooLate);
        }
        frame.capture_ms += time_offset_ms;
        if frame.capture_ms <= self.last_group_ms || frame.capture_ms < now_ms - MAX_AGE_MS {
            return Err(Rejection::TooLate);
        }
        let queue = self.cameras.get_mut(camera).expect("camera was validated");
        if !queue.stream.is_empty() && frame.stream != queue.stream {
            if now_ms - queue.last_receive_ms < STREAM_IDLE_MS {
                return Err(Rejection::StreamBusy);
            }
            queue.frames.clear();
        } else if !queue.stream.is_empty() && frame.sequence <= queue.sequence {
            return Err(Rejection::Duplicate);
        }
        queue.stream.clone_from(&frame.stream);
        queue.sequence = frame.sequence;
        queue.last_receive_ms = now_ms;
        if queue.frames.len() == BUFFERED_FRAMES {
            queue.frames.pop_front();
        }
        queue.frames.push_back(frame);
        Ok(())
    }

    pub fn take_group(&mut self, now_ms: f64) -> Option<Group> {
        for queue in self.cameras.values_mut() {
            queue
                .frames
                .retain(|frame| frame.capture_ms >= now_ms - MAX_AGE_MS);
        }
        // Every feasible group has a frame with the lowest interval start. Try
        // those boundaries, without relying on packet arrival order.
        let mut best = None;
        let mut best_key = (0, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (anchor_id, queue) in &self.cameras {
            for anchor in &queue.frames {
                if anchor.capture_ms > now_ms - self.hold_ms {
                    continue;
                }
                let earliest = anchor.earliest();
                let deadline = earliest + self.tolerance_ms;
                let mut members = vec![(anchor_id.clone(), anchor.sequence)];
                let mut max_capture = anchor.capture_ms;
                let mut min_capture = anchor.capture_ms;
                let mut latest = anchor.latest();
                for (id, other) in &self.cameras {
                    if id == anchor_id {
                        continue;
                    }
                    let closest = other
                        .frames
                        .iter()
                        .filter(|f| f.earliest() >= earliest && f.latest() <= deadline)
                        .min_by(|a, b| {
                            (a.capture_ms - anchor.capture_ms)
                                .abs()
                                .total_cmp(&(b.capture_ms - anchor.capture_ms).abs())
                        });
                    if let Some(frame) = closest {
                        members.push((id.clone(), frame.sequence));
                        max_capture = max_capture.max(frame.capture_ms);
                        min_capture = min_capture.min(frame.capture_ms);
                        latest = latest.max(frame.latest());
                    }
                }
                let span = latest - earliest;
                let key = (members.len(), min_capture, -span);
                if members.len() >= self.minimum_views && key > best_key {
                    best_key = key;
                    best = Some((members, min_capture, max_capture, span));
                }
            }
        }
        let (members, first, last, estimated_span_ms) = best?;
        self.last_group_ms = last;
        let mut views = Vec::with_capacity(members.len());
        for (id, sequence) in members {
            let queue = self.cameras.get_mut(&id).expect("camera exists");
            let index = queue.frames.iter().position(|f| f.sequence == sequence)?;
            views.push((id, queue.frames.remove(index)?));
        }
        for queue in self.cameras.values_mut() {
            queue.frames.retain(|frame| frame.capture_ms > last);
        }
        views.sort_by(|a, b| a.0.cmp(&b.0));
        Some(Group {
            timestamp_ms: first + (last - first) / 2.0,
            skew_ms: last - first,
            estimated_span_ms,
            views,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(time: f64, uncertainty: f64, id: u64) -> Frame {
        Frame {
            stream: "stream".into(),
            sequence: id,
            capture_ms: time,
            uncertainty_ms: uncertainty,
            source: TimestampSource::Capture,
            jpeg: Bytes::new(),
        }
    }

    #[test]
    fn matches_capture_time_and_waits_for_third_view() {
        let mut sync = Synchronizer::new(["a", "b", "c"].map(String::from), 12.0, 50.0, 2);
        assert_eq!(sync.push("c", frame(100.0, 1.0, 0), 125.0, 0.0), Ok(()));
        assert_eq!(sync.push("a", frame(97.0, 1.0, 0), 126.0, 0.0), Ok(()));
        assert!(sync.take_group(145.0).is_none());
        assert_eq!(sync.push("b", frame(101.0, 2.0, 0), 147.0, 0.0), Ok(()));
        let group = sync.take_group(151.0).unwrap();
        assert_eq!(group.views.len(), 3);
        assert_eq!(group.skew_ms, 4.0);
        assert_eq!(group.estimated_span_ms, 7.0);
        assert!(sync.take_group(152.0).is_none());
        assert_eq!(
            sync.push("a", frame(100.0, 1.0, 1), 152.0, 0.0),
            Err(Rejection::TooLate)
        );
    }

    #[test]
    fn rejects_uncertain_matches_and_duplicate_sequences() {
        let mut sync = Synchronizer::new(["a", "b"].map(String::from), 10.0, 20.0, 2);
        assert_eq!(sync.push("a", frame(100.0, 4.0, 0), 120.0, 0.0), Ok(()));
        assert_eq!(sync.push("b", frame(104.0, 4.0, 0), 120.0, 0.0), Ok(()));
        assert_eq!(
            sync.push("b", frame(105.0, 1.0, 0), 121.0, 0.0),
            Err(Rejection::Duplicate)
        );
        assert!(sync.take_group(140.0).is_none());
        assert!(sync.take_group(600.0).is_none());
    }

    #[test]
    fn applies_calibrated_offset_after_validating_wire_timestamp() {
        let mut sync = Synchronizer::new(["a", "b"].map(String::from), 10.0, 20.0, 2);
        assert_eq!(sync.push("a", frame(100.0, 1.0, 0), 102.0, 30.0), Ok(()));
        assert_eq!(sync.push("b", frame(129.0, 1.0, 0), 132.0, 0.0), Ok(()));
        let group = sync.take_group(150.0).unwrap();
        assert_eq!(group.skew_ms, 1.0);
    }
}
