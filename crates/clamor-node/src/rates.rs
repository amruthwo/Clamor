//! Transfer speeds: how fast each copy is going, from its progress over the last few seconds.
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

/// Progress samples older than this do not count.
const WINDOW: Duration = Duration::from_secs(10);
/// A transfer not seen for this long is forgotten.
const FORGET: Duration = Duration::from_secs(120);

#[derive(Default)]
pub struct RateMeter {
    seen: HashMap<String, VecDeque<(Instant, u64)>>,
}

impl RateMeter {
    /// Note that transfer `key` has `done` bytes now; its speed in bytes per second (None until
    /// two samples at least a second apart).
    pub fn sample(&mut self, key: &str, done: u64) -> Option<f64> {
        self.sample_at(key, done, Instant::now())
    }

    fn sample_at(&mut self, key: &str, done: u64, now: Instant) -> Option<f64> {
        self.seen.retain(|_, q| q.back().is_some_and(|(t, _)| now.duration_since(*t) < FORGET));
        let q = self.seen.entry(key.to_string()).or_default();
        if q.back().is_some_and(|(_, d)| done < *d) {
            q.clear(); // started again
        }
        if q.back().is_none_or(|(_, d)| *d != done) || q.len() == 1 {
            q.push_back((now, done));
        }
        while q.len() > 2 && q.front().is_some_and(|(t, _)| now.duration_since(*t) > WINDOW) {
            q.pop_front();
        }
        let (t0, d0) = *q.front()?;
        let secs = now.duration_since(t0).as_secs_f64();
        (secs >= 1.0).then(|| (done - d0) as f64 / secs)
    }

    /// The last known speed of `key`, without adding a sample.
    pub fn rate(&self, key: &str) -> Option<f64> {
        let q = self.seen.get(key)?;
        let ((t0, d0), (t1, d1)) = (q.front()?, q.back()?);
        let secs = t1.duration_since(*t0).as_secs_f64();
        (secs >= 1.0).then(|| (d1 - d0) as f64 / secs)
    }
}

/// "18 MB/s, about 2 min left" for the chat's starting message.
pub fn describe(rate: f64, left: u64) -> String {
    let mbs = rate / 1e6;
    let secs = if rate > 0.0 { left as f64 / rate } else { f64::INFINITY };
    let eta = if !secs.is_finite() {
        String::new()
    } else if secs < 60.0 {
        ", under a minute left".into()
    } else {
        format!(", about {} min left", (secs / 60.0).ceil() as u64)
    };
    format!("{mbs:.0} MB/s{eta}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_over_the_last_seconds() {
        let mut m = RateMeter::default();
        let t = Instant::now();
        assert_eq!(m.sample_at("a", 0, t), None, "one sample: no speed yet");
        assert_eq!(m.sample_at("a", 10_000_000, t + Duration::from_millis(500)), None, "under a second");
        let r = m.sample_at("a", 20_000_000, t + Duration::from_secs(2)).unwrap();
        assert!((r - 10e6).abs() < 1.0, "{r}");
        assert_eq!(m.rate("a").map(|r| r.round()), Some(10e6));
        // Old samples drop out: the speed follows the last 10 s.
        m.sample_at("a", 60_000_000, t + Duration::from_secs(12));
        let r = m.sample_at("a", 100_000_000, t + Duration::from_secs(14)).unwrap();
        assert!(r > 10e6, "the recent, faster part counts: {r}");
        // A restart (fewer bytes) starts afresh.
        assert_eq!(m.sample_at("a", 1_000, t + Duration::from_secs(15)), None);
    }

    #[test]
    fn described_for_people() {
        assert_eq!(describe(18e6, 2_700_000_000), "18 MB/s, about 3 min left");
        assert_eq!(describe(18e6, 100_000_000), "18 MB/s, under a minute left");
    }
}
