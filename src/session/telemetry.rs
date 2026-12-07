//! Request telemetry read over HTTP, for runtimes whose log says nothing about
//! requests (Loom, ADR-024).
//!
//! The figures are still the server's own — its timing of each step, its count
//! of finished requests — so this is the same rule as reading them from a log
//! (ADR-016), only fetched instead of tailed. A poll is a blocking HTTP round
//! trip, so it runs on a worker thread: the session hands its state over, and
//! gets it back with what the server reported.

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use crate::session::context::Reading;
use crate::session::throughput::{Live, Sample};

/// What a poll learned.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A request in progress and its current rate.
    Live(Live),
    /// A finished request's measurement.
    Sample(Sample),
    /// No request is running any more.
    End,
    /// Context capacity, or what the last request used.
    Context(Reading),
    /// The server is up but its model will never serve: Loom's reason.
    Failed(String),
}

/// Where a session's telemetry stands between polls.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TelemetryState {
    /// The model to follow, once the server reports it ready.
    pub model: Option<String>,
    /// Where the next read of the record stream resumes.
    pub cursor: Option<String>,
    /// Output tokens the server had produced at its last idle reading, so a
    /// running request's count starts from there.
    pub output_base: Option<u64>,
}

/// One round of telemetry against `host:port`, updating the state it is given.
pub type Poll = fn(&str, u16, &mut TelemetryState) -> Vec<Event>;

/// How often a session's server is asked.
const INTERVAL: Duration = Duration::from_millis(500);

struct Slot {
    /// `None` while a poll holds it.
    state: Option<TelemetryState>,
    due: Instant,
}

/// The telemetry of every session that has any, polled at most one request at
/// a time per session and never on the caller's thread.
pub struct Telemetry {
    slots: HashMap<String, Slot>,
    tx: Sender<(String, TelemetryState, Vec<Event>)>,
    rx: Receiver<(String, TelemetryState, Vec<Event>)>,
}

impl Default for Telemetry {
    fn default() -> Self {
        let (tx, rx) = channel();
        Self { slots: HashMap::new(), tx, rx }
    }
}

impl Telemetry {
    /// Start a poll of session `id` if one is due and none is in flight.
    pub fn request(&mut self, id: &str, host: &str, port: u16, poll: Poll) {
        let now = Instant::now();
        let slot = self
            .slots
            .entry(id.to_string())
            .or_insert_with(|| Slot { state: Some(TelemetryState::default()), due: now });
        if now < slot.due {
            return;
        }
        let Some(mut state) = slot.state.take() else { return };
        slot.due = now + INTERVAL;
        let (tx, id, host) = (self.tx.clone(), id.to_string(), host.to_string());
        std::thread::spawn(move || {
            let events = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                poll(&host, port, &mut state)
            }))
            .unwrap_or_default();
            let _ = tx.send((id, state, events));
        });
    }

    /// Polls that finished since the last call, by session id. A session that
    /// was forgotten meanwhile gets nothing.
    pub fn poll(&mut self) -> Vec<(String, Vec<Event>)> {
        let mut done = Vec::new();
        for (id, state, events) in self.rx.try_iter() {
            if let Some(slot) = self.slots.get_mut(&id) {
                slot.state = Some(state);
                done.push((id, events));
            }
        }
        done
    }

    /// Drop a session's state: it ended, or its server was replaced.
    #[cfg(test)]
    pub fn forget(&mut self, id: &str) {
        self.slots.remove(id);
    }

    /// Keep only the sessions `keep` names; a poll still in flight for any
    /// other is dropped when it returns.
    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.slots.retain(|id, _| keep(id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counting(_: &str, port: u16, state: &mut TelemetryState) -> Vec<Event> {
        state.output_base = Some(state.output_base.unwrap_or(0) + u64::from(port));
        vec![Event::End]
    }

    fn wait(telemetry: &mut Telemetry) -> Vec<(String, Vec<Event>)> {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let done = telemetry.poll();
            if !done.is_empty() || Instant::now() > deadline {
                return done;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn a_session_is_polled_once_at_a_time_and_keeps_its_state() {
        let mut telemetry = Telemetry::default();
        telemetry.request("a", "localhost", 1, counting);
        telemetry.request("a", "localhost", 1, counting); // in flight: ignored
        let done = wait(&mut telemetry);
        assert_eq!(done, vec![("a".to_string(), vec![Event::End])]);
        assert!(telemetry.poll().is_empty(), "only one poll ran");
        let slot = &telemetry.slots["a"];
        assert_eq!(slot.state.as_ref().unwrap().output_base, Some(1));

        // Not due again yet.
        telemetry.request("a", "localhost", 1, counting);
        assert!(telemetry.slots["a"].state.is_some());
    }

    #[test]
    fn a_forgotten_session_drops_its_result() {
        let mut telemetry = Telemetry::default();
        telemetry.request("a", "localhost", 1, counting);
        telemetry.forget("a");
        std::thread::sleep(Duration::from_millis(50));
        assert!(telemetry.poll().is_empty());
    }
}
