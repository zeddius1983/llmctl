//! The Debug pane's model: the requests a session's relay recorded, read back
//! from its transcript as it grows (see [`crate::relay::transcript`]).

use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde_json::Value;

use crate::relay::transcript::{Event, Reply};

/// How many requests are kept in memory; older ones stay in the file.
const KEEP: usize = 100;

/// How much of an existing transcript is read when a session is first shown.
/// A long-lived session's transcript runs to tens of megabytes, and only its
/// latest requests are worth parsing.
const START_WINDOW: u64 = 8 * 1024 * 1024;

/// The most read on one tick, so a burst of traffic cannot stall a frame.
const READ_LIMIT: u64 = 4 * 1024 * 1024;

/// One recorded request and what came back.
#[derive(Debug, Clone, PartialEq)]
pub struct Exchange {
    pub id: String,
    pub at_ms: u64,
    pub method: String,
    pub path: String,
    pub request: Value,
    pub reply: Reply,
    /// `None` while the reply is still coming.
    pub status: Option<u16>,
    pub elapsed_ms: Option<u64>,
    pub error: Option<String>,
}

impl Exchange {
    pub fn in_flight(&self) -> bool {
        self.status.is_none()
    }
}

/// A transcript, followed as it is written.
#[derive(Debug, Default)]
pub struct DebugLog {
    offset: u64,
    partial: Vec<u8>,
    pub exchanges: VecDeque<Exchange>,
}

impl DebugLog {
    /// Read whatever was appended to the transcript at `path` since last time.
    pub fn poll(&mut self, path: &Path) {
        let Ok(mut file) = std::fs::File::open(path) else { return };
        let Ok(len) = file.metadata().map(|m| m.len()) else { return };
        if len < self.offset {
            // Rotated (or replaced): start over on the new file.
            *self = Self::default();
        }
        let mut skip_partial_line = false;
        if self.offset == 0 && len > START_WINDOW {
            self.offset = len - START_WINDOW;
            skip_partial_line = true;
        }
        if len == self.offset || file.seek(SeekFrom::Start(self.offset)).is_err() {
            return;
        }
        let mut bytes = Vec::new();
        let Ok(read) = file.take(READ_LIMIT).read_to_end(&mut bytes) else { return };
        self.offset += read as u64;
        let mut bytes = &bytes[..];
        if skip_partial_line {
            match bytes.iter().position(|b| *b == b'\n') {
                Some(end) => bytes = &bytes[end + 1..],
                None => return,
            }
        }
        self.partial.extend_from_slice(bytes);
        let Some(last) = self.partial.iter().rposition(|b| *b == b'\n') else { return };
        let complete: Vec<u8> = self.partial.drain(..=last).collect();
        for line in complete.split(|b| *b == b'\n') {
            if let Ok(event) = serde_json::from_slice::<Event>(line) {
                self.apply(event);
            }
        }
    }

    /// Fold one transcript event into the exchanges.
    pub fn apply(&mut self, event: Event) {
        match event {
            Event::Request { id, at_ms, method, path, body } => {
                if self.exchanges.len() == KEEP {
                    self.exchanges.pop_front();
                }
                self.exchanges.push_back(Exchange {
                    id,
                    at_ms,
                    method,
                    path,
                    request: body,
                    reply: Reply::default(),
                    status: None,
                    elapsed_ms: None,
                    error: None,
                });
            }
            Event::Delta { id, reasoning, content } => {
                if let Some(exchange) = self.find(&id) {
                    exchange.reply.reasoning.push_str(&reasoning);
                    exchange.reply.content.push_str(&content);
                }
            }
            Event::Reply { id, status, elapsed_ms, reply, error } => {
                if let Some(exchange) = self.find(&id) {
                    exchange.reply = reply;
                    exchange.status = Some(status);
                    exchange.elapsed_ms = Some(elapsed_ms);
                    exchange.error = error;
                }
            }
        }
    }

    fn find(&mut self, id: &str) -> Option<&mut Exchange> {
        self.exchanges.iter_mut().rev().find(|exchange| exchange.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relay::transcript::Event;
    use serde_json::json;
    use std::io::Write;

    fn line(event: &Event) -> String {
        format!("{}\n", serde_json::to_string(event).unwrap())
    }

    fn request(id: &str) -> Event {
        Event::Request {
            id: id.into(),
            at_ms: 1,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: json!({"messages":[]}),
        }
    }

    #[test]
    fn a_transcript_is_followed_as_it_grows_even_mid_line() {
        let dir = std::env::temp_dir().join(format!("llmctl-debuglog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.jsonl");
        let mut file = std::fs::File::create(&path).unwrap();
        let mut log = DebugLog::default();

        file.write_all(line(&request("a")).as_bytes()).unwrap();
        let delta =
            line(&Event::Delta { id: "a".into(), reasoning: "hm".into(), content: "5".into() });
        let (head, tail) = delta.split_at(10);
        file.write_all(head.as_bytes()).unwrap();
        log.poll(&path);
        assert_eq!(log.exchanges.len(), 1);
        assert!(log.exchanges[0].in_flight());
        assert_eq!(log.exchanges[0].reply.content, "", "half a line is not read yet");

        file.write_all(tail.as_bytes()).unwrap();
        log.poll(&path);
        assert_eq!(log.exchanges[0].reply.reasoning, "hm");
        assert_eq!(log.exchanges[0].reply.content, "5");

        let reply = Reply { content: "51".into(), ..Reply::default() };
        file.write_all(
            line(&Event::Reply { id: "a".into(), status: 200, elapsed_ms: 9, reply, error: None })
                .as_bytes(),
        )
        .unwrap();
        log.poll(&path);
        let exchange = &log.exchanges[0];
        assert_eq!((exchange.status, exchange.reply.content.as_str()), (Some(200), "51"));

        // A rotated transcript starts over.
        std::fs::write(&path, line(&request("b"))).unwrap();
        log.poll(&path);
        assert_eq!(log.exchanges.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["b"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_the_newest_requests_are_kept() {
        let mut log = DebugLog::default();
        for i in 0..KEEP + 5 {
            log.apply(request(&i.to_string()));
        }
        assert_eq!(log.exchanges.len(), KEEP);
        assert_eq!(log.exchanges.front().unwrap().id, "5");
        // A reply for a request that was dropped is ignored.
        log.apply(Event::Reply {
            id: "0".into(),
            status: 200,
            elapsed_ms: 1,
            reply: Reply::default(),
            error: None,
        });
        assert!(log.exchanges.iter().all(Exchange::in_flight));
    }
}
