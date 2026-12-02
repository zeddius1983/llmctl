//! The Debug pane's transcript: what the relay writes for each request it
//! records, and how a server's reply is reassembled from what came back.
//!
//! One JSON object per line, in three kinds. A `request` line is written when a
//! request arrives, `delta` lines while its reply streams in, and a `reply`
//! line when it ends, holding the whole reply. A reader that sees the `reply`
//! can drop the deltas it accumulated, so a transcript read from the middle
//! still renders every request it holds the end of.
//!
//! Replies are understood without knowing which endpoint produced them: every
//! dialect llmctl's runtimes speak (OpenAI chat and text completions,
//! llama.cpp's native `/completion`, Anthropic messages, OpenAI responses) is
//! recognized by its fields, so a chunk that carries none of them is ignored.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One line of a transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Event {
    /// A request arrived. `body` is its JSON, with binary payloads elided (see
    /// [`elide_binary`]); a body that is not JSON is kept as a string.
    Request { id: String, at_ms: u64, method: String, path: String, body: Value },
    /// Reply text that streamed in since the last delta.
    Delta {
        id: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        reasoning: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        content: String,
    },
    /// The request ended. `status` is the server's, or 502 when it could not
    /// be reached; `error` says why a request failed or was cut short.
    Reply {
        id: String,
        status: u16,
        elapsed_ms: u64,
        reply: Reply,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
}

/// What a model said in answer to one request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Reply {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reasoning: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
}

/// A function the model asked to call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// Whether a request to `path` is one whose conversation is worth recording:
/// something that makes the model generate. Health checks, model lists,
/// tokenization and the like pass through unrecorded.
pub fn records(method: &str, path: &str) -> bool {
    let path = path.split('?').next().unwrap_or(path).trim_end_matches('/');
    method.eq_ignore_ascii_case("POST")
        && ["/chat/completions", "/completions", "/completion", "/messages", "/responses"]
            .iter()
            .any(|suffix| path.ends_with(suffix))
}

/// Encoded payloads longer than this are replaced by a note of their size: an
/// attached image would otherwise put megabytes of base64 in the transcript
/// and nothing anyone can read.
const BINARY_FLOOR: usize = 4096;

/// The members the API dialects carry raw base64 in: Anthropic's
/// `source.data` and OpenAI's `input_audio.data`, and the responses API's
/// `file_data`. Images elsewhere arrive as `data:` URLs.
const PAYLOAD_KEYS: [&str; 2] = ["data", "file_data"];

/// Replace encoded binary (images, audio, files) in a request body with a
/// short note.
///
/// Only where binary is actually carried: a `data:` URL with base64 content,
/// or a [`PAYLOAD_KEYS`] member that is base64 through and through. Text is
/// never taken for binary by its looks — minified JSON or code has no spaces
/// either, and a transcript that silently dropped what the model was sent
/// would be worse than a large one.
pub fn elide_binary(value: &mut Value) {
    elide_in(value, None);
}

fn elide_in(value: &mut Value, key: Option<&str>) {
    match value {
        Value::String(text) if text.len() > BINARY_FLOOR => {
            let note = if let Some(url) = text.strip_prefix("data:")
                && let Some((kind, _)) = url.split_once(";base64,")
            {
                Some(kind.split(';').next().unwrap_or(kind).to_string())
            } else if key.is_some_and(|key| PAYLOAD_KEYS.contains(&key)) && is_base64(text) {
                Some("binary".to_string())
            } else {
                None
            };
            if let Some(kind) = note {
                *text = format!("[{} KB of {kind}]", text.len().div_ceil(1024));
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| elide_in(item, None)),
        Value::Object(map) => {
            for (key, member) in map.iter_mut() {
                elide_in(member, Some(key));
            }
        }
        _ => {}
    }
}

/// Whether `text` is entirely base64 (standard or URL-safe alphabet, padding,
/// and line breaks).
fn is_base64(text: &str) -> bool {
    text.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_' | b'\n' | b'\r')
    })
}

/// Builds a [`Reply`] from a response, chunk by chunk or all at once, and hands
/// out the text that arrived since it was last asked.
#[derive(Debug, Default)]
pub struct Assembler {
    reply: Reply,
    pending_reasoning: String,
    pending_content: String,
    /// What the last Anthropic content block was, so its deltas land in the
    /// right place.
    block: Block,
    /// OpenAI responses: which tool call each function-call output item is,
    /// by `output_index`, so its argument deltas join the right one.
    response_calls: std::collections::HashMap<u64, usize>,
    /// An error the server reported in the body rather than the status: in a
    /// streamed chunk (llama.cpp), or as the whole of a `200` reply
    /// (FastFlowLM's `{"error":"Failed to load … model!"}`).
    error: Option<String>,
}

/// The message in an `error` member — an object with a `message`, or a bare
/// string — or `None` if the body carries no error.
pub fn error_message(body: &Value) -> Option<String> {
    let error = body.get("error").filter(|e| !e.is_null())?;
    Some(
        error
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| error.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| error.to_string()),
    )
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
enum Block {
    #[default]
    Text,
    Tool,
}

impl Assembler {
    /// The error the server reported in the reply's body, if it did.
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub fn into_reply(self) -> Reply {
        self.reply
    }

    /// Reasoning and answer text added since the last call.
    pub fn take_pending(&mut self) -> (String, String) {
        (std::mem::take(&mut self.pending_reasoning), std::mem::take(&mut self.pending_content))
    }

    fn reason(&mut self, text: &str) {
        self.reply.reasoning.push_str(text);
        self.pending_reasoning.push_str(text);
    }

    fn say(&mut self, text: &str) {
        self.reply.content.push_str(text);
        self.pending_content.push_str(text);
    }

    /// One server-sent event's `data` object.
    pub fn feed_chunk(&mut self, chunk: &Value) {
        if let Some(message) = error_message(chunk) {
            self.error.get_or_insert(message);
        }
        self.usage(chunk);
        if let Some(choice) = chunk.get("choices").and_then(|c| c.get(0)) {
            if let Some(delta) = choice.get("delta") {
                if let Some(text) = reasoning_of(delta) {
                    self.reason(text);
                }
                if let Some(text) = delta.get("content").and_then(Value::as_str) {
                    self.say(text);
                }
                for call in delta.get("tool_calls").and_then(Value::as_array).into_iter().flatten()
                {
                    let index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    while self.reply.tool_calls.len() <= index {
                        self.reply.tool_calls.push(ToolCall::default());
                    }
                    let entry = &mut self.reply.tool_calls[index];
                    let function = call.get("function");
                    if let Some(name) = function.and_then(|f| f.get("name")).and_then(Value::as_str)
                    {
                        entry.name.push_str(name);
                    }
                    if let Some(args) =
                        function.and_then(|f| f.get("arguments")).and_then(Value::as_str)
                    {
                        entry.arguments.push_str(args);
                    }
                }
            }
            // A text completion streams its text in the choice itself.
            if let Some(text) = choice.get("text").and_then(Value::as_str) {
                self.say(text);
            }
            if let Some(finish) = choice.get("finish_reason").and_then(Value::as_str) {
                self.reply.finish = Some(finish.to_string());
            }
            return;
        }
        match chunk.get("type").and_then(Value::as_str) {
            Some("content_block_start") => {
                let block = chunk.get("content_block");
                let kind = block.and_then(|b| b.get("type")).and_then(Value::as_str);
                self.block = if kind == Some("tool_use") {
                    let name = block.and_then(|b| b.get("name")).and_then(Value::as_str);
                    self.reply.tool_calls.push(ToolCall {
                        name: name.unwrap_or_default().to_string(),
                        arguments: String::new(),
                    });
                    Block::Tool
                } else {
                    Block::Text
                };
            }
            Some("content_block_delta") => {
                let Some(delta) = chunk.get("delta") else { return };
                if let Some(text) = delta.get("thinking").and_then(Value::as_str) {
                    self.reason(text);
                } else if let Some(text) = delta.get("text").and_then(Value::as_str) {
                    self.say(text);
                } else if let Some(json) = delta.get("partial_json").and_then(Value::as_str)
                    && self.block == Block::Tool
                    && let Some(call) = self.reply.tool_calls.last_mut()
                {
                    call.arguments.push_str(json);
                }
            }
            Some("message_delta") => {
                if let Some(stop) =
                    chunk.get("delta").and_then(|d| d.get("stop_reason")).and_then(Value::as_str)
                {
                    self.reply.finish = Some(stop.to_string());
                }
            }
            Some("response.output_item.added") => {
                let item = chunk.get("item");
                if item.and_then(|i| i.get("type")).and_then(Value::as_str) == Some("function_call")
                {
                    let field = |key| {
                        item.and_then(|i| i.get(key))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string()
                    };
                    let index = chunk.get("output_index").and_then(Value::as_u64).unwrap_or(0);
                    self.response_calls.insert(index, self.reply.tool_calls.len());
                    self.reply
                        .tool_calls
                        .push(ToolCall { name: field("name"), arguments: field("arguments") });
                }
            }
            Some("response.function_call_arguments.delta") => {
                let index = chunk.get("output_index").and_then(Value::as_u64).unwrap_or(0);
                let delta = chunk.get("delta").and_then(Value::as_str).unwrap_or_default();
                if let Some(call) =
                    self.response_calls.get(&index).and_then(|i| self.reply.tool_calls.get_mut(*i))
                {
                    call.arguments.push_str(delta);
                }
            }
            Some("response.function_call_arguments.done") => {
                // The whole arguments, which settle any delta that went astray.
                let index = chunk.get("output_index").and_then(Value::as_u64).unwrap_or(0);
                if let Some(arguments) = chunk.get("arguments").and_then(Value::as_str)
                    && let Some(call) = self
                        .response_calls
                        .get(&index)
                        .and_then(|i| self.reply.tool_calls.get_mut(*i))
                {
                    call.arguments = arguments.to_string();
                }
            }
            Some(kind) if kind.starts_with("response.") && kind.ends_with(".delta") => {
                let text = chunk.get("delta").and_then(Value::as_str).unwrap_or_default();
                if kind.contains("reasoning") {
                    self.reason(text);
                } else if kind.contains("output_text") {
                    self.say(text);
                }
            }
            Some("response.completed") => {
                let Some(response) = chunk.get("response") else { return };
                self.usage(response);
                // The final response holds every output item. Whatever the
                // stream did not already deliver — a server that skips the
                // item events — is taken from it, and nothing twice.
                let mut whole = Assembler::default();
                whole.feed_whole(response);
                let whole = whole.into_reply();
                if self.reply.tool_calls.is_empty() {
                    self.reply.tool_calls = whole.tool_calls;
                }
                if self.reply.content.is_empty() {
                    self.say(&whole.content);
                }
                if self.reply.reasoning.is_empty() {
                    self.reason(&whole.reasoning);
                }
            }
            _ => {
                // llama.cpp's native `/completion` streams bare objects.
                if let Some(text) = chunk.get("content").and_then(Value::as_str) {
                    self.say(text);
                }
                if chunk.get("stop").and_then(Value::as_bool) == Some(true) {
                    self.reply.finish.get_or_insert_with(|| "stop".into());
                }
            }
        }
    }

    /// A complete, non-streamed response body.
    pub fn feed_whole(&mut self, body: &Value) {
        if let Some(message) = error_message(body) {
            self.error.get_or_insert(message);
        }
        self.usage(body);
        if let Some(choice) = body.get("choices").and_then(|c| c.get(0)) {
            if let Some(message) = choice.get("message") {
                if let Some(text) = reasoning_of(message) {
                    self.reason(text);
                }
                if let Some(text) = message.get("content").and_then(Value::as_str) {
                    self.say(text);
                }
                for call in
                    message.get("tool_calls").and_then(Value::as_array).into_iter().flatten()
                {
                    let function = call.get("function");
                    let field = |key| {
                        function
                            .and_then(|f| f.get(key))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string()
                    };
                    self.reply
                        .tool_calls
                        .push(ToolCall { name: field("name"), arguments: field("arguments") });
                }
            }
            if let Some(text) = choice.get("text").and_then(Value::as_str) {
                self.say(text);
            }
            if let Some(finish) = choice.get("finish_reason").and_then(Value::as_str) {
                self.reply.finish = Some(finish.to_string());
            }
            return;
        }
        match body.get("content") {
            // Anthropic: a list of typed blocks.
            Some(Value::Array(blocks)) => {
                for block in blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("thinking") => {
                            let text = block.get("thinking").and_then(Value::as_str);
                            self.reason(text.unwrap_or_default());
                        }
                        Some("text") => {
                            self.say(block.get("text").and_then(Value::as_str).unwrap_or_default());
                        }
                        Some("tool_use") => self.reply.tool_calls.push(ToolCall {
                            name: block
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            arguments: block.get("input").map(Value::to_string).unwrap_or_default(),
                        }),
                        _ => {}
                    }
                }
                if let Some(stop) = body.get("stop_reason").and_then(Value::as_str) {
                    self.reply.finish = Some(stop.to_string());
                }
            }
            // llama.cpp's native `/completion`.
            Some(Value::String(text)) => {
                let text = text.clone();
                self.say(&text);
                if body.get("stop").and_then(Value::as_bool) == Some(true) {
                    self.reply.finish = Some("stop".into());
                }
            }
            _ => {}
        }
        // OpenAI responses: a list of output items.
        for item in body.get("output").and_then(Value::as_array).into_iter().flatten() {
            match item.get("type").and_then(Value::as_str) {
                Some("message") => {
                    for part in item.get("content").and_then(Value::as_array).into_iter().flatten()
                    {
                        self.say(part.get("text").and_then(Value::as_str).unwrap_or_default());
                    }
                }
                Some("reasoning") => {
                    let parts = ["content", "summary"]
                        .iter()
                        .filter_map(|key| item.get(*key).and_then(Value::as_array))
                        .flatten();
                    for part in parts {
                        self.reason(part.get("text").and_then(Value::as_str).unwrap_or_default());
                    }
                }
                Some("function_call") => {
                    let field =
                        |key| item.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
                    self.reply
                        .tool_calls
                        .push(ToolCall { name: field("name"), arguments: field("arguments") });
                }
                _ => {}
            }
        }
    }

    /// Token counts, under whichever names this dialect uses. llama.cpp's own
    /// `timings` are the fallback, since a stream carries `usage` only when the
    /// client asked for it.
    fn usage(&mut self, body: &Value) {
        let number = |value: &Value, keys: &[&str]| {
            keys.iter().find_map(|key| value.get(*key).and_then(Value::as_u64))
        };
        let usage = body
            .get("usage")
            .or_else(|| body.get("message").and_then(|m| m.get("usage")))
            .filter(|u| u.is_object());
        if let Some(usage) = usage {
            if let Some(n) = number(usage, &["prompt_tokens", "input_tokens"]) {
                self.reply.prompt_tokens = Some(n);
            }
            if let Some(n) = number(usage, &["completion_tokens", "output_tokens"]) {
                self.reply.completion_tokens = Some(n);
            }
        }
        if let Some(timings) = body.get("timings") {
            if let Some(n) = number(timings, &["prompt_n"]) {
                self.reply.prompt_tokens.get_or_insert(n);
            }
            if let Some(n) = number(timings, &["predicted_n"]) {
                self.reply.completion_tokens.get_or_insert(n);
            }
        }
        if let Some(n) = number(body, &["tokens_evaluated"]) {
            self.reply.prompt_tokens.get_or_insert(n);
        }
        if let Some(n) = number(body, &["tokens_predicted"]) {
            self.reply.completion_tokens.get_or_insert(n);
        }
    }
}

/// Reasoning text in a message or delta: llama.cpp's `reasoning_content`, or
/// the `reasoning` some servers use instead.
fn reasoning_of(message: &Value) -> Option<&str> {
    message
        .get("reasoning_content")
        .and_then(Value::as_str)
        .or_else(|| message.get("reasoning").and_then(Value::as_str))
}

/// Splits a server-sent event stream into the JSON objects its `data:` lines
/// carry, however the bytes happen to be cut up on the way in.
#[derive(Debug, Default)]
pub struct EventStream {
    line: Vec<u8>,
}

impl EventStream {
    /// Feed more of the stream; returns every complete `data:` object in it.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<Value> {
        let mut out = Vec::new();
        for &byte in bytes {
            if byte != b'\n' {
                self.line.push(byte);
                continue;
            }
            let line = std::mem::take(&mut self.line);
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim_end_matches('\r').strip_prefix("data:") else { continue };
            if let Ok(value) = serde_json::from_str::<Value>(data.trim()) {
                out.push(value);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn stream(lines: &[Value]) -> Assembler {
        let mut assembler = Assembler::default();
        let mut events = EventStream::default();
        let mut text = String::new();
        for line in lines {
            text.push_str(&format!("data: {line}\n\n"));
        }
        text.push_str("data: [DONE]\n\n");
        // Cut the stream at awkward places, as a socket would.
        for piece in text.as_bytes().chunks(7) {
            for value in events.feed(piece) {
                assembler.feed_chunk(&value);
            }
        }
        assembler
    }

    #[test]
    fn an_openai_chat_stream_separates_reasoning_from_the_answer() {
        let mut assembler = stream(&[
            json!({"choices":[{"delta":{"role":"assistant","content":null}}]}),
            json!({"choices":[{"delta":{"reasoning_content":"17*3 "}}]}),
            json!({"choices":[{"delta":{"reasoning_content":"is 51"}}]}),
            json!({"choices":[{"delta":{"content":"51"}}]}),
            json!({"choices":[{"finish_reason":"stop","delta":{}}],
                   "timings":{"prompt_n":30,"predicted_n":119}}),
        ]);
        let (reasoning, content) = assembler.take_pending();
        assert_eq!((reasoning.as_str(), content.as_str()), ("17*3 is 51", "51"));
        assert_eq!(assembler.take_pending(), (String::new(), String::new()));
        let reply = assembler.into_reply();
        assert_eq!(reply.reasoning, "17*3 is 51");
        assert_eq!(reply.content, "51");
        assert_eq!(reply.finish.as_deref(), Some("stop"));
        assert_eq!((reply.prompt_tokens, reply.completion_tokens), (Some(30), Some(119)));
    }

    #[test]
    fn streamed_tool_calls_are_joined_by_index() {
        let reply = stream(&[
            json!({"choices":[{"delta":{"tool_calls":[
                {"index":0,"function":{"name":"get_weather","arguments":"{\"ci"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[
                {"index":0,"function":{"arguments":"ty\":\"Paris\"}"}}]}}]}),
            json!({"choices":[{"finish_reason":"tool_calls","delta":{}}],
                   "usage":{"prompt_tokens":12,"completion_tokens":9}}),
        ])
        .into_reply();
        assert_eq!(
            reply.tool_calls,
            [ToolCall { name: "get_weather".into(), arguments: "{\"city\":\"Paris\"}".into() }]
        );
        assert_eq!((reply.prompt_tokens, reply.completion_tokens), (Some(12), Some(9)));
    }

    #[test]
    fn an_anthropic_stream_is_understood() {
        let reply = stream(&[
            json!({"type":"message_start","message":{"usage":{"input_tokens":20}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking"}}),
            json!({"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hm"}}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text"}}),
            json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}),
            json!({"type":"content_block_start","index":2,
                   "content_block":{"type":"tool_use","name":"ls"}}),
            json!({"type":"content_block_delta",
                   "delta":{"type":"input_json_delta","partial_json":"{}"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},
                   "usage":{"output_tokens":5}}),
        ])
        .into_reply();
        assert_eq!(reply.reasoning, "hm");
        assert_eq!(reply.content, "Hi");
        assert_eq!(reply.tool_calls, [ToolCall { name: "ls".into(), arguments: "{}".into() }]);
        assert_eq!(reply.finish.as_deref(), Some("tool_use"));
        assert_eq!((reply.prompt_tokens, reply.completion_tokens), (Some(20), Some(5)));
    }

    /// Regression: a streamed `/v1/responses` tool call was dropped, leaving a
    /// tool-only reply looking empty.
    #[test]
    fn a_streamed_responses_tool_call_is_kept() {
        let reply = stream(&[
            json!({"type":"response.output_item.added","output_index":0,
                   "item":{"type":"function_call","name":"get_weather","arguments":""}}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,
                   "delta":"{\"city\":"}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,
                   "delta":"\"Paris\"}"}),
            json!({"type":"response.function_call_arguments.done","output_index":0,
                   "arguments":"{\"city\":\"Paris\"}"}),
            json!({"type":"response.completed","response":{"output":[
                {"type":"function_call","name":"get_weather","arguments":"{\"city\":\"Paris\"}"}],
                "usage":{"input_tokens":12,"output_tokens":7}}}),
        ])
        .into_reply();
        assert_eq!(
            reply.tool_calls,
            [ToolCall { name: "get_weather".into(), arguments: r#"{"city":"Paris"}"#.into() }],
            "once, not again from the completed response"
        );
        assert_eq!((reply.prompt_tokens, reply.completion_tokens), (Some(12), Some(7)));

        // A stream with only the final event still yields the call and text.
        let reply = stream(&[json!({"type":"response.completed","response":{"output":[
            {"type":"message","content":[{"type":"output_text","text":"ok"}]},
            {"type":"function_call","name":"ls","arguments":"{}"}]}})])
        .into_reply();
        assert_eq!(reply.content, "ok");
        assert_eq!(reply.tool_calls, [ToolCall { name: "ls".into(), arguments: "{}".into() }]);
    }

    /// Regression: FastFlowLM answers a model it cannot load with `200` and
    /// `{"error": …}`, which read as a successful empty reply.
    #[test]
    fn an_error_in_the_body_is_an_error_whatever_the_status() {
        let mut whole = Assembler::default();
        whole.feed_whole(&json!({"error":"Failed to load model-faker model!"}));
        assert_eq!(whole.error(), Some("Failed to load model-faker model!"));

        let mut streamed = Assembler::default();
        streamed.feed_chunk(&json!({"error":{"code":500,"message":"context overflow"}}));
        assert_eq!(streamed.error(), Some("context overflow"));

        let mut fine = Assembler::default();
        fine.feed_whole(&json!({"choices":[{"message":{"content":"ok"}}],"error":null}));
        assert_eq!(fine.error(), None);
    }

    #[test]
    fn whole_responses_in_each_dialect() {
        let mut chat = Assembler::default();
        chat.feed_whole(&json!({"choices":[{"finish_reason":"stop","message":{
            "content":"51","reasoning_content":"think",
            "tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}}],
            "usage":{"prompt_tokens":3,"completion_tokens":4}}));
        let reply = chat.into_reply();
        assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), ("think", "51"));
        assert_eq!(reply.tool_calls.len(), 1);

        let mut native = Assembler::default();
        native.feed_whole(&json!({"content":"Paris","stop":true,"tokens_predicted":2}));
        let reply = native.into_reply();
        assert_eq!(reply.content, "Paris");
        assert_eq!(reply.completion_tokens, Some(2));

        let mut anthropic = Assembler::default();
        anthropic.feed_whole(&json!({"content":[
            {"type":"thinking","thinking":"t"},{"type":"text","text":"a"},
            {"type":"tool_use","name":"ls","input":{"path":"/"}}],"stop_reason":"end_turn"}));
        let reply = anthropic.into_reply();
        assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), ("t", "a"));
        assert_eq!(reply.tool_calls[0].arguments, r#"{"path":"/"}"#);

        let mut responses = Assembler::default();
        responses.feed_whole(&json!({"output":[
            {"type":"reasoning","summary":[{"text":"r"}]},
            {"type":"message","content":[{"type":"output_text","text":"x"}]}]}));
        let reply = responses.into_reply();
        assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), ("r", "x"));
    }

    #[test]
    fn only_generation_endpoints_are_recorded() {
        assert!(records("POST", "/v1/chat/completions"));
        assert!(records("POST", "/completion?x=1"));
        assert!(records("post", "/v1/messages"));
        assert!(records("POST", "/v1/responses"));
        assert!(!records("GET", "/v1/chat/completions"));
        assert!(!records("POST", "/tokenize"));
        assert!(!records("POST", "/v1/messages/count_tokens"));
        assert!(!records("GET", "/health"));
    }

    #[test]
    fn encoded_images_are_elided_but_long_prose_is_kept() {
        let image = format!("data:image/png;base64,{}", "A".repeat(10_000));
        let prose = "word ".repeat(2_000);
        let mut body = json!({"messages":[{"content":[
            {"type":"image_url","image_url":{"url": image}},
            {"type":"text","text": prose.clone()}]}]});
        elide_binary(&mut body);
        let parts = &body["messages"][0]["content"];
        assert_eq!(parts[0]["image_url"]["url"], "[10 KB of image/png]");
        assert_eq!(parts[1]["text"], prose);
    }

    /// Regression: any long string without early whitespace was taken for
    /// binary, so minified JSON and code vanished from the transcript.
    #[test]
    fn only_real_payloads_are_elided() {
        let base64 = "QUJD".repeat(2_000);
        let minified = format!("{{\"rows\":[{}]}}", "{\"id\":1,\"v\":\"x\"},".repeat(400));
        let mut body = json!({
            "messages":[
                {"role":"tool","content": minified.clone()},
                {"role":"user","content":[
                    {"type":"image","source":{"type":"base64","media_type":"image/png","data": base64.clone()}},
                    {"type":"input_audio","input_audio":{"data": base64.clone(),"format":"wav"}},
                    {"type":"text","text": base64.clone()}]}]});
        elide_binary(&mut body);
        let messages = &body["messages"];
        assert_eq!(messages[0]["content"], minified, "minified JSON is text");
        assert_eq!(messages[1]["content"][0]["source"]["data"], "[8 KB of binary]");
        assert_eq!(messages[1]["content"][1]["input_audio"]["data"], "[8 KB of binary]");
        assert_eq!(messages[1]["content"][2]["text"], base64, "text is text, however it looks");

        // A `data` member that is not base64 is someone's data, not a payload.
        let mut body = json!({"data": "word ".repeat(2_000)});
        elide_binary(&mut body);
        assert_eq!(body["data"], "word ".repeat(2_000));
    }

    #[test]
    fn events_round_trip_through_a_line_of_json() {
        let event =
            Event::Delta { id: "1-1".into(), reasoning: String::new(), content: "x".into() };
        let line = serde_json::to_string(&event).unwrap();
        assert_eq!(line, r#"{"kind":"delta","id":"1-1","content":"x"}"#);
        assert_eq!(serde_json::from_str::<Event>(&line).unwrap(), event);
    }
}
