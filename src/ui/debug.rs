//! The Debug pane: one recorded request at a time, as a conversation — what the
//! client sent, what the model thought, and what it answered.
//!
//! Requests arrive in several dialects (OpenAI chat and completions, Anthropic
//! messages, OpenAI responses). Each is reduced to [`Turn`]s here, so the
//! rendering knows nothing of where a turn came from.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Paragraph};
use serde_json::Value;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::session::Session;
use crate::session::debug::Exchange;

/// Who a turn is from, which decides how it is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Speaker {
    System,
    User,
    Assistant,
    Thinking,
    Tool,
    Prompt,
    Error,
}

impl Speaker {
    fn label(self) -> &'static str {
        match self {
            Speaker::System => "system",
            Speaker::User => "user",
            Speaker::Assistant => "assistant",
            Speaker::Thinking => "thinking",
            Speaker::Tool => "tool",
            Speaker::Prompt => "prompt",
            Speaker::Error => "error",
        }
    }

    fn color(self) -> Color {
        match self {
            Speaker::System => Color::Magenta,
            Speaker::User | Speaker::Prompt => Color::Cyan,
            Speaker::Assistant => Color::Green,
            Speaker::Thinking => Color::DarkGray,
            Speaker::Tool => Color::LightBlue,
            Speaker::Error => Color::Red,
        }
    }

    fn body_style(self) -> Style {
        match self {
            Speaker::Thinking => Style::default().fg(Color::Gray).add_modifier(Modifier::ITALIC),
            Speaker::Error => Style::default().fg(Color::Red),
            _ => Style::default(),
        }
    }
}

/// One block of the conversation.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Turn {
    pub speaker: Speaker,
    /// Extra words after the speaker: a tool's name or call id.
    pub note: Option<String>,
    pub text: String,
}

impl Turn {
    fn new(speaker: Speaker, text: impl Into<String>) -> Self {
        Self { speaker, note: None, text: text.into() }
    }
}

/// The turns a request body holds, in order.
pub(super) fn request_turns(body: &Value) -> Vec<Turn> {
    let mut turns = Vec::new();
    if let Some(text) = body.as_str() {
        turns.push(Turn::new(Speaker::Prompt, text));
        return turns;
    }
    if let Some(instructions) = body.get("instructions").and_then(Value::as_str) {
        turns.push(Turn::new(Speaker::System, instructions));
    }
    if let Some(system) = body.get("system") {
        let (_, text) = parts(system);
        turns.push(Turn::new(Speaker::System, text));
    }
    let messages = body.get("messages").or_else(|| body.get("input"));
    match messages {
        Some(Value::String(text)) => turns.push(Turn::new(Speaker::User, text.clone())),
        Some(Value::Array(messages)) => {
            for message in messages {
                message_turns(message, &mut turns);
            }
        }
        _ => {}
    }
    match body.get("prompt") {
        Some(Value::String(text)) => turns.push(Turn::new(Speaker::Prompt, text.clone())),
        Some(Value::Array(prompts)) => {
            for prompt in prompts.iter().filter_map(Value::as_str) {
                turns.push(Turn::new(Speaker::Prompt, prompt));
            }
        }
        _ => {}
    }
    turns
}

fn message_turns(message: &Value, turns: &mut Vec<Turn>) {
    let role = message.get("role").and_then(Value::as_str).unwrap_or_default();
    // An OpenAI responses item that is not a message: a call or its output.
    match message.get("type").and_then(Value::as_str) {
        Some("function_call") => {
            let name = message.get("name").and_then(Value::as_str).unwrap_or_default();
            let args = message.get("arguments").and_then(Value::as_str).unwrap_or_default();
            turns.push(Turn::new(Speaker::Assistant, format!("→ {name}({args})")));
            return;
        }
        Some("function_call_output") => {
            let output = message.get("output").map(|o| parts(o).1).unwrap_or_default();
            turns.push(Turn::new(Speaker::Tool, output));
            return;
        }
        _ => {}
    }
    let speaker = match role {
        "system" | "developer" => Speaker::System,
        "assistant" => Speaker::Assistant,
        "tool" | "function" => Speaker::Tool,
        _ => Speaker::User,
    };
    let reasoning = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (thinking, mut text) = message.get("content").map(parts).unwrap_or_default();
    let thinking = [reasoning, thinking.as_str()].join("");
    if !thinking.trim().is_empty() {
        turns.push(Turn::new(Speaker::Thinking, thinking));
    }
    for call in message.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
        let function = call.get("function");
        let field = |key| function.and_then(|f| f.get(key)).and_then(Value::as_str);
        push_line(
            &mut text,
            &format!(
                "→ {}({})",
                field("name").unwrap_or_default(),
                field("arguments").unwrap_or_default()
            ),
        );
    }
    let note = message
        .get("name")
        .or_else(|| message.get("tool_call_id"))
        .and_then(Value::as_str)
        .map(str::to_string);
    turns.push(Turn { speaker, note: note.filter(|_| speaker == Speaker::Tool), text });
}

/// A message's content as (thinking, text). Content is a plain string, or a
/// list of typed parts; parts that are not text are named in brackets.
fn parts(content: &Value) -> (String, String) {
    let mut thinking = String::new();
    let mut text = String::new();
    match content {
        Value::String(s) => text.push_str(s),
        Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    push_line(&mut text, s);
                    continue;
                }
                let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
                let field = |key| item.get(key).and_then(Value::as_str).unwrap_or_default();
                match kind {
                    "text" | "input_text" | "output_text" => push_line(&mut text, field("text")),
                    "thinking" => push_line(&mut thinking, field("thinking")),
                    "reasoning" | "reasoning_text" => push_line(&mut thinking, field("text")),
                    "image_url" | "image" | "input_image" => push_line(&mut text, "[image]"),
                    "input_audio" | "audio" => push_line(&mut text, "[audio]"),
                    "tool_use" => {
                        let input = item.get("input").map(Value::to_string).unwrap_or_default();
                        push_line(&mut text, &format!("→ {}({input})", field("name")));
                    }
                    "tool_result" => {
                        let (_, result) = item.get("content").map(parts).unwrap_or_default();
                        push_line(&mut text, &format!("← {result}"));
                    }
                    "" => {}
                    other => push_line(&mut text, &format!("[{other}]")),
                }
            }
        }
        Value::Null => {}
        other => text.push_str(&other.to_string()),
    }
    (thinking, text)
}

fn push_line(text: &mut String, line: &str) {
    if !text.is_empty() {
        text.push('\n');
    }
    text.push_str(line);
}

/// The turns of the reply.
pub(super) fn reply_turns(exchange: &Exchange) -> Vec<Turn> {
    let reply = &exchange.reply;
    let mut turns = Vec::new();
    if !reply.reasoning.is_empty() {
        turns.push(Turn::new(Speaker::Thinking, reply.reasoning.clone()));
    }
    let mut text = reply.content.clone();
    for call in &reply.tool_calls {
        push_line(&mut text, &format!("→ {}({})", call.name, call.arguments));
    }
    if !text.is_empty() || (exchange.in_flight() && turns.is_empty()) {
        let text = if text.is_empty() { "…".to_string() } else { text };
        turns.push(Turn::new(Speaker::Assistant, text));
    }
    if let Some(error) = &exchange.error {
        turns.push(Turn::new(Speaker::Error, error.clone()));
    }
    turns
}

/// The request's settings worth knowing at a glance.
fn settings(body: &Value) -> String {
    let mut out = Vec::new();
    if let Some(model) = body.get("model").and_then(Value::as_str) {
        out.push(model.to_string());
    }
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        out.push("stream".into());
    }
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "max_completion_tokens",
        "n_predict",
        "reasoning_effort",
    ] {
        if let Some(value) = body.get(key).filter(|v| !v.is_null()) {
            let value = value.as_str().map(str::to_string).unwrap_or_else(|| value.to_string());
            out.push(format!("{key} {value}"));
        }
    }
    let tools: Vec<&str> = body
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|tool| {
            tool.get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| tool.get("name"))
                .and_then(Value::as_str)
        })
        .collect();
    if !tools.is_empty() {
        out.push(format!("tools: {}", tools.join(", ")));
    }
    out.join(" · ")
}

/// Every row of an exchange, wrapped to `width` columns.
pub(super) fn exchange_rows(exchange: &Exchange, width: usize) -> Vec<Line<'static>> {
    let mut rows: Vec<Line<'static>> = Vec::new();
    let settings = settings(&exchange.request);
    if !settings.is_empty() {
        for row in wrap(&settings, width) {
            rows.push(Line::styled(row, Style::default().fg(Color::DarkGray)));
        }
    }
    let body_width = width.saturating_sub(2).max(1);
    let turns = request_turns(&exchange.request).into_iter().chain(reply_turns(exchange));
    for turn in turns {
        rows.push(Line::raw(""));
        let mut heading = vec![Span::styled(
            format!("▌ {}", turn.speaker.label()),
            Style::default().fg(turn.speaker.color()).add_modifier(Modifier::BOLD),
        )];
        if let Some(note) = &turn.note {
            heading.push(Span::styled(format!(" · {note}"), Style::default().fg(Color::DarkGray)));
        }
        rows.push(Line::from(heading));
        for row in wrap(turn.text.trim_end(), body_width) {
            rows.push(Line::styled(format!("  {row}"), turn.speaker.body_style()));
        }
    }
    if let Some(finish) = &exchange.reply.finish {
        rows.push(Line::styled(format!("  ({finish})"), Style::default().fg(Color::DarkGray)));
    }
    rows
}

/// The exchange's one-line summary, above its turns.
fn header(exchange: &Exchange, position: usize, total: usize, now_ms: u64) -> Line<'static> {
    let dim = Style::default().fg(Color::DarkGray);
    let mut spans = vec![
        Span::styled(format!("‹ {position}/{total} › "), dim),
        Span::raw(format!("{} ", clock(exchange.at_ms))),
        Span::styled(format!("{} ", exchange.path), dim),
    ];
    match exchange.status {
        None => {
            let secs = now_ms.saturating_sub(exchange.at_ms) / 1000;
            spans.push(Span::styled(
                format!("▶ generating {secs}s"),
                Style::default().fg(Color::Green),
            ));
        }
        Some(status) => {
            let ok = (200..300).contains(&status) && exchange.error.is_none();
            let (glyph, color) = if ok { ("✓", Color::Green) } else { ("✖", Color::Red) };
            spans.push(Span::styled(format!("{glyph} {status}"), Style::default().fg(color)));
            if let Some(ms) = exchange.elapsed_ms {
                spans.push(Span::styled(format!(" · {:.1}s", ms as f64 / 1000.0), dim));
            }
        }
    }
    let reply = &exchange.reply;
    if let (Some(prompt), Some(completion)) = (reply.prompt_tokens, reply.completion_tokens) {
        spans.push(Span::styled(format!(" · {prompt}→{completion} tok"), dim));
    }
    Line::from(spans)
}

/// Local wall-clock time of day.
fn clock(at_ms: u64) -> String {
    let secs = (at_ms / 1000) as libc::time_t;
    // SAFETY: `localtime_r` writes only into the `tm` it is given.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
        return "--:--:--".into();
    }
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}

/// Word-wrap `text` to `width` columns, keeping its line breaks; a word longer
/// than the width is broken where it must be.
pub(super) fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for line in text.split('\n') {
        let line = line.trim_end_matches('\r').replace('\t', "    ");
        let mut row = String::new();
        let mut used = 0;
        for word in line.split_inclusive(' ') {
            // A trailing space may hang past the edge; it is trimmed off.
            let visible = word.trim_end().width();
            if used > 0 && used + visible > width {
                rows.push(std::mem::take(&mut row).trim_end().to_string());
                used = 0;
            }
            if used + visible <= width {
                row.push_str(word);
                used += word.width();
                continue;
            }
            for c in word.chars() {
                let cell = c.width().unwrap_or(0);
                if used + cell > width {
                    rows.push(std::mem::take(&mut row));
                    used = 0;
                }
                row.push(c);
                used += cell;
            }
        }
        rows.push(row.trim_end().to_string());
    }
    rows
}

/// Draw the Debug view of `session` into `area`: the exchange picked by id (the
/// newest if none is), scrolled `back` rows up from its end. Returns `back`
/// clamped to what the exchange holds.
pub(super) fn render(
    frame: &mut Frame,
    area: Rect,
    block: Block<'static>,
    session: Option<&Session>,
    pick: Option<&str>,
    back: usize,
) -> usize {
    let inner = block.inner(area);
    let width = usize::from(inner.width);
    let height = usize::from(inner.height);
    let placeholder = |frame: &mut Frame, block: Block<'static>, text: String| {
        let rows: Vec<Line> = wrap(&text, width).into_iter().map(|r| Line::from(r.dim())).collect();
        frame.render_widget(Paragraph::new(Text::from(rows)).block(block), area);
    };
    let Some(session) = session else {
        frame.render_widget(block, area);
        return 0;
    };
    let Some(log) = session.debug.as_ref() else {
        placeholder(
            frame,
            block,
            "This session is not recording. Set the profile's debug option to on and start \
             it again to see its requests here."
                .into(),
        );
        return 0;
    };
    let total = log.exchanges.len();
    let index = pick
        .and_then(|id| log.exchanges.iter().position(|e| e.id == id))
        .unwrap_or(total.saturating_sub(1));
    let Some(exchange) = log.exchanges.get(index) else {
        placeholder(
            frame,
            block,
            format!("No requests yet. Point a client at {}.", session.record.endpoint()),
        );
        return 0;
    };

    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let mut lines = vec![header(exchange, index + 1, total, now_ms)];
    let body_height = height.saturating_sub(1);
    let rows = exchange_rows(exchange, width);
    let back = back.min(rows.len().saturating_sub(body_height));
    let end = rows.len() - back;
    let start = end.saturating_sub(body_height);
    lines.extend(rows[start..end].iter().cloned());

    let mut block = block;
    if back > 0 {
        block = block.title_bottom(
            Line::styled(format!(" ↓ {back} more rows "), Style::default().fg(Color::DarkGray))
                .right_aligned(),
        );
    }
    frame.render_widget(Paragraph::new(Text::from(lines)).block(block), area);
    back
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relay::transcript::{Reply, ToolCall};
    use serde_json::json;

    fn exchange(request: Value, reply: Reply, status: Option<u16>) -> Exchange {
        Exchange {
            id: "1".into(),
            at_ms: 0,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            request,
            reply,
            status,
            elapsed_ms: status.map(|_| 1500),
            error: None,
        }
    }

    fn speakers(turns: &[Turn]) -> Vec<(Speaker, &str)> {
        turns.iter().map(|t| (t.speaker, t.text.as_str())).collect()
    }

    #[test]
    fn an_openai_conversation_reads_as_turns() {
        let body = json!({"model":"gemma","stream":true,"temperature":0.7,"messages":[
            {"role":"system","content":"Be brief."},
            {"role":"user","content":[{"type":"text","text":"What is this?"},
                                      {"type":"image_url","image_url":{"url":"[1 KB]"}}]},
            {"role":"assistant","content":null,"reasoning_content":"look",
             "tool_calls":[{"function":{"name":"zoom","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"a cat"}],
            "tools":[{"type":"function","function":{"name":"zoom"}}]});
        let turns = request_turns(&body);
        assert_eq!(
            speakers(&turns),
            [
                (Speaker::System, "Be brief."),
                (Speaker::User, "What is this?\n[image]"),
                (Speaker::Thinking, "look"),
                (Speaker::Assistant, "→ zoom({})"),
                (Speaker::Tool, "a cat"),
            ]
        );
        assert_eq!(turns[4].note.as_deref(), Some("c1"));
        assert_eq!(settings(&body), "gemma · stream · temperature 0.7 · tools: zoom");
    }

    #[test]
    fn anthropic_and_completion_requests_read_as_turns() {
        let anthropic = json!({"system":[{"type":"text","text":"S"}],"messages":[
            {"role":"user","content":[{"type":"tool_result","content":"42"}]},
            {"role":"assistant","content":[{"type":"thinking","thinking":"t"},
                                           {"type":"tool_use","name":"f","input":{"a":1}}]}]});
        assert_eq!(
            speakers(&request_turns(&anthropic)),
            [
                (Speaker::System, "S"),
                (Speaker::User, "← 42"),
                (Speaker::Thinking, "t"),
                (Speaker::Assistant, r#"→ f({"a":1})"#)
            ]
        );
        assert_eq!(
            speakers(&request_turns(&json!({"prompt":"Once upon"}))),
            [(Speaker::Prompt, "Once upon")]
        );
        assert_eq!(
            speakers(&request_turns(&json!({"instructions":"I","input":"hi"}))),
            [(Speaker::System, "I"), (Speaker::User, "hi")]
        );
    }

    #[test]
    fn the_reply_shows_thinking_then_the_answer_and_its_calls() {
        let reply = Reply {
            reasoning: "17*3".into(),
            content: "51".into(),
            tool_calls: vec![ToolCall { name: "f".into(), arguments: "{}".into() }],
            ..Reply::default()
        };
        let done = exchange(json!({}), reply, Some(200));
        assert_eq!(
            speakers(&reply_turns(&done)),
            [(Speaker::Thinking, "17*3"), (Speaker::Assistant, "51\n→ f({})")]
        );
        let waiting = exchange(json!({}), Reply::default(), None);
        assert_eq!(speakers(&reply_turns(&waiting)), [(Speaker::Assistant, "…")]);
    }

    #[test]
    fn wrapping_breaks_at_spaces_and_keeps_line_breaks() {
        assert_eq!(wrap("the quick brown fox", 10), ["the quick", "brown fox"]);
        assert_eq!(wrap("a\n\nb", 10), ["a", "", "b"]);
        assert_eq!(wrap("abcdefghijkl", 5), ["abcde", "fghij", "kl"]);
        assert_eq!(wrap("日本語テキスト", 6), ["日本語", "テキス", "ト"]);
        for row in wrap(&"word ".repeat(50), 13) {
            assert!(row.width() <= 13, "{row:?}");
        }
    }

    #[test]
    fn rows_fit_the_width_and_the_header_sums_up_the_exchange() {
        let reply = Reply {
            content: "x ".repeat(100),
            prompt_tokens: Some(30),
            completion_tokens: Some(119),
            finish: Some("stop".into()),
            ..Reply::default()
        };
        let done = exchange(json!({"messages":[{"role":"user","content":"hi"}]}), reply, Some(200));
        for row in exchange_rows(&done, 20) {
            assert!(row.width() <= 20, "{row:?}");
        }
        let text: String =
            header(&done, 3, 12, 0).spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(text.starts_with("‹ 3/12 › "), "{text}");
        assert!(text.contains("/v1/chat/completions ✓ 200 · 1.5s · 30→119 tok"), "{text}");
    }
}
