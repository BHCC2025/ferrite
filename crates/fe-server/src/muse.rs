//! Muse-Glimmer output markup -> reasoning / content / tool-call deltas (the model's own message format; see its chat template).
//!
//! The generation prompt ends with `<|start|>assistant`; the model writes its turn as messages, each a header naming the recipient, a body
//! and an end marker: `<|eom|>` (the turn goes on) or `<|eot|>` (the turn ends; the stop token, which the engine does not forward):
//!   ` to=self<|message|>REASONING<|eom|>`
//!   `<|start|>assistant to=commentary<|message|>UPDATE<|eom|>`              (user-visible, the turn goes on)
//!   `<|start|>assistant to=user<|message|>ANSWER<|eot|>`
//!   `<|start|>assistant to=NAME<|message|><atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="K">V</atem:parameter>\n`
//!   `</atem:invoke>\n</atem:function_calls><|eot|>`                         (one call a message)
//! The text fed in is the decoded stream in which every markup special token is ONE sentinel character ([`sentinel`]), so text that merely
//! spells a marker is never taken for one. Reasoning and content stream as they come; a tool call is reported when its message ends.
use crate::parser::Delta;
use crate::toolcall::ToolSet;
use crate::util::random_id;

pub const START: &str = "\u{E010}";
pub const MSG: &str = "\u{E011}";
pub const EOM: &str = "\u{E012}";
pub const EOT: &str = "\u{E013}";

/// The sentinel for a special token's literal text, or None for a special token that is not part of the reply markup.
pub fn sentinel(literal: &str) -> Option<&'static str> {
    Some(match literal {
        "<|start|>" => START,
        "<|message|>" => MSG,
        "<|eom|>" => EOM,
        "<|eot|>" => EOT,
        _ => return None,
    })
}

/// The markup again for a raw trace.
pub fn from_markup(s: &str) -> String {
    s.replace(START, "<|start|>").replace(MSG, "<|message|>").replace(EOM, "<|eom|>").replace(EOT, "<|eot|>")
}

#[derive(Clone, Debug, PartialEq)]
enum State {
    /// reading a header (text up to `<|message|>`)
    Header,
    /// a message body to this recipient
    Body(Recipient),
    /// after the end of a message, before the next `<|start|>`
    Between,
}

#[derive(Clone, Debug, PartialEq)]
enum Recipient {
    Reasoning,
    Content,
    Call(String),
}

pub struct MuseParser {
    tools: Option<ToolSet>,
    max_calls: Option<usize>,
    state: State,
    header: String,
    body: String,
    calls: usize,
    reported: usize,
    malformed: bool,
    content_any: bool,
    /// whitespace held at the end of a reasoning / content message (trimmed at its end)
    ws: String,
    lead: bool,
    new_msg: bool,
}

impl MuseParser {
    pub fn new(tools: Option<ToolSet>, max_calls: Option<usize>) -> Self {
        Self { tools, max_calls, state: State::Header, header: String::new(), body: String::new(), calls: 0, reported: 0,
            malformed: false, content_any: false, ws: String::new(), lead: true, new_msg: true }
    }
    pub fn malformed(&self) -> bool {
        self.malformed
    }
    pub fn in_reasoning(&self) -> bool {
        self.state == State::Body(Recipient::Reasoning)
    }
    pub fn halted(&self) -> bool {
        false
    }
    pub fn tool_calls(&self) -> usize {
        self.reported
    }

    fn recipient(&self) -> Recipient {
        let h = self.header.trim();
        let to = h.rfind("to=").map(|i| h[i + 3..].trim()).unwrap_or("user");
        let to = to.split_whitespace().next().unwrap_or("user");
        match to {
            "self" => Recipient::Reasoning,
            "user" | "commentary" | "" => Recipient::Content,
            name => Recipient::Call(name.to_string()),
        }
    }

    /// Body text of a streamed message (reasoning / content): leading whitespace of the message dropped, trailing held until more text comes.
    fn stream(&mut self, text: &str, out: &mut Vec<Delta>) {
        let State::Body(r) = self.state.clone() else { return };
        let mut t = text;
        if self.lead {
            t = t.trim_start();
            if t.is_empty() {
                return;
            }
            self.lead = false;
        }
        let mut all = std::mem::take(&mut self.ws);
        all.push_str(t);
        let keep = all.trim_end().len();
        self.ws = all[keep..].to_string();
        all.truncate(keep);
        if all.is_empty() {
            return;
        }
        match r {
            Recipient::Reasoning => out.push(Delta::Reasoning(all)),
            Recipient::Content => {
                if self.content_any && self.new_msg {
                    all = format!("\n\n{all}");
                }
                self.new_msg = false;
                self.content_any = true;
                out.push(Delta::Content(all))
            }
            Recipient::Call(_) => {}
        }
    }

    fn end_message(&mut self, out: &mut Vec<Delta>) {
        if let State::Body(Recipient::Call(name)) = &self.state {
            let name = name.clone();
            let body = std::mem::take(&mut self.body);
            if !self.emit_call(&name, &body, out) {
                self.malformed = true;
                let s = body.trim().to_string();
                if !s.is_empty() {
                    let s = if self.content_any { format!("\n\n{s}") } else { s };
                    self.content_any = true;
                    out.push(Delta::Content(s));
                }
            }
        }
        self.ws.clear();
        self.state = State::Between;
    }

    pub fn feed(&mut self, text: &str) -> Vec<Delta> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // the next marker
            let next = [START, MSG, EOM, EOT].iter().filter_map(|m| rest.find(m).map(|i| (i, *m))).min_by_key(|x| x.0);
            let (piece, mark) = match next {
                Some((i, m)) => (&rest[..i], Some(m)),
                None => (rest, None),
            };
            match &self.state {
                State::Header => self.header.push_str(piece),
                State::Body(Recipient::Call(_)) => self.body.push_str(piece),
                State::Body(_) => self.stream(piece, &mut out),
                State::Between => {
                    // text outside any message (a model that skipped `<|start|>`): read as a header
                    self.header.push_str(piece);
                }
            }
            let Some(m) = mark else { break };
            rest = &rest[next.unwrap().0 + m.len()..];
            match m {
                START => {
                    if let State::Body(_) = self.state {
                        self.end_message(&mut out);
                    }
                    self.header.clear();
                    self.state = State::Header;
                }
                MSG => {
                    if matches!(self.state, State::Header | State::Between) {
                        let r = self.recipient();
                        self.header.clear();
                        self.lead = true;
                        self.new_msg = true;
                        self.state = State::Body(r);
                    }
                }
                _ => {
                    if let State::Body(_) = self.state {
                        self.end_message(&mut out);
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        if let State::Body(_) = self.state {
            self.end_message(&mut out);
        }
        out
    }

    /// The offered tool a call means. The model often copies the `tool.function` form of its template's examples into the invoke name
    /// (`bash.bash`, `bash.exec`, `functions.read`) while the message's recipient is the plain tool name. In order: the invoke name when it
    /// is an offered tool, the recipient when it is one, the one part of the dotted name that is one. Else the name as written.
    fn tool_name(&self, name: String, recipient: &str) -> String {
        let Some(tools) = &self.tools else { return if name.is_empty() { recipient.to_string() } else { name } };
        let offered = |n: &str| tools.properties(n).is_some();
        if offered(&name) {
            return name;
        }
        if offered(recipient) || name.is_empty() {
            return recipient.to_string();
        }
        let mut parts: Vec<&str> = name.split('.').filter(|p| offered(p)).collect();
        parts.dedup();
        match parts[..] {
            [one] => one.to_string(),
            _ => name,
        }
    }

    /// `<atem:function_calls><atem:invoke name="N"><atem:parameter name="K">V</atem:parameter>...</atem:invoke></atem:function_calls>`
    fn emit_call(&mut self, recipient: &str, body: &str, out: &mut Vec<Delta>) -> bool {
        const INV0: &str = "<atem:invoke name=\"";
        const P0: &str = "<atem:parameter name=\"";
        const P1: &str = "</atem:parameter>";
        let b = body.trim();
        let b = b.strip_prefix("<atem:function_calls>").unwrap_or(b).trim_start();
        let Some(r) = b.strip_prefix(INV0) else { return false };
        let Some(q) = r.find("\">") else { return false };
        let name = unescape_attr(&r[..q]);
        let mut rest = &r[q + 2..];
        let name = self.tool_name(name, recipient);
        let props = self.tools.as_ref().and_then(|t| t.properties(&name)).cloned();
        let mut args = serde_json::Map::new();
        while let Some(p) = rest.trim_start().strip_prefix(P0) {
            let Some(ke) = p.find("\">") else { return false };
            let key = unescape_attr(&p[..ke]);
            let v = &p[ke + 2..];
            // the value ends at the closing tag followed by the next parameter or the end of the invoke
            let mut from = 0;
            let end = loop {
                match v[from..].find(P1) {
                    Some(i) => {
                        let after = v[from + i + P1.len()..].trim_start();
                        if after.is_empty() || after.starts_with(P0) || after.starts_with("</atem:invoke>") {
                            break Some(from + i);
                        }
                        from += i + P1.len();
                    }
                    None => break None,
                }
            };
            let Some(e) = end else { return false };
            let raw = &v[..e];
            let types = props.as_ref().and_then(|p| p.get(&key)).map(crate::toolcall::extract_types_from_schema).unwrap_or_default();
            args.insert(key, crate::parser::typed_value_glm(raw, &types));
            rest = &v[e + P1.len()..];
        }
        let tail = rest.trim();
        let tail = tail.strip_prefix("</atem:invoke>").unwrap_or(tail).trim();
        let tail = tail.strip_prefix("</atem:function_calls>").unwrap_or(tail).trim();
        if !tail.is_empty() {
            return false;
        }
        self.calls += 1;
        if self.max_calls.is_some_and(|m| self.reported >= m) {
            return true;
        }
        let index = self.reported;
        self.reported += 1;
        out.push(Delta::ToolStart { index, id: random_id("call_", 24), name });
        out.push(Delta::ToolArgs { index, arguments: crate::pyjson::dumps(&serde_json::Value::Object(args), None) });
        true
    }
}

fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(text: &str, tools: Option<ToolSet>) -> (String, String, Vec<(String, String)>) {
        let mut p = MuseParser::new(tools, None);
        let mut d = p.feed(text);
        d.extend(p.finish());
        let (mut r, mut c, mut calls) = (String::new(), String::new(), vec![]);
        for x in d {
            match x {
                Delta::Reasoning(s) => r.push_str(&s),
                Delta::Content(s) => c.push_str(&s),
                Delta::ToolStart { name, .. } => calls.push((name, String::new())),
                Delta::ToolArgs { arguments, .. } => calls.last_mut().unwrap().1.push_str(&arguments),
            }
        }
        (r, c, calls)
    }

    #[test]
    fn reasoning_then_answer() {
        let t = format!(" to=self{MSG}think a bit\n{EOM}{START}assistant to=user{MSG}The answer.{EOT}");
        let (r, c, calls) = run(&t, None);
        assert_eq!(r, "think a bit");
        assert_eq!(c, "The answer.");
        assert!(calls.is_empty());
    }

    #[test]
    fn tool_call() {
        let tools = ToolSet::from_openai(&[serde_json::json!({"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}})]);
        let t = format!(" to=self{MSG}need weather{EOM}{START}assistant to=commentary{MSG}Checking.{EOM}{START}assistant to=get_weather{MSG}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>{EOT}");
        let (r, c, calls) = run(&t, Some(tools));
        assert_eq!(r, "need weather");
        assert_eq!(c, "Checking.");
        assert_eq!(calls, vec![("get_weather".to_string(), "{\"city\": \"Paris\", \"days\": 3}".to_string())]);
    }

    /// One call to `to` with this invoke name, read with the tools bash / read / write (and the namespace `web` with `search`).
    fn named(to: &str, name: &str) -> (String, String) {
        let f = |n: &str| serde_json::json!({"type": "function", "function": {"name": n,
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}}}});
        let tools = ToolSet::from_openai(&[f("bash"), f("read"), f("write"),
            serde_json::json!({"type": "namespace", "name": "web", "tools": [f("search")]})]);
        let t = format!(" to={to}{MSG}<atem:function_calls>\n<atem:invoke name=\"{name}\">\n<atem:parameter name=\"command\">7</atem:parameter>\n<atem:parameter name=\"timeout\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>{EOT}");
        let (_, _, mut calls) = run(&t, Some(tools));
        assert_eq!(calls.len(), 1);
        calls.pop().unwrap()
    }

    #[test]
    fn dotted_tool_names() {
        // the recipient names the tool; argument types come from that tool's schema
        for n in ["bash", "bash.bash", "bash.exec", "bash.execute", "functions.bash", ""] {
            assert_eq!(named("bash", n), ("bash".to_string(), "{\"command\": \"7\", \"timeout\": 3}".to_string()), "{n}");
        }
        // the recipient is wrong too: the one offered part of the name
        assert_eq!(named("read.read", "read.read").0, "read");
        assert_eq!(named("bash.exec", "bash.exec").0, "bash");
        assert_eq!(named("functions.write", "functions.write").0, "write");
        // an offered invoke name wins over the recipient; a namespace tool keeps its full name
        assert_eq!(named("bash", "read").0, "read");
        assert_eq!(named("web.search", "web.search"), ("web.search".to_string(), "{\"command\": \"7\", \"timeout\": 3}".to_string()));
        // unknown or ambiguous: as written
        assert_eq!(named("nope", "nope.run").0, "nope.run");
        assert_eq!(named("x", "read.write").0, "read.write");
    }
}
