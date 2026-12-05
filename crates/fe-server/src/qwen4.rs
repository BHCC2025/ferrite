//! Qwen4's own chat protocol: the tokenizer (`tokenization_qwen4.py`, tiktoken BPE over `tiktoken.model`) and the
//! chat encoder (`encoding_qwen4.py`), ported so that a request's prompt ids are exactly the reference encoder's.
//!
//! The reference renders a conversation as segments, each tokenized on its own: protocol scaffolding with control
//! tokens recognized (`<|im_start|>user\n`, `<think>`, `<tool_call>\n`), data (message text, reasoning, tool schemas
//! and tool-call bodies) as ordinary text, so that text in a message can never spell a control token and BPE never
//! merges across a segment boundary. Rendering the Jinja compat template to one string and tokenizing that does NOT
//! give these ids (the model card says so), hence this module; `FE_Q4_JINJA=1` uses the compat template instead.
//!
//! The model folder must hold `tiktoken.model` and `tokenizer_config.json` (its `added_tokens_decoder` names the
//! control tokens); streaming detokenization keeps using `tokenizer-compat/tokenizer.json` (crate::tokenizer), whose
//! byte table is checked against tiktoken's in the tests.
use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Map, Value as Json};

/// `Qwen4Tokenizer.pat_str`
pub const PAT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// 248044 base tokens + 276 special / reserved slots
pub const VOCAB: usize = 248320;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";

/// tiktoken's encoder with Qwen4's vocabulary.
pub struct Q4Tok {
    ranks: HashMap<Vec<u8>, u32>,
    /// id -> bytes (a special token: its text)
    bytes: Vec<Vec<u8>>,
    /// special text -> id
    special: HashMap<String, u32>,
    /// the longest special text (bytes)
    special_max: usize,
    re: fancy_regex::Regex,
    pub n_base: usize,
}

fn b64_decode(s: &str) -> Result<Vec<u8>> {
    let val = |c: u8| -> Result<u32> {
        Ok(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => bail!("bad base64 character {c:?}"),
        })
    };
    let s = s.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for ch in s.chunks(4) {
        let mut acc = 0u32;
        for (i, &c) in ch.iter().enumerate() {
            acc |= val(c)? << (18 - 6 * i);
        }
        let n = match ch.len() {
            4 => 3,
            3 => 2,
            2 => 1,
            _ => bail!("bad base64 length"),
        };
        for i in 0..n {
            out.push((acc >> (16 - 8 * i)) as u8);
        }
    }
    Ok(out)
}

impl Q4Tok {
    /// `tiktoken.model` (one `base64 rank` line a token) + the control tokens of `tokenizer_config.json`.
    pub fn from_dir(dir: &Path) -> Result<Q4Tok> {
        let path = dir.join("tiktoken.model");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let mut ranks = HashMap::with_capacity(250_000);
        let mut bytes: Vec<Vec<u8>> = Vec::with_capacity(VOCAB);
        for (i, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let (tok, rank) = line.split_once(' ').ok_or_else(|| anyhow!("{}: line {} has no rank", path.display(), i + 1))?;
            let rank: u32 = rank.trim().parse().with_context(|| format!("{}: line {}", path.display(), i + 1))?;
            let b = b64_decode(tok)?;
            if rank as usize != bytes.len() {
                bail!("{}: ranks are not contiguous at line {}", path.display(), i + 1);
            }
            bytes.push(b.clone());
            ranks.insert(b, rank);
        }
        let n_base = bytes.len();
        let cfg: Json = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Json::Null);
        let mut known: HashMap<u32, String> = HashMap::new();
        if let Some(Json::Object(m)) = cfg.get("added_tokens_decoder") {
            for (k, v) in m {
                if let (Ok(id), Some(c)) = (k.parse::<u32>(), v.get("content").and_then(Json::as_str)) {
                    known.insert(id, c.to_string());
                }
            }
        }
        let mut special = HashMap::new();
        for id in n_base..VOCAB {
            let t = known.get(&(id as u32)).cloned().unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            bytes.push(t.as_bytes().to_vec());
            special.insert(t, id as u32);
        }
        if bytes.len() != VOCAB {
            bail!("unexpected Qwen4 vocabulary size {} (base {n_base})", bytes.len());
        }
        let special_max = special.keys().map(|k| k.len()).max().unwrap_or(0);
        let re = fancy_regex::Regex::new(PAT).map_err(|e| anyhow!("pattern: {e}"))?;
        Ok(Q4Tok { ranks, bytes, special, special_max, re, n_base })
    }

    pub fn special_id(&self, s: &str) -> Option<u32> {
        self.special.get(s).copied()
    }

    /// The bytes of token `id`.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// `tokenize_segment(text, allow_special)`: tiktoken `encode(text, allowed_special="all")` or
    /// `encode(text, disallowed_special=())`.
    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !allow_special {
            self.encode_ordinary(text, &mut out);
            return out;
        }
        let mut start = 0;
        while start < text.len() {
            match self.next_special(text, start) {
                Some((at, len, id)) => {
                    self.encode_ordinary(&text[start..at], &mut out);
                    out.push(id);
                    start = at + len;
                }
                None => {
                    self.encode_ordinary(&text[start..], &mut out);
                    break;
                }
            }
        }
        out
    }

    /// The leftmost special token in `text[from..]`: (byte offset, length, id). Every control token starts with `<`,
    /// ends with `>` and holds no other `>`, and none is a prefix of another, so the first `<` where one matches decides.
    fn next_special(&self, text: &str, from: usize) -> Option<(usize, usize, u32)> {
        let b = text.as_bytes();
        let mut i = from;
        while let Some(p) = b[i..].iter().position(|&c| c == b'<') {
            let at = i + p;
            if let Some(end) = b[at..].iter().take(self.special_max).position(|&c| c == b'>') {
                if let Some(cand) = text.get(at..at + end + 1) {
                    if let Some(&id) = self.special.get(cand) {
                        return Some((at, cand.len(), id));
                    }
                }
            }
            i = at + 1;
        }
        None
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        for m in self.re.find_iter(text) {
            let piece = match m {
                Ok(m) => m.as_str().as_bytes(),
                // fancy-regex gave up (backtrack limit): tiktoken would raise; stop here
                Err(e) => {
                    tracing::warn!("qwen4 tokenizer: pattern error {e}; the rest of a segment is not tokenized");
                    break;
                }
            };
            match self.ranks.get(piece) {
                Some(&t) => out.push(t),
                None => self.byte_pair_encode(piece, out),
            }
        }
    }

    /// tiktoken `byte_pair_encode` (the merge loop of `_byte_pair_merge`, leftmost lowest rank first).
    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.len() == 1 {
            out.push(self.ranks[piece]);
            return;
        }
        let rank = |a: usize, b: usize| -> u32 { self.ranks.get(&piece[a..b]).copied().unwrap_or(u32::MAX) };
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min = (u32::MAX, usize::MAX);
        for i in 0..piece.len() - 1 {
            let r = rank(i, i + 2);
            if r < min.0 {
                min = (r, i);
            }
            parts.push((i, r));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));
        let get = |parts: &Vec<(usize, u32)>, i: usize| -> u32 { if i + 3 < parts.len() { rank(parts[i].0, parts[i + 3].0) } else { u32::MAX } };
        while min.0 != u32::MAX {
            let i = min.1;
            if i > 0 {
                parts[i - 1].1 = get(&parts, i - 1);
            }
            parts[i].1 = get(&parts, i);
            parts.remove(i + 1);
            min = (u32::MAX, usize::MAX);
            for (j, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min.0 {
                    min = (r, j);
                }
            }
        }
        for w in parts.windows(2) {
            out.push(self.ranks[&piece[w[0].0..w[1].0]]);
        }
    }

    /// Lossless decode (UTF-8 replacement for invalid bytes), as tiktoken's `decode`.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &i in ids {
            b.extend_from_slice(self.token_bytes(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// One rendered chunk of the conversation (`EncodeSegment`): `special` = control tokens recognized.
#[derive(Clone, Debug, PartialEq)]
pub struct Seg {
    pub text: String,
    pub special: bool,
    /// a snapshot point follows this segment (crate::snapshots: the end of a leading system turn, a reply start)
    pub point: bool,
}

/// `Qwen4ChatEncoder.encode` options.
#[derive(Clone, Debug, Default)]
pub struct EncodeOpts {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    /// "xhigh" | "high" | "low" | "off"
    pub reasoning_effort: Option<String>,
    /// None = true
    pub preserve_thinking: Option<bool>,
}

/// The rendered prompt: ids, the text (the segments joined), the snapshot points (token counts) and the effective
/// reasoning effort.
#[derive(Clone, Debug)]
pub struct Rendered {
    pub ids: Vec<u32>,
    pub text: String,
    pub points: Vec<usize>,
    pub effort: String,
    pub segs: Vec<Seg>,
}

pub const EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

/// `THINKING_MAPPING`: (enable_thinking, reasoning_effort) -> the effective effort; Err for a conflict.
pub fn effective_effort(enable: Option<bool>, effort: Option<&str>) -> Result<&'static str, String> {
    let e = match effort {
        None => None,
        Some(e) => Some(*EFFORTS.iter().find(|x| **x == e).ok_or_else(|| format!("unsupported reasoning_effort value: {e:?}, expected one of xhigh, high, low, off"))?),
    };
    match (enable, e) {
        (None, None) | (Some(true), None) => Ok("high"),
        (None, Some(e)) => Ok(e),
        (Some(false), None) | (Some(false), Some("off")) => Ok("off"),
        (Some(true), Some(e)) if e != "off" => Ok(e),
        _ => Err(format!("conflicting thinking settings: enable_thinking={enable:?} reasoning_effort={effort:?}")),
    }
}

/// Python `str.isspace()` (`str.strip()` removes these): Unicode White_Space plus U+001C..U+001F.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `json.dumps(v, ensure_ascii=False)`
fn dumps(v: &Json) -> String {
    crate::pyjson::dumps(v, None)
}

fn as_text(v: &Json) -> String {
    match v {
        Json::String(s) => s.clone(),
        v => dumps(v),
    }
}

/// The Python encoder's `str(cid)` of a tool-call id
fn id_key(v: &Json) -> String {
    match v {
        Json::String(s) => s.clone(),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        v => v.to_string(),
    }
}

pub struct Encoder<'a> {
    pub tok: &'a Q4Tok,
}

const TOOLS_PROSE: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_PROSE2: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_EX: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

impl<'a> Encoder<'a> {
    pub fn new(tok: &'a Q4Tok) -> Self {
        Encoder { tok }
    }

    /// `encode` + tokenization. `messages` are OpenAI-format (crate::template::normalize_messages output is fine).
    pub fn render(&self, messages: &[Json], tools: Option<&[Json]>, o: &EncodeOpts) -> Result<Rendered, String> {
        let (segs, effort) = self.encode(messages, tools, o)?;
        let mut ids = Vec::new();
        let mut text = String::new();
        let mut points = Vec::new();
        for s in &segs {
            if !s.text.is_empty() {
                ids.extend(self.tok.encode_segment(&s.text, s.special));
                text.push_str(&s.text);
            }
            if s.point && points.last().is_none_or(|&p| p < ids.len()) {
                points.push(ids.len());
            }
        }
        Ok(Rendered { ids, text, points, effort: effort.to_string(), segs })
    }

    pub fn encode(&self, messages: &[Json], tools: Option<&[Json]>, o: &EncodeOpts) -> Result<(Vec<Seg>, &'static str), String> {
        let effort = effective_effort(o.enable_thinking, o.reasoning_effort.as_deref())?;
        let mut msgs = normalize(messages, o.preserve_thinking.unwrap_or(true))?;
        let tools_norm = normalize_tools(tools.unwrap_or(&[]))?;
        msgs.insert(0, serde_json::json!({"role": "system", "content": format!("Reasoning effort is set to {effort}.")}));
        // tools go into the leading system turn (always there: the effort instruction)
        let mut segs: Vec<Seg> = Vec::new();
        let mut leading_system = true;
        for (i, m) in msgs.iter().enumerate() {
            let role = m.get("role").and_then(Json::as_str).unwrap_or("");
            if role != "system" {
                leading_system = false;
            }
            match role {
                "system" => self.render_system(&mut segs, m, if i == 0 && !tools_norm.is_empty() { Some(&tools_norm) } else { None })?,
                "user" => render_turn(&mut segs, "user", m)?,
                "assistant" => self.render_assistant(&mut segs, m)?,
                "tool" => render_tool(&mut segs, m)?,
                r => return Err(format!("unsupported message role: {r:?}")),
            }
            if leading_system {
                if let Some(l) = segs.last_mut() {
                    l.point = true;
                }
            }
        }
        if o.add_generation_prompt {
            sp(&mut segs, &format!("{IM_START}assistant\n"));
            segs.last_mut().unwrap().point = true;
            sp(&mut segs, THINK_O);
            if effort == "off" {
                sp(&mut segs, THINK_C);
            }
        }
        Ok((segs, effort))
    }

    fn render_system(&self, segs: &mut Vec<Seg>, m: &Json, tools: Option<&[Json]>) -> Result<(), String> {
        sp(segs, &format!("{IM_START}system\n"));
        let mut content = Vec::new();
        render_content(&mut content, m.get("content"))?;
        let any_text = content.iter().any(|s| !s.text.is_empty());
        segs.extend(content);
        if let Some(tools) = tools {
            if any_text {
                sp(segs, "\n\n");
            }
            sp(segs, TOOLS_PROSE);
            for t in tools {
                dt(segs, &dumps(t));
                sp(segs, "\n");
            }
            sp(segs, TOOLS_PROSE2);
            sp(segs, &format!("{TOOL_CALL_O}\n"));
            dt(segs, TOOLS_EX);
            sp(segs, TOOL_CALL_C);
        }
        sp(segs, &format!("{IM_END}\n"));
        Ok(())
    }

    fn render_assistant(&self, segs: &mut Vec<Seg>, m: &Json) -> Result<(), String> {
        sp(segs, &format!("{IM_START}assistant\n"));
        // a reply start in the history: the turn that generated it ended its prompt here
        segs.last_mut().unwrap().point = true;
        let mut block = Vec::new();
        render_content(&mut block, m.get("content"))?;
        // canonicalize the outer whitespace of the content's data text (stop at the first media / control segment);
        // emptied segments stay (they render nothing)
        for s in block.iter_mut() {
            if s.text.is_empty() {
                continue;
            }
            if s.special {
                break;
            }
            s.text = s.text.trim_start_matches(py_space).to_string();
            if !s.text.is_empty() {
                break;
            }
        }
        for s in block.iter_mut().rev() {
            if s.text.is_empty() {
                continue;
            }
            if s.special {
                break;
            }
            s.text = s.text.trim_end_matches(py_space).to_string();
            if !s.text.is_empty() {
                break;
            }
        }
        sp(segs, THINK_O);
        let r = reasoning_text(m.get("reasoning_content"));
        dt(segs, r.trim_matches(py_space));
        sp(segs, THINK_C);
        segs.extend(block);
        if let Some(Json::Array(calls)) = m.get("tool_calls") {
            for tc in calls {
                tool_call_segs(segs, tc)?;
            }
        }
        sp(segs, IM_END);
        sp(segs, "\n");
        Ok(())
    }
}

fn sp(segs: &mut Vec<Seg>, text: &str) {
    if !text.is_empty() {
        segs.push(Seg { text: text.to_string(), special: true, point: false });
    }
}

fn dt(segs: &mut Vec<Seg>, text: &str) {
    if !text.is_empty() {
        segs.push(Seg { text: text.to_string(), special: false, point: false });
    }
}

fn render_turn(segs: &mut Vec<Seg>, role: &str, m: &Json) -> Result<(), String> {
    sp(segs, &format!("{IM_START}{role}\n"));
    render_content(segs, m.get("content"))?;
    sp(segs, &format!("{IM_END}\n"));
    Ok(())
}

fn render_tool(segs: &mut Vec<Seg>, m: &Json) -> Result<(), String> {
    sp(segs, &format!("{IM_START}tool\n"));
    render_content(segs, m.get("content"))?;
    sp(segs, &format!("\n{IM_END}\n"));
    Ok(())
}

fn render_content(segs: &mut Vec<Seg>, content: Option<&Json>) -> Result<(), String> {
    match content {
        None | Some(Json::Null) => {}
        Some(Json::String(s)) => dt(segs, s),
        Some(Json::Array(parts)) => {
            for p in parts {
                if let Json::String(s) = p {
                    dt(segs, s);
                    continue;
                }
                match p.get("type").and_then(Json::as_str) {
                    Some("text") => dt(segs, p.get("text").and_then(Json::as_str).unwrap_or("")),
                    Some("image" | "image_url") => sp(segs, "<|vision_start|><|image_pad|><|vision_end|>"),
                    Some("video" | "video_url") => sp(segs, "<|vision_start|><|video_pad|><|vision_end|>"),
                    Some("audio" | "audio_url") => sp(segs, "<|audio_start|><|audio_pad|><|audio_end|>"),
                    t => return Err(format!("unsupported content part type: {t:?}")),
                }
            }
        }
        Some(v) => dt(segs, &as_text(v)),
    }
    Ok(())
}

fn reasoning_text(r: Option<&Json>) -> String {
    match r {
        None | Some(Json::Null) => String::new(),
        Some(Json::String(s)) => s.clone(),
        Some(Json::Array(parts)) => parts
            .iter()
            .map(|p| match p {
                Json::String(s) => s.clone(),
                Json::Object(o) if matches!(o.get("type"), None | Some(Json::Null)) || o.get("type").and_then(Json::as_str) == Some("text") => {
                    o.get("text").and_then(Json::as_str).unwrap_or("").to_string()
                }
                v => as_text(v),
            })
            .collect(),
        Some(v) => as_text(v),
    }
}

/// `_normalize_arguments`: ordered (key, value) pairs.
fn arguments(a: Option<&Json>) -> Result<Vec<(String, Json)>, String> {
    match a {
        None | Some(Json::Null) => Ok(vec![]),
        Some(Json::String(s)) => {
            let s = s.trim_matches(py_space);
            if s.is_empty() {
                return Ok(vec![]);
            }
            let v: Json = serde_json::from_str(s).map_err(|_| format!("tool arguments not valid JSON: {s:?}"))?;
            match v {
                Json::Object(_) | Json::Array(_) => arguments(Some(&v)),
                v => Err(format!("unsupported arguments type: {v}")),
            }
        }
        Some(Json::Object(o)) => Ok(o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Some(Json::Array(items)) => {
            let mut out = vec![];
            for it in items {
                match it {
                    Json::Object(o) => out.extend(o.iter().map(|(k, v)| (k.clone(), v.clone()))),
                    v => return Err(format!("list argument element must be dict, got {v}")),
                }
            }
            Ok(out)
        }
        Some(v) => Err(format!("unsupported arguments type: {v}")),
    }
}

fn tool_call_segs(segs: &mut Vec<Seg>, tc: &Json) -> Result<(), String> {
    let (name, args) = match tc.get("function") {
        Some(f @ Json::Object(_)) => (f.get("name"), f.get("arguments")),
        _ => (tc.get("name"), tc.get("arguments")),
    };
    let name = name.and_then(Json::as_str).unwrap_or("");
    let mut body = format!("<function={name}>\n");
    for (k, v) in arguments(args)? {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    sp(segs, &format!("{TOOL_CALL_O}\n"));
    dt(segs, &body);
    sp(segs, TOOL_CALL_C);
    Ok(())
}

/// `_normalize_tools`
fn normalize_tools(tools: &[Json]) -> Result<Vec<Json>, String> {
    let mut out = vec![];
    for t in tools {
        let Json::Object(o) = t else { return Err(format!("unsupported tool spec: {t}")) };
        if o.get("type").and_then(Json::as_str) == Some("function") && o.contains_key("function") {
            out.push(t.clone());
        } else if let Some(f) = o.get("function") {
            out.push(serde_json::json!({"type": "function", "function": f}));
        } else {
            out.push(serde_json::json!({"type": "function", "function": t}));
        }
    }
    Ok(out)
}

/// `normalize_messages`: developer -> system, `reasoning` -> `reasoning_content`, earlier reasoning dropped when
/// `preserve_thinking` is false, tool results reordered to the order of the calls.
fn normalize(messages: &[Json], preserve_thinking: bool) -> Result<Vec<Json>, String> {
    let mut msgs: Vec<Json> = Vec::with_capacity(messages.len());
    for m in messages {
        let Json::Object(o) = m else { return Err("a message must be an object".into()) };
        let mut o = o.clone();
        if o.get("role").and_then(Json::as_str) == Some("developer") {
            o.insert("role".into(), Json::String("system".into()));
        }
        match o.get("role").and_then(Json::as_str) {
            Some("system" | "user" | "assistant" | "tool") => {}
            r => return Err(format!("unsupported message role: {r:?}, expected system, user, assistant, tool")),
        }
        if !o.contains_key("reasoning_content") {
            if let Some(r) = o.remove("reasoning") {
                o.insert("reasoning_content".into(), r);
            }
        }
        msgs.push(Json::Object(o));
    }
    if !preserve_thinking {
        if let Some(last_user) = msgs.iter().rposition(|m| m.get("role").and_then(Json::as_str) == Some("user")) {
            for m in msgs[..last_user].iter_mut() {
                if m.get("role").and_then(Json::as_str) == Some("assistant") {
                    m["reasoning_content"] = Json::Array(vec![]);
                }
            }
        }
    }
    Ok(reorder_tool_results(msgs))
}

fn reorder_tool_results(messages: Vec<Json>) -> Vec<Json> {
    let mut out = Vec::with_capacity(messages.len());
    let mut index: HashMap<String, (usize, Option<Json>)> = HashMap::new();
    let mut i = 0;
    let n = messages.len();
    while i < n {
        let role = messages[i].get("role").and_then(Json::as_str).unwrap_or("");
        if role == "assistant" {
            index.clear();
            if let Some(Json::Array(calls)) = messages[i].get("tool_calls") {
                for (p, c) in calls.iter().enumerate() {
                    let Json::Object(c) = c else { continue };
                    let Some(id) = c.get("id").filter(|v| !v.is_null()) else { continue };
                    let name = match c.get("function") {
                        Some(Json::Object(f)) => f.get("name").cloned(),
                        _ => c.get("name").cloned(),
                    };
                    index.entry(id_key(id)).or_insert((p + 1, name));
                }
            }
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if role != "tool" {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, Json, Option<Json>)> = vec![];
        let mut unresolved = false;
        let mut off = 0;
        while i < n && messages[i].get("role").and_then(Json::as_str) == Some("tool") {
            let tm = &messages[i];
            let cid = tm.get("tool_call_id").or_else(|| tm.get("id")).filter(|v| !v.is_null());
            match cid.and_then(|c| index.get(&id_key(c))) {
                Some((p, name)) => run.push((Some(*p), off, tm.clone(), name.clone())),
                None => {
                    unresolved = true;
                    run.push((None, off, tm.clone(), None));
                }
            }
            off += 1;
            i += 1;
        }
        if unresolved {
            out.extend(run.into_iter().map(|r| r.2));
        } else {
            run.sort_by_key(|r| (r.0, r.1));
            for (_, _, mut tm, name) in run {
                if let Some(name) = name {
                    if let Json::Object(o) = &mut tm {
                        o.insert("tool".into(), name.clone());
                        if o.contains_key("name") {
                            o.insert("name".into(), name);
                        }
                    }
                }
                out.push(tm);
            }
        }
    }
    out
}

/// The server side of the Qwen4 protocol: the tokenizer and the request -> encoder options mapping.
pub struct Q4Chat {
    pub tok: Q4Tok,
}

impl Q4Chat {
    /// Some when `dir` holds Qwen4's own tokenizer: `tiktoken.model` and a `tokenizer_config.json` whose class is
    /// `Qwen4Tokenizer`. FE_Q4_JINJA=1: None (the compat Jinja template renders the prompt).
    pub fn from_dir(dir: &Path) -> Result<Option<Q4Chat>> {
        if std::env::var("FE_Q4_JINJA").is_ok_and(|v| v == "1") {
            return Ok(None);
        }
        let cfg: Json = match std::fs::read_to_string(dir.join("tokenizer_config.json")) {
            Ok(s) => serde_json::from_str(&s).unwrap_or(Json::Null),
            Err(_) => return Ok(None),
        };
        if cfg.get("tokenizer_class").and_then(Json::as_str) != Some("Qwen4Tokenizer") || !dir.join("tiktoken.model").exists() {
            return Ok(None);
        }
        Ok(Some(Q4Chat { tok: Q4Tok::from_dir(dir)? }))
    }

    pub fn render(&self, messages: &[Json], tools: Option<&[Json]>, o: &EncodeOpts) -> Result<Rendered, String> {
        Encoder::new(&self.tok).render(messages, tools, o)
    }

    /// Ids of `text` as message data (no control tokens).
    pub fn data_ids(&self, text: &str) -> Vec<u32> {
        self.tok.encode_segment(text, false)
    }

    /// Ids of `text` as protocol scaffolding (control tokens recognized).
    pub fn proto_ids(&self, text: &str) -> Vec<u32> {
        self.tok.encode_segment(text, true)
    }
}

/// An OpenAI `reasoning_effort` onto Qwen4's four levels: none -> off, minimal / low -> low, medium / high -> high,
/// xhigh / max -> xhigh.
pub fn map_openai_effort(e: &str) -> Option<&'static str> {
    Some(match e.trim().to_ascii_lowercase().as_str() {
        "none" | "off" => "off",
        "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" | "maximum" => "xhigh",
        _ => return None,
    })
}

/// Encoder options from a request: `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`,
/// `preserve_thinking`), the request's own `enable_thinking` / `reasoning_effort`, the server default. A thinking-off
/// switch beats an effort (no 400 for `enable_thinking: false` + an effort); an unknown effort is a 400.
pub fn request_opts(kwargs: &Map<String, Json>, req_enable: Option<bool>, req_effort: Option<&str>, default_effort: Option<&str>,
    add_generation_prompt: bool) -> Result<EncodeOpts, String> {
    let enable = match kwargs.get("enable_thinking") {
        Some(Json::Bool(b)) => Some(*b),
        Some(Json::Null) | None => req_enable,
        Some(v) => return Err(format!("unsupported enable_thinking value: {v}, expected true, false or null")),
    };
    let bad = |e: &str| format!("unsupported reasoning_effort value: {e:?}, expected one of xhigh, high, low, off (or none, minimal, medium, max)");
    let effort = match kwargs.get("reasoning_effort") {
        Some(Json::String(s)) => Some(map_openai_effort(s).ok_or_else(|| bad(s))?),
        Some(Json::Null) | None => match req_effort {
            Some(e) => Some(map_openai_effort(e).ok_or_else(|| bad(e))?),
            None => default_effort.and_then(map_openai_effort),
        },
        Some(v) => return Err(bad(&v.to_string())),
    };
    let (enable, effort) = match (enable, effort) {
        (Some(false), _) => (Some(false), None),
        (Some(true), Some("off")) => (Some(true), None),
        x => x,
    };
    let preserve = match kwargs.get("preserve_thinking") {
        Some(Json::Bool(b)) => Some(*b),
        _ => None,
    };
    Ok(EncodeOpts { add_generation_prompt, enable_thinking: enable, reasoning_effort: effort.map(str::to_string), preserve_thinking: preserve })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub fn dir() -> Option<std::path::PathBuf> {
        let d = std::path::PathBuf::from(std::env::var("Q4_TOK_DIR").unwrap_or_else(|_| "/var/tmp/models/Qwen4-35B-A3B-NVFP4".into()));
        d.join("tiktoken.model").exists().then_some(d)
    }

    #[test]
    fn base64() {
        assert_eq!(b64_decode("IQ==").unwrap(), b"!");
        assert_eq!(b64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(b64_decode("aGVs").unwrap(), b"hel");
    }

    #[test]
    fn effort_mapping() {
        assert_eq!(effective_effort(None, None), Ok("high"));
        assert_eq!(effective_effort(Some(false), None), Ok("off"));
        assert_eq!(effective_effort(Some(true), Some("low")), Ok("low"));
        assert!(effective_effort(Some(false), Some("high")).is_err());
        assert!(effective_effort(Some(true), Some("off")).is_err());
        let o = request_opts(&Map::new(), Some(false), Some("high"), None, true).unwrap();
        assert_eq!((o.enable_thinking, o.reasoning_effort.as_deref()), (Some(false), None));
        let o = request_opts(&Map::new(), None, Some("medium"), None, true).unwrap();
        assert_eq!(o.reasoning_effort.as_deref(), Some("high"));
        assert!(request_opts(&Map::new(), None, Some("bogus"), None, true).is_err());
    }

    /// The README's example: `<think>` inside a user message is ordinary text; the reply opens a think block.
    #[test]
    fn model_card_example() {
        let Some(d) = dir() else { return };
        let c = Q4Chat::from_dir(&d).unwrap().unwrap();
        let r = c.render(&[json!({"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"})], None,
            &EncodeOpts { add_generation_prompt: true, reasoning_effort: Some("high".into()), ..Default::default() }).unwrap();
        let want = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562,
            1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068];
        assert_eq!(r.ids, want);
        // points: the end of the (effort) system turn, the reply start
        assert_eq!(r.points, vec![13, 35]);
    }

    /// The reference encoder's ids (tools/qwen4_encoder_ref.py over encoding_qwen4.py + tiktoken) for 24 conversations:
    /// tools, agent history with reordered tool results, thinking off / efforts, unicode, whitespace, long text.
    #[test]
    fn encoder_matches_reference() {
        let Some(d) = dir() else { return };
        let c = Q4Chat::from_dir(&d).unwrap().unwrap();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/qwen4-encoder-cases.json");
        let cases: Vec<Json> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert!(cases.len() >= 20);
        let mut bad = vec![];
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let msgs = case["messages"].as_array().unwrap();
            let tools = case["tools"].as_array().map(|t| t.as_slice());
            let o = &case["opts"];
            let opts = EncodeOpts {
                add_generation_prompt: o["add_generation_prompt"].as_bool().unwrap_or(true),
                enable_thinking: o.get("enable_thinking").and_then(Json::as_bool),
                reasoning_effort: o.get("reasoning_effort").and_then(Json::as_str).map(str::to_string),
                preserve_thinking: o.get("preserve_thinking").and_then(Json::as_bool),
            };
            let want: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            // the server's normalization first (arguments strings -> objects etc.), as prepare_chat does
            let norm = crate::template::normalize_messages(msgs).unwrap();
            let got = c.render(&norm, tools, &opts).unwrap();
            // (a bare string inside a content list is not OpenAI format: the server's normalization replaces it)
            let bare = msgs.iter().any(|m| m["content"].as_array().is_some_and(|p| p.iter().any(Json::is_string)));
            if got.ids != want && !bare {
                let at = got.ids.iter().zip(&want).take_while(|(a, b)| a == b).count();
                eprintln!("{name}: first difference at {at} (got {} ids, want {}): got {:?} want {:?} | text {:?}", got.ids.len(), want.len(),
                    &got.ids[at..(at + 6).min(got.ids.len())], &want[at..(at + 6).min(want.len())], c.tok.decode(&want[at.saturating_sub(8)..(at + 6).min(want.len())]));
                bad.push(name.to_string());
            }
            // the raw messages (no server normalization) too
            let raw = c.render(msgs, tools, &opts).unwrap();
            if raw.ids != want {
                bad.push(format!("{name} (raw)"));
            }
        }
        assert!(bad.is_empty(), "differ: {bad:?}");
    }

    /// Every base token's bytes in tokenizer-compat/tokenizer.json (the streaming decoder's table) equal tiktoken's.
    #[test]
    fn compat_byte_table_matches_tiktoken() {
        let Some(d) = dir() else { return };
        let compat = d.join("tokenizer-compat");
        if !compat.join("tokenizer.json").exists() {
            return;
        }
        let q = Q4Tok::from_dir(&d).unwrap();
        let t = crate::tokenizer::Tok::from_dir(&compat).unwrap();
        let mut bad = 0;
        for id in 0..VOCAB as u32 {
            let a = q.token_bytes(id);
            let b = t.token_bytes(id, false).unwrap_or(&[]);
            // reserved slots the compat file does not list decode to nothing there
            if id as usize >= q.n_base && b.is_empty() {
                continue;
            }
            if a != b {
                bad += 1;
                if bad < 5 {
                    eprintln!("id {id}: tiktoken {a:?} compat {b:?}");
                }
            }
        }
        assert_eq!(bad, 0);
    }
}
