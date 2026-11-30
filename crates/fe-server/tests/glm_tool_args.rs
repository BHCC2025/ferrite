//! GLM tool calls through the API (in process, mock engine with a fixed raw reply, the GLM-5.3 tokenizer and template): a string
//! argument comes back byte for byte (leading indentation, inner and trailing newlines), and the next turn renders the reply as the
//! model wrote it, so the prompt cache keeps it. Needs a GLM model folder's tokenizer and template (FE_GLM_DIR); skipped without one.
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use fe_server::mock::{MockConfig, MockEngine};
use fe_server::server::{AppState, GenDefaults, ServerConfig, router};
use fe_server::template::{ChatTemplate, normalize_messages};
use fe_server::tokenizer::Tok;
use http_body_util::BodyExt;
use serde_json::{Map, Value as Json, json};
use tower::ServiceExt;

const CONTENT: &str = "    def f():\n        return 1\n\n";
const REASONING: &str = "The user wants a file.";
const TEXT: &str = "Writing it.";

fn glm_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var("FE_GLM_DIR").ok()?);
    let ok = d.join("tokenizer.json").exists() && std::fs::read_to_string(d.join("chat_template.jinja")).is_ok_and(|t| t.contains("<arg_key>"));
    if !ok {
        eprintln!("skipped: no GLM model folder (set FE_GLM_DIR)");
    }
    ok.then_some(d)
}

fn raw_reply() -> String {
    format!("{REASONING}</think>{TEXT}<tool_call>write<arg_key>content</arg_key><arg_value>{CONTENT}</arg_value><arg_key>path</arg_key><arg_value>a.py</arg_value></tool_call>")
}

fn tools() -> Json {
    json!([{"type": "function", "function": {"name": "write", "description": "Write a file", "parameters": {"type": "object",
        "properties": {"content": {"type": "string"}, "path": {"type": "string"}}, "required": ["content", "path"]}}}])
}

fn state(dir: &std::path::Path) -> Arc<AppState> {
    let tok = Arc::new(Tok::from_dir(dir).unwrap());
    let template = Arc::new(ChatTemplate::from_dir(dir).unwrap());
    let mut defaults = GenDefaults::from_dir(dir, &tok);
    defaults.apply_template(&template);
    let engine = Arc::new(MockEngine::new(tok.clone(), MockConfig { delay: Duration::ZERO, reply: Some(raw_reply()), ..Default::default() }));
    let cfg = ServerConfig { model_id: "glm-5.3".into(), max_concurrent: 1, max_context: 131_072, defaults };
    AppState::new(engine, tok, template, cfg)
}

async fn post(s: &Arc<AppState>, body: Json) -> Vec<u8> {
    let req = Request::builder().method("POST").uri("/v1/chat/completions").header("content-type", "application/json")
        .body(Body::from(body.to_string())).unwrap();
    let resp = router(s.clone()).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    resp.into_body().collect().await.unwrap().to_bytes().to_vec()
}

fn messages() -> Json {
    json!([{"role": "user", "content": "Write a.py with a function f."}])
}

#[tokio::test]
async fn glm_string_argument_is_byte_exact_non_stream() {
    let Some(dir) = glm_dir() else { return };
    let s = state(&dir);
    let v: Json = serde_json::from_slice(&post(&s, json!({"messages": messages(), "tools": tools(), "max_tokens": 400})).await).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
    let calls = m["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    let args: Json = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["content"].as_str().unwrap().as_bytes(), CONTENT.as_bytes());
    assert_eq!(args["path"], "a.py");
    assert_eq!(m["reasoning_content"], REASONING);
    assert_eq!(m["content"], TEXT);
}

#[tokio::test]
async fn glm_string_argument_is_byte_exact_stream() {
    let Some(dir) = glm_dir() else { return };
    let s = state(&dir);
    let bytes = post(&s, json!({"messages": messages(), "tools": tools(), "max_tokens": 400, "stream": true})).await;
    let mut args = String::new();
    for line in String::from_utf8(bytes).unwrap().lines() {
        let Some(d) = line.strip_prefix("data: ") else { continue };
        if d == "[DONE]" {
            continue;
        }
        let e: Json = serde_json::from_str(d).unwrap();
        for tc in e["choices"][0]["delta"]["tool_calls"].as_array().into_iter().flatten() {
            if let Some(a) = tc["function"]["arguments"].as_str() {
                args.push_str(a);
            }
        }
    }
    let a: Json = serde_json::from_str(&args).unwrap();
    assert_eq!(a["content"].as_str().unwrap().as_bytes(), CONTENT.as_bytes());
}

#[test]
fn glm_next_turn_renders_the_reply_as_written() {
    // the history the client sends back (reasoning_content, content, tool_calls as returned) renders the generated text exactly
    let Some(dir) = glm_dir() else { return };
    let t = ChatTemplate::from_dir(&dir).unwrap();
    let args = fe_server::pyjson::dumps(&json!({"content": CONTENT, "path": "a.py"}), None);
    let hist = json!([{"role": "user", "content": "Write a.py with a function f."},
        {"role": "assistant", "content": TEXT, "reasoning_content": REASONING,
         "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "write", "arguments": args}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]);
    let msgs = normalize_messages(hist.as_array().unwrap()).unwrap();
    let first = t.render(&msgs[..1], Some(tools().as_array().unwrap()), true, &Map::new()).unwrap();
    let next = t.render(&msgs, Some(tools().as_array().unwrap()), true, &Map::new()).unwrap();
    assert!(first.ends_with("<think>"), "generation prompt");
    let held = format!("{first}{}", raw_reply());
    assert!(next.starts_with(&held), "the next turn does not start with the prompt + the reply as generated");
}
