#!/usr/bin/env python3
"""Reference ids of Qwen4's own chat encoder (encoding_qwen4.py + tiktoken) for a fixed set of conversations.

Writes crates/fe-server/tests/data/qwen4-encoder-cases.json: [{name, messages, tools, opts, ids}], which the Rust
test fe_server::qwen4::tests::encoder_matches_reference renders and compares token for token.

Run in a venv with tiktoken (not on the Mac):
  python3 tools/qwen4_encoder_ref.py /var/tmp/models/Qwen4-35B-A3B-NVFP4 crates/fe-server/tests/data/qwen4-encoder-cases.json
"""
import json
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

repo, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
import encoding_qwen4 as E  # noqa: E402

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+|\s+(?!\S)|\s+")


class Tok:
    def __init__(self, repo):
        ranks = load_tiktoken_bpe(f"{repo}/tiktoken.model")
        cfg = json.load(open(f"{repo}/tokenizer_config.json"))
        known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
        n = len(ranks)
        specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, n + 276)}
        self.enc = tiktoken.Encoding(name="q4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def decode(self, ids, **kw):
        return self.enc.decode(ids if isinstance(ids, list) else [ids])


tok = Tok(repo)
enc = E.Qwen4ChatEncoder(tok)

weather = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city. Ünïcode — “quotes”.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                                          "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
bash = {"type": "function", "function": {"name": "bash", "description": "Run a shell command", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}}
bare = {"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}

code = "def f(x):\n    return x  # <think> </think> <tool_call> <|im_end|>\n\n\n\tif a<b>c: pass\r\n"
uni = "日本語のテキスト، عربي, emoji 🦀🦀, combining é and NFC é, ZWJ 👩‍💻,  nbsp　ideographic\x1c\x1f"
cases = []


def add(name, messages, tools=None, **opts):
    opts.setdefault("add_generation_prompt", True)
    ids = enc.render_tokens(messages, tools, **opts)
    cases.append({"name": name, "messages": messages, "tools": tools, "opts": opts, "ids": ids})


add("plain", [{"role": "user", "content": "Hello there!"}])
add("think_off", [{"role": "user", "content": "Hi"}], enable_thinking=False)
for e in ["xhigh", "high", "low", "off"]:
    add(f"effort_{e}", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], reasoning_effort=e)
add("enable_true_low", [{"role": "user", "content": "x"}], enable_thinking=True, reasoning_effort="low")
add("code_and_markup", [{"role": "user", "content": code}])
add("unicode", [{"role": "system", "content": uni}, {"role": "user", "content": uni + "  \n\n  "}])
add("whitespace_runs", [{"role": "user", "content": "a  b   c\n\n\n  d\t\t e      \n"}, ])
add("tools_no_system", [{"role": "user", "content": "Weather in Oslo?"}], [weather, bash, bare])
add("tools_with_system", [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "Weather in Oslo?"}], [weather])
add("tools_empty_system", [{"role": "system", "content": ""}, {"role": "user", "content": "q"}], [weather])
hist = [
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": "List files then check weather."},
    {"role": "assistant", "content": "  I will call two tools.\n\n", "reasoning_content": "\n  Need ls and weather.  \n",
     "tool_calls": [
         {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\", \"days\": 3}"}},
         {"id": "call_a", "type": "function", "function": {"name": "bash", "arguments": {"command": "ls -la /tmp", "timeout": 2.5}}},
     ]},
    {"role": "tool", "tool_call_id": "call_a", "content": "total 0\ndrwx  .\n"},
    {"role": "tool", "tool_call_id": "call_b", "content": "{\"temp\": -3.5, \"sky\": \"snow\"}"},
    {"role": "assistant", "content": "Done: files listed, it snows.", "reasoning": "summarize"},
    {"role": "user", "content": "Thanks. Now with no tools."},
]
add("agent_history", hist, [weather, bash])
add("agent_history_no_preserve", hist, [weather, bash], preserve_thinking=False)
add("agent_history_think_off", hist, [weather, bash], enable_thinking=False)
add("tool_unmatched_ids", [
    {"role": "user", "content": "go"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "x1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "zz", "content": "second"},
    {"role": "tool", "tool_call_id": "x1", "content": "first"},
], [bash])
add("args_types", [
    {"role": "user", "content": "go"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments":
        "{\"s\": \"str  \\n with newline\", \"i\": 7, \"f\": 1e-05, \"b\": true, \"n\": null, \"l\": [1, \"two\", 3.0], \"o\": {\"k\": \"ü\"}}"}}]},
    {"role": "tool", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]},
])
add("content_parts", [{"role": "user", "content": [{"type": "text", "text": "first "}, "raw string part", {"type": "text", "text": " third"}]}])
add("developer_role", [{"role": "developer", "content": "Dev rules."}, {"role": "user", "content": "hi"}])
add("no_gen_prompt", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], add_generation_prompt=False)
add("assistant_ws_only", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "   \n  "}, {"role": "user", "content": "b"}])
long_text = " ".join(f"word{i} {'x' * (i % 13)} {i * 7919 % 1000}" for i in range(3000))
add("long", [{"role": "user", "content": long_text}])
add("long_letters", [{"role": "user", "content": "a" * 5000 + "B" * 300 + "\n" * 50 + " " * 70}])

json.dump(cases, open(out, "w"), ensure_ascii=False)
print(f"{len(cases)} cases, {sum(len(c['ids']) for c in cases)} ids -> {out}")
