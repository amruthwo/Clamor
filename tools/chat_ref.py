#!/usr/bin/env python3
"""Render a model's chat template the way Hugging Face's apply_chat_template does, for tests.

Usage: chat_ref.py HF_REPO CONVERSATIONS.json OUT.json

Fetches tokenizer_config.json from the Hub, renders each conversation with jinja2
(ImmutableSandboxedEnvironment, trim_blocks, lstrip_blocks, raise_exception, strftime_now,
add_generation_prompt=True) and writes {template, bos_token, eos_token, rendered: [...]}.
"""
import json, sys
from datetime import datetime
from huggingface_hub import hf_hub_download
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

repo, convs_path, out_path = sys.argv[1:4]
# "owner/name/folder": the files are in a folder (Qwen4 keeps its Jinja template in tokenizer-compat/).
repo, _, sub = repo.partition("/")[0] + "/" + repo.split("/")[1], None, "/".join(repo.split("/")[2:]) or None
hf_hub_download = (lambda f, sub=sub: lambda r, n: f(r, n, subfolder=sub))(hf_hub_download)
cfg = json.load(open(hf_hub_download(repo, "tokenizer_config.json"), encoding="utf-8"))
# Newer repos (Qwen3.6) keep the template in its own file, which transformers reads when the
# config has none.
template = cfg.get("chat_template") or open(hf_hub_download(repo, "chat_template.jinja"), encoding="utf-8").read()
if isinstance(template, list):  # some repos store named templates
    template = next(t["template"] for t in template if t["name"] == "default")
def tok_str(t):
    return t["content"] if isinstance(t, dict) else (t or "")
bos, eos = tok_str(cfg.get("bos_token")), tok_str(cfg.get("eos_token"))

def raise_exception(msg):
    raise Exception(msg)
class AssistantTracker(Extension):
    """transformers' {% generation %} block: marks assistant text for training; renders its body."""
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)
    def _render(self, caller):
        return caller()
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[AssistantTracker])
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = lambda f: datetime.now().strftime(f)
# Hugging Face's own tojson (transformers.utils.chat_template_utils): json.dumps, non-ASCII kept.
def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.filters["tojson"] = tojson
t = env.from_string(template)
# Each conversation is a list of messages, or {"messages": [...], "tools": [...]}.
def render(c):
    if isinstance(c, dict):
        return t.render(messages=c["messages"], tools=c.get("tools"), add_generation_prompt=True, bos_token=bos, eos_token=eos)
    return t.render(messages=c, add_generation_prompt=True, bos_token=bos, eos_token=eos)
rendered = [render(c) for c in json.load(open(convs_path, encoding="utf-8"))]
json.dump({"template": template, "bos_token": bos, "eos_token": eos, "rendered": rendered}, open(out_path, "w", encoding="utf-8"))
print(f"{repo}: rendered {len(rendered)} conversations")
