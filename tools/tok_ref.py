#!/usr/bin/env python3
"""Reference tokenization with Hugging Face `tokenizers`, for the Rust tokenizer tests.

Usage: tok_ref.py HF_REPO_OR_TOKENIZER_JSON CORPUS.json OUT.json [--tekken MISTRAL_REPO]

--tekken: Mistral's tokenizers are authored as tekken.json (tiktoken style, read by mistral_common);
converted tokenizer.json files (unsloth's, for example) carry the vocabulary but swap in Llama 3's
splitting pattern. With --tekken the splitting pattern is the one MISTRAL_REPO's tekken.json declares
(and whole words are looked up before merging, as tiktoken does), the BPE is still Hugging Face's.

Writes the vocabulary (by id), merges ("left right", in rank order), token types (llama.cpp's
GGUF convention: special added tokens are CONTROL=3, other added tokens USER_DEFINED=4,
the rest NORMAL=1) and, for every corpus string, the ids with special tokens recognised
("special") and with special tokens treated as plain text ("plain").
"""
import json, os, sys
from tokenizers import Tokenizer

src, corpus_path, out_path = sys.argv[1:4]
if os.path.exists(src):
    tk = Tokenizer.from_file(src)
elif src.count("/") > 1:  # "owner/name/folder": tokenizer.json in a folder (Qwen4's tokenizer-compat/)
    from huggingface_hub import hf_hub_download
    owner, name, sub = src.split("/", 2)
    tk = Tokenizer.from_file(hf_hub_download(f"{owner}/{name}", "tokenizer.json", subfolder=sub))
else:
    tk = Tokenizer.from_pretrained(src)
if "--tekken" in sys.argv:
    from huggingface_hub import hf_hub_download
    from tokenizers import Regex, pre_tokenizers
    cfg = json.load(open(hf_hub_download(sys.argv[sys.argv.index("--tekken") + 1], "tekken.json"), encoding="utf-8"))["config"]
    split = pre_tokenizers.Split(Regex(cfg["pattern"]), behavior="isolated")
    if hasattr(pre_tokenizers, "ByteLevel"):
        tk.pre_tokenizer = pre_tokenizers.Sequence([split, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    else:
        # tokenizers 1.0: the byte-level step belongs to the BPE model ("byte_level").
        assert json.loads(tk.to_str())["model"].get("byte_level"), "expected a byte-level BPE model"
        tk.pre_tokenizer = split
spec = json.loads(tk.to_str())
vocab = spec["model"]["vocab"]
added = {a["id"]: a for a in spec["added_tokens"]}
n = max(max(vocab.values()), max(added, default=-1)) + 1
tokens = [""] * n
for t, i in vocab.items():
    tokens[i] = t
types = [1] * n
for i, a in added.items():
    tokens[i] = a["content"]
    types[i] = 3 if a["special"] else 4
merges = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]

corpus = json.load(open(corpus_path, encoding="utf-8"))
cases = []
if hasattr(tk, "compile"):
    # tokenizers 1.0: encoding moved to a compiled tokenizer, special-token handling per call.
    ctk = tk.compile()
    enc = lambda text, as_text: ctk.encode(text, add_special_tokens=False, encode_special_tokens=as_text).ids
    dec = ctk.decode
else:
    def enc(text, as_text):
        tk.encode_special_tokens = as_text
        return tk.encode(text, add_special_tokens=False).ids
    dec = tk.decode
for text in corpus:
    special = enc(text, False)
    plain = enc(text, True)
    # Hugging Face's own decoding of the plain ids: what a round trip can give back at best (a
    # vocabulary without a token for a character drops it: Hunyuan's has no "\r").
    cases.append({"text": text, "special": special, "plain": plain, "decoded": dec(plain, skip_special_tokens=False)})
json.dump({"tokens": tokens, "merges": merges, "types": types, "cases": cases}, open(out_path, "w", encoding="utf-8"))
print(f"{src}: {n} tokens, {len(merges)} merges, {len(cases)} cases")
