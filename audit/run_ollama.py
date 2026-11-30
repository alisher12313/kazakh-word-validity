#!/usr/bin/env python3
"""Pilot 3 generation: every prompt x every seed x every model through a local Ollama server.

  python audit/run_ollama.py --models qwen2.5:1.5b qwen2.5:7b --seeds 1 2 3 --out audit/outputs

Sampling: temperature 0.7, top-p 0.9, at most 32 new tokens; all other options are Ollama's
defaults (recorded in models.json). One raw JSON line per generation is appended to
<out>/generations.jsonl; finished (model, prompt, seed) triples are skipped on restart.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
OPTIONS = {"temperature": 0.7, "top_p": 0.9, "num_predict": 32}


def call(host: str, path: str, payload: dict | None = None, timeout: int = 600) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(host + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:1.5b", "qwen2.5:7b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    prompts = [json.loads(l) for l in open(args.out / "prompts.jsonl", encoding="utf-8")]
    gen_path = args.out / "generations.jsonl"
    done = set()
    if gen_path.exists():
        for l in open(gen_path, encoding="utf-8"):
            g = json.loads(l)
            done.add((g["model"], g["prompt_id"], g["seed"]))

    tags = {m["name"]: m for m in call(args.host, "/api/tags")["models"]}
    meta = dict(ollama_version=call(args.host, "/api/version")["version"], options=OPTIONS, seeds=args.seeds,
                models={})
    for model in args.models:
        show = call(args.host, "/api/show", {"model": model})
        meta["models"][model] = dict(digest=tags[model]["digest"], size=tags[model]["size"],
                                     details=show.get("details"), parameters=show.get("parameters"),
                                     template=show.get("template"), system=show.get("system"))
    (args.out / "models.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(gen_path, "a", encoding="utf-8", newline="\n") as fh:
        for model in args.models:
            t0, n = time.time(), 0
            for seed in args.seeds:
                for p in prompts:
                    if (model, p["prompt_id"], seed) in done:
                        continue
                    r = call(args.host, "/api/chat", {
                        "model": model, "stream": False, "keep_alive": "30m",
                        "messages": [{"role": "user", "content": p["prompt"]}],
                        "options": {**OPTIONS, "seed": seed}})
                    fh.write(json.dumps(dict(
                        model=model, digest=meta["models"][model]["digest"], prompt_id=p["prompt_id"], seed=seed,
                        response=r["message"]["content"], done_reason=r.get("done_reason"),
                        eval_count=r.get("eval_count"), prompt_eval_count=r.get("prompt_eval_count"),
                        total_duration_ns=r.get("total_duration"), created_at=r.get("created_at")),
                        ensure_ascii=False) + "\n")
                    fh.flush()
                    n += 1
                    if n % 100 == 0:
                        print(f"{model}: {n} generations, {time.time() - t0:.0f}s", flush=True)
            print(f"{model}: done ({n} new) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
