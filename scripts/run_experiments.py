"""Run baseline and mitigation experiments on the plausible-corruption task set.

Each (model, strategy, condition) gets its own generated config and output folder:
    evaluation/runs/<strategy>/<condition>/<model>/fc/<category>/...
Conditions:
    P0            fault-free version of each task
    P3_native     ToolMaze's original (detectable) corruption
    P3_plausible  our plausible value shift
All runs use the P0 system prompt so the agent is never told that faults exist.

Usage:
    python scripts/run_experiments.py --model google/gemma-4-26b-a4b-it
    python scripts/run_experiments.py --model openai/gpt-5.5 --strategies none --limit 2
"""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

BASE_CONFIG = "evaluation/configs/openai_eval_config_c1.yaml"
MANIFEST = "data/plausible_tasks/manifest.json"
GEN_DIR = "evaluation/configs/generated"
LOG = "evaluation/runs/run_log.jsonl"
CONDITIONS = {
    "P0": ("data/perturbed_tasks", "P0"),
    "P3_native": ("data/perturbed_tasks", "P3"),
    "P3_plausible": ("data/plausible_tasks", "P3"),
}

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--strategies", nargs="+", default=["none", "self_check", "redundant"])
parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--workers", type=int, default=4)
args = parser.parse_args()

os.makedirs(GEN_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG), exist_ok=True)
slug = args.model.replace("/", "_")


def make_config(strategy, condition):
    cfg = yaml.safe_load(open(BASE_CONFIG))
    cfg["agent"]["model"] = args.model
    cfg["agent"]["force_p0_prompt"] = True
    cfg["agent"]["mitigation"] = strategy
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY is not set; run: export OPENAI_API_KEY=...")
    cfg["agent"]["api_key"] = key
    cfg["judge"]["api_key"] = key
    cfg["data"]["output_dir"] = f"evaluation/runs/{strategy}/{condition}"
    path = f"{GEN_DIR}/{slug}__{strategy}__{condition}.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def run_one(job):
    strategy, condition, cfg, cat, task_dir, task_id = job
    cmd = [sys.executable, "evaluation/scripts/run_eval.py", "--config", cfg,
           "--task-category", cat, "--task-dir", task_dir,
           "--task-id", task_id, "--no-parallel"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    if "Result: PASS" in out:
        result = "PASS"
    elif "Result: FAIL" in out:
        result = "FAIL"
    else:
        result = "ERROR"
    m = re.search(r"Tokens: (\d+)", out)
    return {
        "model": args.model, "strategy": strategy, "condition": condition,
        "task_id": task_id, "result": result,
        "tokens": int(m.group(1)) if m else None,
        "cached": "Inference exists" in out,
        "error_tail": out[-400:] if result == "ERROR" else "",
    }


tasks = [m["task"] for m in json.load(open(MANIFEST))]
if args.limit:
    tasks = tasks[:args.limit]

jobs, missing = [], []
for strategy in args.strategies:
    for condition in args.conditions:
        root, mode = CONDITIONS[condition]
        cfg = make_config(strategy, condition)
        for tid in tasks:
            cat = tid.split("_")[0].lower()
            task_dir = f"{root}/{cat}"
            if not os.path.exists(f"{task_dir}/{tid}_{mode}.json"):
                missing.append(f"{tid}_{mode} ({condition})")
                continue
            jobs.append((strategy, condition, cfg, cat, task_dir, f"{tid}_{mode}"))

print(f"model={args.model} jobs={len(jobs)} missing={len(missing)} workers={args.workers}")
for m in missing[:10]:
    print("  missing:", m)

records = []
with ThreadPoolExecutor(max_workers=args.workers) as ex, open(LOG, "a") as log:
    futures = [ex.submit(run_one, j) for j in jobs]
    for i, fut in enumerate(as_completed(futures), 1):
        r = fut.result()
        records.append(r)
        log.write(json.dumps(r) + "\n")
        log.flush()
        note = " (cached)" if r["cached"] else ""
        print(f"[{i}/{len(jobs)}] {r['strategy']:10} {r['condition']:13} {r['task_id']:18} "
              f"{r['result']:5} tokens={r['tokens']}{note}", flush=True)

print("\n=== Pass counts ===")
for strategy in args.strategies:
    for condition in args.conditions:
        rs = [r for r in records if r["strategy"] == strategy and r["condition"] == condition]
        if rs:
            n = sum(r["result"] == "PASS" for r in rs)
            print(f"  {strategy:10} {condition:13} {n}/{len(rs)}")

bad = [r for r in records if r["result"] == "ERROR" or r["tokens"] == 0]
print(f"\nInvalid runs (ERROR or 0 tokens): {len(bad)}")
for r in bad[:20]:
    print(f"  {r['strategy']} {r['condition']} {r['task_id']} {r['result']} tokens={r['tokens']}")
    if r["error_tail"]:
        print("    ", r["error_tail"].replace("\n", " ")[-200:])
