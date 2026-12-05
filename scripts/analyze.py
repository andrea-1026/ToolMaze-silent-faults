"""Analyze CS6180 experiment results.

Inputs : evaluation/runs/<strategy>/<condition>/<model>/fc/<category>/{inferences,evaluations}/
         data/plausible_tasks/manifest.json
Outputs: analysis/runs.csv        one row per run
         analysis/summary.csv     one row per model x strategy x condition
         analysis/crossover.csv   crossover fault rates with bootstrap CIs
         analysis/figures/*.png
Metrics:
  strict_pass   ToolMaze judge verdict
  lenient_pass  ignores skipped build_* helper tools; on P3 the fault must be
                handled (victim tool not reached, or called again after the fault)
  hit           the agent called the victim tool (P3 only)
  retried       the victim tool was called at least twice
  propagated    plausible condition only: a corrupted value appears again after
                the tool output that introduced it
Cost of a run = total tokens + tool_calls * TOOL_CALL_COST (token-equivalents).
Fault rate p = share of tasks that hit a fault:
  success(p) = (1-p) * success_P0 + p * success_P3, cost likewise,
  cost per success = cost(p) / success(p).
"""
import glob
import json
import os
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUNS = "evaluation/runs"
OUT = "analysis"
FIG = f"{OUT}/figures"
STRATEGIES = ["none", "self_check", "redundant"]
CONDITIONS = ["P0", "P3_native", "P3_plausible"]
TOOL_CALL_COSTS = [0, 500, 2000]
MAIN_TOOL_COST = 500
PAIRS = [("self_check", "redundant"), ("none", "redundant")]
PS = [i / 100 for i in range(101)]
BOOTSTRAP = 1000
random.seed(0)
os.makedirs(FIG, exist_ok=True)

manifest = {m["task"]: m for m in json.load(open("data/plausible_tasks/manifest.json"))}


def total_tokens(obj):
    found = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "total_tokens" and isinstance(v, (int, float)):
                    found.append(v)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(obj)
    return max(found) if found else None


def count_value(value, text):
    return len(re.findall(r"(?<![\w.])" + re.escape(str(value)) + r"(?![\w])", text))


# ---------- load runs ----------
rows = []
for ev_path in glob.glob(f"{RUNS}/*/*/*/fc/*/evaluations/*_eval.json"):
    parts = ev_path.split("/")
    strategy, condition, model, category = parts[2], parts[3], parts[4], parts[6]
    inf_path = ev_path.replace("/evaluations/", "/inferences/").replace("_eval.json", "_inference.json")
    if not os.path.exists(inf_path):
        continue
    ev = json.load(open(ev_path))
    text = open(inf_path).read()
    inf = json.loads(text)
    tc = ev.get("trace_check") or {}
    actual = (tc.get("actual") or {}).get("execution_trace") or []
    victim = tc.get("victim_tool")
    missing = tc.get("missing_tools") or []
    missing_core = [t for t in missing if not t.startswith("build_")]
    victim_calls = actual.count(victim) if victim else 0
    is_p3 = condition != "P0"
    hit = is_p3 and victim_calls >= 1
    retried = victim_calls >= 2
    lenient = (not missing_core) and ((not hit or retried) if is_p3 else True)
    propagated = None
    if condition == "P3_plausible" and ev["task_id"] in manifest:
        counts = [count_value(p["corrupted"], text) for p in manifest[ev["task_id"]]["per_path"]]
        propagated = max(counts) >= 2
    rows.append({
        "model": model, "strategy": strategy, "condition": condition,
        "category": category, "task": ev["task_id"],
        "invalid": "Error during execution" in text,
        "strict_pass": bool(ev.get("pass")), "lenient_pass": bool(lenient),
        "hit": bool(hit), "retried": bool(retried), "propagated": propagated,
        "tokens": total_tokens(inf), "tool_calls": len(actual),
        "failure_reason": ev.get("failure_reason"),
    })

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/runs.csv", index=False)
print(f"runs loaded: {len(df)} | invalid: {int(df['invalid'].sum())} | "
      f"runs without a token count: {int(df['tokens'].isna().sum())}")
valid = df[~df["invalid"] & df["tokens"].notna()].copy()

# ---------- summary ----------
records = []
for (model, strategy, condition), g in valid.groupby(["model", "strategy", "condition"]):
    hits = g[g["hit"]]
    plaus = g[g["propagated"].notna()]
    records.append({
        "model": model, "strategy": strategy, "condition": condition, "n": len(g),
        "strict_pass": g["strict_pass"].mean(),
        "lenient_pass": g["lenient_pass"].mean(),
        "hit_rate": g["hit"].mean() if condition != "P0" else float("nan"),
        "retry_given_hit": hits["retried"].mean() if len(hits) else float("nan"),
        "propagation_rate": plaus["propagated"].astype(bool).mean() if len(plaus) else float("nan"),
        "mean_tokens": g["tokens"].mean(),
        "mean_tool_calls": g["tool_calls"].mean(),
    })
summary = pd.DataFrame(records)
summary["s"] = summary["strategy"].map(STRATEGIES.index)
summary["c"] = summary["condition"].map(CONDITIONS.index)
summary = summary.sort_values(["model", "s", "c"]).drop(columns=["s", "c"])
summary.to_csv(f"{OUT}/summary.csv", index=False)
with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
    print("\n=== Summary ===")
    print(summary.to_string(index=False))


# ---------- crossover ----------
def cell(table, strategy, condition, tasks):
    return table[(strategy, condition)].loc[tasks]


def cps(table, strategy, corruption, k, tasks):
    a, b = cell(table, strategy, "P0", tasks), cell(table, strategy, corruption, tasks)
    s0, s3 = a["lenient_pass"].mean(), b["lenient_pass"].mean()
    c0 = (a["tokens"] + k * a["tool_calls"]).mean()
    c3 = (b["tokens"] + k * b["tool_calls"]).mean()
    out = []
    for p in PS:
        s = (1 - p) * s0 + p * s3
        c = (1 - p) * c0 + p * c3
        out.append(c / s if s > 0 else float("inf"))
    return out


def crossover(table, corruption, k, tasks, cheap, costly):
    for p, x, y in zip(PS, cps(table, cheap, corruption, k, tasks), cps(table, costly, corruption, k, tasks)):
        if y <= x:
            return p
    return float("nan")


cross_rows = []
full_models = [m for m, g in valid.groupby("model") if set(STRATEGIES) <= set(g["strategy"])]
for model in full_models:
    g = valid[valid["model"] == model]
    table = {key: sub.set_index("task") for key, sub in g.groupby(["strategy", "condition"])}
    for corruption in ("P3_native", "P3_plausible"):
        needed = [(s, c) for s in STRATEGIES for c in ("P0", corruption)]
        tasks = sorted(set.intersection(*[set(table[key].index) for key in needed if key in table]))
        for cheap, costly in PAIRS:
            for k in TOOL_CALL_COSTS:
                point = crossover(table, corruption, k, tasks, cheap, costly)
                boots = []
                for _ in range(BOOTSTRAP):
                    sample = [random.choice(tasks) for _ in tasks]
                    boots.append(crossover(table, corruption, k, sample, cheap, costly))
                finite = sorted(b for b in boots if b == b)
                cross_rows.append({
                    "model": model, "corruption": corruption, "cheap": cheap, "costly": costly,
                    "tool_call_cost": k, "n_tasks": len(tasks), "crossover_p": point,
                    "ci_low": finite[int(0.025 * len(finite))] if finite else float("nan"),
                    "ci_high": finite[int(0.975 * len(finite)) - 1] if finite else float("nan"),
                    "share_never_cross": 1 - len(finite) / BOOTSTRAP,
                })
cross = pd.DataFrame(cross_rows)
cross.to_csv(f"{OUT}/crossover.csv", index=False)
print("\n=== Crossover fault rate (costly strategy becomes cheaper per success) ===")
if len(cross):
    print(cross.to_string(index=False, float_format="{:.3f}".format))

# ---------- figures ----------
models = sorted(valid["model"].unique())
for metric, fname, label in [("lenient_pass", "pass_rates_lenient.png", "Success rate (lenient)"),
                             ("strict_pass", "pass_rates_strict.png", "Success rate (ToolMaze judge)")]:
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        sm = summary[summary["model"] == model]
        strategies = [s for s in STRATEGIES if s in set(sm["strategy"])]
        width = 0.8 / len(strategies)
        for i, s in enumerate(strategies):
            vals = [sm[(sm["strategy"] == s) & (sm["condition"] == c)][metric].mean() for c in CONDITIONS]
            ax.bar([x + i * width for x in range(len(CONDITIONS))], vals, width, label=s)
        ax.set_xticks([x + width * (len(strategies) - 1) / 2 for x in range(len(CONDITIONS))])
        ax.set_xticklabels(["No fault", "Native fault", "Plausible fault"])
        ax.set_title(model)
        ax.set_ylim(0, 1)
        ax.set_ylabel(label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/{fname}", dpi=200)
    plt.close(fig)

for model in full_models:
    g = valid[valid["model"] == model]
    table = {key: sub.set_index("task") for key, sub in g.groupby(["strategy", "condition"])}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, corruption, title in zip(axes, ("P3_native", "P3_plausible"), ("Native (detectable) faults", "Plausible faults")):
        needed = [(s, c) for s in STRATEGIES for c in ("P0", corruption)]
        tasks = sorted(set.intersection(*[set(table[key].index) for key in needed if key in table]))
        for s in STRATEGIES:
            ax.plot([p * 100 for p in PS], cps(table, s, corruption, MAIN_TOOL_COST, tasks), label=s)
        p_star = crossover(table, corruption, MAIN_TOOL_COST, tasks, "self_check", "redundant")
        if p_star == p_star:
            ax.axvline(p_star * 100, linestyle="--", color="gray")
            ax.text(p_star * 100 + 1, ax.get_ylim()[1] * 0.9, f"crossover {p_star:.0%}", color="gray")
        ax.set_title(f"{title} (n={len(tasks)})")
        ax.set_xlabel("Fault rate: % of tasks that hit a faulty tool")
        ax.set_ylabel(f"Cost per successful task (token-equiv., tool call = {MAIN_TOOL_COST})")
        ax.set_yscale("log")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/crossover_{model}.png", dpi=200)
    plt.close(fig)

print(f"\nFigures written to {FIG}/")
