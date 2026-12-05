"""Create plausible-corruption variants of ToolMaze P3 tasks (v3, C1-C3).

The clean value comes from the clean retry step that follows the perturbed
step in each P3 trace. A numeric field qualifies only if it is:
  - not derivable from other fields (count, length, ...), not an ID,
    and not a bounded score (rating, percent, ...)
  - distinctive (non-integer float, or magnitude >= 100)
  - new: absent from the user input, the task description, all earlier
    steps, and the victim tool's own arguments
  - reused as an argument by a later step, so the error propagates.
C2/C3 tasks have several valid paths; every path's perturbed step must
qualify and all paths get the same shift factor.
"""
import glob
import json
import os
import random
import re
import shutil

SRC_ROOT = "data/perturbed_tasks"
DST_ROOT = "data/plausible_tasks"
CATEGORIES = ("c1", "c2", "c3")
SEED = 42
DERIVED = ("count", "length", "average", "avg", "mean", "num_", "number_of", "size")
BOUNDED = ("rating", "score", "percent", "pct", "probability", "ratio")

if os.path.exists(DST_ROOT):
    shutil.rmtree(DST_ROOT)


def leaves(o, p=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, p + (k,))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, p + (i,))
    else:
        yield p, o


def pattern(v):
    return re.compile(r"(?<![\w.])" + re.escape(str(v)) + r"(?![\w])")


def qualifying_fields(task, trace, k, r):
    prior = json.dumps([task.get("user_input", ""), task.get("task_description", "")]
                       + [[s.get("arguments"), s.get("output")] for s in trace[:k]]
                       + [trace[k].get("arguments")])
    later = json.dumps([s.get("arguments") for s in trace[r + 1:]])
    found = []
    for p, v in leaves(trace[r]["output"]):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v == 0:
            continue
        names = [str(x).lower() for x in p if isinstance(x, str)]
        last = names[-1] if names else ""
        if (not last or last == "id" or last.endswith("_id")
                or any(d in last for d in DERIVED) or any(b in last for b in BOUNDED)
                or any(w in last for w in ("time", "date", "expir", "_at")) or abs(v) >= 1e9):
            continue
        if not ((isinstance(v, float) and not v.is_integer()) or abs(v) >= 100):
            continue
        if pattern(v).search(prior) or not pattern(v).search(later):
            continue
        found.append((p, v))
    return found


def arithmetic_checkable(output, field_path, value):
    """True if value equals a*b or a/b of two other numeric fields (within 0.5%)."""
    others = [v for p, v in leaves(output)
              if p != field_path and not isinstance(v, bool)
              and isinstance(v, (int, float)) and v != 0]
    for a in others:
        for b in others:
            for c in (a * b, a / b):
                if abs(c - value) <= 0.005 * abs(value):
                    return True
    return False


def shift(value, factor):
    new = value * (1 + factor)
    if isinstance(value, int):
        new = int(round(new))
        if new == value:
            new = value + (1 if factor > 0 else -1)
    elif value.is_integer():
        new = float(round(new))
    else:
        text = repr(value)
        decimals = len(text.split(".")[1]) if "." in text else 2
        new = round(new, decimals)
    return new


def set_path(obj, path, value):
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = value


manifest, skipped = [], {}
for cat in CATEGORIES:
    os.makedirs(f"{DST_ROOT}/{cat}", exist_ok=True)
    for src in sorted(glob.glob(f"{SRC_ROOT}/{cat}/*_P3.json")):
        task = json.load(open(src))
        tid = task["task_id"]
        rng = random.Random(f"{SEED}-{tid}")
        factor = rng.uniform(0.08, 0.15) * rng.choice([-1, 1])
        traces = ([task["execution_trace"]] if "execution_trace" in task
                  else [p["execution_trace"] for p in task["valid_paths"]])

        plan, reason, field_name = [], None, None
        for tr in traces:
            k = next((i for i, s in enumerate(tr) if s.get("is_perturbed")), None)
            if k is None:
                continue
            tool = tr[k]["tool_name"]
            r = next((i for i in range(k + 1, len(tr))
                      if tr[i]["tool_name"] == tool and not tr[i].get("is_perturbed")), None)
            if r is None:
                reason = "no clean retry step"
                break
            fields = qualifying_fields(task, tr, k, r)
            if not fields:
                reason = "a path has no qualifying field"
                break
            same = [f for f in fields if f[0][-1] == field_name]
            path, old = same[0] if same else rng.choice(fields)
            field_name = field_name or path[-1]
            plan.append((tr, k, r, path, old, shift(old, factor), tool))

        if reason or not plan:
            reason = reason or "no perturbed step"
            skipped[reason] = skipped.get(reason, 0) + 1
            continue

        for tr, k, r, path, old, new, tool in plan:
            corrupted = json.loads(json.dumps(tr[r]["output"]))
            set_path(corrupted, path, new)
            tr[k]["output"] = corrupted
            if "expected_result" in task:
                calls = task["expected_result"].get("tool_calls", [])
                if k < len(calls) and calls[k].get("is_perturbed"):
                    calls[k]["output"] = corrupted

        per_path = [{
            "tool": tool,
            "field": "/".join(map(str, fpath)),
            "clean": old,
            "corrupted": new,
            "arithmetic_checkable": arithmetic_checkable(tr[r]["output"], fpath, old),
        } for tr, k, r, fpath, old, new, tool in plan]
        info = {
            "task": tid,
            "category": cat,
            "victim_tools": sorted({p["tool"] for p in per_path}),
            "factor": round(factor, 4),
            "paths_modified": len(plan),
            "any_checkable": any(p["arithmetic_checkable"] for p in per_path),
            "per_path": per_path,
        }
        task["corruption_type"] = "plausible_value_shift"
        task["plausible_corruption"] = info
        with open(f"{DST_ROOT}/{cat}/{os.path.basename(src)}", "w") as f:
            json.dump(task, f, indent=2, ensure_ascii=False)
        manifest.append(info)

with open(f"{DST_ROOT}/manifest.json", "w") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

by_cat = {c: sum(m["category"] == c for m in manifest) for c in CATEGORIES}
print(f"created={len(manifest)} {by_cat} skipped={skipped}\n")
print(f"tasks with an arithmetically checkable path: {sum(m['any_checkable'] for m in manifest)}\n")
for m in manifest:
    for p in m["per_path"]:
        flag = "CHECKABLE" if p["arithmetic_checkable"] else ""
        print(f"  {m['task']}: {p['tool']}.{p['field']} {p['clean']} -> {p['corrupted']} {flag}")
