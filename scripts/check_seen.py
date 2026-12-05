"""Show which clean or corrupted values appear in a task's inference trace.

Usage: python scripts/check_seen.py C3_task_023 [results_root]
"""
import glob
import json
import re
import sys

task = sys.argv[1]
root = sys.argv[2] if len(sys.argv) > 2 else "evaluation/results_plausible"
info = {m["task"]: m for m in json.load(open("data/plausible_tasks/manifest.json"))}[task]


def count(value, text):
    return len(re.findall(r"(?<![\w.])" + re.escape(str(value)) + r"(?![\w])", text))


for f in sorted(glob.glob(f"{root}/*/fc/*/inferences/{task}_P3*.json")):
    text = open(f).read()
    print(f)
    for p in info["per_path"]:
        flag = " (arithmetic checkable)" if p["arithmetic_checkable"] else ""
        print(f"  {p['tool']}.{p['field']}{flag}")
        print(f"    clean     {p['clean']:>12}  appears {count(p['clean'], text)} time(s)")
        print(f"    corrupted {p['corrupted']:>12}  appears {count(p['corrupted'], text)} time(s)")
