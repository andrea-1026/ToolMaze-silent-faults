# When Tools Lie: The Cost of Recovering from Silent Tool Faults in LLM Agents

CS6180 Generative AI final project (Northeastern University, Fall 2026) by Jing Liu (Andrea).

This fork of [ToolMaze](https://github.com/Zhudongsheng75/ToolMaze) (Zhu et al., arXiv:2606.05806) studies what happens when a tool silently returns a well-formed but wrong value, and what it costs to defend against it. It compares three prompt-level strategies (no mitigation, self-check, redundant tool calls) under three conditions (no fault, ToolMaze's native fault, and a new *plausible* fault) and computes the fault rate at which redundant verification becomes cost-effective.

The original ToolMaze documentation is in `README.md`.

## What this fork adds

| File | Purpose |
|---|---|
| `scripts/make_plausible.py` | Builds the plausible-fault tasks: shifts one numeric value by 8–15% if it is real data, new to the agent at the fault, and reused by a later step. Writes `data/plausible_tasks/` and `manifest.json` (seed 42). |
| `scripts/run_experiments.py` | Runs every (strategy, condition) cell for one model through ToolMaze's evaluator, one generated config per cell. |
| `scripts/analyze.py` | Computes success, retry, propagation and token metrics, the crossover fault rates with bootstrap CIs, and the figures. |
| `scripts/check_seen.py` | Shows whether the clean or corrupted value appears in a run's trajectory. |
| `evaluation/agents/openai_agent.py` | Adds a `mitigation` option (`none`, `self_check`, `redundant`, `fault_aware`) appended to the system prompt. |
| `evaluation/scripts/run_eval.py` | Passes the `mitigation` option from the config to the agent. |
| `analysis/` | Result tables (`summary.csv`, `crossover.csv`, `error_categories.csv`, `runs.csv`) and figures. |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the ToolMaze dataset from https://huggingface.co/datasets/dongsheng/ToolMaze and place `perturbed_tasks/`, `tasks/` and `templates/` under `data/`.

Models are called through [OpenRouter](https://openrouter.ai). Set your key as an environment variable; never write it into a config file:

```bash
export OPENAI_API_KEY="sk-or-..."
```

## Reproduce the experiments

```bash
# 1. Build the 32 plausible-fault tasks (C1-C3)
python scripts/make_plausible.py

# 2. Run all strategies and conditions
python scripts/run_experiments.py --model google/gemma-4-26b-a4b-it --workers 3
python scripts/run_experiments.py --model openai/gpt-5.5 --strategies none --workers 1

# 3. Compute metrics, crossover points and figures
python scripts/analyze.py
```

Runs are cached: an existing result is not re-run. A run that failed at the API (for example, insufficient credit) is saved with zero tokens and an `Error during execution` message; delete those result files before re-running. `run_experiments.py` prints any such runs at the end.

Every run uses ToolMaze's fault-free system prompt (`force_p0_prompt: true`), so the agent is never told whether faults are present.

## Main results (Gemma 4 26B, 32 tasks, lenient success)

| Strategy | No fault | Native fault | Plausible fault | Wrong value spreads (plausible) | Mean tokens |
|---|---|---|---|---|---|
| None | 75% | 6% | 6% | 66% | 18.6k |
| Self-check | 75% | 19% | 0% | 59% | 19.6k |
| Redundant calls | 63% | 63% | 47% | 16% | 26.7k |

Redundant calls become cheaper per successful task than the self-check once about 43% (plausible faults, 95% CI 18–58%) to 53% (native faults, CI 24–80%) of tasks hit a faulty tool. GPT-5.5 without mitigation never re-called the tool after a plausible fault and spread the wrong value in 68% of runs.

## Notes

- Each (task, strategy, condition) cell was run once, at temperature 1.
- Faults are transient: the first call to the victim tool is corrupted and later calls are clean.
- Lenient success ignores skipped `build_*` helper tools, which all models frequently skip regardless of faults.
