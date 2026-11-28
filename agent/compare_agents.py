"""Put the JSON agent and the code agent side by side, brain by brain.

    uv run python -m agent.compare_agents
    uv run python -m agent.compare_agents --json-report reports/phase4_eval.json \\
        --code-report reports/phase4_eval_code_agent.json --markdown reports/phase4_json_vs_code.md

The JSON report comes from agent/evaluate.py and the code report from agent/code_agent.py, both
on the same benchmark. Only the brains that ran with the code agent are compared. The tables of
agent/analyze_eval.py are reused (success, faithful success, steps without a valid call, steps
and tokens, why each run fails), and these are added:

* how many tool calls a run makes and how many of them fit in one step, which is the point of
  acting with code: a snippet can chain several calls;
* the core tasks that only one of the two agents solves, per brain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.analyze_eval import analyse, render


def merge(json_results: dict, code_results: dict) -> dict:
    """{"thinking (JSON)": ..., "thinking (código)": ...} for the brains of the code report."""
    merged = {}
    for key, result in code_results.items():
        brain = key.removesuffix("_code")
        if brain in json_results:
            merged[f"{brain} (JSON)"] = json_results[brain]
        merged[f"{brain} (código)"] = result
    return merged


def calls_in_step(step: dict) -> int:
    """Tool calls made in one step: 0 for a step without action or that only answers."""
    action = step.get("action")
    if not action:
        return 0
    if action["name"] == "python_code":
        return len(action["arguments"].get("tool_calls", []))
    return 0 if action["name"] == "final_answer" else 1


def call_stats(rows: list[dict]) -> dict:
    """Tool calls per run, per step and how many steps made more than one call (core tasks)."""
    core = [r for r in rows if r.get("core", True)]
    per_step = [calls_in_step(s) for r in core for s in r["steps"]]
    total = sum(per_step)
    return {
        "calls_per_run": total / len(core) if core else 0.0,
        "calls_per_step": total / len(per_step) if per_step else 0.0,
        "multi_call_steps": sum(1 for n in per_step if n > 1),
        "n_steps": len(per_step),
    }


def only_one_solves(merged: dict) -> dict[str, dict[str, list[str]]]:
    """Per brain, the core tasks solved by the JSON agent only and by the code agent only."""
    out = {}
    for name in merged:
        if not name.endswith(" (código)"):
            continue
        brain = name.removesuffix(" (código)")
        if f"{brain} (JSON)" not in merged:
            continue
        ok = {
            kind: {
                r["id"]
                for r in merged[f"{brain} ({kind})"]["rows"]
                if r.get("core", True) and r["correct"]
            }
            for kind in ("JSON", "código")
        }
        out[brain] = {
            "json_only": sorted(ok["JSON"] - ok["código"]),
            "code_only": sorted(ok["código"] - ok["JSON"]),
        }
    return out


def render_comparison(merged: dict) -> str:
    """Markdown with the analyze_eval tables plus the call statistics and the disagreements."""
    analysis = analyse(merged)
    lines = [render(analysis, grid=False).rstrip(), ""]
    names = list(analysis["brains"])
    stats = {name: call_stats(merged[name]["rows"]) for name in names}
    lines += [
        "### Llamadas a herramientas\n",
        "| Métrica | " + " | ".join(names) + " |",
        "|" + "|".join(["---"] * (len(names) + 1)) + "|",
        "| Llamadas por tarea | "
        + " | ".join(f"{stats[n]['calls_per_run']:.1f}" for n in names)
        + " |",
        "| Llamadas por paso | "
        + " | ".join(f"{stats[n]['calls_per_step']:.2f}" for n in names)
        + " |",
        "| Pasos con más de una llamada | "
        + " | ".join(f"{stats[n]['multi_call_steps']}/{stats[n]['n_steps']}" for n in names)
        + " |",
        "",
    ]
    disagreements = only_one_solves(merged)
    if disagreements:
        lines += ["### Tareas que solo resuelve uno de los dos\n"]
        for brain, d in disagreements.items():
            lines.append(
                f"* `{brain}`: solo JSON {', '.join(d['json_only']) or '-'}; "
                f"solo código {', '.join(d['code_only']) or '-'}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--json-report", default="reports/phase4_eval.json")
    parser.add_argument("--code-report", default="reports/phase4_eval_code_agent.json")
    parser.add_argument("--markdown", default=None, help="also write the tables to this file")
    args = parser.parse_args()

    json_results = json.loads(Path(args.json_report).read_text(encoding="utf-8"))
    code_results = json.loads(Path(args.code_report).read_text(encoding="utf-8"))
    text = render_comparison(merge(json_results, code_results))
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
