"""The JSON-versus-code comparison on small made-up reports."""

from agent.compare_agents import call_stats, merge, only_one_solves, render_comparison


def row(task_id, correct, steps, core=True, **extra):
    return {
        "id": task_id,
        "core": core,
        "correct": correct,
        "succeeded": True,
        "final_answer": "x",
        "required_tools": [],
        "required_tools_used": True,
        "tools_used": [],
        "n_steps": len(steps),
        "tokens_used": 100,
        "steps": steps,
        **extra,
    }


def json_step(name):
    return {"thought": "", "action": {"name": name, "arguments": {}}, "observation": None}


def code_step(*tools):
    calls = [{"name": t, "arguments": {}, "ok": True} for t in tools]
    return {
        "thought": "",
        "action": {"name": "python_code", "arguments": {"code": "", "tool_calls": calls}},
        "observation": None,
    }


def report(*rows):
    return {"rows": list(rows), "n_tasks": len(rows)}


JSON = {
    "thinking": report(
        row("t1", True, [json_step("dose_calculator"), json_step("final_answer")]),
        row(
            "t2",
            True,
            [json_step("convert_units"), json_step("dose_calculator"), json_step("final_answer")],
        ),
    ),
    "rlm": report(row("t1", False, [])),
}
CODE = {
    "thinking_code": report(
        row("t1", True, [code_step("dose_calculator")]),
        row("t2", False, [code_step("convert_units", "dose_calculator")]),
    )
}


def test_merge_names_the_two_agents_and_leaves_out_brains_without_code_agent():
    merged = merge(JSON, CODE)
    assert list(merged) == ["thinking (JSON)", "thinking (código)"]


def test_call_stats_counts_several_calls_in_one_step():
    merged = merge(JSON, CODE)
    json_stats = call_stats(merged["thinking (JSON)"]["rows"])
    code_stats = call_stats(merged["thinking (código)"]["rows"])
    # (1 + 2) calls over 2 tasks; final_answer is not a call
    assert json_stats["calls_per_run"] == 1.5
    assert json_stats["multi_call_steps"] == 0
    assert code_stats["calls_per_run"] == 1.5 and code_stats["multi_call_steps"] == 1
    assert code_stats["calls_per_step"] == 1.5  # 3 calls in 2 steps


def test_only_one_solves_lists_the_disagreements():
    assert only_one_solves(merge(JSON, CODE)) == {
        "thinking": {"json_only": ["t2"], "code_only": []}
    }


def test_render_comparison_has_both_agents_and_the_extra_tables():
    text = render_comparison(merge(JSON, CODE))
    assert "thinking (JSON)" in text and "thinking (código)" in text
    assert "Llamadas por paso" in text and "solo JSON t2" in text
