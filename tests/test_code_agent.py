"""The code agent with a scripted model: no weights are loaded.

The model is replaced by one that returns prepared outputs, so the real smolagents loop, the
real tools and the wrapper between them are tested deterministically.
"""

import pytest

pytest.importorskip("smolagents")

from smolagents.models import ChatMessage, MessageRole, Model, TokenUsage  # noqa: E402

from agent.code_agent import (  # noqa: E402
    CodeAgentRunner,
    evaluate_brain,
    strip_thinking,
    wrap_tool,
)
from agent.react_agent import ReActAgent  # noqa: E402
from tool_use.tools import SHEETS_DIR  # noqa: E402


class ScriptedModel(Model):
    """Says the prepared outputs one after another (the last one repeats). 15 tokens each."""

    def __init__(self, outputs):
        super().__init__(model_id="scripted")
        self.outputs = list(outputs)
        self.calls = 0

    def generate(self, messages, stop_sequences=None, **kwargs):
        text = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=text,
            raw={"thinking": ""},
            token_usage=TokenUsage(input_tokens=10, output_tokens=5),
        )


def code(*lines):
    return "Thought: de acuerdo.\n```python\n" + "\n".join(lines) + "\n```"


def run(outputs, max_steps=5):
    runner = CodeAgentRunner(ScriptedModel(outputs))
    return runner, runner.run("task", max_steps=max_steps)


def test_one_snippet_can_chain_two_tools_and_answer():
    runner, response = run(
        [
            code(
                "ml = convert_units(value=0.5, from_unit='l', to_unit='ml')",
                "rate = dose_calculator(expression=f'{ml} / 4', decimals=1)",
                "final_answer(f'{rate} mL/h')",
            )
        ]
    )
    assert response.succeeded and response.n_steps == 1
    assert "125" in response.final_answer
    assert [r.name for r in runner.last_calls] == ["convert_units", "dose_calculator"]
    assert [c["name"] for c in response.steps[0].action.arguments["tool_calls"]] == [
        "convert_units",
        "dose_calculator",
    ]
    assert response.tokens_used == 15  # one model call: 10 prompt + 5 generated tokens


def test_output_without_code_is_a_step_without_action_and_the_model_can_recover():
    _, response = run(["Pienso que la respuesta es 125.", code("final_answer('125 mL/h')")])
    assert response.succeeded and response.n_steps == 2
    assert response.steps[0].action is None  # nothing to run: counts as a step without valid call
    assert "code" in response.steps[0].observation.lower()
    assert response.steps[1].action is not None


def test_a_failing_tool_stops_the_snippet_and_the_model_sees_the_error():
    _, response = run(
        [
            code("dose_calculator(expression='2 ^ x')", "print('no llega aquí')"),
            code("final_answer('hecho')"),
        ]
    )
    assert response.succeeded and response.final_answer == "hecho"
    assert "no llega aquí" not in (response.steps[0].observation or "")
    assert (
        "RuntimeError" in response.steps[0].observation or "Error" in response.steps[0].observation
    )


def test_tool_that_requires_confirmation_is_not_run():
    files_before = set(SHEETS_DIR.glob("*")) if SHEETS_DIR.exists() else set()
    runner, response = run(
        [
            code(
                "create_preparation_sheet(medication='x', concentration='1 mg/ml', dose='1 mg',"
                " administration='1 ml', steps='a')"
            ),
            code("final_answer('no puedo generar la hoja')"),
        ]
    )
    files_after = set(SHEETS_DIR.glob("*")) if SHEETS_DIR.exists() else set()
    assert files_after == files_before  # the PDF was not written
    assert "requires user confirmation" in response.steps[0].observation
    assert runner.last_calls[0].requires_confirmation
    assert response.succeeded  # the model could go on


def test_running_out_of_steps_is_not_success_and_the_extra_attempt_is_not_a_step():
    _, response = run([code("print('sigo pensando')")], max_steps=3)
    assert not response.succeeded
    assert response.n_steps == 3 and len(response.steps) == 3
    assert response.final_answer == ""


def test_empty_final_answer_is_reported_as_an_empty_answer():
    _, response = run([code("final_answer('')")])
    assert response.succeeded and response.final_answer == ""


def test_every_registry_tool_can_be_wrapped_with_the_schema_of_its_function():
    runner = CodeAgentRunner(ScriptedModel([]))
    tools = {
        spec.name: wrap_tool(spec, runner.executor, [])
        for spec in runner.registry.tools.values()
        if spec.name != "final_answer"
    }
    assert set(tools) == {
        "search_medication_cima",
        "convert_units",
        "dose_calculator",
        "create_preparation_sheet",
        "search_knowledge_base",
    }
    dose = tools["dose_calculator"].inputs
    assert dose["expression"]["type"] == "string" and not dose["expression"].get("nullable")
    assert dose["decimals"]["type"] == "integer" and dose["decimals"]["nullable"]
    assert all(t.inputs and t.description for t in tools.values())


def test_strip_thinking_keeps_only_what_is_after_the_reasoning():
    assert strip_thinking("<think>```python\nmal()\n```</think>\nHecho") == "Hecho"
    assert strip_thinking("<think>no termino de pensar") == ""  # cut by the token limit
    assert strip_thinking("sin razonamiento") == "sin razonamiento"


def test_evaluate_brain_builds_rows_like_agent_evaluate():
    tasks = [
        {
            "id": "x1",
            "task": "t",
            "core": True,
            "required_tools": ["dose_calculator"],
            "check": {"type": "number", "value": 125},
        }
    ]
    runner = CodeAgentRunner(
        ScriptedModel(
            [
                code(
                    "r = dose_calculator(expression='500 / 4', decimals=0)",
                    "final_answer(f'{r} mL/h')",
                )
            ]
        )
    )
    (row,) = evaluate_brain(runner, tasks, "thinking", max_steps=5)
    assert row["correct"] and row["required_tools_used"]
    assert row["tools_used"] == ["dose_calculator", "final_answer"]
    assert row["tool_calls"] == 1 and row["n_steps"] == 1 and row["succeeded"]


def test_the_executor_is_the_one_of_the_json_agent():
    runner = CodeAgentRunner(ScriptedModel([]))
    assert isinstance(runner.executor, ReActAgent)
    assert "search_knowledge_base" in runner.registry.tools
