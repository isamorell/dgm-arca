"""Phase 4: the JSON agent against a code agent (smolagents CodeAgent) on the same tasks.

The ReAct agent of agent/react_agent.py acts by writing one JSON tool call per step. The
CodeAct paper argues that a model that acts by writing Python code needs fewer steps and
solves more tasks, because a single snippet can chain several tool calls and do the
arithmetic itself. This module runs the CodeAgent of smolagents on the same benchmark so that
we can check whether that holds for our task:

    uv run python -m agent.code_agent --brains thinking base
    uv run python -m agent.compare_agents

What is kept equal on purpose: the weights and the decoding (greedy, same token limit and
same thinking flag as the JSON agent), the tools (the very same registry, the same timeout
and the same rule for tools that need confirmation), the search_knowledge_base retriever,
the task benchmark, the answer checker and max_steps.

What necessarily differs: the system prompt (the one of smolagents, plus the domain rules of
our own prompt in CODE_AGENT_INSTRUCTIONS) and the action format (a Python snippet instead
of a JSON call). The CodeAgent has no memory compression, so a run that gets very long is
not summarised as in the JSON agent.

The result file has the same shape as agent/evaluate.py writes, with the brains named
thinking_code and base_code, so agent/analyze_eval.py can read it too.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from smolagents import CodeAgent, Tool
from smolagents.agents import ActionStep
from smolagents.models import (
    ChatMessage,
    MessageRole,
    Model,
    TokenUsage,
    get_clean_message_list,
    remove_content_after_stop_sequences,
    tool_role_conversions,
)
from smolagents.tools import get_json_schema

from agent.evaluate import check_answer, summarise
from agent.react_agent import BRAINS, MAX_NEW_TOKENS, ReActAgent, search_knowledge_base
from api.schemas import AgentAction, AgentResponse, AgentStep, ToolCallRecord
from tool_use.parser import THINK_PATTERN
from tool_use.tools import default_registry

CODE_BRAINS = ("base", "thinking")  # the rlm adapter was never trained to write code

# The domain rules of REACT_SYSTEM_PROMPT that do not depend on the JSON format. They are
# appended to the smolagents system prompt so both agents get the same instructions.
CODE_AGENT_INSTRUCTIONS = """Rules for this task:
- Think and write in Spanish: your reasoning, your Thought and your final answer. Write every
  tool argument in Spanish too, including the queries you send to search_knowledge_base, and
  use Spanish drug names (for example "cefotaxima", not "cefotaxime").
- Never invent the result of a tool. Print it and wait for the observation.
- If a tool fails, read the error, fix the arguments or choose another tool.
- For clinical questions (dosage, dose adjustments, contraindications, interactions), search
  the knowledge base with search_knowledge_base before answering and base your answer only on
  the passages it returns. Cite the ids of the passages you use exactly as they appear, in
  square brackets. If the passages do not answer the question, say so in final_answer instead
  of answering from your own knowledge.
"""

_SCHEMA_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


def strip_thinking(text: str) -> str:
    """Remove the reasoning block, so that code written inside it is never executed.

    A think block that was cut by the token limit and never closed leaves nothing usable
    after it, so only what came before it is kept.
    """
    visible = THINK_PATTERN.sub("", text)
    return visible.split("<think>", 1)[0].strip()


class RepoModel(Model):
    """A smolagents model that generates with the same weights and decoding as ReActAgent.

    The weights come from core.models.get_llm, the decoding is greedy with MAX_NEW_TOKENS new
    tokens, and thinking is on for every brain except base, exactly as in
    ReActAgent.generate. The reasoning block is removed from the message that smolagents
    parses and kept in raw["thinking"] for the trace. Token counts are prompt plus
    generated tokens, the same quantity the JSON agent adds up in tokens_used.
    """

    def __init__(self, brain: str, **kwargs):
        if brain not in CODE_BRAINS:
            raise ValueError(
                f"brain must be one of {CODE_BRAINS} for the code agent, got {brain!r}"
            )
        model_id = BRAINS["thinking"]() if brain == "thinking" else BRAINS["base"]()
        super().__init__(flatten_messages_as_text=True, model_id=model_id, **kwargs)
        self.brain = brain

    def generate(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        import torch

        from core.models import get_llm

        tokenizer, model = get_llm(self.model_id)
        clean = get_clean_message_list(
            messages, role_conversions=tool_role_conversions, flatten_messages_as_text=True
        )
        text = tokenizer.apply_chat_template(
            clean,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.brain != "base",
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        options = {"stop_strings": stop_sequences, "tokenizer": tokenizer} if stop_sequences else {}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                **options,
            )
        prompt_tokens = int(inputs["input_ids"].shape[1])
        raw = tokenizer.decode(out[0, prompt_tokens:], skip_special_tokens=True)
        content = strip_thinking(raw)
        if stop_sequences:
            content = remove_content_after_stop_sequences(content, stop_sequences)
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            raw={"thinking": raw},
            token_usage=TokenUsage(
                input_tokens=prompt_tokens, output_tokens=int(out.shape[1]) - prompt_tokens
            ),
        )


def wrap_tool(spec, executor: ReActAgent, calls: list[ToolCallRecord]) -> Tool:
    """Turn a tool of our registry into a smolagents Tool that the generated code can call.

    The schema (types, argument descriptions and which arguments are optional) is read from
    the function itself, as the registry does for the JSON agent. The call goes through
    executor._call_tool, so the timeout and the rule for tools that need confirmation are the
    ones of the JSON agent. A failed call raises, which is how a code agent sees an error:
    the snippet stops and the model reads the message. Every call is appended to calls.
    """
    schema = get_json_schema(spec.fn)["function"]
    parameters = schema["parameters"]
    required = set(parameters.get("required", []))
    tool_inputs = {}
    for name, prop in parameters["properties"].items():
        kind = prop.get("type")
        tool_inputs[name] = {
            "type": kind if kind in _SCHEMA_TYPES else "any",
            "description": prop.get("description") or name,
        }
        if name not in required:
            tool_inputs[name]["nullable"] = True

    class RegistryTool(Tool):
        skip_forward_signature_validation = True
        name = spec.name
        description = schema["description"]
        inputs = tool_inputs
        output_type = "any"

        def forward(self, **arguments):
            record = executor._call_tool(spec.name, arguments)
            calls.append(record)
            if not record.ok:
                raise RuntimeError(record.error)
            return record.result

    return RegistryTool()


def _thought(step: ActionStep) -> str:
    """What the model reasoned in a step: its think block, or the text before the code."""
    message = step.model_output_message
    raw = (
        message.raw.get("thinking", "")
        if message is not None and isinstance(message.raw, dict)
        else ""
    )
    think = THINK_PATTERN.search(raw)
    if think:
        return think.group("think").strip()
    return str(step.model_output or "").split("```", 1)[0].strip()


def _observation(step: ActionStep) -> str | None:
    """Execution logs and result of the snippet, plus the error if the step failed."""
    parts = [step.observations] if step.observations else []
    if step.error is not None:
        parts.append(f"{type(step.error).__name__}: {step.error}")
    return "\n".join(parts) or None


class CodeAgentRunner:
    """Runs the smolagents CodeAgent on one task at a time and returns an AgentResponse.

    The model is built once and shared. The CodeAgent itself is created per task, so no
    variable or memory of one task can leak into the next.
    """

    def __init__(self, model: Model, brain_label: str = ""):
        self.model = model
        self.brain_label = brain_label or str(getattr(model, "model_id", ""))
        self.registry = default_registry().register(search_knowledge_base)
        # Only used for its _call_tool: same timeout and confirmation rule as the JSON agent.
        self.executor = ReActAgent(registry=self.registry)
        self.last_calls: list[ToolCallRecord] = []  # tool calls of the last run, in order

    def run(self, task: str, max_steps: int = 10) -> AgentResponse:
        calls: list[ToolCallRecord] = []
        calls_per_step: dict[int, list[ToolCallRecord]] = {}
        seen = 0

        def on_step(step, agent=None):
            nonlocal seen
            calls_per_step[step.step_number] = calls[seen:]
            seen = len(calls)

        agent = CodeAgent(
            tools=[
                wrap_tool(spec, self.executor, calls)
                for spec in self.registry.tools.values()
                if spec.name != "final_answer"
            ],  # smolagents brings its own final_answer
            model=self.model,
            instructions=CODE_AGENT_INSTRUCTIONS,
            max_steps=max_steps,
            code_block_tags="markdown",
            verbosity_level=0,
            step_callbacks={ActionStep: on_step},
        )
        result = agent.run(task, max_steps=max_steps, return_full_result=True)
        self.last_calls = calls

        steps = []
        for step in agent.memory.steps:
            # The step after the last allowed one is the extra attempt smolagents makes to
            # force an answer when max_steps runs out: it is not a step of the run.
            if not isinstance(step, ActionStep) or step.step_number > max_steps:
                continue
            action = None  # stays None when the output had no code block to run
            if step.code_action is not None:
                action = AgentAction(
                    name="python_code",
                    arguments={
                        "code": step.code_action,
                        "tool_calls": [
                            {"name": r.name, "arguments": r.arguments, "ok": r.ok}
                            for r in calls_per_step.get(step.step_number, [])
                        ],
                    },
                )
            steps.append(
                AgentStep(thought=_thought(step), action=action, observation=_observation(step))
            )
        finished = result.state == "success"
        usage = result.token_usage
        return AgentResponse(
            final_answer=str(result.output) if finished and result.output is not None else "",
            steps=steps,
            n_steps=len(steps),
            succeeded=finished,
            model=self.brain_label,
            tokens_used=int(usage.total_tokens) if usage else 0,
        )


def evaluate_brain(
    runner: CodeAgentRunner, tasks: list[dict], brain: str, max_steps: int
) -> list[dict]:
    """Run every task with the code agent and build the rows in the format of agent.evaluate."""
    rows, errors = [], 0
    for i, task in enumerate(tasks, 1):
        started = time.perf_counter()
        try:
            response = runner.run(task["task"], max_steps=max_steps).model_dump()
        except Exception as error:  # noqa: BLE001 - one bad task must not lose the whole run
            errors += 1
            print(
                f"[{brain}_code] {task.get('id', '?')}: error {type(error).__name__}: {error}",
                flush=True,
            )
            response = AgentResponse(
                final_answer="", steps=[], n_steps=0, succeeded=False
            ).model_dump()
            runner.last_calls = []
        used = {record.name for record in runner.last_calls}
        if response["succeeded"]:
            used.add("final_answer")
        ok = response["succeeded"] and check_answer(task, response["final_answer"])
        rows.append(
            {
                **task,
                **response,
                "correct": ok,
                "tools_used": sorted(used),
                "required_tools_used": set(task.get("required_tools", [])) <= used,
                "tool_calls": len(runner.last_calls),
                "latency_s": round(time.perf_counter() - started, 1),
            }
        )
        print(
            f"[{brain}_code] {i}/{len(tasks)} {task.get('id', '?')}: "
            f"{'OK' if ok else 'fail'} ({response['n_steps']} steps)",
            flush=True,
        )
    if errors == len(tasks):
        raise RuntimeError(
            f"every task failed with an error for brain {brain!r}: see the messages above"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bench", default="agent/bench/tasks.jsonl")
    parser.add_argument("--brains", nargs="+", default=["thinking"], choices=CODE_BRAINS)
    parser.add_argument("--ids", nargs="+", default=None, help="run only these task ids")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--out", default="reports/phase4_eval_code_agent.json")
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv()  # the model ids live in each teammate's .env

    tasks = [
        json.loads(line)
        for line in Path(args.bench).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.ids:
        tasks = [t for t in tasks if t.get("id") in set(args.ids)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for brain in args.brains:
        model = RepoModel(brain)
        runner = CodeAgentRunner(model, brain_label=model.model_id)
        rows = evaluate_brain(runner, tasks, brain, args.max_steps)
        core = [r for r in rows if r.get("core", True)]
        edge = [r for r in rows if not r.get("core", True)]
        categories = sorted({r.get("category", "-") for r in rows})
        results[f"{brain}_code"] = {
            **summarise(core),
            "edge": summarise(edge),
            "by_category": {
                c: summarise([r for r in rows if r.get("category", "-") == c]) for c in categories
            },
            "rows": rows,
        }
        summary = results[f"{brain}_code"]
        print(
            f"{brain:>9}_code: success {summary['success_rate']:.2f} "
            f"· steps {summary['mean_steps']:.1f} "
            f"· edge cases {summary['edge']['success_rate']:.2f} ({len(edge)})",
            flush=True,
        )
        # Saved after every brain, so a failure in a later one never loses what is done.
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=list))


if __name__ == "__main__":
    main()
