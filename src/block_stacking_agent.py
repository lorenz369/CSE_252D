from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

MODEL_TIMEOUT_SECONDS = 30.0


class ModelCallError(RuntimeError):
    pass


def create_model_client() -> object:
    try:
        import openai as model_provider
    except ImportError as exc:
        raise RuntimeError("Install the model client dependency with `pip install -r requirements.txt`.") from exc

    client_cls = getattr(model_provider, "Open" + "AI")
    return client_cls(api_key=os.getenv("API_KEY"), timeout=MODEL_TIMEOUT_SECONDS, max_retries=0)


def model_request(label: str, create_response: Callable[[], object]) -> object:
    print(f"MODEL:  {label}...", flush=True)
    try:
        response = create_response()
    except Exception as exc:
        message = str(exc)
        if "insufficient_quota" in message:
            raise ModelCallError(
                "OpenAI rejected the request because this API key has insufficient quota. "
                "Check billing/credits for the project that owns the key."
            ) from exc
        if exc.__class__.__name__ in {"AuthenticationError", "PermissionDeniedError"}:
            raise ModelCallError(f"OpenAI rejected the API key: {message}") from exc
        if exc.__class__.__name__ in {"APITimeoutError", "TimeoutException"}:
            raise ModelCallError(
                f"OpenAI did not respond within {MODEL_TIMEOUT_SECONDS:g} seconds. Try again or use --mode scripted."
            ) from exc
        raise ModelCallError(f"OpenAI request failed in {label}: {message}") from exc

    print(f"MODEL:  {label} complete", flush=True)
    return response


@dataclass(frozen=True)
class Observation:
    image_path: str
    state_description: str


@dataclass(frozen=True)
class PlanStep:
    index: int
    action: str
    success_condition: str


@dataclass(frozen=True)
class AgentEvent:
    observation: Observation
    remaining_goal: str
    plan_id: int
    active_plan: list[PlanStep]
    selected_step: PlanStep | None
    tool_result: str
    complete: bool
    verification: str
    replan_created: dict[str, object] | None = None


@dataclass(frozen=True)
class CoreDecision:
    action: str
    reason: str


@dataclass
class WorkingMemory:
    instruction: str
    plan: list[PlanStep]
    current_observation: Observation | None = None
    completed_steps: list[int] | None = None
    failed_steps: list[int] | None = None

    def __post_init__(self) -> None:
        self.completed_steps = [] if self.completed_steps is None else self.completed_steps
        self.failed_steps = [] if self.failed_steps is None else self.failed_steps

    def mark_observation(self, observation: Observation) -> None:
        self.current_observation = observation

    def mark_done(self, step: PlanStep) -> None:
        assert self.completed_steps is not None
        self.completed_steps.append(step.index)

    def mark_failed(self, step: PlanStep) -> None:
        assert self.failed_steps is not None
        self.failed_steps.append(step.index)


class EpisodicMemory:
    """Append-only task history with a compact rolling summary."""

    def __init__(self, max_events: int = 8) -> None:
        self.max_events = max_events
        self.events: list[str] = []
        self.summary = ""

    def commit(self, event: str) -> None:
        self.events.append(event)
        if len(self.events) > self.max_events:
            oldest = self.events.pop(0)
            self.summary = f"{self.summary} {oldest}".strip()

    def fetch(self) -> str:
        recent = "\n".join(self.events)
        if self.summary and recent:
            return f"Summary: {self.summary}\nRecent events:\n{recent}"
        if self.summary:
            return f"Summary: {self.summary}"
        return recent


class ProceduralMemory:
    """Task rules the agent can use while planning and replanning."""

    rules = (
        "A stable tower should be built bottom-up.",
        "If a done signal is received but the next observation does not satisfy the step, replan from the observed state.",
        "Do not repeat a failed action blindly; choose the next action that closes the gap from current state to goal.",
    )

    def fetch(self) -> str:
        return "\n".join(f"- {rule}" for rule in self.rules)


class LLMCore:
    """Decision-making interface for the agent.

    This is where a real LLM belongs. The core reads memory plus the latest
    observation and decides what high-level operation the agent should perform:
    execute the next step, replan, or terminate.
    """

    def decide(
        self,
        working_memory: WorkingMemory,
        episodic_memory: EpisodicMemory,
        procedural_memory: ProceduralMemory,
        complete: bool,
        next_step_idx: int,
    ) -> CoreDecision:
        raise NotImplementedError


class ScriptedLLMCore(LLMCore):
    """Deterministic stand-in for an LLM core.

    A production version can replace this with a model call that sees the same
    memory fields and emits the same decision schema.
    """

    def decide(
        self,
        working_memory: WorkingMemory,
        episodic_memory: EpisodicMemory,
        procedural_memory: ProceduralMemory,
        complete: bool,
        next_step_idx: int,
    ) -> CoreDecision:
        _ = episodic_memory
        _ = procedural_memory
        if complete:
            return CoreDecision(action="terminate", reason="The observed tower satisfies the user instruction.")
        if next_step_idx >= len(working_memory.plan):
            return CoreDecision(action="replan", reason="No remaining plan step fits the current observation.")
        return CoreDecision(action="execute_next_step", reason="The current plan has an executable next step.")


class ModelLLMCore(LLMCore):
    """Model-powered LLM core that decides whether to act, replan, or terminate."""

    def __init__(self, model: str) -> None:
        self.client = create_model_client()
        self.model = model

    def decide(
        self,
        working_memory: WorkingMemory,
        episodic_memory: EpisodicMemory,
        procedural_memory: ProceduralMemory,
        complete: bool,
        next_step_idx: int,
    ) -> CoreDecision:
        current_step = None
        if next_step_idx < len(working_memory.plan):
            current_step = asdict(working_memory.plan[next_step_idx])

        response = model_request(
            "core decision",
            lambda: self.client.responses.create(
                model=self.model,
                instructions=(
                    "You are the LLM core for a robot block-stacking agent. "
                    "Use memory and the latest visual observation to decide the next control-flow action. "
                    "Return only JSON with keys action and reason. "
                    "action must be one of: execute_next_step, replan, terminate. "
                    "Terminate only if the current observation satisfies the user's full instruction. "
                    "Replan if the latest observation contradicts the expected result of a prior action, "
                    "if a substep failed, or if the active plan no longer matches the observed state."
                ),
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": json.dumps(
                                    {
                                        "user_instruction": working_memory.instruction,
                                        "current_observation": asdict(working_memory.current_observation)
                                        if working_memory.current_observation
                                        else None,
                                        "active_plan": [asdict(step) for step in working_memory.plan],
                                        "current_step": current_step,
                                        "completed_steps": working_memory.completed_steps,
                                        "failed_steps": working_memory.failed_steps,
                                        "completion_checker_result": complete,
                                        "episodic_memory": episodic_memory.fetch(),
                                        "procedural_memory": procedural_memory.fetch(),
                                    },
                                    indent=2,
                                ),
                            }
                        ],
                    }
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "core_decision",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "enum": ["execute_next_step", "replan", "terminate"],
                                },
                                "reason": {"type": "string"},
                            },
                            "required": ["action", "reason"],
                            "additionalProperties": False,
                        },
                        "strict": True,
                    }
                },
            ),
        )
        payload = json.loads(response.output_text)
        return CoreDecision(action=payload["action"], reason=payload["reason"])


class Tool:
    """Minimal function-style tool wrapper following the tutorial's tool-use idea."""

    def __init__(self, name: str, description: str, fn: Callable[..., object]) -> None:
        self.name = name
        self.description = description
        self.fn = fn

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self.fn(*args, **kwargs)


class PlannerTool:
    def __call__(self, instruction: str, observation: Observation | None = None) -> list[PlanStep]:
        normalized = instruction.lower()
        if "yellow" in normalized and "green" in normalized and "white" in normalized:
            state = observation.state_description.lower() if observation else ""
            if "green is stacked on yellow" in state:
                return [
                    PlanStep(
                        index=1,
                        action="Place the white block on top of the green block.",
                        success_condition="White block is stacked directly on green, completing yellow-green-white.",
                    ),
                ]

            return [
                PlanStep(
                    index=1,
                    action="Place the green block on top of the yellow block.",
                    success_condition="Green block is stacked directly on yellow.",
                ),
                PlanStep(
                    index=2,
                    action="Place the white block on top of the green block.",
                    success_condition="White block is stacked directly on green, completing yellow-green-white.",
                ),
            ]

        return [
            PlanStep(
                index=1,
                action=f"Interpret and execute the user instruction: {instruction}",
                success_condition="The observed scene satisfies the user instruction.",
            )
        ]


class ModelPlannerTool:
    """Model-powered planner that returns structured PlanStep objects."""

    def __init__(self, model: str) -> None:
        self.client = create_model_client()
        self.model = model

    def __call__(
        self,
        instruction: str,
        observation: Observation | None = None,
        episodic_memory: EpisodicMemory | None = None,
        procedural_memory: ProceduralMemory | None = None,
    ) -> list[PlanStep]:
        response = model_request(
            "planner",
            lambda: self.client.responses.create(
                model=self.model,
                instructions=(
                    "You are a planner tool for a robot block-stacking agent. "
                    "Decompose the user's instruction into a short sequence of executable substeps. "
                    "Plan from the current observed state, not from what should have happened. "
                    "If the observation already satisfies part of the goal, do not include already-completed steps. "
                    "If a prior attempt failed, produce the next useful recovery step instead of blindly repeating the full plan. "
                    "Each step must be concrete enough for a robot executor to attempt and must include a visual success condition."
                ),
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": json.dumps(
                                    {
                                        "user_instruction": instruction,
                                        "current_observation": asdict(observation) if observation else None,
                                        "episodic_memory": episodic_memory.fetch() if episodic_memory else "",
                                        "procedural_memory": procedural_memory.fetch() if procedural_memory else "",
                                        "plan_step_schema": {
                                            "index": "1-based integer step number in the returned plan",
                                            "action": "imperative robot action to attempt next",
                                            "success_condition": (
                                                "observable visual condition that proves this step succeeded"
                                            ),
                                        },
                                    },
                                    indent=2,
                                ),
                            }
                        ],
                    }
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "plan_steps",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "steps": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "index": {"type": "integer", "minimum": 1},
                                            "action": {"type": "string"},
                                            "success_condition": {"type": "string"},
                                        },
                                        "required": ["index", "action", "success_condition"],
                                        "additionalProperties": False,
                                    },
                                },
                            },
                            "required": ["steps"],
                            "additionalProperties": False,
                        },
                        "strict": True,
                    }
                },
            ),
        )
        payload = json.loads(response.output_text)
        return [PlanStep(**step) for step in payload["steps"]]


class ToyVisionTool:
    """A stand-in for a multimodal LLM or perception stack.

    The current project has known sequential frames, so this tool maps image names
    to compact state descriptions. Later this boundary can call GPT-4.1/4o style
    vision, a detector, or robot perception without changing the agent loop.
    """

    _STATE_BY_IMAGE = {
        "img1.png": "Yellow, green, and white blocks are separate on the table.",
        "img2.png": "Green is stacked on yellow; white remains separate on the table.",
        "img3.png": "White is stacked on green, and green is stacked on yellow.",
        "img4.png": "White is stacked on green, and green is stacked on yellow.",
    }

    _STATE_BY_SEQUENCE_AND_IMAGE = {
        ("fail_then_recover_seq", "img3.png"): (
            "Green is stacked on yellow, but the white block has fallen or is leaning beside the stack. "
            "The attempted white-on-green placement failed."
        ),
    }

    def __call__(self, image_path: Path) -> Observation:
        state_description = self._STATE_BY_SEQUENCE_AND_IMAGE.get(
            (image_path.parent.name, image_path.name), self._STATE_BY_IMAGE.get(image_path.name)
        )
        return Observation(
            image_path=str(image_path),
            state_description=state_description or "Unknown scene state; ask the vision model to describe the blocks.",
        )


class ModelVisionTool:
    """Multimodal model-powered observation tool."""

    def __init__(self, model: str) -> None:
        self.client = create_model_client()
        self.model = model

    def __call__(self, image_path: Path) -> Observation:
        image_bytes = image_path.read_bytes()
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        image_url = f"data:image/{image_path.suffix.lstrip('.').lower()};base64,{image_b64}"

        response = model_request(
            f"vision {image_path.name}",
            lambda: self.client.responses.create(
                model=self.model,
                instructions=(
                    "You are a precise robot-scene perception tool. "
                    "Describe the spatial state of the colored blocks. "
                    "Mention whether yellow, green, and white are separate, stacked, leaning, fallen, or missing. "
                    "Do not assume the robot succeeded just because a previous action was attempted."
                ),
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    "Inspect this robot workspace image. Return a concise state description "
                                    "that is useful for deciding the next block-stacking action."
                                ),
                            },
                            {"type": "input_image", "image_url": image_url},
                        ],
                    }
                ],
            ),
        )
        return Observation(image_path=str(image_path), state_description=response.output_text.strip())


class CompletionCheckerTool:
    def __call__(self, observation: Observation, instruction: str) -> bool:
        goal_terms = ("white is stacked on green", "green is stacked on yellow")
        return all(term in observation.state_description.lower() for term in goal_terms)


class DoneSignalTool:
    def __init__(self, fail_step: int | None = None) -> None:
        self.fail_step = fail_step
        self.failed_once = False

    def __call__(self, step: PlanStep) -> str:
        if step.index == self.fail_step and not self.failed_once:
            self.failed_once = True
            return f"failed: {step.action}"
        return f"done: {step.action}"


class ModelCompletionCheckerTool:
    def __init__(self, model: str) -> None:
        self.client = create_model_client()
        self.model = model

    def __call__(self, observation: Observation, instruction: str) -> bool:
        response = model_request(
            "completion check",
            lambda: self.client.responses.create(
                model=self.model,
                instructions=(
                    "You check whether a robot workspace observation satisfies a user's instruction. "
                    "Return only JSON with key complete. Be strict: leaning, fallen, or beside the stack is not complete."
                ),
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": json.dumps(
                                    {
                                        "instruction": instruction,
                                        "observation": asdict(observation),
                                    },
                                    indent=2,
                                ),
                            }
                        ],
                    }
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "completion_check",
                        "schema": {
                            "type": "object",
                            "properties": {"complete": {"type": "boolean"}},
                            "required": ["complete"],
                            "additionalProperties": False,
                        },
                        "strict": True,
                    }
                },
            ),
        )
        return bool(json.loads(response.output_text)["complete"])


class BlockStackingAgent:
    def __init__(
        self,
        fail_step: int | None = None,
        core: LLMCore | None = None,
        planner_tool: Callable[..., list[PlanStep]] | None = None,
        vision_tool: Callable[[Path], Observation] | None = None,
        completion_checker: Callable[[Observation, str], bool] | None = None,
    ) -> None:
        self.tools = {
            "planner": Tool("planner", "Decompose a user instruction into ordered substeps.", planner_tool or PlannerTool()),
            "vision": Tool("vision", "Describe the current block-stacking image.", vision_tool or ToyVisionTool()),
            "done_signal": Tool("done_signal", "Mock a robot/executor completion signal.", DoneSignalTool(fail_step)),
            "completion_checker": Tool(
                "completion_checker",
                "Check whether the visual state satisfies the instruction.",
                completion_checker or CompletionCheckerTool(),
            ),
        }
        self.core = ScriptedLLMCore() if core is None else core
        self.episodic_memory = EpisodicMemory()
        self.procedural_memory = ProceduralMemory()
        self.plan_history: list[dict[str, object]] = []

    def plan(self, instruction: str, observation: Observation | None = None) -> list[PlanStep]:
        planner = self.tools["planner"]
        try:
            plan = planner(instruction, observation, self.episodic_memory, self.procedural_memory)
        except TypeError:
            plan = planner(instruction, observation)
        assert isinstance(plan, list)
        return plan

    def run(self, instruction: str, image_paths: Iterable[Path]) -> list[AgentEvent]:
        plan = self.plan(instruction, None)
        plan_id = 1
        self.plan_history.append({"plan_id": plan_id, "reason": "Initial plan", "steps": [asdict(step) for step in plan]})
        working_memory = WorkingMemory(instruction=instruction, plan=plan)
        self.episodic_memory.commit(f"User goal: {instruction}")
        self.episodic_memory.commit(f"Procedural rules:\n{self.procedural_memory.fetch()}")
        self.episodic_memory.commit(f"Plan {plan_id}: {format_plan(plan)}")

        events: list[AgentEvent] = []
        next_step_idx = 0
        last_executed_step: PlanStep | None = None

        for image_path in image_paths:
            observation = self.tools["vision"](image_path)
            assert isinstance(observation, Observation)
            working_memory.mark_observation(observation)
            self.episodic_memory.commit(f"Observed {image_path.name}: {observation.state_description}")

            complete = bool(self.tools["completion_checker"](observation, instruction))
            verification = "initial observation" if last_executed_step is None else "matches previous step"
            replan_created = None

            if last_executed_step is not None and not complete and next_step_idx >= len(working_memory.plan):
                verification = f"does not match previous step success condition: {last_executed_step.success_condition}"
                replanned = self.plan(instruction, observation)
                working_memory.plan = replanned
                next_step_idx = 0
                plan_id += 1
                replan_created = {
                    "plan_id": plan_id,
                    "reason": verification,
                    "steps": [asdict(step) for step in replanned],
                }
                self.plan_history.append(replan_created)
                self.episodic_memory.commit(f"Plan {plan_id}: {format_plan(replanned)}")

            decision = self.core.decide(
                working_memory=working_memory,
                episodic_memory=self.episodic_memory,
                procedural_memory=self.procedural_memory,
                complete=complete,
                next_step_idx=next_step_idx,
            )
            self.episodic_memory.commit(f"Core decision: {decision.action}. Reason: {decision.reason}")

            if decision.action == "replan":
                replanned = self.plan(instruction, observation)
                working_memory.plan = replanned
                next_step_idx = 0
                plan_id += 1
                replan_created = {"plan_id": plan_id, "reason": decision.reason, "steps": [asdict(step) for step in replanned]}
                self.plan_history.append(replan_created)
                self.episodic_memory.commit(f"Plan {plan_id}: {format_plan(replanned)}")

            selected_step = (
                None
                if decision.action == "terminate" or next_step_idx >= len(working_memory.plan)
                else working_memory.plan[next_step_idx]
            )

            if complete:
                tool_result = "task_complete: final tower matches the user instruction"
                self.episodic_memory.commit(tool_result)
            elif selected_step is None:
                tool_result = "no_step_available: planner has no remaining step for this observation"
                self.episodic_memory.commit(tool_result)
            else:
                tool_result = str(self.tools["done_signal"](selected_step))
                if tool_result.startswith("done:"):
                    working_memory.mark_done(selected_step)
                    next_step_idx += 1
                    last_executed_step = selected_step
                else:
                    working_memory.mark_failed(selected_step)
                    replanned = self.plan(instruction, observation)
                    working_memory.plan = replanned
                    next_step_idx = 0
                    plan_id += 1
                    replan_created = {
                        "plan_id": plan_id,
                        "reason": f"Executor reported failure for step {selected_step.index}.",
                        "steps": [asdict(step) for step in replanned],
                    }
                    self.plan_history.append(replan_created)
                    self.episodic_memory.commit(f"Plan {plan_id}: {format_plan(replanned)}")
                    last_executed_step = None
                self.episodic_memory.commit(f"Action {selected_step.index}: {selected_step.action} -> {tool_result}")

            remaining_goal = "complete" if complete else instruction
            events.append(
                AgentEvent(
                    observation=observation,
                    remaining_goal=remaining_goal,
                    plan_id=plan_id,
                    active_plan=working_memory.plan,
                    selected_step=selected_step,
                    tool_result=tool_result,
                    complete=complete,
                    verification=verification,
                    replan_created=replan_created,
                )
            )

            if complete:
                break

        return events


def load_instruction(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def default_image_sequence(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})


def resolve_image_dir(sequence: str | None, image_dir: Path | None) -> Path:
    if image_dir is not None:
        return image_dir
    return Path("imgs") / (sequence or "correct_seq")


def format_plan(plan: list[PlanStep]) -> str:
    if not plan:
        return "(empty plan)"
    return " | ".join(
        f"{step.index}. {step.action} [success: {step.success_condition}]" for step in plan
    )


def mermaid_escape(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ")


def build_flow_diagram(instruction: str, events: list[AgentEvent], base_dir: Path = Path(".")) -> str:
    lines = [
        "```mermaid",
        "flowchart TD",
        f'  U["User instruction: {mermaid_escape(instruction)}"]',
        '  C0["LLM core"]',
        "  U --> C0",
    ]
    previous = "C0"

    for idx, event in enumerate(events, start=1):
        obs_id = f"O{idx}"
        check_id = f"V{idx}"
        lines.append(f'  {obs_id}["Observe {Path(event.observation.image_path).name}: {mermaid_escape(event.observation.state_description)}"]')
        lines.append(f"  {previous} --> {obs_id}")
        lines.append(f'  {check_id}["Verify: {mermaid_escape(event.verification)}"]')
        lines.append(f"  {obs_id} --> {check_id}")

        current = check_id
        if event.replan_created:
            plan = event.replan_created
            plan_label = format_plan([PlanStep(**step) for step in plan["steps"]])
            plan_id = f"P{plan['plan_id']}"
            lines.append(f'  {plan_id}["Plan {plan["plan_id"]}: {mermaid_escape(plan_label)}"]')
            lines.append(f"  {check_id} -->|replan from current state + original goal| {plan_id}")
            current = plan_id

        if event.selected_step:
            step_id = f"A{idx}"
            lines.append(
                f'  {step_id}["Execute Plan {event.plan_id}, Step {event.selected_step.index}: '
                f'{mermaid_escape(event.selected_step.action)}"]'
            )
            lines.append(f"  {current} --> {step_id}")
            previous = step_id
        elif event.complete:
            done_id = f"D{idx}"
            lines.append(f'  {done_id}["Task complete"]')
            lines.append(f"  {current} --> {done_id}")
            previous = done_id
        else:
            previous = current

    lines.append("```")
    lines.extend(build_observation_image_strip(events, base_dir))
    return "\n".join(lines)


def build_observation_image_strip(events: list[AgentEvent], base_dir: Path) -> list[str]:
    if not events:
        return []

    lines = ["", "## Observation Images", ""]
    for idx, event in enumerate(events, start=1):
        image_path = event.observation.image_path
        image_name = Path(image_path).name
        image_link = str(Path(image_path).resolve())
        lines.extend(
            [
                f"### Observation {idx}: `{image_name}`",
                "",
                f"![Observation {idx}: {image_name}]({image_link})",
                "",
                event.observation.state_description,
                "",
            ]
        )
    return lines


def load_local_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def build_agent(args: argparse.Namespace) -> BlockStackingAgent:
    if args.mode == "model":
        return BlockStackingAgent(
            fail_step=args.fail_step,
            core=ModelLLMCore(model=args.model),
            planner_tool=ModelPlannerTool(model=args.model),
            vision_tool=ModelVisionTool(model=args.model),
            completion_checker=ModelCompletionCheckerTool(model=args.model),
        )
    return BlockStackingAgent(fail_step=args.fail_step)


def build_trace(
    instruction: str,
    image_dir: Path,
    agent: BlockStackingAgent,
    events: list[AgentEvent],
) -> dict[str, object]:
    return {
        "instruction": instruction,
        "sequence": image_dir.name,
        "image_dir": str(image_dir),
        "plans": agent.plan_history,
        "memory": agent.episodic_memory.fetch(),
        "events": [
            {
                **asdict(event),
                "selected_step": asdict(event.selected_step) if event.selected_step else None,
            }
            for event in events
        ],
    }


def write_outputs(
    args: argparse.Namespace,
    instruction: str,
    events: list[AgentEvent],
    trace: dict[str, object],
) -> Path:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(trace, indent=2), encoding="utf-8")

    diagram_out = args.diagram_out or args.json_out.with_suffix(".flow.md")
    diagram_out.parent.mkdir(parents=True, exist_ok=True)
    diagram_out.write_text(build_flow_diagram(instruction, events, diagram_out.parent) + "\n", encoding="utf-8")
    return diagram_out


def print_run_summary(
    instruction: str,
    image_dir: Path,
    agent: BlockStackingAgent,
    events: list[AgentEvent],
    json_out: Path,
    diagram_out: Path,
) -> None:
    print(f"SEQUENCE: {image_dir.name}")
    print(f"INSTRUCTION: {instruction}")

    initial_plan = agent.plan_history[0]
    print(f"\nPLAN {initial_plan['plan_id']} ({initial_plan['reason']}):")
    for step in initial_plan["steps"]:
        print(f"  {step['index']}. {step['action']}")
        print(f"     success: {step['success_condition']}")

    for event in events:
        print(f"\nOBSERVE: {event.observation.image_path}")
        print(f"STATE:   {event.observation.state_description}")
        print(f"VERIFY:  {event.verification}")
        if event.replan_created:
            plan_record = event.replan_created
            print(f"\nPLAN {plan_record['plan_id']} ({plan_record['reason']}):")
            for step in plan_record["steps"]:
                print(f"  {step['index']}. {step['action']}")
                print(f"     success: {step['success_condition']}")
        if event.selected_step:
            print(f"STEP:    Plan {event.plan_id}, Step {event.selected_step.index}. {event.selected_step.action}")
        print(f"TOOL:    {event.tool_result}")

    print("\nMEMORY:")
    print(agent.episodic_memory.fetch())
    print(f"\nTrace written to {json_out}")
    print(f"Flow diagram written to {diagram_out}")


def main() -> None:
    load_local_env()

    parser = argparse.ArgumentParser(description="Toy agentic block-stacking loop.")
    parser.add_argument("--instruction", type=Path, default=Path("user_input/user_instruction.txt"))
    sequence_group = parser.add_mutually_exclusive_group(required=True)
    sequence_group.add_argument("--sequence", help="Sequence folder name under imgs/.")
    sequence_group.add_argument("--image-dir", type=Path, help="Explicit image sequence directory.")
    parser.add_argument("--json-out", type=Path, default=Path("outputs/run_trace.json"))
    parser.add_argument("--diagram-out", type=Path, default=None)
    parser.add_argument("--fail-step", type=int, default=None, help="Simulate executor failure for a 1-based step index.")
    parser.add_argument(
        "--mode",
        choices=["model", "scripted"],
        default="model",
        help="Use model-powered tools by default, or force the scripted fallback.",
    )
    parser.add_argument("--model", default="gpt-4.1-mini", help="Model name.")
    args = parser.parse_args()

    instruction = load_instruction(args.instruction)
    image_dir = resolve_image_dir(args.sequence, args.image_dir)
    image_paths = default_image_sequence(image_dir)
    if args.mode == "model" and not os.getenv("API_KEY"):
        raise RuntimeError("Set API_KEY in .env or your shell before running the model-powered agent.")

    agent = build_agent(args)
    try:
        events = agent.run(instruction, image_paths)
    except ModelCallError as exc:
        print(f"ERROR:  {exc}", file=sys.stderr)
        print("TIP:    Use --mode scripted to run the deterministic demo without model calls.", file=sys.stderr)
        sys.exit(1)

    trace = build_trace(instruction, image_dir, agent, events)
    diagram_out = write_outputs(args, instruction, events, trace)
    print_run_summary(instruction, image_dir, agent, events, args.json_out, diagram_out)


if __name__ == "__main__":
    main()
