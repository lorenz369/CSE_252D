# Toy Block-Stacking Agent

This repo is a tiny prototype for an agentic robot-planning loop. The point is
not physical robot control yet. The point is the decision loop around execution:

1. read the user instruction,
2. observe the current image,
3. make or update a plan,
4. execute one substep,
5. verify the next observation against the intended state,
6. continue, terminate, or replan.

The default instruction is stored in `user_input/user_instruction.txt`:

```text
Stack the 3 blocks into a tower. Yellow on bottom, green in middle, white on top.
```

## Install

Use Python 3 and install the OpenAI client dependency:

```bash
python3 -m pip install -r requirements.txt
```

Create a local environment file for your API key:

```bash
cp .env.example .env
```

Then edit `.env` so it contains your real key:

```bash
API_KEY=your_real_key_here
```

`.env` is ignored by git, so the key should stay local. `.env.example` is safe
to commit because it only contains a placeholder.

## Run

Every run must explicitly choose the image sequence that gets passed to the
agent.

Run the default successful sequence with the model-powered tools:

```bash
python3 src/block_stacking_agent.py --sequence correct_seq
```

Run the failure-and-recovery sequence with the model-powered tools:

```bash
python3 src/block_stacking_agent.py --sequence fail_then_recover_seq
```

Run without any API calls using the deterministic scripted fallback:

```bash
python3 src/block_stacking_agent.py --mode scripted --sequence correct_seq
```

Run the scripted recovery scenario:

```bash
python3 src/block_stacking_agent.py --mode scripted --sequence fail_then_recover_seq
```

Use an image folder outside `imgs/`:

```bash
python3 src/block_stacking_agent.py --image-dir path/to/some_other_seq
```

Useful optional flags:

```bash
python3 src/block_stacking_agent.py \
  --sequence fail_then_recover_seq \
  --model gpt-4.1-mini \
  --json-out outputs/run_trace_model_failure.json
```

The run prints a readable trace and writes:

```text
outputs/run_trace.json
outputs/run_trace.flow.md
```

## Agent Logic

The current system has model-powered and scripted versions of the same tool
boundaries. The control loop does not care which implementation is plugged in.

```mermaid
flowchart TD
  U["User instruction"]
  I["Current image"]
  M["Working memory<br/>active plan, current observation,<br/>completed steps, failed steps"]
  E["Episodic memory<br/>recent observations, actions,<br/>tool results, replans"]
  P["Procedural memory<br/>bottom-up stacking, verify after done,<br/>replan on mismatch"]
  C["LLM core<br/>decides execute_next_step, replan, terminate"]
  PT["Planner tool<br/>returns ordered PlanStep objects"]
  VT["Vision tool<br/>image -> state description"]
  XT["Done signal / executor<br/>mock robot action result"]
  CT["Completion checker<br/>does observation satisfy goal?"]
  VFY{"Does the observed state<br/>match the intended state?"}
  DONE["Terminate<br/>task complete"]

  U --> C
  I --> VT
  VT --> M
  M --> C
  E --> C
  P --> C
  C -->|"needs plan or recovery"| PT
  PT --> M
  C -->|"execute next substep"| XT
  XT -->|"done signal"| I
  VT --> CT
  CT --> C
  CT --> VFY
  VFY -->|"yes"| C
  VFY -->|"full goal satisfied"| DONE
  VFY -->|"no, verification failed"| PT
```

The key design idea is verification after every action. The executor can say
`done`, but the agent still checks the next image. If the new observation does
not satisfy the previous step's success condition, the agent replans from the
current observed state instead of pretending the action worked.

## Recovery Example

In `fail_then_recover_seq`, the robot tries to put white on green. The executor
returns `done`, but the next image shows that white has fallen or is leaning
beside the stack. That verification step is a failure, so the agent replans from
the current observation and tries the remaining useful step again.

```mermaid
flowchart TD
  U["User instruction:<br/>Yellow on bottom, green in middle, white on top"]
  C0["LLM core"]
  U --> C0

  O1["Observe img1.png:<br/>yellow, green, and white are separate"]
  C0 --> O1
  V1["Verify:<br/>initial observation"]
  O1 --> V1
  A1["Execute Plan 1, Step 1:<br/>place green on yellow"]
  V1 --> A1

  O2["Observe img2.png:<br/>green is stacked on yellow;<br/>white remains separate"]
  A1 --> O2
  V2["Verify:<br/>matches previous step"]
  O2 --> V2
  A2["Execute Plan 1, Step 2:<br/>place white on green"]
  V2 --> A2

  O3["Observe img3.png:<br/>green is on yellow, but white has fallen<br/>or is leaning beside the stack"]
  A2 --> O3
  V3["Verify: FAIL<br/>does not match expected state:<br/>white should be stacked directly on green"]
  O3 --> V3
  P2["Replan from current state:<br/>only remaining useful step is<br/>place white on green"]
  V3 --> P2
  A3["Execute Plan 2, Step 1:<br/>place white on green"]
  P2 --> A3

  O4["Observe img4.png:<br/>white is stacked on green;<br/>green is stacked on yellow"]
  A3 --> O4
  V4["Verify:<br/>matches previous step"]
  O4 --> V4
  D4["Task complete"]
  V4 --> D4

  classDef fail fill:#ffdddd,stroke:#cc0000,color:#660000,stroke-width:2px;
  classDef replan fill:#fff3cd,stroke:#b8860b,color:#5c4300,stroke-width:2px;
  class V3 fail;
  class P2 replan;
```

The same run also writes a generated Mermaid file:

[outputs/run_trace_fail_then_recover.flow.md](outputs/run_trace_fail_then_recover.flow.md)

The visual sequence for that trace is:

| Observation | Image | Meaning |
| --- | --- | --- |
| `img1.png` | ![Observation 1](imgs/fail_then_recover_seq/img1.png) | All blocks are separate. |
| `img2.png` | ![Observation 2](imgs/fail_then_recover_seq/img2.png) | Green is stacked on yellow; white remains separate. |
| `img3.png` | ![Observation 3](imgs/fail_then_recover_seq/img3.png) | Verification fails: white is fallen or leaning beside the stack. |
| `img4.png` | ![Observation 4](imgs/fail_then_recover_seq/img4.png) | Recovery succeeds: white is stacked on green, green on yellow. |

## Code Structure

The main file is `src/block_stacking_agent.py`.

- `Observation`, `PlanStep`, `AgentEvent`, and `CoreDecision` are the structured
  records passed around the agent.
- `WorkingMemory` stores the current task state: instruction, active plan,
  current observation, completed steps, and failed steps.
- `EpisodicMemory` stores the trace of what has happened so far.
- `ProceduralMemory` stores fixed rules about bottom-up stacking and replanning.
- `PlannerTool` and `ModelPlannerTool` produce substeps.
- `ToyVisionTool` and `ModelVisionTool` turn images into state descriptions.
- `CompletionCheckerTool` and `ModelCompletionCheckerTool` decide whether the
  final goal is satisfied.
- `DoneSignalTool` mocks a robot/executor response.
- `ScriptedLLMCore` and `ModelLLMCore` decide whether to execute, replan, or
  terminate.

## Image Sequences

`imgs/correct_seq/` is the clean success case:

- `img1.png`: all blocks are separate.
- `img2.png`: green has been placed on yellow.
- `img3.png`: white has been placed on green, completing the tower.

`imgs/fail_then_recover_seq/` demonstrates recovery:

- `img1.png`: all blocks are separate.
- `img2.png`: green has been placed on yellow.
- `img3.png`: white placement failed; white is fallen or leaning beside stack.
- `img4.png`: white is successfully stacked on green.

Any folder under `imgs/` can be passed with `--sequence`. The agent reads image
files in filename order, so new scenarios should use names like
`01_start.png`, `02_failed_attempt.png`, and `03_recovered.png`.

## Outputs

The JSON trace includes:

- the instruction,
- selected image sequence,
- all plans and replans,
- episodic memory,
- every observation/action/verification event.

The Mermaid flow diagram is generated from the same events. It shows the actual
observe, verify, execute, replan, and terminate path taken during the run.

## Next Steps

The upgrade path is to keep the same tool boundaries and replace one boundary at
a time:

1. Use `ModelLLMCore` instead of `ScriptedLLMCore`.
2. Use `ModelPlannerTool` instead of `PlannerTool`.
3. Use `ModelVisionTool` instead of `ToyVisionTool`.
4. Replace `DoneSignalTool` with a robot action interface that returns success,
   failure, or needs-replan.

The memory layer is already shaped around that future interface: failed actions
are recorded, observations are retained, and the planner can be called again
from the current observed state.
