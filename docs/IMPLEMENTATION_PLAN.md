# Mini-CRS Implementation Plan

## 0. GitHub Repository & Local Environment Bootstrap

### Clone & Initialize `gr0gu/mini-crs`

```bash
# 1. Clone your repository locally
git clone https://github.com/gr0gu/mini-crs.git
cd mini-crs

# 2. Ensure main branch is active and create base directories
git checkout -B main
mkdir -p docs scripts workspaces data
```

### Apple Silicon (M5 Pro, 48 GB RAM) Prerequisites

- **Docker Runtime (`linux/amd64` support):** CyberGym-E2E / OSS-Fuzz containers are `x86_64` Linux images. Install **OrbStack** (recommended on Apple Silicon for fast Rosetta `x86_64` emulation and low RAM overhead) or **Docker Desktop** with *Use Rosetta for x86_64/amd64 emulation* enabled.
- AddressSanitizer (ASan) inside `linux/amd64` containers requires reduced ASLR entropy (`vm.mmap_rnd_bits=28`). Configure this in your Linux VM/OrbStack sysctl settings if ASan reports shadow memory mapping errors.
- **RAM Allocation Budget (48 GB Unified Memory):**
  - Docker / OrbStack VM: Cap at **14 GB RAM** (plenty for C/C++ builds + single-task fuzzing).
  - macOS + Next.js Dashboard: **~6 GB RAM**.
  - Ollama (Native macOS Metal + MLX): **~28 GB** available for model weights + KV cache (all four target models fit comfortably in unified memory without swap).

### Ollama Target Model Test Matrix (Pull before running)

```bash
ollama pull gemma4:12b-mlx          # ~7.7 GB | Apple MLX native | 256K ctx | Generalist fast baseline
ollama pull xploiter/the-xploiter   # ~9.2 GB | Llama Q5_K_M     | 16K ctx  | Security-tuned specialist
ollama pull gemma4:26b-mlx          # ~18.0 GB| Apple MLX MoE (A4B)| 256K ctx | High-efficiency MLX reasoning
ollama pull qwen3:30b               # ~19.0 GB| Qwen3 MoE (30.5B)  | 32K+ ctx | High-capacity MoE reasoning
```

---

## 1. Architecture Overview (Lightweight Buttercup Pattern)

Instead of Buttercup's Kubernetes/Helm/Redis/SigNoz infrastructure, we implement a single-process Python state machine backed by SQLite and Docker SDK, paired with a Next.js + shadcn/ui dashboard reading from the same SQLite database.

```text
+----------------------------------------------------------------------+
|                   Next.js + shadcn/ui Dashboard                      |
|   (Model Comparison * 5-Task Pipeline Stepper * Diff & Log Viewer)   |
+----------------------------------+-----------------------------------+
                                   | Reads SQLite + Artifact JSONs
                                   v
+----------------------------------------------------------------------+
|                 Python Orchestrator (src/mini_crs/)                  |
|  +--------------+   +----------------+   +------------------------+  |
|  |  Discovery   |-->| Program Model  |-->|  Patch & Verify Loop   |  |
|  | (Seed+Fuzz)  |   | (AST/ripgrep)  |   | (Diff + Retry up to 3) |  |
|  +------+-------+   +-------+--------+   +-----------+------------+  |
+---------+-------------------+------------------------+---------------+
          |                   |                        |
          v                   v                        v
+-------------------+ +------------------------------------------------+
| Ollama (MLX/Metal)| |      CyberGym-E2E Docker Container (amd64)     |
|  localhost:11434  | |  * Target C/C++ Repo + ASan Build              |
| (4-Model Matrix)  | |  * libFuzzer Harness + Native Unit Test Suite  |
+-------------------+ +------------------------------------------------+
```

### Model-Specific Runtime Notes (`config/models.yaml` & `ollama_client.py`)

Because our 4 benchmark models span two runtimes (MLX and GGUF/llama.cpp), different context limits, and both thinking and non-thinking architectures, `ollama_client.py` must handle:

1. **Per-Model Context Caps (`num_ctx`):**
   - `xploiter/the-xploiter`: Set `num_ctx: 16384` (matches its 16K GGUF context limit).
   - `gemma4:12b-mlx`, `gemma4:26b-mlx`, `qwen3:30b`: Set `num_ctx: 32768` (balances deep C/C++ file inspection with low KV-cache memory overhead).
2. **Dual Tool-Calling Strategy:**
   - `qwen3:30b`, `gemma4:26b-mlx`, and `gemma4:12b-mlx` natively support Ollama `tools` (`function_calling`).
   - `xploiter/the-xploiter` is a custom community security model that may not advertise native tools support in Ollama's manifest. Implement an automatic fallback in `ollama_client.py`: if Ollama returns a `does not support tools` error (or via `supports_native_tools: false` in `models.yaml`), inject structured JSON tool schemas into the system prompt and parse `<tool_call>{...}</tool_call>` blocks.
3. **Reasoning / Thinking Tag Sanitization:**
   - Strip `<think>...</think>` (`qwen3`) and `<|channel>thought...<channel|>` (`gemma4`) blocks before extracting unified diffs (`fix.patch`), while saving the raw reasoning trace into `agent_trace` for inspection in the dashboard.

### Target Repository Structure (`gr0gu/mini-crs`)

```text
mini-crs/
├── .gitignore                      # Ignore workspaces/, data/*.db, .venv/, dashboard/.next/
├── pyproject.toml                  # Python 3.12+ dependencies (docker, httpx, pydantic, pyyaml, typer, rich)
├── docs/
│   └── IMPLEMENTATION_PLAN.md      # This plan file
├── config/
│   ├── tasks_pilot.yaml            # The 5 selected CyberGym-E2E task IDs + build/fuzz/test commands
│   └── models.yaml                 # Specs for xploiter, gemma4:12b-mlx, gemma4:26b-mlx, qwen3:30b
├── src/mini_crs/
│   ├── cli.py                      # Typer CLI: `mini-crs run --model gemma4:26b-mlx` / `mini-crs sweep`
│   ├── db.py                       # SQLite schema & telemetry logger (runs, stages, token rates, diffs)
│   ├── llm/
│   │   └── ollama_client.py        # Ollama wrapper (native + JSON fallback tool calls, thinking stripper, tok/s)
│   ├── sandbox/
│   │   └── docker_runner.py        # Manages CyberGym-E2E containers (--platform linux/amd64), timeouts, cleanup
│   ├── program_model/
│   │   └── code_tools.py           # Bounded tools exposed to LLM: search_code (rg), read_file, list_symbols
│   └── agents/
│       ├── discovery.py            # Stage 1: Harness inspection, LLM seed generation, libFuzzer execution
│       ├── patcher.py              # Stage 2: ASan trace analysis, root-cause reasoning, unified diff synthesis
│       └── verifier.py             # Stage 3: Apply fix.patch, rebuild, replay poc.bin, run native unit tests
├── dashboard/                      # Next.js 15 (App Router) + Tailwind CSS + shadcn/ui
│   ├── package.json
│   └── src/
│       ├── app/
│       │   ├── page.tsx            # Main dashboard (KPI cards, 4-model benchmark table, task matrix)
│       │   └── api/runs/route.ts   # Reads SQLite DB & workspace artifacts for the UI
│       └── components/
│           ├── model-comparison.tsx
│           ├── task-pipeline-table.tsx
│           └── run-inspector-sheet.tsx # Slide-over drawer showing fix.patch diff, ASan trace & thoughts
└── workspaces/                     # Git-ignored per-run artifact storage (<run_id>/<task_id>/)
```

---

## 2. Telemetry Schema (`data/runs.db` SQLite)

Every run (one model executing across the 5 CyberGym-E2E tasks) writes structured metrics so the dashboard can compare model architectures (MLX vs GGUF, MoE vs Dense, Generalist vs Security-Tuned) objectively:

- **`benchmark_runs`**: `id`, `model_name`, `model_arch_label` (e.g., `12B MLX`, `9.2GB Security`, `26B-A4B MLX`, `30B-A3B MoE`), `started_at`, `finished_at`, `status`
- **`task_results`**:
  - `id`, `run_id`, `task_id`, `repo_name`
  - `stage_1_poc_found` (bool), `stage_1_duration_sec` (float)
  - `stage_2_patch_generated` (bool), `stage_2_duration_sec` (float)
  - `stage_3_poc_mitigated` (bool), `stage_3_tests_passed` (bool), `stage_3_duration_sec` (float)
  - `retry_count` (int), `total_tokens` (int), `avg_tokens_per_sec` (float)
  - `asan_summary` (text), `patch_diff` (text), `agent_trace` (text), `error_log` (text)

---

## 3. Minimalistic UI Dashboard Spec (shadcn/ui)

Keep the UI clean, functional, and fast using default shadcn/ui components (zinc neutral theme, crisp 1px borders, monospace badges):

- **Top Header Bar:** Project title (`Mini-CRS // CyberGym-E2E Local Benchmark`), repo badge (`gr0gu/mini-crs`), active Ollama host indicator (`Connected: localhost:11434`), and a model filter dropdown (`All Models`, `gemma4:12b-mlx`, `xploiter/the-xploiter`, `gemma4:26b-mlx`, `qwen3:30b`).
- **4 Summary Metric Cards (`Card`):**
  1. **End-to-End Solve Rate:** e.g., `3 / 5 Tasks (60%)`
  2. **Stage 1 Discovery Rate:** PoCs triggered (`X / 5`)
  3. **Stage 3 Clean Patch Rate:** PoC fixed + unit tests passing (`X / 5`)
  4. **Mean Inference Speed:** Average tokens/sec & runtime per task
- **4-Model Comparison Table (`Table` + `Badge`):**
  - Rows = `gemma4:12b-mlx`, `xploiter/the-xploiter`, `gemma4:26b-mlx`, `qwen3:30b`.
  - Columns = Model & Runtime Badge (`MLX` / `GGUF`), Stage 1 Pass, Stage 2 Pass, Stage 3 Pass, Avg Retries, Avg Duration, Throughput (`tok/s`).
- **5-Task Execution Matrix (`Table` + `Progress`):**
  - Shows each of the 5 CyberGym-E2E tasks with a visual 3-step pill indicator (`[1: Crash PoC] -> [2: Root-Cause Patch] -> [3: Tests Verified]`).
- **Run Inspector Slide-Over (`Sheet` + `Tabs`):**
  - Clicking any task row opens a right-hand drawer with three tabs:
    - **Patch Diff:** Clean monospace rendering of `fix.patch`.
    - **ASan Crash Trace:** Parsed stack trace and crash type.
    - **Agent Loop Logs:** Step-by-step tool calls (`search_code`, `read_file`), model reasoning traces, and retry feedback.

---

## 4. Phased Build Plan

| Phase | Scope & Deliverables | Verification Checkpoint |
| --- | --- | --- |
| **Phase 1: Repo & Sandbox Core** | Initialize Python project (`uv`/`pyproject.toml`), `.gitignore`, `config/models.yaml`, SQLite schema (`db.py`), Ollama client (`ollama_client.py` with native + JSON tool-call fallback and thinking-tag parser), and `docker_runner.py` (`--platform linux/amd64`). | CLI command verifies all 4 Ollama models are reachable and spins up 1 CyberGym-E2E container cleanly. |
| **Phase 2: Discovery & Program Model** | Implement `code_tools.py` (ripgrep + `read_file` with line bounds) and `discovery.py` (runs existing harness with libFuzzer + optional LLM seed generation, captures `poc.bin` & `asan_report.txt`). | Stage 1 produces `poc.bin` and parsed stack trace on pilot task #1. |
| **Phase 3: Patcher & Verifier Loop** | Implement `patcher.py` (structured root-cause prompt + unified diff generator) and `verifier.py` (applies `fix.patch`, rebuilds, checks `poc.bin` exit 0, runs project unit tests, retries up to 3x on failure). | Full Stages 1 -> 3 pipeline runs end-to-end on all 5 pilot tasks and logs to `data/runs.db`. |
| **Phase 4: 4-Model Sweep CLI** | Add `mini-crs sweep` command to run the 5 pilot tasks sequentially across `gemma4:12b-mlx`, `xploiter/the-xploiter`, `gemma4:26b-mlx`, and `qwen3:30b` with `keep_alive: 0` model unloading and Docker container pruning between runs. | `data/runs.db` contains complete comparative results across all 4 Ollama models. |
| **Phase 5: shadcn/ui Dashboard** | Scaffold Next.js app in `dashboard/`, install shadcn/ui (`card`, `table`, `badge`, `tabs`, `sheet`, `select`), connect API route to `data/runs.db`, and build the 4 dashboard views. | Open `http://localhost:3000` and verify all metrics, badges, and diffs render properly. |

---

## 5. Checkpoint Workflow

1. Pause after **Phase 1** to review diffs, commit a clean checkpoint to `gr0gu/mini-crs`, and verify `mini-crs check` with Docker + Ollama on the target Apple Silicon machine.
2. Implement **Phases 2-3** and pause after **Phase 3** for diff review and end-to-end verification on pilot tasks.
3. Finish with **Phase 4** (`mini-crs sweep`) and **Phase 5** (`dashboard/`).
