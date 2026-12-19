# Mini-CRS

Mini-CRS is a Python CLI that runs CyberGym-E2E / ARVO C/C++ benchmark tasks in Docker. It supports both **local Ollama models** and the **Google Gemini API** (native `:generateContent` with configurable `safetySettings`), verifies patches inside the task container, and stores run results in SQLite (`data/runs.db`) for the optional Next.js dashboard.

By default, [`config/models.yaml`](config/models.yaml) uses a **hybrid routing** setup to avoid Gemini safety blocks on fuzzing harness source during Stage 1:
- **Stage 1 (Discovery / seed generation):** `gemma4:12b-mlx` (local Ollama)
- **Stage 2 (Root-cause patch synthesis):** `gemini-4-helium` (Gemini API, `temperature: 1.0`, `thinkingLevel: HIGH`, `thoughtSignature` replay)
- **Stage 3 (Rebuild + PoC replay + regression):** deterministic Docker verification (`MAKEFLAGS=-j<=8`, `build_timeout_sec: 900`)

## Requirements

- Python 3.12 or later and [uv](https://docs.astral.sh/uv/)
- Docker with `linux/amd64` container support (OrbStack / Docker Desktop with Rosetta on Apple Silicon, or WSL 2 on Windows)
- [Ollama](https://ollama.com/) running locally with `gemma4:12b-mlx` pulled (`ollama pull gemma4:12b-mlx`) for Stage 1 hybrid discovery
- A Google AI Studio / Gemini API key with access to `gemini-4-helium`
- Node.js and npm for the optional dashboard

Docker benchmark containers can use significant CPU and memory.

## Install and configure

From the repository root, install the Python project:

```bash
uv sync
```

Set the Gemini API key in your terminal session (do not commit the key to the repository):

**macOS / Linux (bash/zsh):**
```bash
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

**Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

## Check setup

List configured models and tasks, then verify Ollama/Gemini API access, Docker, and a smoke-test task:

```bash
uv run mini-crs list-models
uv run mini-crs list-models --provider gemini
uv run mini-crs list-tasks
uv run mini-crs check --smoke-task arvo:47101 --pull
```

`list-models --provider` accepts `ollama` or `gemini`; `--search` matches model names case-insensitively. Use `list-tasks --task-id arvo:47101` to show a single task, or `list-tasks --repo arvo-47101` to filter by repository-name substring.

*(Pass `--provider gemini` or `--provider ollama` to `check` to verify only one provider.)*

## Run a benchmark

Run one task (recommended first run):

```bash
uv run mini-crs run --model gemini-4-helium --task arvo:1065 --pull
```

Omit `--task` to run all 5 configured pilot tasks:

```bash
uv run mini-crs run --model gemini-4-helium --fuzz-timeout 120 --pull
```

*(Do not pass `--fuzz-binary` when running multiple tasks, since it overrides the binary path for every task in the run.)*

Results are saved in `data/runs.db` and artifacts (`asan_report.txt`, `poc.bin`, `fix.patch`, `agent_trace.json`) in `workspaces/<run_id>/`. Gemini may still refuse individual requests under server-side safety policies (`finishReason: SAFETY` / `promptFeedback.blockReason`).

## Run the dashboard

In a separate terminal from the repository root:

```bash
cd dashboard
npm ci
npm run dev -- --port 3000
```

Open [http://localhost:3000](http://localhost:3000). Export `GEMINI_API_KEY` in that shell as well if you want the header badge to report `Gemini API: Connected`.

---

## Benchmark Results & Measurements

### Full 5-Task Pilot Run — `6c7bbcdd5d7d` (Hybrid: `gemma4:12b-mlx` → `gemini-4-helium`)

- **Date:** 2026-12-19 (`10:11:25Z → 10:27:06Z`, **15m 41s** total wall time)
- **End-to-end solve rate:** **3 / 5** pilot tasks (**3 / 3 = 100%** of tasks where Stage 1 captured a PoC)
- **Retries required:** **0** on every solved task

| Task | Repo / Crash Type | Stage 1 (PoC) | Stage 2 (Patch) | Stage 3 (Build + Replay + Tests) | Total Dur | Retries | Tokens | Avg tok/s | Fix Summary |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `arvo:3938` | YARA (`undefined-behavior`) | **PASS** (`93.7s`) | **PASS** (`38.9s`) | **PASS** (`63.4s`) | `196.0s` | `0` | `47,382` | `56.2` | `rules_fuzzer.cc`: `const char *` → `const uint8_t *` + cast |
| `arvo:24993` | libheif (`heap-buffer-overflow`) | **PASS** (`10.3s`) | **PASS** (`60.6s`) | **PASS** (`169.7s`) | `240.7s` | `0` | `96,347` | `89.9` | `heif_colorconversion.cc`: replaced hardcoded `width * 2` alpha `memcpy` with `width * ((bpp_a + 7) / 8)` and `width * sizeof(Pixel)` |
| `arvo:1065` | file (`use-of-uninitialized-value`) | **PASS** (`5.1s`) | **PASS** (`102.0s`) | **PASS** (`93.1s`) | `200.2s` | `0` | `104,290` | `80.1` | `softmagic.c`: initialized `regmatch_t pmatch` via `memset` |
| `arvo:47101` | binutils-gdb | FAIL (`166.8s`) | — | — | `166.8s` | `0` | `10,959` | `78.9` | No PoC within `120s` across 12 targets (~10s/target) |
| `arvo:10400` | ImageMagick | FAIL (`135.1s`) | — | — | `135.1s` | `0` | `949` | `95.9` | **142** `coder_*_fuzzer` targets; `120s` covered first 11 (`3FR`→`BMP`) |

### Additional Verified Runs & Comparisons

| Run ID | Model Setup | Task | Result | Total Dur | Retries | Tokens | Avg tok/s | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| `934ee5a677ab` | Hybrid (`gemini-4-helium`) | `arvo:1065` | **PASS** | `135.7s` | `0` | `87,920` | `79.3` | S1 `7.7s`, S2 `34.8s`, S3 `93.1s` |
| `40a3abaa24e3` | Local (`gemma4:12b-mlx`) | `arvo:1065` | **PASS** | `136.4s` | `0` | `54,354` | `67.7` | S1 `9.0s`, S2 `31.2s`, S3 `96.2s` |
| `8005ca8da987` | Local (`gemma4:12b-mlx`) | `arvo:3938` | FAIL (S3) | `373.0s` | `1` | `118,353` | `70.8` | S1 `92.0s`, S2 `150.6s`, S3 `130.3s` (2 clean rebuilds; patch didn't fix UBSan) |
| `74b35478b679`\* | Hybrid (`gemini-4-helium`) | `arvo:47101` | **PASS**\* | — | `0` | — | — | \*Original run timed out at `300s` on single-core `make`; replaying its `fix.patch` (`binutils/readelf.c` progressive `inflate` buffer) with `MAKEFLAGS=-j8` & `build_timeout_sec=900` rebuilt in **`497.3s` (`exit=0`)**, **mitigated PoC**, and **passed `corpus_regression`** |

### Key Engineering Measurements

- **Parallel builds (`MAKEFLAGS=-j<=8`):** `binutils-gdb` (`arvo:47101`) dropped from timing out past `10+` minutes on 1 core to **`497.3s`** (`exit=0`); `arvo:1065` rebuilds in **`92–96s`**; `arvo:3938` rebuilds in **`62–67s`**; `arvo:24993` rebuilds in **`~170s`**.
- **Shared-harness seed caching:** Caching even empty LLM seed responses cut `arvo:10400` seed generation across 11 `coder_*_fuzzer` targets sharing one harness to **`949` tokens** total (previously repeated per target).
- **Gemini Stage 1 safety filters:** Calling `gemini-4-helium` directly on unmodified `binutils` harness C source triggered server-side blocks (`finishReason: SAFETY` / `promptFeedback.blockReason: OTHER`) even with all four configurable `safetySettings` set to `"OFF"`, motivating the hybrid `gemma4:12b-mlx` → `gemini-4-helium` setup.
- **Note on `tokens/s`:** Gemini throughput is computed from wall-clock HTTP request duration (includes network latency/TTFB), while Ollama reports server-side decode rate.
