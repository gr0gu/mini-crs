# Mini-CRS

Mini-CRS is a Python CLI that runs CyberGym-E2E / ARVO C/C++ benchmark tasks in Docker. It uses the configured Gemini API model for seed generation and patch attempts, verifies changes in the task container, and stores run results in SQLite for the optional dashboard.

## Requirements

- Python 3.12 or later and [uv](https://docs.astral.sh/uv/)
- Docker Desktop with WSL 2 and `linux/amd64` container support on Windows; Docker must be running
- A Gemini API key with access to the configured model (`gemini-4-helium`)
- Node.js and npm for the optional dashboard

Docker benchmark containers can use significant CPU and memory.

## Install and configure

From the repository root, install the Python project:

```powershell
uv sync
```

Set the Gemini API key in PowerShell before running Mini-CRS. This sets it for the current terminal session; do not put the key in the repository:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

## Check setup

List configured models and tasks, then check Gemini, Docker, and a smoke-test task:

```powershell
uv run mini-crs list-models
uv run mini-crs list-models --provider gemini
uv run mini-crs list-tasks
uv run mini-crs check --smoke-task arvo:47101 --pull
```

`list-models --provider` accepts `ollama` or `gemini`; `--search` matches model
names case-insensitively. Without either filter, all configured models are shown.

Use `list-tasks --task-id arvo:47101` to display a single configured task, or
`list-tasks --repo arvo-47101` to filter by a repository-name substring.

## Run a benchmark

Run one task (the recommended first run):

```powershell
uv run mini-crs run --model gemini-4-helium --task arvo:47101 --pull
```

Omit `--task arvo:47101` to run all configured pilot tasks. Results are saved in `data/runs.db` and run artifacts in `workspaces/`. Gemini may refuse individual requests under its safety policies; if that happens, the affected stage may not complete.

## Run the dashboard

In a separate PowerShell window, from the repository root:

```powershell
cd dashboard
npm ci
npm run dev -- --port 3000
```

Open [http://localhost:3000](http://localhost:3000). To use another port, replace `3000` in the command and URL (for example, `3001`).
