import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import YAML from "yaml";
import type {
  BenchmarkRunRow,
  ConfiguredModel,
  DashboardPayload,
  TaskResultView,
  TraceEventItem,
} from "./types";

function resolveRepoRoot(): string {
  const cwd = process.cwd();
  if (fs.existsSync(path.join(cwd, "config", "models.yaml"))) {
    return cwd;
  }
  const parent = path.resolve(cwd, "..");
  if (fs.existsSync(path.join(parent, "config", "models.yaml"))) {
    return parent;
  }
  return parent;
}

function sanitizeTaskDir(taskId: string): string {
  return taskId.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") || "task";
}

function querySqliteRows<T>(dbPath: string, sql: string, params: string[] = []): T[] {
  try {
    // Use dynamic require so Next.js bundler ignores the built-in `node:sqlite` specifier.
    const nodeRequire = eval("require") as NodeRequire;
    const sqlite = nodeRequire("node:sqlite") as {
      DatabaseSync: new (p: string, opts?: { readOnly?: boolean }) => {
        prepare: (s: string) => { all: (...args: unknown[]) => T[] };
        close: () => void;
      };
    };
    const db = new sqlite.DatabaseSync(dbPath, { readOnly: true });
    try {
      const stmt = db.prepare(sql);
      return stmt.all(...params);
    } finally {
      db.close();
    }
  } catch {
    // Fallback for Node < 22.5 using macOS/Linux `sqlite3 -json`
    const escaped = sql.replace(
      /\?/g,
      () => `'${(params.shift() ?? "").replace(/'/g, "''")}'`
    );
    const out = execFileSync("sqlite3", ["-readonly", "-json", dbPath, escaped], {
      encoding: "utf8",
      timeout: 5000,
    });
    if (!out.trim()) return [];
    return JSON.parse(out) as T[];
  }
}

function readOptionalText(filePath: string): string {
  try {
    if (fs.existsSync(filePath)) {
      return fs.readFileSync(filePath, "utf8");
    }
  } catch {
    // ignore read errors
  }
  return "";
}

function parseTrace(raw: string): TraceEventItem[] {
  if (!raw.trim()) return [];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter(
        (item): item is TraceEventItem =>
          typeof item === "object" && item !== null && "stage" in item && "event" in item
      );
    }
  } catch {
    // ignore malformed trace
  }
  return [];
}

async function checkOllama(host: string): Promise<{ connected: boolean; version: string | null }> {
  try {
    const resp = await fetch(`${host.replace(/\/$/, "")}/api/version`, {
      signal: AbortSignal.timeout(1500),
      cache: "no-store",
    });
    if (!resp.ok) {
      return { connected: false, version: null };
    }
    const data = (await resp.json()) as { version?: string };
    return { connected: true, version: data.version ?? "ok" };
  } catch {
    return { connected: false, version: null };
  }
}

async function checkGemini(
  apiBase: string
): Promise<{ configured: boolean; connected: boolean }> {
  const apiKey = process.env.GEMINI_API_KEY?.trim() || "";
  if (!apiKey) {
    return { configured: false, connected: false };
  }
  try {
    const resp = await fetch(`${apiBase.replace(/\/$/, "")}/models?pageSize=1`, {
      headers: { "x-goog-api-key": apiKey },
      signal: AbortSignal.timeout(1500),
      cache: "no-store",
    });
    return { configured: true, connected: resp.ok };
  } catch {
    return { configured: true, connected: false };
  }
}

interface RawTaskJoinRow {
  id: number;
  run_id: string;
  model_name: string;
  model_arch_label: string;
  run_started_at: string;
  run_status: string;
  task_id: string;
  repo_name: string;
  stage_1_poc_found: number;
  stage_1_duration_sec: number;
  stage_2_patch_generated: number;
  stage_2_duration_sec: number;
  stage_3_poc_mitigated: number;
  stage_3_tests_passed: number;
  stage_3_duration_sec: number;
  retry_count: number;
  total_tokens: number;
  avg_tokens_per_sec: number;
  asan_summary: string;
  patch_diff: string;
  agent_trace: string;
  error_log: string;
}

export async function loadDashboardData(modelFilter?: string): Promise<DashboardPayload> {
  const repoRoot = resolveRepoRoot();
  const dbPath = path.resolve(
    process.env.MINI_CRS_DB_PATH || path.join(repoRoot, "data", "runs.db")
  );
  const workspacesDir = path.join(repoRoot, "workspaces");

  let ollamaHost = process.env.OLLAMA_HOST?.trim() || "http://localhost:11434";
  if (!ollamaHost.startsWith("http://") && !ollamaHost.startsWith("https://")) {
    ollamaHost = `http://${ollamaHost}`;
  }
  let apiBase =
    process.env.GEMINI_API_BASE?.trim() ||
    "https://generativelanguage.googleapis.com/v1beta";

  let configuredModels: ConfiguredModel[] = [];
  const modelsYamlPath = path.join(repoRoot, "config", "models.yaml");
  if (fs.existsSync(modelsYamlPath)) {
    const rawModels = YAML.parse(fs.readFileSync(modelsYamlPath, "utf8")) as {
      ollama_host?: string;
      api_base?: string;
      models?: ConfiguredModel[];
    };
    if (!process.env.OLLAMA_HOST && rawModels?.ollama_host) {
      ollamaHost = rawModels.ollama_host;
    }
    if (!process.env.GEMINI_API_BASE && rawModels?.api_base) {
      apiBase = rawModels.api_base;
    }
    configuredModels = Array.isArray(rawModels?.models)
      ? rawModels.models.map((m) => ({
          ...m,
          provider: m.provider || (m.runtime === "API" ? "gemini" : "ollama"),
        }))
      : [];
  }

  const activeProviders = Array.from(
    new Set(configuredModels.filter((m) => m.enabled).map((m) => m.provider || "ollama"))
  );
  const checkOllamaEnabled =
    activeProviders.length === 0 || activeProviders.includes("ollama");
  const checkGeminiEnabled = activeProviders.includes("gemini");

  let configuredTasks: { task_id: string; repo_name: string; docker_image: string }[] = [];
  const tasksYamlPath = path.join(repoRoot, "config", "tasks_pilot.yaml");
  if (fs.existsSync(tasksYamlPath)) {
    const rawTasks = YAML.parse(fs.readFileSync(tasksYamlPath, "utf8")) as {
      tasks?: { task_id: string; repo_name: string; docker_image: string }[];
    };
    configuredTasks = Array.isArray(rawTasks?.tasks) ? rawTasks.tasks : [];
  }

  const [ollamaStatus, geminiStatus] = await Promise.all([
    checkOllamaEnabled
      ? checkOllama(ollamaHost)
      : Promise.resolve({ connected: false, version: null }),
    checkGeminiEnabled
      ? checkGemini(apiBase)
      : Promise.resolve({
          configured: Boolean(process.env.GEMINI_API_KEY?.trim()),
          connected: false,
        }),
  ]);
  const dbExists = fs.existsSync(dbPath);
  if (!dbExists) {
    return {
      ollamaHost,
      ollamaConnected: ollamaStatus.connected,
      ollamaVersion: ollamaStatus.version,
      apiBase,
      geminiConfigured: geminiStatus.configured,
      geminiConnected: geminiStatus.connected,
      activeProviders,
      dbPath,
      dbExists: false,
      configuredModels,
      configuredTasks,
      runs: [],
      tasks: [],
    };
  }

  const runsSql = modelFilter
    ? "SELECT id, model_name, model_arch_label, started_at, finished_at, status FROM benchmark_runs WHERE model_name = ? ORDER BY started_at DESC"
    : "SELECT id, model_name, model_arch_label, started_at, finished_at, status FROM benchmark_runs ORDER BY started_at DESC";
  const runs = querySqliteRows<BenchmarkRunRow>(
    dbPath,
    runsSql,
    modelFilter ? [modelFilter] : []
  );

  const tasksSql = modelFilter
    ? `
      SELECT
        t.*,
        r.model_name AS model_name,
        r.model_arch_label AS model_arch_label,
        r.started_at AS run_started_at,
        r.status AS run_status
      FROM task_results t
      JOIN benchmark_runs r ON r.id = t.run_id
      WHERE r.model_name = ?
      ORDER BY r.started_at DESC, t.id DESC
    `
    : `
      SELECT
        t.*,
        r.model_name AS model_name,
        r.model_arch_label AS model_arch_label,
        r.started_at AS run_started_at,
        r.status AS run_status
      FROM task_results t
      JOIN benchmark_runs r ON r.id = t.run_id
      ORDER BY r.started_at DESC, t.id DESC
    `;

  const rawRows = querySqliteRows<RawTaskJoinRow>(
    dbPath,
    tasksSql,
    modelFilter ? [modelFilter] : []
  );

  const tasks: TaskResultView[] = rawRows.map((row) => {
    const wsDir = path.join(workspacesDir, row.run_id, sanitizeTaskDir(row.task_id));
    const diskPatch = readOptionalText(path.join(wsDir, "fix.patch"));
    const diskAsan = readOptionalText(path.join(wsDir, "asan_report.txt"));
    const diskTrace = readOptionalText(path.join(wsDir, "agent_trace.json"));
    let pocBytes: number | null = null;
    try {
      const pocPath = path.join(wsDir, "poc.bin");
      if (fs.existsSync(pocPath)) {
        pocBytes = fs.statSync(pocPath).size;
      }
    } catch {
      pocBytes = null;
    }

    return {
      id: row.id,
      run_id: row.run_id,
      model_name: row.model_name,
      model_arch_label: row.model_arch_label,
      run_started_at: row.run_started_at,
      run_status: row.run_status,
      task_id: row.task_id,
      repo_name: row.repo_name,
      stage_1_poc_found: Boolean(row.stage_1_poc_found),
      stage_1_duration_sec: Number(row.stage_1_duration_sec || 0),
      stage_2_patch_generated: Boolean(row.stage_2_patch_generated),
      stage_2_duration_sec: Number(row.stage_2_duration_sec || 0),
      stage_3_poc_mitigated: Boolean(row.stage_3_poc_mitigated),
      stage_3_tests_passed: Boolean(row.stage_3_tests_passed),
      stage_3_duration_sec: Number(row.stage_3_duration_sec || 0),
      retry_count: Number(row.retry_count || 0),
      total_tokens: Number(row.total_tokens || 0),
      avg_tokens_per_sec: Number(row.avg_tokens_per_sec || 0),
      asan_summary: row.asan_summary || "",
      asan_raw: diskAsan || row.asan_summary || "",
      patch_diff: row.patch_diff || diskPatch || "",
      agent_trace: parseTrace(row.agent_trace || diskTrace),
      error_log: row.error_log || "",
      poc_bytes: pocBytes,
    };
  });

  return {
    ollamaHost,
    ollamaConnected: ollamaStatus.connected,
    ollamaVersion: ollamaStatus.version,
    apiBase,
    geminiConfigured: geminiStatus.configured,
    geminiConnected: geminiStatus.connected,
    activeProviders,
    dbPath,
    dbExists: true,
    configuredModels,
    configuredTasks,
    runs,
    tasks,
  };
}
