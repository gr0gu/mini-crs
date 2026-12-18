export interface ConfiguredModel {
  name: string;
  enabled: boolean;
  provider?: string;
  arch_label: string;
  runtime: string;
  num_ctx: number;
  supports_native_tools: boolean;
  thinking_format: string;
  notes: string;
}

export interface BenchmarkRunRow {
  id: string;
  model_name: string;
  model_arch_label: string;
  started_at: string;
  finished_at: string | null;
  status: string;
}

export interface TraceEventItem {
  stage: string;
  event: string;
  detail: Record<string, unknown>;
}

export interface TaskResultView {
  id: number;
  run_id: string;
  model_name: string;
  model_arch_label: string;
  run_started_at: string;
  run_status: string;
  task_id: string;
  repo_name: string;
  stage_1_poc_found: boolean;
  stage_1_duration_sec: number;
  stage_2_patch_generated: boolean;
  stage_2_duration_sec: number;
  stage_3_poc_mitigated: boolean;
  stage_3_tests_passed: boolean;
  stage_3_duration_sec: number;
  retry_count: number;
  total_tokens: number;
  avg_tokens_per_sec: number;
  asan_summary: string;
  asan_raw: string;
  patch_diff: string;
  agent_trace: TraceEventItem[];
  error_log: string;
  poc_bytes: number | null;
}

export interface DashboardPayload {
  ollamaHost: string;
  ollamaConnected: boolean;
  ollamaVersion: string | null;
  apiBase: string;
  geminiConfigured: boolean;
  geminiConnected: boolean;
  activeProviders: string[];
  dbPath: string;
  dbExists: boolean;
  configuredModels: ConfiguredModel[];
  configuredTasks: { task_id: string; repo_name: string; docker_image: string }[];
  runs: BenchmarkRunRow[];
  tasks: TaskResultView[];
}
