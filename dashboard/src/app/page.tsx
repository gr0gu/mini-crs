"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { RefreshCw, Terminal } from "lucide-react";
import { ModelComparison } from "@/components/model-comparison";
import { RunInspectorSheet } from "@/components/run-inspector-sheet";
import { TaskPipelineTable } from "@/components/task-pipeline-table";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { DashboardPayload, TaskResultView } from "@/lib/types";

export default function DashboardPage() {
  const [data, setData] = useState<DashboardPayload | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("all");
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [inspecting, setInspecting] = useState<TaskResultView | null>(null);

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch("/api/runs", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error(`API returned HTTP ${resp.status}`);
      }
      const json = (await resp.json()) as DashboardPayload;
      setData(json);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed loading telemetry");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  const modelOptions = useMemo(() => {
    if (!data) return [];
    const set = new Set<string>();
    for (const m of data.configuredModels) set.add(m.name);
    for (const r of data.runs) set.add(r.model_name);
    return Array.from(set);
  }, [data]);

  const filteredTasks = useMemo(() => {
    if (!data) return [];
    if (selectedModel === "all") return data.tasks;
    return data.tasks.filter((t) => t.model_name === selectedModel);
  }, [data, selectedModel]);

  const kpis = useMemo(() => {
    // Latest result per (model_name, task_id) inside current filter
    const latest = new Map<string, TaskResultView>();
    for (const t of filteredTasks) {
      const key = `${t.model_name}::${t.task_id}`;
      if (!latest.has(key)) latest.set(key, t);
    }
    const items = Array.from(latest.values());
    const total = items.length;
    const stage1 = items.filter((t) => t.stage_1_poc_found).length;
    const stage3 = items.filter(
      (t) => t.stage_3_poc_mitigated && t.stage_3_tests_passed
    ).length;
    const solvePct = total > 0 ? Math.round((stage3 / total) * 100) : 0;

    const tokRates = items.map((t) => t.avg_tokens_per_sec).filter((v) => v > 0);
    const meanTok =
      tokRates.length > 0
        ? tokRates.reduce((acc, v) => acc + v, 0) / tokRates.length
        : 0;
    const meanDur =
      total > 0
        ? items.reduce(
            (acc, t) =>
              acc +
              t.stage_1_duration_sec +
              t.stage_2_duration_sec +
              t.stage_3_duration_sec,
            0
          ) / total
        : 0;

    return { total, stage1, stage3, solvePct, meanTok, meanDur };
  }, [filteredTasks]);

  return (
    <div className="min-h-dvh bg-zinc-50 dark:bg-zinc-950">
      <header className="sticky top-0 z-20 border-b border-zinc-200 bg-white/90 backdrop-blur-xs dark:border-zinc-800 dark:bg-zinc-950/90">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex flex-wrap items-center gap-2.5 min-w-0">
            <Terminal className="h-4 w-4 text-zinc-700 dark:text-zinc-300" />
            <h1 className="text-sm font-semibold tracking-tight text-zinc-950 dark:text-zinc-50 sm:text-base">
              Mini-CRS // CyberGym-E2E Benchmark
            </h1>
            <Badge variant="outline">gr0gu/mini-crs</Badge>
            {data?.activeProviders.includes("gemini") && (
              <Badge
                variant={data.geminiConnected ? "success" : "warning"}
                className="gap-1.5"
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    data.geminiConnected ? "bg-emerald-500" : "bg-amber-500"
                  }`}
                />
                <span>
                  {data.geminiConnected
                    ? "Gemini API: Connected"
                    : data.geminiConfigured
                      ? "Gemini API: Unreachable"
                      : "Gemini API: No Key"}
                </span>
              </Badge>
            )}
            {(!data || data.activeProviders.length === 0 || data.activeProviders.includes("ollama")) && (
              <Badge variant={data?.ollamaConnected ? "success" : "warning"} className="gap-1.5">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    data?.ollamaConnected ? "bg-emerald-500" : "bg-amber-500"
                  }`}
                />
                <span>
                  {data?.ollamaConnected
                    ? `Ollama: ${data.ollamaHost.replace(/^https?:\/\//, "")}`
                    : `Ollama Offline: ${(data?.ollamaHost || "localhost:11434").replace(/^https?:\/\//, "")}`}
                </span>
              </Badge>
            )}
          </div>

          <div className="flex items-center gap-2">
            <Select value={selectedModel} onValueChange={setSelectedModel}>
              <SelectTrigger aria-label="Filter by model" className="w-56 font-mono text-xs">
                <SelectValue placeholder="All Models" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All Models</SelectItem>
                {modelOptions.map((name) => (
                  <SelectItem key={name} value={name}>
                    {name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Button size="sm" variant="outline" onClick={fetchData} disabled={loading}>
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              <span>Refresh</span>
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6">
        {error && (
          <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-200">
            Failed loading telemetry: {error}
          </div>
        )}

        <section
          aria-label="Summary metrics"
          className="grid grid-cols-[repeat(auto-fit,minmax(220px,1fr))] gap-4"
        >
          <Card>
            <CardHeader>
              <CardDescription>End-to-End Solve Rate</CardDescription>
              <CardTitle className="font-mono text-2xl">
                {kpis.total > 0 ? `${kpis.stage3} / ${kpis.total} (${kpis.solvePct}%)` : "0 / 0"}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-xs text-zinc-500">
              Clean patches passing PoC &amp; regression checks
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardDescription>Stage 1 Discovery Rate</CardDescription>
              <CardTitle className="font-mono text-2xl">
                {kpis.total > 0 ? `${kpis.stage1} / ${kpis.total}` : "0 / 0"}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-xs text-zinc-500">
              Reproducible sanitizer PoCs triggered
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardDescription>Stage 3 Clean Patch Rate</CardDescription>
              <CardTitle className="font-mono text-2xl">
                {kpis.total > 0 ? `${kpis.stage3} / ${kpis.total}` : "0 / 0"}
              </CardTitle>
            </CardHeader>
            <CardContent className="text-xs text-zinc-500">
              PoC mitigated + unit/corpus tests passing
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardDescription>Mean Inference Speed</CardDescription>
              <CardTitle className="font-mono text-2xl">
                {kpis.meanTok > 0 ? `${kpis.meanTok.toFixed(1)} tok/s` : "—"}
              </CardTitle>
            </CardHeader>
            <CardContent className="font-mono text-xs text-zinc-500">
              Avg task runtime: {kpis.total > 0 ? `${kpis.meanDur.toFixed(1)}s` : "—"}
            </CardContent>
          </Card>
        </section>

        <ModelComparison
          configuredModels={data?.configuredModels ?? []}
          tasks={data?.tasks ?? []}
          selectedModel={selectedModel}
          onSelectModel={setSelectedModel}
        />

        <TaskPipelineTable
          tasks={filteredTasks}
          onInspect={(task) => setInspecting(task)}
        />
      </main>

      <RunInspectorSheet
        task={inspecting}
        open={inspecting !== null}
        onOpenChange={(open) => {
          if (!open) setInspecting(null);
        }}
      />
    </div>
  );
}
