"use client";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { ConfiguredModel, TaskResultView } from "@/lib/types";

interface ModelComparisonProps {
  configuredModels: ConfiguredModel[];
  tasks: TaskResultView[];
  selectedModel: string;
  onSelectModel: (model: string) => void;
}

interface ModelMetricsRow {
  name: string;
  archLabel: string;
  runtime: string;
  enabled: boolean;
  totalTasks: number;
  stage1Pass: number;
  stage2Pass: number;
  stage3Pass: number;
  avgRetries: number;
  avgDurationSec: number;
  avgTokPerSec: number;
}

function buildComparisonRows(
  configuredModels: ConfiguredModel[],
  tasks: TaskResultView[]
): ModelMetricsRow[] {
  const byModel = new Map<string, TaskResultView[]>();
  for (const t of tasks) {
    const arr = byModel.get(t.model_name) ?? [];
    arr.push(t);
    byModel.set(t.model_name, arr);
  }

  const seen = new Set<string>();
  const rows: ModelMetricsRow[] = [];

  const appendRow = (
    name: string,
    archLabel: string,
    runtime: string,
    enabled: boolean
  ) => {
    seen.add(name);
    const items = byModel.get(name) ?? [];
    // Deduplicate to latest result per task_id when computing benchmark pass rates
    const latestByTask = new Map<string, TaskResultView>();
    for (const item of items) {
      if (!latestByTask.has(item.task_id)) {
        latestByTask.set(item.task_id, item);
      }
    }
    const deduped = Array.from(latestByTask.values());
    const n = deduped.length;
    const stage1Pass = deduped.filter((t) => t.stage_1_poc_found).length;
    const stage2Pass = deduped.filter((t) => t.stage_2_patch_generated).length;
    const stage3Pass = deduped.filter(
      (t) => t.stage_3_poc_mitigated && t.stage_3_tests_passed
    ).length;
    const avgRetries =
      n > 0 ? deduped.reduce((acc, t) => acc + t.retry_count, 0) / n : 0;
    const avgDurationSec =
      n > 0
        ? deduped.reduce(
            (acc, t) =>
              acc +
              t.stage_1_duration_sec +
              t.stage_2_duration_sec +
              t.stage_3_duration_sec,
            0
          ) / n
        : 0;
    const tokRates = deduped
      .map((t) => t.avg_tokens_per_sec)
      .filter((v) => v > 0);
    const avgTokPerSec =
      tokRates.length > 0
        ? tokRates.reduce((acc, v) => acc + v, 0) / tokRates.length
        : 0;

    rows.push({
      name,
      archLabel,
      runtime,
      enabled,
      totalTasks: n,
      stage1Pass,
      stage2Pass,
      stage3Pass,
      avgRetries,
      avgDurationSec,
      avgTokPerSec,
    });
  };

  for (const cfg of configuredModels) {
    appendRow(cfg.name, cfg.arch_label, cfg.runtime, cfg.enabled);
  }
  for (const [modelName, items] of byModel.entries()) {
    if (!seen.has(modelName)) {
      appendRow(
        modelName,
        items[0]?.model_arch_label || "Custom",
        modelName.startsWith("gemini-") ? "API" : "Ollama",
        true
      );
    }
  }
  return rows;
}

export function ModelComparison({
  configuredModels,
  tasks,
  selectedModel,
  onSelectModel,
}: ModelComparisonProps) {
  const rows = buildComparisonRows(configuredModels, tasks);

  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between gap-2">
        <div>
          <CardTitle>Model Matrix Comparison</CardTitle>
          <CardDescription>
            Latest pass rates per task across configured API, MLX &amp; GGUF models (click a row to filter)
          </CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        <Table label="Model Benchmark Comparison">
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>Model &amp; Runtime</TableHead>
              <TableHead className="text-right">Stage 1 Pass</TableHead>
              <TableHead className="text-right">Stage 2 Pass</TableHead>
              <TableHead className="text-right">Stage 3 Pass</TableHead>
              <TableHead className="text-right">Avg Retries</TableHead>
              <TableHead className="text-right">Avg Duration</TableHead>
              <TableHead className="text-right">Throughput (tok/s)</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((row) => {
              const isSelected = selectedModel === row.name;
              return (
                <TableRow
                  key={row.name}
                  tabIndex={0}
                  onClick={() => onSelectModel(isSelected ? "all" : row.name)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectModel(isSelected ? "all" : row.name);
                    }
                  }}
                  className={
                    isSelected
                      ? "cursor-pointer bg-zinc-100/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-zinc-400 dark:bg-zinc-800/70"
                      : "cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-zinc-400"
                  }
                >
                  <TableCell>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-medium text-zinc-950 dark:text-zinc-50">
                        {row.name}
                      </span>
                      <Badge
                        variant={
                          row.runtime === "API" || row.runtime === "MLX"
                            ? "default"
                            : "secondary"
                        }
                      >
                        {row.runtime}
                      </Badge>
                      <Badge variant="outline">{row.archLabel}</Badge>
                      {!row.enabled && (
                        <Badge variant="outline" className="text-zinc-400">
                          staged
                        </Badge>
                      )}
                    </div>
                  </TableCell>
                  <TableCell className="text-right font-mono">
                    {row.totalTasks > 0 ? `${row.stage1Pass} / ${row.totalTasks}` : "—"}
                  </TableCell>
                  <TableCell className="text-right font-mono">
                    {row.totalTasks > 0 ? `${row.stage2Pass} / ${row.totalTasks}` : "—"}
                  </TableCell>
                  <TableCell className="text-right font-mono">
                    {row.totalTasks > 0 ? (
                      <Badge
                        variant={
                          row.stage3Pass > 0
                            ? "success"
                            : row.stage1Pass > 0
                            ? "warning"
                            : "outline"
                        }
                      >
                        {row.stage3Pass} / {row.totalTasks}
                      </Badge>
                    ) : (
                      "—"
                    )}
                  </TableCell>
                  <TableCell className="text-right font-mono">
                    {row.totalTasks > 0 ? row.avgRetries.toFixed(2) : "—"}
                  </TableCell>
                  <TableCell className="text-right font-mono">
                    {row.totalTasks > 0 ? `${row.avgDurationSec.toFixed(1)}s` : "—"}
                  </TableCell>
                  <TableCell className="text-right font-mono">
                    {row.avgTokPerSec > 0 ? `${row.avgTokPerSec.toFixed(1)}` : "—"}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}
