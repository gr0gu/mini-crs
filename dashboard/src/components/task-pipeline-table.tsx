"use client";

import { useState } from "react";
import { ArrowRight, CheckCircle2, Circle, XCircle } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { TaskResultView } from "@/lib/types";

interface TaskPipelineTableProps {
  tasks: TaskResultView[];
  onInspect: (task: TaskResultView) => void;
}

function StagePill({
  label,
  passed,
  attempted,
}: {
  label: string;
  passed: boolean;
  attempted: boolean;
}) {
  const variant = passed ? "success" : attempted ? "destructive" : "outline";
  return (
    <Badge variant={variant} className="gap-1">
      {passed ? (
        <CheckCircle2 className="h-3 w-3" />
      ) : attempted ? (
        <XCircle className="h-3 w-3" />
      ) : (
        <Circle className="h-3 w-3" />
      )}
      <span>{label}</span>
    </Badge>
  );
}

export function TaskPipelineTable({ tasks, onInspect }: TaskPipelineTableProps) {
  const [showAllHistory, setShowAllHistory] = useState(false);

  const displayed = showAllHistory
    ? tasks
    : (() => {
        const latest = new Map<string, TaskResultView>();
        for (const t of tasks) {
          const key = `${t.model_name}::${t.task_id}`;
          if (!latest.has(key)) {
            latest.set(key, t);
          }
        }
        return Array.from(latest.values());
      })();

  return (
    <Card>
      <CardHeader className="flex flex-wrap flex-row items-center justify-between gap-2">
        <div>
          <CardTitle>Task Execution Matrix</CardTitle>
          <CardDescription>
            Click any row to inspect fix.patch diffs, ASan crash traces, and agent reasoning logs
          </CardDescription>
        </div>
        <div className="flex items-center gap-2">
          <Button
            size="sm"
            variant={!showAllHistory ? "default" : "outline"}
            onClick={() => setShowAllHistory(false)}
          >
            Latest per Task
          </Button>
          <Button
            size="sm"
            variant={showAllHistory ? "default" : "outline"}
            onClick={() => setShowAllHistory(true)}
          >
            All Runs ({tasks.length})
          </Button>
        </div>
      </CardHeader>
      <CardContent>
        {displayed.length === 0 ? (
          <div className="rounded-md border border-dashed border-zinc-200 p-8 text-center text-xs text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
            No task telemetry recorded yet. Run{" "}
            <code className="font-mono text-zinc-900 dark:text-zinc-100">
              uv run mini-crs sweep
            </code>{" "}
            or{" "}
            <code className="font-mono text-zinc-900 dark:text-zinc-100">
              uv run mini-crs run --model gemini-4-helium --task arvo:47101
            </code>{" "}
            to populate results.
          </div>
        ) : (
          <Table label="CyberGym-E2E Task Pipeline Matrix">
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>Task / Repo</TableHead>
                <TableHead>Model</TableHead>
                <TableHead>Pipeline Stages</TableHead>
                <TableHead className="w-28">Progress</TableHead>
                <TableHead className="text-right">Retries</TableHead>
                <TableHead className="text-right">Tokens</TableHead>
                <TableHead className="text-right">tok/s</TableHead>
                <TableHead className="text-right">Duration</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {displayed.map((row) => {
                const s3Clean = row.stage_3_poc_mitigated && row.stage_3_tests_passed;
                const completedStages =
                  (row.stage_1_poc_found ? 1 : 0) +
                  (row.stage_2_patch_generated ? 1 : 0) +
                  (s3Clean ? 1 : 0);
                const progressPct = Math.round((completedStages / 3) * 100);
                const totalDur =
                  row.stage_1_duration_sec +
                  row.stage_2_duration_sec +
                  row.stage_3_duration_sec;

                return (
                  <TableRow
                    key={row.id}
                    tabIndex={0}
                    onClick={() => onInspect(row)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onInspect(row);
                      }
                    }}
                    className="cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-zinc-400"
                  >
                    <TableCell>
                      <div className="flex flex-col">
                        <span className="font-mono font-semibold text-zinc-950 dark:text-zinc-50">
                          {row.task_id}
                        </span>
                        <span className="text-[11px] text-zinc-500">
                          {row.repo_name} · run {row.run_id}
                        </span>
                      </div>
                    </TableCell>
                    <TableCell>
                      <div className="flex flex-col">
                        <span className="font-mono text-xs">{row.model_name}</span>
                        <span className="text-[11px] text-zinc-500">
                          {row.model_arch_label}
                        </span>
                      </div>
                    </TableCell>
                    <TableCell>
                      <div className="flex flex-wrap items-center gap-1">
                        <StagePill
                          label="1: Crash PoC"
                          passed={row.stage_1_poc_found}
                          attempted={true}
                        />
                        <ArrowRight className="h-3 w-3 text-zinc-400" />
                        <StagePill
                          label="2: Root-Cause Patch"
                          passed={row.stage_2_patch_generated}
                          attempted={row.stage_1_poc_found}
                        />
                        <ArrowRight className="h-3 w-3 text-zinc-400" />
                        <StagePill
                          label="3: Tests Verified"
                          passed={s3Clean}
                          attempted={row.stage_2_patch_generated}
                        />
                      </div>
                    </TableCell>
                    <TableCell>
                      <div className="flex items-center gap-2">
                        <Progress value={progressPct} className="h-1.5" />
                        <span className="font-mono text-[11px] text-zinc-500">
                          {completedStages}/3
                        </span>
                      </div>
                    </TableCell>
                    <TableCell className="text-right font-mono">
                      {row.retry_count}
                    </TableCell>
                    <TableCell className="text-right font-mono">
                      {row.total_tokens.toLocaleString()}
                    </TableCell>
                    <TableCell className="text-right font-mono">
                      {row.avg_tokens_per_sec > 0
                        ? row.avg_tokens_per_sec.toFixed(1)
                        : "—"}
                    </TableCell>
                    <TableCell className="text-right font-mono">
                      {totalDur.toFixed(1)}s
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}
