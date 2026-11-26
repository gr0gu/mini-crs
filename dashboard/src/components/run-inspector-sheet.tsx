"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { TaskResultView, TraceEventItem } from "@/lib/types";

interface RunInspectorSheetProps {
  task: TaskResultView | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

function DiffRenderer({ diff }: { diff: string }) {
  const [copied, setCopied] = useState(false);

  if (!diff.trim()) {
    return (
      <div className="rounded-md border border-dashed border-zinc-200 p-6 text-center text-xs text-zinc-500 dark:border-zinc-800">
        No patch diff generated for this task run.
      </div>
    );
  }

  const lines = diff.split("\n");

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(diff);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className="flex flex-col gap-2 min-w-0">
      <div className="flex items-center justify-between">
        <span className="font-mono text-xs text-zinc-500">fix.patch ({lines.length} lines)</span>
        <Button size="sm" variant="outline" onClick={handleCopy}>
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </Button>
      </div>
      <pre className="overflow-x-auto rounded-md border border-zinc-200 bg-zinc-950 p-3 font-mono text-xs leading-5 text-zinc-100 dark:border-zinc-800">
        {lines.map((line, idx) => {
          let cls = "text-zinc-200";
          if (line.startsWith("+") && !line.startsWith("+++")) {
            cls = "bg-emerald-950/60 text-emerald-300";
          } else if (line.startsWith("-") && !line.startsWith("---")) {
            cls = "bg-rose-950/60 text-rose-300";
          } else if (line.startsWith("@@")) {
            cls = "text-cyan-300";
          } else if (line.startsWith("diff --git") || line.startsWith("---") || line.startsWith("+++")) {
            cls = "text-zinc-400 font-semibold";
          }
          return (
            <div key={idx} className={`px-1 ${cls}`}>
              {line || " "}
            </div>
          );
        })}
      </pre>
    </div>
  );
}

function TraceEventRow({ event, index }: { event: TraceEventItem; index: number }) {
  const detail = event.detail ?? {};
  const thinking = typeof detail.thinking === "string" ? detail.thinking : "";
  const contentPreview =
    typeof detail.content_preview === "string" ? detail.content_preview : "";
  const outputPreview =
    typeof detail.output_preview === "string" ? detail.output_preview : "";

  const compactDetail = Object.fromEntries(
    Object.entries(detail).filter(
      ([k]) => k !== "thinking" && k !== "content_preview" && k !== "output_preview"
    )
  );

  const stageVariant =
    event.stage === "discovery"
      ? "secondary"
      : event.stage === "patcher"
      ? "default"
      : "outline";

  return (
    <div className="rounded-md border border-zinc-200 bg-white p-3 text-xs dark:border-zinc-800 dark:bg-zinc-900/50 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="font-mono text-[11px] text-zinc-400">#{index + 1}</span>
          <Badge variant={stageVariant}>{event.stage}</Badge>
          <span className="font-mono font-medium text-zinc-900 dark:text-zinc-100">
            {event.event}
          </span>
        </div>
        {typeof detail.tokens_per_sec === "number" && detail.tokens_per_sec > 0 && (
          <span className="font-mono text-[11px] text-zinc-500">
            {String(detail.tokens ?? 0)} tok · {detail.tokens_per_sec.toFixed(1)} tok/s
          </span>
        )}
      </div>

      {Object.keys(compactDetail).length > 0 && (
        <pre className="mt-2 overflow-x-auto rounded bg-zinc-50 p-2 font-mono text-[11px] text-zinc-700 dark:bg-zinc-950 dark:text-zinc-300">
          {JSON.stringify(compactDetail, null, 2)}
        </pre>
      )}

      {thinking && (
        <details className="mt-2">
          <summary className="cursor-pointer font-mono text-[11px] text-amber-600 dark:text-amber-400">
            Model thinking trace ({thinking.length} chars)
          </summary>
          <pre className="mt-1 overflow-x-auto whitespace-pre-wrap rounded bg-zinc-950 p-2 font-mono text-[11px] text-amber-200/90">
            {thinking}
          </pre>
        </details>
      )}

      {(contentPreview || outputPreview) && (
        <details className="mt-2">
          <summary className="cursor-pointer font-mono text-[11px] text-zinc-500">
            {outputPreview ? "Tool output preview" : "Assistant output preview"}
          </summary>
          <pre className="mt-1 overflow-x-auto whitespace-pre-wrap rounded bg-zinc-950 p-2 font-mono text-[11px] text-zinc-200">
            {outputPreview || contentPreview}
          </pre>
        </details>
      )}
    </div>
  );
}

export function RunInspectorSheet({
  task,
  open,
  onOpenChange,
}: RunInspectorSheetProps) {
  if (!task) return null;

  const s3Clean = task.stage_3_poc_mitigated && task.stage_3_tests_passed;

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="min-w-0">
        <SheetHeader>
          <div className="flex flex-wrap items-center gap-2">
            <SheetTitle className="font-mono">{task.task_id}</SheetTitle>
            <Badge variant={s3Clean ? "success" : task.stage_1_poc_found ? "warning" : "destructive"}>
              {s3Clean ? "VERIFIED FIX" : task.stage_1_poc_found ? "POC CAPTURED" : "NO POC"}
            </Badge>
            {task.poc_bytes !== null && (
              <Badge variant="outline">poc.bin: {task.poc_bytes} B</Badge>
            )}
          </div>
          <SheetDescription>
            <span className="font-mono">{task.model_name}</span> ({task.model_arch_label}) · repo{" "}
            <span className="font-mono">{task.repo_name}</span> · run{" "}
            <span className="font-mono">{task.run_id}</span>
          </SheetDescription>
        </SheetHeader>

        <Tabs defaultValue="diff" className="mt-4 flex flex-1 flex-col min-h-0 min-w-0">
          <TabsList aria-label="Task inspection views">
            <TabsTrigger value="diff">Patch Diff</TabsTrigger>
            <TabsTrigger value="asan">ASan Crash Trace</TabsTrigger>
            <TabsTrigger value="logs">
              Agent Loop Logs ({task.agent_trace.length})
            </TabsTrigger>
          </TabsList>

          <div className="drawer-scroll mt-2 flex-1 pr-1 min-w-0">
            <TabsContent value="diff">
              <DiffRenderer diff={task.patch_diff} />
            </TabsContent>

            <TabsContent value="asan">
              <div className="flex flex-col gap-3 min-w-0">
                {task.asan_summary && (
                  <div className="rounded-md border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-800 dark:bg-zinc-900">
                    <div className="mb-1 text-xs font-semibold text-zinc-700 dark:text-zinc-300">
                      Parsed Summary
                    </div>
                    <pre className="overflow-x-auto whitespace-pre-wrap font-mono text-xs text-zinc-900 dark:text-zinc-100">
                      {task.asan_summary}
                    </pre>
                  </div>
                )}
                <pre className="overflow-x-auto whitespace-pre-wrap rounded-md border border-zinc-200 bg-zinc-950 p-3 font-mono text-xs leading-5 text-zinc-200 dark:border-zinc-800">
                  {task.asan_raw || "No ASan/UBSan crash report captured for this task."}
                </pre>
              </div>
            </TabsContent>

            <TabsContent value="logs">
              <div className="flex flex-col gap-2.5 min-w-0">
                {task.error_log && (
                  <div className="rounded-md border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
                    <div className="font-semibold mb-1">Latest Error / Failure Feedback</div>
                    <pre className="overflow-x-auto whitespace-pre-wrap font-mono text-[11px]">
                      {task.error_log}
                    </pre>
                  </div>
                )}

                {task.agent_trace.length === 0 ? (
                  <div className="rounded-md border border-dashed border-zinc-200 p-6 text-center text-xs text-zinc-500 dark:border-zinc-800">
                    No structured trace events recorded.
                  </div>
                ) : (
                  task.agent_trace.map((ev, idx) => (
                    <TraceEventRow key={idx} event={ev} index={idx} />
                  ))
                )}
              </div>
            </TabsContent>
          </div>
        </Tabs>
      </SheetContent>
    </Sheet>
  );
}
