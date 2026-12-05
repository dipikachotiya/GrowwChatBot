import type { ChatResponse } from "../lib/api";

const STAGE_ROWS: Array<{ key: string; label: string }> = [
  { key: "pii_ms", label: "PII scan" },
  { key: "intent_ms", label: "Intent" },
  { key: "retrieval_ms", label: "Retrieval" },
  { key: "generation_ms", label: "Generation" },
  { key: "validation_ms", label: "Validation" },
];

function formatMs(value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) return "…";
  if (value < 1) return "<1 ms";
  return `${Math.round(value)} ms`;
}

export function StageTrace({
  stages,
  response,
  pending,
}: {
  stages: Record<string, number>;
  response?: ChatResponse;
  pending: boolean;
}) {
  const hasStage = STAGE_ROWS.some((row) => stages[row.key] !== undefined);
  if (!hasStage && !response && !pending) return null;

  return (
    <details className="mt-3 rounded-xl border border-black/5 bg-groww-soft/70 px-3 py-2">
      <summary className="cursor-pointer select-none text-[11px] font-medium text-groww-muted focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-groww-green">
        Demo pipeline trace
        {pending && (
          <span className="ml-2 rounded-full bg-white px-2 py-0.5 text-[10px] text-groww-muted">
            running…
          </span>
        )}
      </summary>
      <div className="mt-2 space-y-1 border-t border-black/5 pt-2">
        {STAGE_ROWS.map((row) => (
          <div
            key={row.key}
            className="flex items-center justify-between gap-3 text-[11px]"
          >
            <span className="text-groww-muted">{row.label}</span>
            <span className="font-mono tabular-nums text-groww-ink">
              {formatMs(stages[row.key])}
            </span>
          </div>
        ))}
        <div className="flex items-center justify-between gap-3 border-t border-black/5 pt-1.5 text-[11px]">
          <span className="text-groww-muted">Retrieved</span>
          <span className="font-mono tabular-nums text-groww-ink">
            {response ? `${response.retrieval.length} chunk${response.retrieval.length === 1 ? "" : "s"}` : "…"}
          </span>
        </div>
        <div className="flex items-center justify-between gap-3 text-[11px]">
          <span className="text-groww-muted">Model</span>
          <span className="max-w-[60%] truncate font-mono text-groww-ink" title={response?.model || undefined}>
            {response?.model || "…"}
          </span>
        </div>
        <div className="flex items-center justify-between gap-3 text-[11px]">
          <span className="text-groww-muted">Request</span>
          <span className="max-w-[60%] truncate font-mono text-groww-ink" title={response?.request_id || undefined}>
            {response?.request_id || "…"}
          </span>
        </div>
        <div className="flex items-center justify-between gap-3 border-t border-black/5 pt-1.5 text-[11px]">
          <span className="text-groww-muted">Total</span>
          <span className="font-mono tabular-nums text-groww-ink">
            {formatMs(stages["total_ms"])}
          </span>
        </div>
      </div>
    </details>
  );
}
