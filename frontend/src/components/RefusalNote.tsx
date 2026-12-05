import type { RefusalReason } from "../lib/api";

const LABELS: Record<RefusalReason, string> = {
  advice: "No investment advice — facts only",
  comparison: "Comparisons aren't covered",
  performance: "Performance isn't covered",
  pii: "Privacy notice — personal data isn't repeated",
  injection: "Instructions ignored — only the five pages are used",
  not_covered: "Outside the five covered pages",
  ambiguous_fund: "More than one fund matches",
  error: "Temporary error",
};

export function RefusalNote({ reason }: { reason: RefusalReason }) {
  return (
    <div className="mb-2 flex items-center gap-2 text-[11px] font-medium uppercase tracking-wide text-groww-muted">
      <svg
        aria-hidden="true"
        viewBox="0 0 20 20"
        fill="none"
        className="h-4 w-4 shrink-0 text-emerald-700/70"
      >
        <circle cx="10" cy="10" r="7.5" stroke="currentColor" strokeWidth="1.4" />
        <path
          d="M10 9v4.5M10 6.5v.1"
          stroke="currentColor"
          strokeWidth="1.6"
          strokeLinecap="round"
        />
      </svg>
      <span>{LABELS[reason]}</span>
    </div>
  );
}
