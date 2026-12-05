import { isAllowedSourceUrl, sourceDomain, type Citation } from "../lib/api";

function ExternalIcon() {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 20 20"
      fill="none"
      className="h-4 w-4 shrink-0 text-groww-muted"
    >
      <path
        d="M7.5 5H5.5A1.5 1.5 0 0 0 4 6.5v8A1.5 1.5 0 0 0 5.5 16h8a1.5 1.5 0 0 0 1.5-1.5v-2M11 4h5v5M9 11l7-7"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function SourceCard({ citation }: { citation: Citation }) {
  const allowed = isAllowedSourceUrl(citation.url);
  const displayUrl = citation.url.replace(/^https?:\/\//, "");

  const body = (
    <>
      <img
        src="/groww-mark.svg"
        alt=""
        width={20}
        height={20}
        className="h-5 w-5 shrink-0 rounded"
      />
      <span className="min-w-0 flex-1">
        <span className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
          <span className="text-xs font-semibold text-groww-ink">
            {sourceDomain(citation.url)}
          </span>
          <span className="rounded-full bg-groww-soft px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-groww-muted">
            {citation.section.replace(/_/g, " ")}
          </span>
        </span>
        <span className="mt-0.5 block truncate text-[11px] text-groww-muted">
          {displayUrl}
        </span>
      </span>
      {allowed ? (
        <ExternalIcon />
      ) : (
        <span className="shrink-0 text-[10px] text-groww-muted">Link disabled</span>
      )}
    </>
  );

  return (
    <div className="mt-3">
      {allowed ? (
        <a
          href={citation.url}
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-3 rounded-xl border border-black/5 bg-white px-3 py-2.5 transition hover:border-groww-green/40 hover:shadow-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-groww-green"
        >
          {body}
          <span className="sr-only"> (opens in a new tab)</span>
        </a>
      ) : (
        <div className="flex items-center gap-3 rounded-xl border border-dashed border-black/10 bg-white px-3 py-2.5">
          {body}
        </div>
      )}
      <p className="mt-1.5 text-[11px] text-groww-muted">
        Last updated from sources: {citation.last_updated || "unknown"}
      </p>
    </div>
  );
}
