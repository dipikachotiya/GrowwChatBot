import ReactMarkdown from "react-markdown";

import { isAllowedSourceUrl } from "../lib/api";

const ALLOWED_ELEMENTS = [
  "p",
  "strong",
  "em",
  "ul",
  "ol",
  "li",
  "code",
  "a",
  "table",
  "thead",
  "tbody",
  "tr",
  "th",
  "td",
];

export function MarkdownLite({ text }: { text: string }) {
  return (
    <div className="text-[15px] leading-7 text-groww-ink">
      <ReactMarkdown
        skipHtml
        allowedElements={ALLOWED_ELEMENTS}
        unwrapDisallowed
        components={{
          p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
          strong: ({ children }) => (
            <strong className="font-semibold text-groww-ink">{children}</strong>
          ),
          em: ({ children }) => <em className="italic">{children}</em>,
          ul: ({ children }) => (
            <ul className="mb-2 list-disc space-y-1 pl-5 last:mb-0">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="mb-2 list-decimal space-y-1 pl-5 last:mb-0">{children}</ol>
          ),
          li: ({ children }) => <li className="pl-0.5">{children}</li>,
          code: ({ children }) => (
            <code className="rounded bg-groww-soft px-1 py-0.5 font-mono text-[13px]">
              {children}
            </code>
          ),
          a: ({ href, children }) =>
            isAllowedSourceUrl(href) ? (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="font-medium text-emerald-700 underline decoration-emerald-600/40 underline-offset-2 hover:decoration-emerald-600"
              >
                {children}
              </a>
            ) : (
              <span
                className="cursor-not-allowed text-groww-muted underline decoration-dotted underline-offset-2"
                title="Link disabled: outside the five allowlisted Groww pages"
              >
                {children}
              </span>
            ),
          table: ({ children }) => (
            <div className="my-2 overflow-x-auto rounded-xl border border-black/5">
              <table className="w-full border-collapse text-left text-sm">
                {children}
              </table>
            </div>
          ),
          thead: ({ children }) => (
            <thead className="bg-groww-soft text-xs uppercase tracking-wide text-groww-muted">
              {children}
            </thead>
          ),
          th: ({ children }) => (
            <th className="border-b border-black/5 px-3 py-2 font-medium">{children}</th>
          ),
          td: ({ children }) => (
            <td className="border-b border-black/5 px-3 py-2 align-top last:border-b-0">
              {children}
            </td>
          ),
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
