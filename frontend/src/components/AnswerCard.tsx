import type { ChatMessage } from "../hooks/useChat";
import { MarkdownLite } from "./MarkdownLite";
import { RefusalNote } from "./RefusalNote";
import { SourceCard } from "./SourceCard";
import { StageTrace } from "./StageTrace";

function TypingIndicator() {
  return (
    <div className="flex items-center gap-1.5 py-1" role="status" aria-label="Assistant is typing">
      <span className="sr-only">Assistant is typing…</span>
      {[0, 1, 2].map((index) => (
        <span
          key={index}
          aria-hidden="true"
          className="h-1.5 w-1.5 animate-bounce rounded-full bg-groww-muted/60 motion-reduce:animate-none"
          style={{ animationDelay: `${index * 120}ms` }}
        />
      ))}
    </div>
  );
}

export function AnswerCard({
  message,
  isStreaming,
  onRetry,
}: {
  message: ChatMessage;
  isStreaming: boolean;
  onRetry: (assistantId: string) => void;
}) {
  const response = message.response;
  const reason = response?.refusal_reason ?? null;
  const citation = response?.citation ?? message.citation;

  return (
    <article className="flex items-start gap-2.5">
      <div
        aria-hidden="true"
        className="mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-xl bg-groww-green/15 text-xs font-bold text-emerald-700"
      >
        G
      </div>
      <div className="min-w-0 flex-1 rounded-2xl rounded-tl-md border border-black/5 bg-white px-4 py-3 shadow-card">
        {reason && <RefusalNote reason={reason} />}
        {message.pending && !message.text && <TypingIndicator />}
        {message.text && <MarkdownLite text={message.text} />}
        {message.stopped && (
          <p className="mt-1 text-xs text-groww-muted">
            {message.text ? "Stopped. Partial answer shown." : "Stopped before an answer was ready."}{" "}
            <button
              type="button"
              onClick={() => onRetry(message.id)}
              disabled={isStreaming}
              className="font-medium text-emerald-700 underline decoration-emerald-600/40 underline-offset-2 hover:decoration-emerald-600 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Try again
            </button>
          </p>
        )}
        {message.error && (
          <div
            role="alert"
            className="mt-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-5 text-amber-900"
          >
            <p>{message.error}</p>
            <button
              type="button"
              onClick={() => onRetry(message.id)}
              disabled={isStreaming}
              className="mt-1 font-semibold text-amber-900 underline decoration-amber-700/40 underline-offset-2 hover:decoration-amber-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Try again
            </button>
          </div>
        )}
        {citation && <SourceCard citation={citation} />}
        <StageTrace
          stages={message.stages}
          response={response}
          pending={message.pending}
        />
      </div>
    </article>
  );
}
