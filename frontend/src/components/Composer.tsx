import { useEffect, useRef, useState, type KeyboardEvent } from "react";

export function Composer({
  onSend,
  onStop,
  isStreaming,
}: {
  onSend: (text: string) => void;
  onStop: () => void;
  isStreaming: boolean;
}) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const wasStreaming = useRef(false);

  useEffect(() => {
    const element = textareaRef.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 160)}px`;
  }, [value]);

  useEffect(() => {
    if (wasStreaming.current && !isStreaming) textareaRef.current?.focus();
    wasStreaming.current = isStreaming;
  }, [isStreaming]);

  const submit = () => {
    const text = value.trim();
    if (!text || isStreaming) return;
    onSend(text);
    setValue("");
    requestAnimationFrame(() => textareaRef.current?.focus());
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey) return;
    if (event.nativeEvent.isComposing) return;
    event.preventDefault();
    submit();
  };

  return (
    <div>
      <div className="flex items-end gap-2 rounded-2xl border border-black/10 bg-white p-2 shadow-sm focus-within:border-groww-green/50">
        <textarea
          ref={textareaRef}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={handleKeyDown}
          rows={1}
          maxLength={1000}
          disabled={isStreaming}
          aria-label="Ask a facts-only question"
          aria-describedby="composer-hint"
          placeholder={
            isStreaming
              ? "Streaming answer…"
              : "Ask about expense ratio, exit load, SIP, lock-in…"
          }
          className="max-h-40 min-h-[42px] flex-1 resize-none bg-transparent px-2 py-2 text-sm leading-6 text-groww-ink outline-none placeholder:text-groww-muted/70 disabled:cursor-not-allowed"
        />
        {isStreaming ? (
          <button
            type="button"
            onClick={onStop}
            className="rounded-xl border border-black/10 bg-groww-soft px-4 py-2 text-sm font-semibold text-groww-ink transition hover:border-black/20 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-groww-green"
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            onClick={submit}
            disabled={!value.trim()}
            className="rounded-xl bg-groww-green px-4 py-2 text-sm font-semibold text-[#263238] shadow-sm transition hover:brightness-95 disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-groww-green"
          >
            Send
          </button>
        )}
      </div>
      <p
        id="composer-hint"
        className="mt-2 text-center text-[10px] leading-4 text-groww-muted"
      >
        Facts-only. No investment advice. Information sourced from Groww pages;
        verify on the official page.
      </p>
    </div>
  );
}
