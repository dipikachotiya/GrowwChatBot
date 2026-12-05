import { useEffect, useRef, useState } from "react";

import type { ChatMessage } from "../hooks/useChat";
import { AnswerCard } from "./AnswerCard";
import { Welcome } from "./Welcome";

export function MessageList({
  messages,
  isStreaming,
  onSend,
  onRetry,
}: {
  messages: ChatMessage[];
  isStreaming: boolean;
  onSend: (text: string) => void;
  onRetry: (assistantId: string) => void;
}) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const nearBottom = useRef(true);
  const [showJump, setShowJump] = useState(false);

  const handleScroll = () => {
    const element = scrollRef.current;
    if (!element) return;
    const distance =
      element.scrollHeight - element.scrollTop - element.clientHeight;
    nearBottom.current = distance < 96;
    if (nearBottom.current) setShowJump(false);
  };

  useEffect(() => {
    const element = scrollRef.current;
    if (!element) return;
    if (nearBottom.current) {
      element.scrollTop = element.scrollHeight;
    } else if (messages.length > 0) {
      setShowJump(true);
    }
  }, [messages]);

  const jumpToLatest = () => {
    const element = scrollRef.current;
    if (!element) return;
    element.scrollTo({ top: element.scrollHeight, behavior: "smooth" });
    nearBottom.current = true;
    setShowJump(false);
  };

  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        aria-live="polite"
        aria-busy={isStreaming}
        aria-label="Conversation"
        className="flex-1 overflow-y-auto overscroll-contain px-1 pb-4"
      >
        {messages.length === 0 ? (
          <Welcome onSelect={onSend} />
        ) : (
          <div className="flex flex-col gap-4 py-5">
            {messages.map((message) =>
              message.role === "user" ? (
                <div key={message.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-br-md bg-groww-green px-4 py-2.5 text-sm font-medium leading-6 text-[#263238] shadow-sm">
                    {message.text}
                  </div>
                </div>
              ) : (
                <AnswerCard
                  key={message.id}
                  message={message}
                  isStreaming={isStreaming}
                  onRetry={onRetry}
                />
              ),
            )}
          </div>
        )}
      </div>

      {showJump && (
        <button
          type="button"
          onClick={jumpToLatest}
          className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full border border-black/5 bg-white px-3 py-1.5 text-[11px] font-medium text-groww-ink shadow-card transition hover:border-groww-green/40 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-groww-green"
        >
          New answer ↓
        </button>
      )}
    </div>
  );
}
