import { useEffect, useState } from "react";

import { Composer } from "./components/Composer";
import { MessageList } from "./components/MessageList";
import { useChat } from "./hooks/useChat";
import { fetchHealth, type HealthResponse } from "./lib/api";

function App() {
  const { messages, isStreaming, send, stop, retry } = useChat();
  const [health, setHealth] = useState<HealthResponse | null | undefined>(
    undefined,
  );

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((payload) => setHealth(payload))
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setHealth(null);
      });
    return () => controller.abort();
  }, []);

  const setupMessage =
    health === null
      ? "Backend not reachable. Start the API on port 8000, then reload."
      : health && health.collection_count === 0
        ? "Index not built — run build_index before chatting."
        : null;

  return (
    <div className="flex h-[100dvh] flex-col bg-groww-soft text-groww-ink">
      <header className="sticky top-0 z-10 border-b border-black/5 bg-white/90 backdrop-blur">
        <div className="mx-auto flex w-full max-w-3xl items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div
              aria-hidden="true"
              className="grid h-9 w-9 place-items-center rounded-xl bg-groww-green text-sm font-bold text-white shadow-sm"
            >
              G
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight">
                GrowwChatbot
              </div>
              <div className="text-[11px] text-groww-muted">
                HDFC Mutual Fund FAQ
              </div>
            </div>
          </div>
          <span className="rounded-full border border-groww-green/30 bg-groww-green/10 px-3 py-1 text-[11px] font-medium text-emerald-700">
            Facts-only
          </span>
        </div>
      </header>

      {setupMessage && (
        <div
          role="status"
          className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-center text-xs text-amber-900"
        >
          {setupMessage}
        </div>
      )}

      <main className="mx-auto flex min-h-0 w-full max-w-3xl flex-1 flex-col px-4 sm:px-6">
        <MessageList
          messages={messages}
          isStreaming={isStreaming}
          onSend={send}
          onRetry={retry}
        />
      </main>

      <div className="border-t border-black/5 bg-white/95 backdrop-blur">
        <div className="composer-safe mx-auto w-full max-w-3xl px-4 pt-3 sm:px-6">
          <Composer onSend={send} onStop={stop} isStreaming={isStreaming} />
        </div>
      </div>
    </div>
  );
}

export default App;
