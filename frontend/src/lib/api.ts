/** Typed client for the P5 chat API and SSE stream. */

export const ALLOWED_SOURCE_URLS = [
  "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
  "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
  "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
  "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
  "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
] as const;

const ALLOWED_SOURCE_SET = new Set<string>(ALLOWED_SOURCE_URLS);

export type RefusalReason =
  | "advice"
  | "comparison"
  | "performance"
  | "pii"
  | "injection"
  | "not_covered"
  | "ambiguous_fund"
  | "error";

export interface Citation {
  url: string;
  title: string;
  section: string;
  last_updated: string;
}

export interface RetrievalHit {
  chunk_id: string;
  score: number;
  fund_slug: string;
  section: string;
}

export interface ChatResponse {
  request_id: string;
  answer: string;
  refused: boolean;
  refusal_reason: RefusalReason | null;
  citation: Citation | null;
  retrieval: RetrievalHit[];
  stages: Record<string, number>;
  model: string;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  collection_count: number;
  llm_reachable: boolean;
  corpus_docs: number;
  version: string;
}

export interface StagePayload {
  stage: string;
  ms: number;
}

export interface StreamHandlers {
  onStage?: (payload: StagePayload) => void;
  onToken?: (text: string) => void;
  onCitation?: (citation: Citation) => void;
  onDone?: (response: ChatResponse) => void;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryable: boolean;

  constructor(
    message: string,
    options: { status?: number; code?: string; retryable?: boolean } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status ?? 0;
    this.code = options.code ?? "unknown";
    this.retryable = options.retryable ?? true;
  }
}

function apiUrl(path: string): string {
  const base = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");
  return `${base}${path}`;
}

/** Exact allowlist check: https, groww.in, and one of the five paths. */
export function isAllowedSourceUrl(raw: string | null | undefined): boolean {
  if (!raw) return false;
  try {
    const url = new URL(raw);
    if (url.protocol !== "https:" || url.hostname !== "groww.in") return false;
    if (url.search || url.hash) return false;
    return ALLOWED_SOURCE_SET.has(`${url.origin}${url.pathname}`);
  } catch {
    return false;
  }
}

export function sourceDomain(raw: string): string {
  try {
    return new URL(raw).hostname.replace(/^www\./, "");
  } catch {
    return "groww.in";
  }
}

/** Read the per-tab session id; refresh starts a clean conversation. */
export function getSessionId(): string {
  const key = "growwchat_session_id";
  try {
    const existing = sessionStorage.getItem(key);
    if (existing && existing.length <= 128) return existing;
    const created = createId();
    sessionStorage.setItem(key, created);
    return created;
  } catch {
    return createId();
  }
}

export function createId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `id_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

async function readError(response: Response): Promise<ApiError> {
  let message =
    response.status >= 500
      ? "The answer service is temporarily unavailable. Please try again."
      : `The answer service returned ${response.status}.`;
  let code = "http_error";
  let retryable = response.status >= 500;
  try {
    const payload = (await response.json()) as {
      error?: { code?: string; message?: string; retryable?: boolean };
    };
    if (payload.error?.message) message = payload.error.message;
    if (payload.error?.code) code = payload.error.code;
    if (typeof payload.error?.retryable === "boolean") {
      retryable = payload.error.retryable;
    }
  } catch {
    // Keep the status-based fallback when the body is not JSON.
  }
  return new ApiError(message, { status: response.status, code, retryable });
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(apiUrl("/api/health"), {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) throw await readError(response);
  return (await response.json()) as HealthResponse;
}

interface ParsedFrame {
  event: string;
  data: unknown;
}

/** Parse one SSE frame, joining multiple `data:` lines with newlines. */
export function parseSseFrame(frame: string): ParsedFrame | null {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of frame.split(/\r?\n/)) {
    if (!line || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    if (colon === -1) continue;
    const field = line.slice(0, colon);
    let value = line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") dataLines.push(value);
  }
  if (dataLines.length === 0) return null;
  try {
    return { event, data: JSON.parse(dataLines.join("\n")) as unknown };
  } catch {
    return null;
  }
}

/**
 * POST the message and consume the SSE stream. Resolves after `done`; rejects
 * on `error`, HTTP failure, or abort. Callback failures propagate.
 */
export async function streamChat(
  message: string,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(apiUrl("/api/chat/stream"), {
    method: "POST",
    headers: {
      Accept: "text/event-stream",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ message, session_id: getSessionId() }),
    signal,
  });

  if (!response.ok) throw await readError(response);
  if (!response.body) {
    throw new ApiError("Streaming is not supported in this browser.", {
      code: "no_stream",
      retryable: true,
    });
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatch = (frame: ParsedFrame) => {
    const data = frame.data as Record<string, unknown>;
    switch (frame.event) {
      case "stage":
        if (typeof data.stage === "string" && typeof data.ms === "number") {
          handlers.onStage?.({ stage: data.stage, ms: data.ms });
        }
        break;
      case "token":
        if (typeof data.text === "string") handlers.onToken?.(data.text);
        break;
      case "citation":
        if (
          typeof data.url === "string" &&
          typeof data.title === "string" &&
          typeof data.section === "string" &&
          typeof data.last_updated === "string"
        ) {
          handlers.onCitation?.({
            url: data.url,
            title: data.title,
            section: data.section,
            last_updated: data.last_updated,
          });
        }
        break;
      case "done": {
        handlers.onDone?.(data as unknown as ChatResponse);
        break;
      }
      case "error":
        throw new ApiError(
          typeof data.message === "string"
            ? data.message
            : "The assistant is temporarily unavailable.",
          {
            code: "stream_error",
            retryable: data.retryable !== false,
          },
        );
      default:
        break;
    }
  };

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let match = /\r?\n\r?\n/.exec(buffer);
      while (match && match.index !== undefined) {
        const frame = buffer.slice(0, match.index);
        buffer = buffer.slice(match.index + match[0].length);
        const parsed = parseSseFrame(frame);
        if (parsed) dispatch(parsed);
        match = /\r?\n\r?\n/.exec(buffer);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      const parsed = parseSseFrame(buffer);
      if (parsed) dispatch(parsed);
    }
  } catch (error) {
    await reader.cancel().catch(() => undefined);
    throw error;
  } finally {
    reader.releaseLock();
  }
}
