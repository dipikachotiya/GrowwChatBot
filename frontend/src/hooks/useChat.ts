import { useCallback, useRef, useState } from "react";

import {
  ApiError,
  createId,
  streamChat,
  type ChatResponse,
  type Citation,
} from "../lib/api";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  /** Original question, kept on the assistant message so retry can resend it. */
  question?: string;
  response?: ChatResponse;
  citation?: Citation;
  stages: Record<string, number>;
  pending: boolean;
  stopped?: boolean;
  error?: string;
}

const STREAM_TIMEOUT_MS = 20_000;

export interface UseChat {
  messages: ChatMessage[];
  isStreaming: boolean;
  send: (text: string) => void;
  stop: () => void;
  retry: (assistantId: string) => void;
}

export function useChat(): UseChat {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const streamingRef = useRef(false);

  const run = useCallback(async (raw: string, appendUser: boolean) => {
    const question = raw.trim();
    if (!question || streamingRef.current) return;

    const assistantId = createId();
    const userMessage: ChatMessage = {
      id: createId(),
      role: "user",
      text: question,
      stages: {},
      pending: false,
    };
    const assistantMessage: ChatMessage = {
      id: assistantId,
      role: "assistant",
      text: "",
      question,
      stages: {},
      pending: true,
    };
    setMessages((previous) => [
      ...previous,
      ...(appendUser ? [userMessage] : []),
      assistantMessage,
    ]);

    streamingRef.current = true;
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;
    let timedOut = false;
    let completed = false;
    const timer = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, STREAM_TIMEOUT_MS);

    const patch = (change: (message: ChatMessage) => ChatMessage) => {
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId ? change(message) : message,
        ),
      );
    };

    try {
      await streamChat(
        question,
        {
          onStage: ({ stage, ms }) => {
            patch((message) => ({
              ...message,
              stages: { ...message.stages, [`${stage}_ms`]: ms },
            }));
          },
          onToken: (text) => {
            patch((message) => ({ ...message, text: message.text + text }));
          },
          onCitation: (citation) => {
            patch((message) => ({ ...message, citation }));
          },
          onDone: (response) => {
            completed = true;
            patch((message) => ({
              ...message,
              text: response.answer,
              response,
              citation: response.citation ?? message.citation,
              stages: { ...message.stages, ...response.stages },
              pending: false,
            }));
          },
        },
        controller.signal,
      );

      if (!completed && !controller.signal.aborted) {
        patch((message) => ({
          ...message,
          pending: false,
          error: "The response ended unexpectedly. Please try again.",
        }));
      }
    } catch (error) {
      if (controller.signal.aborted) {
        if (timedOut) {
          patch((message) => ({
            ...message,
            pending: false,
            error: "The assistant took too long. Please try again.",
          }));
        } else {
          patch((message) => ({ ...message, pending: false, stopped: true }));
        }
      } else {
        patch((message) => ({
          ...message,
          pending: false,
          error:
            error instanceof ApiError
              ? error.message
              : error instanceof TypeError
                ? "Can't reach the answer service. Check the connection and try again."
                : "Something went wrong. Please try again.",
        }));
      }
    } finally {
      window.clearTimeout(timer);
      if (abortRef.current === controller) abortRef.current = null;
      streamingRef.current = false;
      setIsStreaming(false);
    }
  }, []);

  const send = useCallback(
    (text: string) => {
      void run(text, true);
    },
    [run],
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const retry = useCallback(
    (assistantId: string) => {
      if (streamingRef.current) return;
      const target = messages.find(
        (message) => message.id === assistantId && message.role === "assistant",
      );
      if (!target?.question) return;
      setMessages((previous) =>
        previous.filter((message) => message.id !== assistantId),
      );
      void run(target.question, false);
    },
    [messages, run],
  );

  return { messages, isStreaming, send, stop, retry };
}
