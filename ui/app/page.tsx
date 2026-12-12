// The chat page: example questions, the conversation, and the input box.
// "use client" = this runs in the browser (it needs state and click handlers).
"use client";

import { useEffect, useRef, useState } from "react";
import { AnswerView } from "@/components/AnswerView";
import type { Answer, Turn } from "@/lib/types";

// Shown on the empty screen; clicking one asks it.
const EXAMPLES = [
  "How many sick leaves do I get in a year?",
  "Can I work from home?",
  "What should I do if my laptop is stolen?",
  "What is the notice period when I resign?",
];

// Calls our own Next.js route (/api/chat), which forwards to FastAPI.
// Throws an Error with a readable message on any failure.
async function ask(question: string, sessionId: string): Promise<Answer> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, session_id: sessionId }),
  });
  const data = await res.json().catch(() => null); // null if the body isn't JSON
  if (!res.ok) {
    const detail = data?.detail;
    // FastAPI validation errors arrive as a list of {msg}.
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
    throw new Error(message || `Request failed (${res.status})`);
  }
  return data as Answer;
}

export default function Home() {
  // Every question asked so far, each with its own status (loading / done / error).
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  // One id per chat window: groups its questions into one Langfuse session.
  const [sessionId, setSessionId] = useState(() => crypto.randomUUID());
  const bottomRef = useRef<HTMLDivElement>(null); // invisible marker at the end of the list
  // One question at a time: the input and buttons are disabled while busy.
  const busy = turns.some((t) => t.status === "loading");

  // Keep the newest message in view whenever the conversation changes.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  async function submit(question: string) {
    const q = question.trim();
    if (!q || busy) return;
    const id = crypto.randomUUID();
    setInput("");
    // Show the question right away with a loading state, then replace that
    // turn (found by id) with the answer or the error when the request ends.
    setTurns((prev) => [...prev, { id, question: q, status: "loading" }]);
    try {
      const answer = await ask(q, sessionId);
      setTurns((prev) => prev.map((t) => (t.id === id ? { id, question: q, status: "done", answer } : t)));
    } catch (e) {
      const error = e instanceof Error ? e.message : "Something went wrong";
      setTurns((prev) => prev.map((t) => (t.id === id ? { id, question: q, status: "error", error } : t)));
    }
  }

  return (
    <div className="flex h-dvh flex-col bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      <header className="border-b border-zinc-200 bg-white/80 backdrop-blur dark:border-zinc-800 dark:bg-zinc-900/80">
        <div className="mx-auto flex max-w-3xl items-center justify-between px-4 py-3">
          <div>
            <h1 className="font-semibold">HR Policy Assistant</h1>
            <p className="text-xs text-zinc-500">Answers come only from company HR policies, with sources.</p>
          </div>
          {turns.length > 0 && (
            <button
              type="button"
              onClick={() => {
                setTurns([]);
                setSessionId(crypto.randomUUID());
              }}
              disabled={busy}
              className="rounded-md px-3 py-1.5 text-sm text-zinc-600 hover:bg-zinc-100 disabled:opacity-50 dark:text-zinc-400 dark:hover:bg-zinc-800"
            >
              New chat
            </button>
          )}
        </div>
      </header>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl space-y-8 px-4 py-8">
          {turns.length === 0 && (
            <div className="pt-10 text-center">
              <h2 className="text-2xl font-semibold">What would you like to know?</h2>
              <p className="mt-2 text-sm text-zinc-500">Ask about leave, work from home, conduct, exits and more.</p>
              <div className="mt-8 grid gap-2 sm:grid-cols-2">
                {EXAMPLES.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => submit(q)}
                    className="rounded-lg border border-zinc-200 bg-white px-4 py-3 text-left text-sm hover:border-indigo-300 hover:bg-indigo-50/50 dark:border-zinc-800 dark:bg-zinc-900 dark:hover:border-indigo-800 dark:hover:bg-indigo-950/30"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}

          {turns.map((turn) => (
            <section key={turn.id} className="space-y-4">
              <div className="flex justify-end">
                <p className="max-w-[85%] rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2.5 text-white">
                  {turn.question}
                </p>
              </div>
              <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
                {turn.status === "loading" && (
                  <div className="space-y-2" aria-live="polite" aria-label="Searching policies">
                    <p className="text-sm text-zinc-500">Searching the policies…</p>
                    <div className="h-3 w-4/5 animate-pulse rounded bg-zinc-200 dark:bg-zinc-800" />
                    <div className="h-3 w-3/5 animate-pulse rounded bg-zinc-200 dark:bg-zinc-800" />
                  </div>
                )}
                {turn.status === "done" && <AnswerView answer={turn.answer} />}
                {turn.status === "error" && (
                  <div className="flex items-center justify-between gap-4 text-sm text-red-700 dark:text-red-400">
                    <span>{turn.error}</span>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        setTurns((prev) => prev.filter((t) => t.id !== turn.id));
                        submit(turn.question);
                      }}
                      className="shrink-0 rounded-md border border-red-200 px-3 py-1 hover:bg-red-50 disabled:opacity-50 dark:border-red-900 dark:hover:bg-red-950"
                    >
                      Retry
                    </button>
                  </div>
                )}
              </div>
            </section>
          ))}
          <div ref={bottomRef} />
        </div>
      </main>

      <footer className="border-t border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submit(input);
          }}
          className="mx-auto flex max-w-3xl items-end gap-2 px-4 py-3"
        >
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                submit(input);
              }
            }}
            rows={1}
            maxLength={1000}
            placeholder="Ask a question about HR policies…"
            aria-label="Your question"
            className="max-h-40 min-h-11 flex-1 resize-none rounded-xl border border-zinc-300 bg-white px-4 py-2.5 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-200 dark:border-zinc-700 dark:bg-zinc-950 dark:focus:ring-indigo-900"
          />
          <button
            type="submit"
            disabled={busy || !input.trim()}
            className="h-11 rounded-xl bg-indigo-600 px-5 font-medium text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Ask
          </button>
        </form>
        <p className="pb-3 text-center text-[11px] text-zinc-400">
          Check important answers with HR. Enter to send, Shift+Enter for a new line.
        </p>
      </footer>
    </div>
  );
}
