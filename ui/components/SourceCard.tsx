// One cited source: policy > section, file, effective date and match score.
// Click to expand the quoted text the answer was based on.
"use client";

import { useState } from "react";
import type { Citation } from "@/lib/types";

export function SourceCard({
  citation,
  highlighted,
}: {
  citation: Citation;
  highlighted: boolean;
}) {
  const [open, setOpen] = useState(false);
  const { number, policy_name, section_path, source_file, effective_date, snippet, score } =
    citation;

  return (
    <li
      id={`source-${citation.number}`} // target for AnswerView's scroll-to-source
      className={`rounded-lg border bg-white p-3 text-sm transition-colors dark:bg-zinc-900 ${
        highlighted
          ? "border-indigo-400 ring-2 ring-indigo-200 dark:ring-indigo-900"
          : "border-zinc-200 dark:border-zinc-800"
      }`}
    >
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-start gap-3 text-left"
      >
        <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded bg-indigo-100 text-xs font-semibold text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300">
          {number}
        </span>
        <span className="min-w-0 flex-1">
          <span className="block font-medium text-zinc-900 dark:text-zinc-100">
            {policy_name}
            {section_path && (
              <span className="font-normal text-zinc-500"> › {section_path}</span>
            )}
          </span>
          <span className="mt-0.5 block text-xs text-zinc-500">
            {source_file}
            {effective_date && <> · effective {effective_date}</>} · match {score.toFixed(2)}
          </span>
        </span>
        <span className="text-xs text-zinc-400" aria-hidden>
          {open ? "Hide" : "Show"}
        </span>
      </button>
      {open && (
        <p className="mt-3 whitespace-pre-wrap border-t border-zinc-100 pt-3 leading-relaxed text-zinc-600 dark:border-zinc-800 dark:text-zinc-400">
          {snippet}
          {snippet.length >= 300 && "…" /* the backend cuts snippets at 300 chars */}
        </p>
      )}
    </li>
  );
}
