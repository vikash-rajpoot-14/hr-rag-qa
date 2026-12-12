// One assistant reply: the answer text with clickable [n] markers, then its source cards.
"use client";

import { useState } from "react";
import type { Answer } from "@/lib/types";
import { SourceCard } from "./SourceCard";

// Turns "6 days [1][2]." into text plus clickable citation markers.
function AnswerText({
  text,
  known,
  onCite,
}: {
  text: string;
  known: Set<number>;
  onCite: (n: number) => void;
}) {
  return (
    <p className="whitespace-pre-wrap leading-relaxed">
      {/* Split on markers but keep them: "a [1] b" -> ["a ", "[1]", " b"] */}
      {text.split(/(\[\d+\])/g).map((part, i) => {
        const match = part.match(/^\[(\d+)\]$/);
        const n = match ? Number(match[1]) : null;
        // Plain text, or a marker with no matching source: render as text.
        if (n === null || !known.has(n)) return <span key={i}>{part}</span>;
        return (
          <button
            key={i}
            type="button"
            onClick={() => onCite(n)}
            className="mx-0.5 inline-flex h-4 min-w-4 -translate-y-1 items-center justify-center rounded bg-indigo-100 px-1 text-[10px] font-semibold text-indigo-700 hover:bg-indigo-200 dark:bg-indigo-950 dark:text-indigo-300"
            aria-label={`Show source ${n}`}
          >
            {n}
          </button>
        );
      })}
    </p>
  );
}

export function AnswerView({ answer }: { answer: Answer }) {
  // Which source card is highlighted after clicking its [n] marker.
  const [highlighted, setHighlighted] = useState<number | null>(null);
  // Only these numbers become clickable; the backend already dropped invalid citations.
  const known = new Set(answer.citations.map((c) => c.number));

  function cite(n: number) {
    setHighlighted(n);
    document.getElementById(`source-${n}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // "Not covered by the policies": show the message in an amber box, with no sources.
  if (!answer.answerable) {
    return (
      <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
        {answer.answer}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <AnswerText text={answer.answer} known={known} onCite={cite} />
      {answer.citations.length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
            Sources
          </h3>
          <ul className="space-y-2">
            {answer.citations.map((c) => (
              <SourceCard key={c.number} citation={c} highlighted={highlighted === c.number} />
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
