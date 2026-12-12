// Mirrors hr_rag.llm.schemas (Answer, Citation) on the Python side.

export type Citation = {
  number: number;
  policy_name: string;
  section_path: string;
  source_file: string;
  effective_date: string | null;
  snippet: string;
  score: number;
};

export type Answer = {
  question: string;
  answer: string;
  answerable: boolean;
  citations: Citation[];
};

// One question in the conversation. `status` decides which fields exist,
// so TypeScript won't let us read `answer` before it has arrived.
export type Turn =
  | { id: string; question: string; status: "loading" }
  | { id: string; question: string; status: "done"; answer: Answer }
  | { id: string; question: string; status: "error"; error: string };
