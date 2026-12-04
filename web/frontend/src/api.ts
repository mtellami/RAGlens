export type Snapshot = {
  id: string;
  name: string;
  commit: string | null;
  files: number;
  chunks: number;
};

export type AppSettings = {
  model: string;
  models: string[];
  sqlite_version: string;
  read_only: boolean;
  algorithms: RetrievalAlgorithm[];
};

export const algorithmNames = { tfidf: "TF-IDF", bm25: "BM25", splade: "SPLADE" };
export type RetrievalAlgorithm = keyof typeof algorithmNames;
export const DEFAULT_TOP_K = 5;
export const MAX_TOP_K = 30;

export type Source = {
  id: string;
  file_id: string;
  file_path: string;
  start_line: number;
  end_line: number;
  excerpt: string;
  url: string | null;
};

export type SymbolMatch = Source & { name: string; kind: string };
export type Answer = { model: string; text: string; evidence: Record<string, string>; prompt_tokens: number };
export type RankedQuestion = {
  sources: Source[];
  job_id: string | null;
  generation_error: string | null;
  answer_model: string | null;
  answer: Answer | null;
};
export type QuestionResult = RankedQuestion | { retrieval_job_id: string };
export type IndexProgress = { completed: number; total: number };
export type ImportStage = "reading" | "indexing" | "saving";

type Job<T> = { import_stage?: ImportStage | null } & (
  | { state: "queued" | "running" | "failed"; message: string; progress?: IndexProgress | null }
  | { state: "ready"; result: T }
);

export type Notice = { text: string; error?: boolean };

export function errorNotice(error: unknown): Notice {
  return {
    text: error instanceof Error ? error.message : "The request failed.",
    error: true,
  };
}

async function fetchResponse(
  path: string,
  { body, signal, method = body ? "POST" : "GET" }:
    { body?: object; signal?: AbortSignal; method?: "GET" | "POST" | "DELETE" } = {},
): Promise<Response> {
  const response = await fetch(path, {
    signal, method,
    ...(body && {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) {
    const error: { detail?: unknown } | null = await response.json().catch(() => null);
    const detail = error?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status}).`);
  }
  return response;
}

export async function request<T>(
  path: string, options?: Parameters<typeof fetchResponse>[1],
): Promise<T> {
  const response = await fetchResponse(path, options);
  return response.json();
}

export async function streamQuestion(
  path: string,
  body: object,
  signal: AbortSignal,
  onRanked: (ranked: RankedQuestion) => Promise<void>,
): Promise<RankedQuestion> {
  const response = await fetchResponse(path, { body: { ...body, stream: true }, signal });
  const reader = response.body?.pipeThrough(new TextDecoderStream()).getReader();
  if (!reader) throw new Error("The answer stream is unavailable.");

  let buffer = "";
  let ranked = false;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        const result: RankedQuestion = JSON.parse(line);
        signal.throwIfAborted();
        if (ranked) return result;
        ranked = true;
        await onRanked(result);
        signal.throwIfAborted();
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
  throw new Error("The answer stream ended early. Try again.");
}

export async function waitForJob<T>(
  id: string,
  onUpdate: (job: Job<T>) => void,
  signal?: AbortSignal,
): Promise<T> {
  while (true) {
    const job = await request<Job<T>>(`/api/jobs/${id}`, { signal });
    if (job.state === "failed") throw new Error(job.message);
    onUpdate(job);
    if (job.state === "ready") return job.result;
    await new Promise((resolve) => setTimeout(resolve, 500));
    signal?.throwIfAborted();
  }
}

export function fileLabel(source: Source): string {
  const { file_path, start_line, end_line } = source;
  const lines = start_line === end_line ? start_line : `${start_line}–${end_line}`;
  return `${file_path}:${lines}`;
}
