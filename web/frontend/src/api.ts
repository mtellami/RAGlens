export type Snapshot = {
  id: string;
  name: string;
  commit: string | null;
  files: number;
  chunks: number;
};

export type AppSettings = { model: string; sqlite_version: string };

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
export type Answer = { text: string; evidence: Record<string, string>; prompt_tokens: number };
export type QuestionResult = {
  sources: Source[];
  job_id: string | null;
  generation_error: string | null;
};

type Job<T> =
  | { state: "queued" | "running" | "failed"; message: string }
  | { state: "ready"; result: T };

export type Notice = { text: string; error?: boolean };

export function errorNotice(error: unknown): Notice {
  return {
    text: error instanceof Error ? error.message : "The request failed.",
    error: true,
  };
}

export async function request<T>(
  path: string,
  { body, signal, method = body ? "POST" : "GET" }:
    { body?: object; signal?: AbortSignal; method?: "GET" | "POST" | "DELETE" } = {},
): Promise<T> {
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
  const result: T = await response.json();
  return result;
}

export async function waitForJob<T>(
  id: string,
  onProgress: (state: "queued" | "running", message: string) => void,
  signal?: AbortSignal,
): Promise<T> {
  while (true) {
    const job = await request<Job<T>>(`/api/jobs/${id}`, { signal });
    if (job.state === "ready") return job.result;
    if (job.state === "failed") throw new Error(job.message);
    onProgress(job.state, job.message);
    await new Promise((resolve) => setTimeout(resolve, 500));
    signal?.throwIfAborted();
  }
}

export function fileLabel(source: Source): string {
  const { file_path, start_line, end_line } = source;
  const lines = start_line === end_line ? start_line : `${start_line}–${end_line}`;
  return `${file_path}:${lines}`;
}
