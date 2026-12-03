import { useEffect, useRef } from "react";
import {
  algorithmNames, fileLabel, type Answer, type IndexProgress, type Notice, type RetrievalAlgorithm, type Source,
} from "./api";

export function Status({ notice }: { notice?: Notice }) {
  return (
    <p role="status" className={notice ? `text-sm wrap-anywhere ${notice.error ? "text-error" : "text-muted"}` : "sr-only"}>
      {notice?.text}
    </p>
  );
}

export function PipelineActivity({ steps, completed, active, notice, indexProgress }: {
  steps: string[];
  completed: number;
  active?: number;
  notice?: Notice;
  indexProgress?: IndexProgress | null;
}) {
  return (
    <section aria-label="Pipeline activity" className="my-3 rounded-lg border border-edge bg-panel px-4 py-3">
      <ol className="flex flex-wrap items-center gap-x-3 gap-y-2">
        {steps.map((label, index) => {
          const running = active === index;
          const done = index < completed;
          const failed = notice?.error && index === completed;
          const tone = running ? "text-accent" : failed ? "text-error" : "text-muted";
          return (
            <li key={label} aria-current={running ? "step" : undefined}
              className={`flex items-center gap-2 text-xs ${tone}`}>
              {index > 0 && <span aria-hidden="true" className="mr-1 opacity-60">→</span>}
              <span aria-hidden="true"
                className={`grid size-4 place-items-center rounded-full border border-current ${running ? "animate-pulse motion-reduce:animate-none" : ""}`}>
                {done ? "✓" : failed ? "!" : running ? "•" : ""}
              </span>
              {label}
              {(done || failed) && <span className="sr-only">{done ? " complete" : " failed"}</span>}
            </li>
          );
        })}
      </ol>
      {indexProgress && (
        <div className="mt-2 flex items-center gap-3">
          <progress aria-label="SPLADE indexing progress"
            aria-valuetext={`${indexProgress.completed} of ${indexProgress.total} excerpts indexed`}
            className="block h-2 min-w-0 flex-1 accent-accent" value={indexProgress.completed} max={indexProgress.total} />
          <span aria-hidden="true" className="min-w-12 text-right text-xs text-muted tabular-nums">
            {(indexProgress.completed / indexProgress.total).toLocaleString(undefined, {
              style: "percent", maximumFractionDigits: 1,
            })}
          </span>
        </div>
      )}
      {notice && <div className="mt-2"><Status notice={notice} /></div>}
    </section>
  );
}

export function ResultButton({ source, title, detail, onOpen }: {
  source: Source;
  title?: string;
  detail?: string;
  onOpen: (source: Source) => void;
}) {
  return (
    <button type="button" onClick={() => onOpen(source)}
      className="block w-full min-w-0 cursor-pointer rounded-md border border-edge bg-panel px-3 py-2.5 text-left hover:border-accent">
      <span className="block text-sm font-medium wrap-anywhere">{title ?? fileLabel(source)}</span>
      <code className="mt-0.5 block truncate text-xs text-muted">{detail ?? source.excerpt.trim()}</code>
    </button>
  );
}

export function SearchResultsPanel({ sources, algorithm, answer, onOpen }: {
  sources: Source[];
  algorithm?: RetrievalAlgorithm;
  answer?: Answer;
  onOpen: (source: Source) => void;
}) {
  const cited = new Set<string>();
  if (answer) {
    for (const [, number] of answer.text.matchAll(/\[(\d+)\]/g)) {
      const id = answer.evidence[number];
      if (id) cited.add(id);
    }
  }
  return (
    <details className="group mt-4 rounded-xl border border-edge bg-panel">
      <summary className="flex cursor-pointer list-none flex-wrap items-center gap-2 rounded-xl px-4 py-3.5 text-sm font-semibold sm:px-5 [&::-webkit-details-marker]:hidden">
        <svg aria-hidden="true" viewBox="0 0 16 16" className="size-4 text-muted group-open:rotate-90"
          fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
          <path d="m6 4 4 4-4 4" />
        </svg>
        Search results
        {algorithm && (
          <span className="rounded-full border border-edge px-2 py-0.5 font-mono text-xs font-normal text-muted">
            {algorithmNames[algorithm]}
          </span>
        )}
        <span className="text-xs font-normal text-muted">
          {sources.length} {sources.length === 1 ? "excerpt" : "excerpts"}
        </span>
      </summary>
      <ol className="divide-y divide-edge overflow-hidden rounded-b-xl border-t border-edge">
        {sources.map((source, index) => (
          <li key={source.id}>
            <button type="button" onClick={() => onOpen(source)}
              className="grid w-full cursor-pointer grid-cols-[auto_minmax(0,1fr)] items-center gap-x-3 gap-y-2 px-4 py-3 text-left hover:bg-card focus-visible:-outline-offset-2 sm:grid-cols-[auto_minmax(0,1fr)_auto] sm:px-5">
              <span aria-label={`Rank ${index + 1}`}
                className="self-start rounded-md bg-highlight px-1.5 py-0.5 font-mono text-xs tabular-nums text-accent">
                {index + 1}
              </span>
              <span className="min-w-0">
                <span className="block font-mono text-xs font-medium wrap-anywhere text-content sm:text-sm">
                  {source.file_path}
                </span>
                <code className="mt-1 block truncate text-xs text-muted">{source.excerpt.trim()}</code>
              </span>
              <span className="col-start-2 flex flex-wrap items-center gap-2 text-xs sm:col-start-auto sm:justify-end">
                {cited.has(source.id) && (
                  <span className="rounded-full border border-emerald-400/20 bg-emerald-400/10 px-2 py-0.5 text-emerald-300">
                    Cited in answer
                  </span>
                )}
                <span className="font-mono text-muted">
                  L{source.start_line}{source.start_line === source.end_line ? "" : `–${source.end_line}`}
                </span>
                <span aria-hidden="true" className="rounded-md border border-edge px-2 py-1 text-content">View</span>
              </span>
            </button>
          </li>
        ))}
      </ol>
    </details>
  );
}

export function AnswerPanels({ answer, sources, onOpen }: {
  answer: Answer;
  sources: Source[];
  onOpen: (source: Source) => void;
}) {
  const evidence = new Map(sources.map((source) => [source.id, source]));
  const context = Object.entries(answer.evidence).flatMap(([number, id]) => {
    const source = evidence.get(id);
    return source ? [{ number, source }] : [];
  });
  const citationStyle = "cursor-pointer rounded bg-highlight px-1.5 py-0.5 font-mono text-xs text-accent hover:bg-accent/20";
  return (
    <div className={`my-4 grid gap-4 ${context.length ? "md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]" : ""}`}>
      <section aria-labelledby="answer-heading" className="min-w-0 rounded-xl border border-edge bg-panel p-4 sm:p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 id="answer-heading" className="section-title mb-0 flex items-center gap-2 text-accent">
            <svg aria-hidden="true" viewBox="0 0 24 24" className="size-4 shrink-0" fill="none"
              stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
              <path d="M10 4l1.9 5.1L17 11l-5.1 1.9L10 18l-1.9-5.1L3 11l5.1-1.9L10 4Z" />
              <path d="M19 3v4m-2-2h4m-2 10v6m-3-3h6" />
            </svg>
            Answer
          </h2>
          <p className="max-w-full rounded-full border border-edge px-2.5 py-1 font-mono text-xs wrap-anywhere text-muted">
            {answer.model}
          </p>
        </div>
        <div className="text-base leading-relaxed wrap-anywhere whitespace-pre-wrap">
          {answer.text.split(/(\[\d+\])/g).map((part, position) => {
            const number = /^\[(\d+)\]$/.exec(part)?.[1];
            const source = number ? evidence.get(answer.evidence[number]) : undefined;
            return source
              ? <button key={position} type="button" onClick={() => onOpen(source)}
                  className={citationStyle} title={fileLabel(source)}>{part}</button>
              : part;
          })}
        </div>
      </section>
      {context.length > 0 && (
        <section aria-labelledby="top-excerpts-heading" className="min-w-0 rounded-xl border border-edge bg-panel p-4 sm:p-5">
          <h2 id="top-excerpts-heading" className="section-title mb-1">Top excerpts</h2>
          <p className="mb-3 text-xs text-muted">Context sent to the model</p>
          <dl className="mb-3 grid grid-cols-2 gap-2">
            <div className="flex min-w-0 flex-col rounded-lg border border-edge bg-canvas px-3 py-2">
              <dt className="order-1 text-xs text-muted">{context.length === 1 ? "excerpt" : "excerpts"}</dt>
              <dd className="text-lg font-semibold wrap-anywhere tabular-nums">{context.length.toLocaleString()}</dd>
            </div>
            <div className="flex min-w-0 flex-col rounded-lg border border-edge bg-canvas px-3 py-2">
              <dt className="order-1 text-xs text-muted">prompt tokens</dt>
              <dd className="text-lg font-semibold wrap-anywhere tabular-nums">{answer.prompt_tokens.toLocaleString()}</dd>
            </div>
          </dl>
          <ol className="space-y-1">
            {context.map(({ number, source }) => (
              <li key={number}>
                <button type="button" onClick={() => onOpen(source)}
                  className="flex w-full cursor-pointer items-baseline gap-2 rounded-md px-1.5 py-1 text-left font-mono text-xs hover:bg-card">
                  <span className="shrink-0 text-accent">[{number}]</span>
                  <span className="min-w-0 wrap-anywhere">{fileLabel(source)}</span>
                </button>
              </li>
            ))}
          </ol>
        </section>
      )}
    </div>
  );
}

export type OpenFile = { source: Source; text: string };

export function SourcePanel({ file, notice, onClose }: { file?: OpenFile; notice?: Notice; onClose: () => void }) {
  const scroll = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const box = scroll.current;
    const first = box?.querySelector("[data-highlight]");
    if (box && first) {
      box.scrollTop += first.getBoundingClientRect().top - box.getBoundingClientRect().top;
      box.scrollLeft = 0;
    }
  }, [file]);
  const lines = file?.text.split(/\r\n|\r|\n/) ?? [];
  const start = file ? Math.max(0, file.source.start_line - 13) : 0;
  const end = file ? file.source.end_line + 12 : 0;
  return (
    <section aria-labelledby="source-heading" className="flex h-full min-h-0 flex-col">
      <div className="mb-3 flex shrink-0 items-center justify-between gap-3">
        <h2 id="source-heading" className="text-xs font-semibold tracking-wider text-muted uppercase">Source</h2>
        <button type="button" aria-label="Close source" className="button size-9 px-0" onClick={onClose}>×</button>
      </div>
      <Status notice={notice ?? (!file ? { text: "Select a result to open its file." } : undefined)} />
      {file && (
        <>
          <div className="mb-2 flex shrink-0 items-baseline justify-between gap-3 text-xs">
            <span className="min-w-0 font-mono wrap-anywhere">{fileLabel(file.source)}</span>
            {file.source.url && (
              <a className="shrink-0 text-accent underline" href={file.source.url}
                target="_blank" rel="noreferrer">GitHub</a>
            )}
          </div>
          <div ref={scroll} tabIndex={0} aria-label="Source code"
            className="min-h-0 flex-1 overflow-auto rounded-md border border-edge bg-canvas font-mono text-xs leading-5">
            <div className="min-w-full w-max">
              {lines.slice(start, end).map((line, index) => {
                const number = start + index + 1;
                const highlighted = number >= file.source.start_line && number <= file.source.end_line;
                return (
                  <div key={number} data-highlight={highlighted || undefined}
                    className={`flex pr-3 whitespace-pre [tab-size:4] ${highlighted ? "bg-highlight" : ""}`}>
                    <span aria-hidden="true" className="w-12 shrink-0 pr-3 text-right text-muted select-none">{number}</span>
                    <span>{line}</span>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
