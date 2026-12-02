import { useEffect, useRef } from "react";
import { fileLabel, type Answer, type Notice, type Source } from "./api";

export function Status({ notice }: { notice?: Notice }) {
  return (
    <p role="status" className={notice ? `text-sm wrap-anywhere ${notice.error ? "text-error" : "text-muted"}` : "sr-only"}>
      {notice?.text}
    </p>
  );
}

export function PipelineActivity({ steps, completed, active, notice }: {
  steps: string[];
  completed: number;
  active?: number;
  notice?: Notice;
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

export function AnswerPanel({ answer, sources, onOpen }: {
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
    <section aria-labelledby="answer-heading" className="my-4 rounded-lg border border-edge bg-panel p-4">
      <h2 id="answer-heading" className="section-title text-accent">Answer</h2>
      <div className="text-sm leading-relaxed wrap-anywhere whitespace-pre-wrap">
        {answer.text.split(/(\[\d+\])/g).map((part, position) => {
          const number = /^\[(\d+)\]$/.exec(part)?.[1];
          const source = number ? evidence.get(answer.evidence[number]) : undefined;
          return source
            ? <button key={position} type="button" onClick={() => onOpen(source)}
                className={citationStyle} title={fileLabel(source)}>{part}</button>
            : part;
        })}
      </div>
      {context.length > 0 && (
        <div className="mt-3">
          <p className="mb-2 text-xs text-muted">
            Context sent to the model · {context.length} {context.length === 1 ? "excerpt" : "excerpts"}
            {" · "}{answer.prompt_tokens.toLocaleString()} prompt tokens
          </p>
          <div className="flex flex-wrap gap-1.5">
            {context.map(({ number, source }) => (
              <button key={number} type="button" className={`${citationStyle} wrap-anywhere text-left`}
                onClick={() => onOpen(source)}>[{number}] {fileLabel(source)}</button>
            ))}
          </div>
        </div>
      )}
    </section>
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
