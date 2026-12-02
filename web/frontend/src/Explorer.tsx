import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  errorNotice, fileLabel, request, waitForJob,
  type Answer, type AppSettings, type Notice, type QuestionResult, type Source, type SymbolMatch,
} from "./api";
import { AnswerPanel, PipelineActivity, ResultButton, SourcePanel, Status, type OpenFile } from "./Panels";

type QueryView = {
  sources: Source[];
  answer?: Answer;
  generate?: boolean;
  ranked?: boolean;
  phase?: "ranking" | "queued" | "generating";
  notice?: Notice;
};

type RequestKind = "query" | "file" | "symbol";

const phaseLabel = {
  ranking: "Ranking excerpts with BM25…",
  queued: "Answer queued…",
  generating: "Generating an answer from the selected excerpts…",
};

export function Explorer({ snapshotId, question, setQuestion, symbol, setSymbol }: {
  snapshotId: string;
  question: string;
  setQuestion: (value: string) => void;
  symbol: string;
  setSymbol: (value: string) => void;
}) {
  const [query, setQuery] = useState<QueryView>({ sources: [] });
  const [symbols, setSymbols] = useState<SymbolMatch[]>([]);
  const [symbolNotice, setSymbolNotice] = useState<Notice>();
  const [references, setReferences] = useState(false);
  const [skipGeneration, setSkipGeneration] = useState(false);
  const [settings, setSettings] = useState<AppSettings>();
  const [settingsNotice, setSettingsNotice] = useState<Notice>();
  const [file, setFile] = useState<OpenFile>();
  const [sourceNotice, setSourceNotice] = useState<Notice>();
  const sourceDialog = useRef<HTMLDialogElement>(null);
  const settingsDialog = useRef<HTMLDialogElement>(null);
  const backdropPressed = useRef(false);
  const pending = useRef<Partial<Record<RequestKind, AbortController>>>({});
  const endpoint = `/api/snapshots/${snapshotId}`;

  useEffect(() => {
    const requests = pending.current;
    return () => Object.values(requests).forEach((controller) => controller.abort());
  }, []);

  function begin(kind: RequestKind): AbortSignal {
    pending.current[kind]?.abort();
    const controller = new AbortController();
    pending.current[kind] = controller;
    return controller.signal;
  }

  async function submitQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!snapshotId) return;
    const generate = !skipGeneration;
    const signal = begin("query");
    let view: QueryView = { sources: [], generate };
    setQuery({ ...view, phase: "ranking" });

    try {
      const result = await request<QuestionResult>(`${endpoint}/questions`, {
        body: { question, generate }, signal,
      });
      if (signal.aborted) return;
      view = { ...view, sources: result.sources, ranked: true };

      if (result.job_id) {
        setQuery({ ...view, phase: "queued" });
        const answer = await waitForJob<Answer>(
          result.job_id,
          (state) => setQuery({
            ...view, phase: state === "queued" ? "queued" : "generating",
          }),
          signal,
        );
        if (!signal.aborted) setQuery({ ...view, answer });
      } else {
        let notice: Notice | undefined;
        if (result.generation_error) notice = { text: result.generation_error, error: true };
        else if (!view.sources.length) notice = { text: "No relevant sources found." };
        setQuery({ ...view, notice });
      }
    } catch (error) {
      if (!signal.aborted) setQuery({ ...view, notice: errorNotice(error) });
    }
  }

  async function openSettings() {
    settingsDialog.current?.showModal();
    if (settings) return;
    try {
      setSettings(await request<AppSettings>("/api/settings"));
      setSettingsNotice(undefined);
    } catch (error) {
      setSettingsNotice(errorNotice(error));
    }
  }

  async function openSource(source: Source) {
    const dialog = sourceDialog.current;
    if (dialog && !dialog.open) dialog.showModal();
    const signal = begin("file");
    setFile(undefined);
    setSourceNotice({ text: "Opening source…" });
    try {
      const result = await request<{ text: string }>(`${endpoint}/files/${source.file_id}`, { signal });
      if (signal.aborted) return;
      setFile({ source, text: result.text });
      setSourceNotice(undefined);
    } catch (error) {
      if (!signal.aborted) setSourceNotice(errorNotice(error));
    }
  }

  async function findSymbols(name: string, showReferences: boolean) {
    const signal = begin("symbol");
    setSymbols([]);
    setReferences(showReferences);
    setSymbolNotice({ text: showReferences ? `Finding references to ${name}…` : "Finding definitions…" });
    try {
      const parameters = new URLSearchParams({ name, references: String(showReferences) });
      const results = await request<SymbolMatch[]>(`${endpoint}/symbols?${parameters}`, { signal });
      if (signal.aborted) return;
      setSymbols(results);
      if (!results.length) setSymbolNotice({ text: "No matches found." });
      else setSymbolNotice(showReferences ? { text: `Candidate references to ${name}` } : undefined);
    } catch (error) {
      if (!signal.aborted) setSymbolNotice(errorNotice(error));
    }
  }

  const steps = query.generate ? ["Rank excerpts", "Generate with code context"] : ["Rank excerpts"];
  const activeStep = query.phase === "ranking" ? 0 : query.phase ? 1 : undefined;
  const completedSteps = query.answer ? steps.length : query.ranked ? 1 : 0;
  const queryNotice = query.phase ? { text: phaseLabel[query.phase] } : query.notice;
  const showResults = query.sources.length > 0 && (!query.generate || Boolean(query.answer));

  return (
    <main className="explore-enter mx-auto w-full max-w-4xl px-4 pt-10 pb-12 sm:px-8 sm:pt-16">
      <section aria-labelledby="question-heading" className="min-w-0">
        <h1 id="question-heading" className={`${snapshotId ? "mb-6" : "mb-2"} text-3xl font-semibold tracking-tight sm:text-4xl`}>
          Explore a codebase
        </h1>
        {!snapshotId && <p className="mb-6 text-sm text-muted">Add a repository to start asking questions.</p>}
        <form onSubmit={submitQuestion} className="grid gap-2 rounded-xl border border-edge bg-panel p-4">
          <label htmlFor="question" className="text-sm font-medium">Question or search query</label>
          <div className="field py-2.5 focus-within:border-accent">
            <textarea id="question" value={question} onChange={(event) => setQuestion(event.target.value)}
              className="block h-5 w-full resize-none overflow-x-hidden overflow-y-auto leading-5 wrap-anywhere outline-none placeholder:text-muted/80"
              rows={1} maxLength={4000} placeholder="Where is configuration loaded?" required />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <button type="submit" className="button primary" disabled={!snapshotId}>Explore</button>
              <label className="flex min-h-9 cursor-pointer items-center gap-2 text-sm">
                <input type="checkbox" checked={skipGeneration}
                  onChange={(event) => setSkipGeneration(event.target.checked)}
                  className="toggle-input peer sr-only" />
                <span aria-hidden="true" className="toggle-track" />
                Skip generation
              </label>
            </div>
            <button type="button" aria-label="Explore parameters"
              title="Explore parameters" onClick={() => void openSettings()} className="button ml-auto size-9 px-0">
              <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="1.75"
                strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M4 7h9m4 0h3M4 17h3m4 0h9" />
                <circle cx="15" cy="7" r="2" /><circle cx="9" cy="17" r="2" />
              </svg>
            </button>
          </div>
        </form>
        {query.phase ? (
          <PipelineActivity steps={steps} completed={completedSteps} active={activeStep} notice={queryNotice} />
        ) : <Status notice={queryNotice} />}
        {query.answer && <AnswerPanel answer={query.answer} sources={query.sources} onOpen={openSource} />}
        {showResults && (
          <details className="mt-5 rounded-xl border border-edge bg-panel p-4">
            <summary id="result-heading" className="cursor-pointer text-sm font-semibold">
              Search results <span className="ml-2 text-xs font-normal text-muted">{query.sources.length} excerpts</span>
            </summary>
            <div className="grid grid-cols-[minmax(0,1fr)] gap-2">
              {query.sources.map((source) => <ResultButton key={source.id} source={source} onOpen={openSource} />)}
            </div>
          </details>
        )}
      </section>
      <dialog ref={settingsDialog} aria-labelledby="settings-heading" className="overlay import-dialog"
        onClick={(event) => {
          if (event.target === event.currentTarget) settingsDialog.current?.close();
        }}>
        <div className="mb-5 flex items-center justify-between gap-4">
          <h2 id="settings-heading" className="text-xl font-semibold tracking-tight">Explore parameters</h2>
          <button type="button" aria-label="Close parameters" className="button size-9 px-0"
            onClick={() => settingsDialog.current?.close()}>×</button>
        </div>
        <div className="grid gap-3">
          <section className="grid gap-3 rounded-lg border border-edge bg-card p-4">
            <h3 className="text-sm font-semibold">Algorithm</h3>
            <label className="grid gap-1.5 text-xs text-muted">Ranking algorithm
              <select className="field" value="BM25" disabled><option>BM25</option></select>
            </label>
            <p className="text-xs text-muted">Top K ranked excerpts: <span className="font-medium text-content">5</span></p>
          </section>
          <section className="grid gap-3 rounded-lg border border-edge bg-card p-4">
            <h3 className="text-sm font-semibold">Model</h3>
            <label className="grid gap-1.5 text-xs text-muted">Answer generation model
              <select className="field" value={settings?.model ?? "Qwen/Qwen3-0.6B"} disabled>
                <option>{settings?.model ?? "Qwen/Qwen3-0.6B"}</option>
              </select>
            </label>
          </section>
          <section className="grid gap-2 rounded-lg border border-edge bg-card p-4">
            <h3 className="text-sm font-semibold">Vector database</h3>
            <p className="text-sm">SQLite</p>
            <p className="text-xs text-muted">Version: {settings?.sqlite_version ?? "Loading…"}</p>
          </section>
          <Status notice={settingsNotice} />
        </div>
      </dialog>
      <dialog ref={sourceDialog} aria-labelledby="source-heading" className="overlay source-drawer"
        onPointerDown={(event) => {
          const drawer = event.currentTarget;
          backdropPressed.current = event.target === drawer && event.clientX < drawer.getBoundingClientRect().left;
        }}
        onClick={(event) => {
          const drawer = event.currentTarget;
          if (backdropPressed.current && event.target === drawer && event.clientX < drawer.getBoundingClientRect().left) {
            drawer.close();
          }
          backdropPressed.current = false;
        }}
        onClose={() => {
          if (!sourceDialog.current?.open) pending.current.file?.abort();
        }}>
        <SourcePanel file={file} notice={sourceNotice} onClose={() => sourceDialog.current?.close()} />
      </dialog>
      <section aria-labelledby="symbol-heading" className="mt-8 border-t border-edge pt-4">
        <h2 id="symbol-heading" className="section-title">Find a symbol</h2>
        <section aria-label="Symbols">
          <form onSubmit={(event) => {
            event.preventDefault();
            if (snapshotId) void findSymbols(symbol, false);
          }} className="mb-2 flex gap-2">
            <label className="sr-only" htmlFor="symbol">Symbol name</label>
            <input id="symbol" className="field" value={symbol} onChange={(event) => setSymbol(event.target.value)}
              placeholder="Function or class name" maxLength={250} required />
            <button type="submit" className="button" disabled={!snapshotId}>Find</button>
          </form>
          <Status notice={symbolNotice} />
          <div className="mt-2 grid grid-cols-[minmax(0,1fr)] gap-2">
            {symbols.map((match) => (
              <div key={match.id} className="flex min-w-0 gap-1.5">
                <ResultButton source={match} title={`${match.name} · ${match.kind}`}
                  detail={fileLabel(match)} onOpen={openSource} />
                {!references && (
                  <button type="button" className="button" onClick={() => void findSymbols(match.name, true)}>
                    Find references
                  </button>
                )}
              </div>
            ))}
          </div>
        </section>
      </section>
    </main>
  );
}
