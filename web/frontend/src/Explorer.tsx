import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  algorithmNames, DEFAULT_TOP_K, errorNotice, fileLabel, MAX_TOP_K, request, streamQuestion, waitForJob,
  type Answer, type AppSettings, type IndexProgress, type Notice, type QuestionResult, type RankedQuestion,
  type RetrievalAlgorithm, type Source, type SymbolMatch,
} from "./api";
import {
  AnswerPanels, ResultButton, SearchResultsPanel, SourcePanel, Status, type OpenFile,
} from "./Panels";
import { PipelineActivity, type PipelinePhase } from "./PipelineActivity";

type QueryView = {
  sources: Source[];
  answer?: Answer;
  generate?: boolean;
  algorithm?: RetrievalAlgorithm;
  phase?: PipelinePhase;
  k?: number;
  model?: string;
  notice?: Notice;
  indexProgress?: IndexProgress | null;
};

type RequestKind = "query" | "file" | "symbol";

function waitForPipelineMotion(milliseconds: number) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return Promise.resolve();
  return new Promise<void>((resolve) => window.setTimeout(resolve, milliseconds));
}

export function Explorer({
  snapshotId, snapshotChunks, question, setQuestion, algorithm, setAlgorithm, answerModel, setAnswerModel,
  topK, setTopK, symbol, setSymbol, settings, settingsNotice,
}: {
  snapshotId: string;
  snapshotChunks?: number;
  settings?: AppSettings;
  settingsNotice?: Notice;
  question: string;
  setQuestion: (value: string) => void;
  algorithm: RetrievalAlgorithm;
  setAlgorithm: (value: RetrievalAlgorithm) => void;
  answerModel: string;
  setAnswerModel: (value: string) => void;
  topK: number;
  setTopK: (value: number) => void;
  symbol: string;
  setSymbol: (value: string) => void;
}) {
  const [query, setQuery] = useState<QueryView>({ sources: [] });
  const [symbols, setSymbols] = useState<SymbolMatch[]>([]);
  const [symbolNotice, setSymbolNotice] = useState<Notice>();
  const [references, setReferences] = useState(false);
  const [skipGeneration, setSkipGeneration] = useState(false);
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
    let view: QueryView = { sources: [], generate, algorithm, k: topK };
    const ranking = `Ranking excerpts with ${algorithmNames[algorithm]}…`;
    const hostedGeneration = settings?.read_only && generate;
    setQuery({ ...view, phase: "ranking", notice: { text: ranking } });
    const scan = waitForPipelineMotion(900);
    const path = `${endpoint}/questions`;
    const body = { question, generate, algorithm, k: topK, model: generate && answerModel ? answerModel : undefined };

    try {
      const response = hostedGeneration
        ? await streamQuestion(path, body, signal, async (ranked) => {
          await scan;
          if (signal.aborted || !ranked.sources.length) return;
          view = { ...view, sources: ranked.sources, model: ranked.answer_model ?? undefined };
          setQuery({ ...view, phase: "queued" });
          await waitForPipelineMotion(950);
          if (signal.aborted) return;
          setQuery({
            ...view, phase: "generating",
            notice: { text: "Qwen is preparing an answer. The first answer may take longer while the model loads." },
          });
          await waitForPipelineMotion(500);
        })
        : await request<QuestionResult>(path, { body, signal });
      const result = "retrieval_job_id" in response
        ? await waitForJob<RankedQuestion>(response.retrieval_job_id, (job) => {
          if (!signal.aborted && job.state !== "ready") {
            const { state, message, progress: indexProgress } = job;
            const text = state === "queued" ? "SPLADE retrieval queued…" : message === "Running" ? ranking : message;
            setQuery({ ...view, phase: "ranking", notice: { text }, indexProgress });
          }
        }, signal)
        : response;
      await scan;
      if (signal.aborted) return;
      view = { ...view, sources: result.sources, model: result.answer_model ?? undefined };

      if (result.job_id) {
        setQuery({ ...view, phase: "queued" });
        const transfer = waitForPipelineMotion(950);
        let generation: Promise<void> | undefined;
        const answer = await waitForJob<Answer>(
          result.job_id,
          (job) => {
            if (signal.aborted || job.state === "queued" || job.state === "failed") return;
            generation ??= transfer.then(async () => {
              if (signal.aborted) return;
              const text = job.state === "running" && job.message !== "Running"
                ? job.message : "Generating an answer from the selected excerpts…";
              setQuery({ ...view, phase: "generating", notice: { text } });
              await waitForPipelineMotion(500);
            });
          },
          signal,
        );
        await generation;
        if (!signal.aborted) setQuery({ ...view, answer });
      } else {
        let notice: Notice | undefined;
        if (result.generation_error) notice = { text: result.generation_error, error: true };
        else if (!view.sources.length) notice = { text: "No relevant sources found." };
        setQuery({ ...view, answer: result.answer ?? undefined, notice });
      }
    } catch (error) {
      if (!signal.aborted) {
        pending.current.query?.abort();
        setQuery({ ...view, notice: errorNotice(error) });
      }
    }
  }

  function stopWaiting() {
    pending.current.query?.abort();
    setQuery({ sources: [], notice: { text: "Stopped waiting for results." } });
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

  const queryNotice = query.phase === "queued" ? { text: "Sending selected excerpts to the model…" } : query.notice;
  const showResults = query.sources.length > 0
    && (settings?.read_only || !query.generate || Boolean(query.answer) || !query.phase);

  return (
    <main className="explore-enter mx-auto w-full max-w-6xl px-4 pt-10 pb-12 sm:px-8 sm:pt-16 lg:px-10">
      <section aria-labelledby="question-heading" className="min-w-0">
        <h1 id="question-heading" className={`${snapshotId ? "mb-6" : "mb-2"} text-3xl font-semibold tracking-tight sm:text-4xl`}>
          Explore a codebase
        </h1>
        {!snapshotId && settings && !settings.read_only && (
          <p className="mb-6 text-sm text-muted">Add a repository to start asking questions.</p>
        )}
        <form onSubmit={submitQuestion}
          className="flex flex-col gap-2 rounded-xl border border-edge bg-panel p-2 focus-within:border-accent sm:flex-row sm:items-center">
          <label htmlFor="question" className="sr-only">Question or search query</label>
          <div className="flex min-w-0 flex-1 items-center gap-3 rounded-lg px-3 focus-within:bg-card">
            <svg viewBox="0 0 24 24" className="size-[18px] shrink-0 text-muted" fill="none" stroke="currentColor"
              strokeWidth="1.75" strokeLinecap="round" aria-hidden="true">
              <circle cx="10.5" cy="10.5" r="5.5" /><path d="m15 15 4 4" />
            </svg>
            <textarea id="question" value={question} onChange={(event) => setQuestion(event.target.value)}
              className="block min-h-10 w-full min-w-0 resize-none overflow-x-hidden overflow-y-auto py-2.5 text-base leading-5 wrap-anywhere placeholder:text-muted/80 focus-visible:outline-none"
              rows={1} maxLength={4000} placeholder="Where is configuration loaded?" required />
          </div>
          <div className="flex flex-wrap items-center gap-2 px-1 pb-1 sm:shrink-0 sm:px-0 sm:pb-0">
            <label className="mr-auto flex min-h-9 cursor-pointer items-center gap-2 text-sm sm:mr-2">
              <input type="checkbox" checked={skipGeneration}
                onChange={(event) => setSkipGeneration(event.target.checked)}
                className="toggle-input peer sr-only" />
              <span aria-hidden="true" className="toggle-track" />
              Skip generation
            </label>
            <button type="button" aria-label="Explore parameters"
              title="Explore parameters" onClick={() => settingsDialog.current?.showModal()} className="button size-10 px-0">
              <svg viewBox="0 0 24 24" className="size-4" fill="none" stroke="currentColor" strokeWidth="1.75"
                strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M4 7h9m4 0h3M4 17h3m4 0h9" />
                <circle cx="15" cy="7" r="2" /><circle cx="9" cy="17" r="2" />
              </svg>
            </button>
            {query.phase ? (
              <button type="button" className="button min-h-10 gap-2 px-4"
                onClick={(event) => {
                  event.preventDefault();
                  stopWaiting();
                }}
                aria-label="Stop waiting for results" title="Stop waiting for results">
                <span aria-hidden="true" className="size-3 rounded-full border-2 border-edge border-t-accent motion-safe:animate-spin" />
                Stop waiting
              </button>
            ) : (
              <button type="submit" className="button primary min-h-10 px-4" disabled={!snapshotId}>Explore</button>
            )}
          </div>
        </form>
        {query.phase && query.algorithm && query.k !== undefined ? (
          <PipelineActivity phase={query.phase} algorithm={query.algorithm} k={query.k} snapshotChunks={snapshotChunks}
            selectedCount={query.sources.length} generate={Boolean(query.generate)} model={query.model}
            notice={queryNotice} indexProgress={query.indexProgress} />
        ) : <Status notice={queryNotice} />}
        {query.answer && <AnswerPanels answer={query.answer} sources={query.sources} onOpen={openSource} />}
        {showResults && <SearchResultsPanel sources={query.sources} algorithm={query.algorithm}
          answer={query.answer} onOpen={openSource} />}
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
              <select className="field" value={algorithm}
                onChange={(event) => setAlgorithm(event.target.value as RetrievalAlgorithm)}>
                {(settings?.algorithms ?? ["bm25" as const]).map((value) => (
                  <option key={value} value={value}>{algorithmNames[value]}</option>
                ))}
              </select>
            </label>
            {algorithm === "splade" && (
              <p className="text-xs text-muted">SPLADE indexes each snapshot on first use and downloads the model as needed.</p>
            )}
            <label className="grid gap-1.5 text-xs text-muted">Top K ranked excerpts
              <input type="number" className="field" defaultValue={topK} min={DEFAULT_TOP_K} max={MAX_TOP_K}
                step={1} required aria-describedby="top-k-range"
                onBlur={(event) => {
                  const input = event.currentTarget;
                  if (input.validity.valid) setTopK(input.valueAsNumber);
                  else input.value = String(topK);
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter") event.currentTarget.blur();
                }} />
            </label>
            <p id="top-k-range" className="text-xs text-muted">Enter a whole number from {DEFAULT_TOP_K} to {MAX_TOP_K}.</p>
          </section>
          <section className="grid gap-3 rounded-lg border border-edge bg-card p-4">
            <h3 className="text-sm font-semibold">Model</h3>
            <label className="grid gap-1.5 text-xs text-muted">Answer generation model
              <select className="field" value={answerModel || settings?.model || ""}
                disabled={!settings || settings.models.length === 1}
                onChange={(event) => setAnswerModel(event.target.value)}>
                {settings ? settings.models.map((model) => (
                  <option key={model} value={model}>{model}</option>
                )) : <option value="">{settingsNotice ? "Unavailable" : "Loading…"}</option>}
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
