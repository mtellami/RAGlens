import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  errorNotice, fileLabel, request, waitForJob,
  type Answer, type Notice, type QuestionResult, type Source, type SymbolMatch,
} from "./api";
import { AnswerPanel, ResultButton, SourcePanel, Status, type OpenFile } from "./Panels";

type QueryView = {
  sources: Source[];
  answer?: Answer;
  loading?: string;
  notice?: Notice;
};

type RequestKind = "query" | "file" | "symbol";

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
  const [file, setFile] = useState<OpenFile>();
  const [sourceNotice, setSourceNotice] = useState<Notice>();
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
    const generate = (event.nativeEvent as SubmitEvent).submitter?.getAttribute("value") !== "search";
    const signal = begin("query");
    setQuery({ sources: [], notice: { text: "Searching…" } });

    let sources: Source[] = [];
    try {
      const result = await request<QuestionResult>(`${endpoint}/questions`, {
        body: { question, generate }, signal,
      });
      if (signal.aborted) return;
      sources = result.sources;

      if (result.job_id) {
        setQuery({ sources, loading: "Answer queued…" });
        const answer = await waitForJob<Answer>(
          result.job_id,
          (state) => setQuery({
            sources, loading: state === "queued" ? "Answer queued…" : "Generating answer…",
          }),
          signal,
        );
        if (!signal.aborted) setQuery({ sources, answer });
      } else {
        let notice: Notice | undefined;
        if (result.generation_error) notice = { text: result.generation_error, error: true };
        else if (!sources.length) notice = { text: "No relevant sources found." };
        setQuery({ sources, notice });
      }
    } catch (error) {
      if (!signal.aborted) setQuery({ sources, notice: errorNotice(error) });
    }
  }

  async function openSource(source: Source) {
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

  return (
    <main className="grid min-w-0 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
      <section aria-labelledby="question-heading" className="min-w-0 p-4 sm:p-6">
        <h1 id="question-heading" className="mb-4 text-2xl font-semibold tracking-tight">Explore a codebase</h1>
        <form onSubmit={submitQuestion} className="grid gap-2 rounded-lg border border-edge bg-panel p-3">
          <label htmlFor="question" className="text-sm font-medium">Question or search query</label>
          <div className="field py-2.5 focus-within:border-accent">
            <textarea id="question" value={question} onChange={(event) => setQuestion(event.target.value)}
              className="block h-5 w-full resize-none overflow-x-hidden overflow-y-auto leading-5 wrap-anywhere outline-none placeholder:text-muted/80"
              rows={1} maxLength={4000} placeholder="Where is configuration loaded?" required />
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="submit" className="button primary" disabled={!snapshotId}>Ask question</button>
            <button type="submit" className="button" value="search" disabled={!snapshotId}>Search only</button>
          </div>
        </form>
        <div className="mt-3"><Status notice={query.notice} /></div>
        <AnswerPanel answer={query.answer} loading={query.loading} sources={query.sources} onOpen={openSource} />
        <section aria-labelledby="result-heading" className="mt-5">
          <h2 id="result-heading" className="section-title">Search results</h2>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-2">
            {query.sources.map((source) => <ResultButton key={source.id} source={source} onOpen={openSource} />)}
          </div>
        </section>
      </section>
      <aside aria-label="Source and symbols" className="min-w-0 border-t border-edge bg-panel p-4 sm:p-6 lg:border-t-0 lg:border-l">
        <SourcePanel file={file} notice={sourceNotice} />
        <section aria-labelledby="symbol-heading" className="mt-5 border-t border-edge pt-4">
          <h2 id="symbol-heading" className="section-title">Symbols</h2>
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
      </aside>
    </main>
  );
}
