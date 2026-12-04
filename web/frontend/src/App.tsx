import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import logo from "./logo.png";
import { DEFAULT_TOP_K, errorNotice, request, waitForJob, type AppSettings, type Notice, type RetrievalAlgorithm, type Snapshot } from "./api";
import { Explorer } from "./Explorer";
import { animateImportSteps, ImportProgress } from "./ImportProgress";
import { Status } from "./Panels";

export function App() {
  const [snapshots, setSnapshots] = useState<Snapshot[]>([]);
  const [snapshotId, setSnapshotId] = useState("");
  const [snapshotNotice, setSnapshotNotice] = useState<Notice>();
  const [settings, setSettings] = useState<AppSettings>();
  const [settingsNotice, setSettingsNotice] = useState<Notice>();
  const [refreshing, setRefreshing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [importStep, setImportStep] = useState<number>();
  const [importRevision, setImportRevision] = useState(0);
  const [question, setQuestion] = useState("");
  const [algorithm, setAlgorithm] = useState<RetrievalAlgorithm>("bm25");
  const [answerModel, setAnswerModel] = useState("");
  const [topK, setTopK] = useState(DEFAULT_TOP_K);
  const [symbol, setSymbol] = useState("");
  const importDialog = useRef<HTMLDialogElement>(null);
  const repositoryUrl = useRef<HTMLInputElement>(null);
  const importRequest = useRef<AbortController>(null);
  const refreshRequest = useRef<AbortController>(null);
  const snapshot = snapshots.find((item) => item.id === snapshotId);
  const importing = importStep !== undefined;
  const readOnly = settings?.read_only;

  const loadSnapshots = useCallback(async () => {
    refreshRequest.current?.abort();
    const controller = new AbortController();
    refreshRequest.current = controller;
    const { signal } = controller;

    setRefreshing(true);
    setSnapshotNotice(undefined);
    try {
      const list = await request<Snapshot[]>("/api/snapshots", { signal });
      if (signal.aborted) return;
      setSnapshots(list);
      setSnapshotId((current) => list.some((item) => item.id === current) ? current : list[0]?.id ?? "");
    } catch (error) {
      if (!signal.aborted) setSnapshotNotice(errorNotice(error));
    } finally {
      if (!signal.aborted) setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void request<AppSettings>("/api/settings", { signal }).then((result) => {
      if (!signal.aborted) setSettings(result);
    }).catch((error) => {
      if (!signal.aborted) setSettingsNotice(errorNotice(error));
    });
    void loadSnapshots();
    return () => {
      controller.abort();
      refreshRequest.current?.abort();
      importRequest.current?.abort();
    };
  }, [loadSnapshots]);

  async function deleteSnapshot() {
    if (!snapshot || deleting) return;
    setDeleting(true);
    setSnapshotNotice(undefined);
    try {
      await request<{ id: string }>(`/api/snapshots/${snapshot.id}`, { method: "DELETE" });
      const remaining = snapshots.filter((item) => item.id !== snapshot.id);
      setSnapshots(remaining);
      setSnapshotId(remaining[0]?.id ?? "");
    } catch (error) {
      setSnapshotNotice(errorNotice(error));
    } finally {
      setDeleting(false);
    }
  }

  async function importRepository(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (importRequest.current) return;
    const form = new FormData(event.currentTarget);
    const url = String(form.get("url") ?? "");
    const ref = String(form.get("ref") ?? "").trim() || null;
    const controller = new AbortController();
    importRequest.current = controller;
    const { signal } = controller;

    setImportStep(0);
    importDialog.current?.close();
    try {
      const animation = animateImportSteps(setImportStep, signal);
      const { job_id } = await request<{ job_id: string }>("/api/imports", {
        body: { url, ref }, signal,
      });
      const imported = await waitForJob<Snapshot>(
        job_id, (job) => animation.advance(job.import_stage), signal,
      );
      await animation.finish();
      if (signal.aborted) return;

      refreshRequest.current?.abort();
      setRefreshing(false);
      setSnapshotNotice(undefined);
      setSnapshots((items) => [imported, ...items.filter((item) => item.id !== imported.id)]);
      setSnapshotId(imported.id);
      setImportRevision((revision) => revision + 1);
      importDialog.current?.close();
    } catch (error) {
      if (!signal.aborted) {
        setSnapshotNotice(errorNotice(error));
      }
    } finally {
      if (!signal.aborted) setImportStep(undefined);
      controller.abort();
      importRequest.current = null;
    }
  }

  return (
    <>
      <header className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-edge bg-panel px-4 py-2.5 sm:px-6">
        <div className="flex shrink-0 items-center gap-2 font-semibold tracking-tight">
          <img src={logo} alt="" width={28} height={28} className="shrink-0" />
          RAGlens
        </div>
        <div className="flex min-w-0 flex-[1_1_10rem] gap-2 sm:max-w-88">
          <label className="sr-only" htmlFor="snapshots">Snapshot</label>
          <select id="snapshots" value={snapshotId} disabled={deleting}
            onChange={(event) => setSnapshotId(event.target.value)}
            className="field h-9 truncate bg-card py-0 font-mono">
            {(!readOnly || !snapshotId) && <option value="">Choose a snapshot</option>}
            {snapshots.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name} · {(item.commit ?? item.id).slice(0, 8)}
              </option>
            ))}
          </select>
          <button className="button size-9 px-0 text-lg" type="button" disabled={refreshing || deleting}
            aria-label="Refresh snapshots" title="Refresh snapshots" onClick={() => void loadSnapshots()}>
            <span aria-hidden="true">↻</span>
          </button>
          {!readOnly && <button className="button size-9 px-0 hover:border-error hover:text-error" type="button"
            disabled={!settings || !snapshot || refreshing || deleting || importing}
            aria-label="Delete snapshot" title="Delete snapshot from RAGlens"
            onClick={() => void deleteSnapshot()}>
            <svg className="size-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75"
              strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M4 7h16M10 7V4h4v3m4 0-1 13H7L6 7m4 4v5m4-5v5" />
            </svg>
          </button>}
        </div>
        {snapshot && (
          <p className="text-xs whitespace-nowrap text-muted sm:ml-auto">
            {snapshot.files.toLocaleString()} files · {snapshot.chunks.toLocaleString()} excerpts
          </p>
        )}
        <button type="button" className={`button primary ${snapshot ? "" : "sm:ml-auto"}`}
          disabled={!settings || readOnly || deleting || importing}
          title={readOnly ? "The demo uses a preloaded repository" : undefined}
          onClick={() => {
            importDialog.current?.showModal();
            if (!importing) repositoryUrl.current?.focus();
          }}>
          {importing ? "Importing…" : "+ Add repository"}
        </button>
        <Status notice={snapshotNotice} />
      </header>
      <dialog ref={importDialog} aria-labelledby="import-heading" className="overlay import-dialog">
        <div className="mb-5 flex items-center justify-between gap-4">
          <h2 id="import-heading" className="text-xl font-semibold tracking-tight">Add repository</h2>
          <button type="button" aria-label="Close import" className="button size-9 px-0"
            onClick={() => importDialog.current?.close()}>×</button>
        </div>
        <form onSubmit={importRepository} className="grid gap-3">
          <label htmlFor="repo-url" className="text-sm">Public GitHub URL</label>
          <input ref={repositoryUrl} id="repo-url" name="url" type="url" className="field"
            placeholder="https://github.com/owner/repo" required />
          <details className="text-sm text-muted">
            <summary className="cursor-pointer">Choose a branch or tag</summary>
            <label htmlFor="repo-ref" className="sr-only">Branch or tag</label>
            <input id="repo-ref" name="ref" className="field mt-2" placeholder="Default branch"
              maxLength={250} />
          </details>
          <button type="submit" className="button primary mt-2">Import and index</button>
        </form>
      </dialog>
      <main className="min-h-[calc(100dvh-4rem)]">
        {importing ? (
          <ImportProgress step={importStep} />
        ) : (
          <Explorer key={`${snapshotId}:${importRevision}`} snapshotId={snapshotId} snapshotChunks={snapshot?.chunks}
            settings={settings} settingsNotice={settingsNotice}
            question={question} setQuestion={setQuestion} algorithm={algorithm} setAlgorithm={setAlgorithm}
            answerModel={answerModel} setAnswerModel={setAnswerModel} topK={topK} setTopK={setTopK}
            symbol={symbol} setSymbol={setSymbol} />
        )}
      </main>
    </>
  );
}
