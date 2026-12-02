import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import logo from "./logo.png";
import { errorNotice, request, waitForJob, type Notice, type Snapshot } from "./api";
import { Explorer } from "./Explorer";
import { Status } from "./Panels";

export function App() {
  const [snapshots, setSnapshots] = useState<Snapshot[]>([]);
  const [snapshotId, setSnapshotId] = useState("");
  const [snapshotNotice, setSnapshotNotice] = useState<Notice>();
  const [refreshing, setRefreshing] = useState(false);
  const [importNotice, setImportNotice] = useState<Notice>();
  const [importing, setImporting] = useState(false);
  const [question, setQuestion] = useState("");
  const [symbol, setSymbol] = useState("");
  const refreshRequest = useRef<AbortController>(null);
  const snapshot = snapshots.find((item) => item.id === snapshotId);

  const loadSnapshots = useCallback(async (preferred?: string) => {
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
      setSnapshotId((current) => {
        const selected = preferred ?? current;
        return list.some((item) => item.id === selected) ? selected : list[0]?.id ?? "";
      });
    } catch (error) {
      if (!signal.aborted) setSnapshotNotice(errorNotice(error));
    } finally {
      if (!signal.aborted) setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadSnapshots();
    return () => refreshRequest.current?.abort();
  }, [loadSnapshots]);

  async function importRepository(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const url = String(form.get("url") ?? "");
    const ref = String(form.get("ref") ?? "").trim() || null;

    setImporting(true);
    setImportNotice({ text: "Starting import…" });
    try {
      const { job_id } = await request<{ job_id: string }>("/api/imports", {
        body: { url, ref },
      });
      const imported = await waitForJob<Snapshot>(
        job_id,
        (_state, text) => setImportNotice({ text }),
      );
      await loadSnapshots(imported.id);
      setImportNotice({ text: `Imported ${imported.name}` });
    } catch (error) {
      setImportNotice(errorNotice(error));
    } finally {
      setImporting(false);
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
          <select id="snapshots" value={snapshotId} onChange={(event) => setSnapshotId(event.target.value)}
            className="field h-9 truncate bg-card py-0 font-mono">
            <option value="">Choose a snapshot</option>
            {snapshots.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name} · {(item.commit ?? item.id).slice(0, 8)}
              </option>
            ))}
          </select>
          <button className="button size-9 px-0 text-lg" type="button" disabled={refreshing}
            aria-label="Refresh snapshots" title="Refresh snapshots" onClick={() => void loadSnapshots()}>
            <span aria-hidden="true">↻</span>
          </button>
        </div>
        {snapshot && (
          <p className="text-xs whitespace-nowrap text-muted sm:ml-auto">
            {snapshot.files.toLocaleString()} files · {snapshot.chunks.toLocaleString()} excerpts
          </p>
        )}
        <Status notice={snapshotNotice} />
      </header>
      <div className="grid sm:min-h-[calc(100dvh-3.625rem)] sm:grid-cols-[14rem_minmax(0,1fr)]">
        <aside aria-labelledby="import-heading" className="border-b border-edge bg-panel p-4 sm:border-r sm:border-b-0">
          <h2 id="import-heading" className="section-title">Import a repository</h2>
          <form onSubmit={importRepository} className="grid gap-2.5">
            <label htmlFor="repo-url" className="text-sm">Public GitHub URL</label>
            <input id="repo-url" name="url" type="url" className="field"
              placeholder="https://github.com/owner/repo" required />
            <label htmlFor="repo-ref" className="text-sm">Branch or tag <span className="text-muted">(optional)</span></label>
            <input id="repo-ref" name="ref" className="field" placeholder="Default branch" maxLength={250} />
            <button type="submit" className="button primary" disabled={importing}>Import repository</button>
            <Status notice={importNotice} />
          </form>
          <p className="mt-3 text-xs wrap-anywhere text-muted">
            For a local folder, run <code>uv run python -m src import_repo &lt;folder&gt;</code>.
          </p>
        </aside>
        <Explorer key={snapshotId} snapshotId={snapshotId}
          question={question} setQuestion={setQuestion} symbol={symbol} setSymbol={setSymbol} />
      </div>
    </>
  );
}
