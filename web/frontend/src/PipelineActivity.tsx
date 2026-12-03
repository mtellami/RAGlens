import type { CSSProperties } from "react";
import { algorithmNames, type IndexProgress, type Notice, type RetrievalAlgorithm } from "./api";
import { Status } from "./Panels";

const phases = ["ranking", "queued", "generating"] as const;
export type PipelinePhase = typeof phases[number];
export const pipelineScanMs = 900;
export const pipelineHandoffMs = 950;
export const pipelineGenerationMs = 450;

const columns = 12;
const rows = 6;
const excerptDots = Array.from({ length: columns * rows }, (_, index) => ({
  index,
  column: index % columns,
  row: Math.floor(index / columns),
}));

const modelLayers = [
  { x: 35, ys: [42, 66, 90] },
  { x: 69, ys: [26, 46, 66, 86, 106] },
  { x: 107, ys: [26, 46, 66, 86, 106] },
  { x: 141, ys: [42, 66, 90] },
];

const chipOrigins = [[26, 58], [12, 41], [35, 34], [39, 68], [19, 72]];

function ModelNetwork({ generating }: { generating: boolean }) {
  return (
    <svg viewBox="0 -12 176 144" fill="none" aria-hidden="true" className="w-full max-w-60 text-accent">
      {generating && (
        <ellipse cx="88" cy="66" rx="84" ry="61" fill="currentColor" className="pipeline-model-glow" />
      )}
      <ellipse cx="88" cy="66" rx="84" ry="61" fill="currentColor" fillOpacity=".05"
        stroke="currentColor" strokeOpacity={generating ? ".55" : ".25"} strokeWidth="1.25" />
      <g stroke="currentColor" strokeOpacity=".35" strokeWidth=".75" strokeDasharray="1.5 3"
        className={generating ? "pipeline-model-edges" : undefined}>
        {modelLayers.slice(1).map(({ x, ys }, index) => {
          const previous = modelLayers[index];
          return previous.ys.flatMap((y1) => ys.map((y2) => (
            <line key={`${x}-${y1}-${y2}`} x1={previous.x} y1={y1} x2={x} y2={y2} />
          )));
        })}
      </g>
      {modelLayers.map(({ x, ys }, layer) => ys.map((y, index) => (
        <circle key={`${x}-${y}`} cx={x} cy={y} r={index % 2 === 0 ? "3.2" : "2.3"}
          fill="currentColor" opacity={generating ? ".7" : ".35"}
          className={generating ? "pipeline-model-node" : undefined}
          style={generating ? { animationDelay: `${(layer * 3 + index) * 95}ms` } : undefined} />
      )))}
      {generating && [74, 88, 102].map((x, index) => (
        <circle key={x} cx={x} cy="-4" r="2.7" fill="currentColor"
          className="pipeline-model-signal" style={{ animationDelay: `${index * 130}ms` }} />
      ))}
    </svg>
  );
}

export function PipelineActivity({
  phase, algorithm, k, snapshotChunks, selectedCount, generate, model, notice, indexProgress,
}: {
  phase: PipelinePhase;
  algorithm: RetrievalAlgorithm;
  k: number;
  snapshotChunks?: number;
  selectedCount: number;
  generate: boolean;
  model?: string;
  notice?: Notice;
  indexProgress?: IndexProgress | null;
}) {
  const ranking = phase === "ranking";
  const transferring = phase === "queued";
  const scanning = ranking;
  const excerptCount = ranking ? snapshotChunks : selectedCount;
  const algorithmName = algorithmNames[algorithm];
  const active = phases.indexOf(phase);
  const labels = generate ? ["Retrieve excerpts", "Select context", "Generate answer"] : ["Retrieve excerpts"];

  return (
    <section aria-labelledby="pipeline-heading" className="explore-enter my-4 rounded-xl border border-edge bg-panel p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="pipeline-heading" className="text-sm font-semibold">Exploring your codebase</h2>
        <div className="flex flex-wrap gap-2 text-xs text-muted">
          <span className="rounded-md border border-edge px-2 py-1">Retriever <strong className="font-medium text-content">{algorithmName}</strong></span>
          <span className="rounded-md border border-edge px-2 py-1">Top K <strong className="font-medium text-content">{k}</strong></span>
        </div>
      </div>
      <ol className="my-3 flex flex-wrap gap-x-4 gap-y-2.5">
        {labels.map((label, index) => (
          <li key={label} aria-current={active === index ? "step" : undefined}
            className={`flex items-center gap-2 text-xs ${active === index ? "text-accent" : "text-muted"}`}>
            {index > 0 && <span aria-hidden="true" className="h-px w-4 bg-edge sm:w-6" />}
            <span aria-hidden="true" className="grid size-5 place-items-center rounded-full border border-current tabular-nums">
              {index < active ? "✓" : index + 1}
            </span>
            {label}
            {index < active && <span className="sr-only"> complete</span>}
          </li>
        ))}
      </ol>
      <div className={`relative grid items-center gap-3 overflow-hidden rounded-lg border border-edge bg-canvas px-4 py-5 sm:min-h-48 sm:px-6 ${generate ? "sm:grid-cols-[minmax(0,1.15fr)_minmax(1rem,5rem)_minmax(0,1fr)]" : ""}`}>
        <div className={`w-full max-w-84 ${generate ? "" : "justify-self-center"}`}>
          <p className="mb-3 text-xs font-medium text-muted">
            {ranking ? "Snapshot excerpts" : "Selected excerpts"}
            {excerptCount !== undefined && (
              <span className="ml-2 font-mono tabular-nums text-content">
                {excerptCount.toLocaleString()}
              </span>
            )}
          </p>
          <div aria-hidden="true" className="relative grid grid-cols-12 place-items-center gap-2 overflow-hidden py-2 sm:gap-2.5">
            {excerptDots.map(({ index, column, row }) => {
              const selected = !ranking && (columns - 1 - column) * rows + row < selectedCount;
              return (
                <span key={index} className={`size-1.5 rounded-full bg-accent sm:size-2 ${selected ? "opacity-90" : "opacity-20"} ${scanning ? "pipeline-scan-dot" : ""}`}
                  style={scanning ? { animationDelay: `${column * 72}ms` } : undefined} />
              );
            })}
            {scanning && <span className="pipeline-beam absolute inset-y-0 left-0 w-10 border-r border-accent bg-linear-to-r from-transparent to-accent/30" />}
            {transferring && <span className="pipeline-context-pulse absolute right-0 size-14 rounded-full border border-accent" />}
          </div>
        </div>
        {generate && (
          <>
            <div aria-hidden="true" className="relative mx-auto h-6 w-10 rotate-90 sm:w-full sm:rotate-0">
              <span className="absolute inset-x-0 top-1/2 border-t border-dashed border-accent/35" />
              {transferring && (
                <span className="pipeline-transfer absolute inset-x-0 top-1/2 h-px" />
              )}
            </div>
            <div className="grid min-w-0 justify-items-center gap-2 text-center">
              <ModelNetwork generating={phase === "generating"} />
              {model && <p className="font-mono text-xs wrap-anywhere text-muted">{model}</p>}
            </div>
          </>
        )}
        {transferring && chipOrigins.slice(0, selectedCount).map(([x, y], index) => (
          <span key={index} aria-hidden="true"
            className="pipeline-chip absolute z-10 rounded-md border border-accent/60 bg-highlight px-1.5 py-0.5 font-mono text-xs text-accent"
            style={{ "--origin-x": `${x}%`, "--origin-y": `${y}%`, animationDelay: `${index * 45}ms` } as CSSProperties}>
            [{index + 1}]
          </span>
        ))}
      </div>
      {indexProgress && (
        <div className="mt-3 flex items-center gap-3">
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
      {notice && <div className="mt-3"><Status notice={notice} /></div>}
    </section>
  );
}
