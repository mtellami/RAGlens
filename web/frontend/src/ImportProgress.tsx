import type { Notice } from "./api";
import { Status } from "./Panels";

const stepDuration = 2000;
const steps = [
  {
    label: "Read files",
    icon: <><path d="M4 6.5h16v12H4z" /><path d="M4 6.5V4h7l2 2.5" /></>,
  },
  {
    label: "Build search index",
    icon: <><circle cx="10.5" cy="10.5" r="5.5" /><path d="m15 15 4.5 4.5" /></>,
  },
  {
    label: "Build symbol index",
    icon: <><path d="M7 12h4m2-2.5 3-3m-3 8 3 3" /><circle cx="5" cy="12" r="2" /><circle cx="18" cy="5" r="2" /><circle cx="18" cy="19" r="2" /><circle cx="13" cy="12" r="2" /></>,
  },
];

export async function animateImportSteps(
  onStep: (step: number) => void,
  signal: AbortSignal,
) {
  for (let step = 1; step <= steps.length; step++) {
    await new Promise((resolve) => setTimeout(resolve, stepDuration));
    if (signal.aborted) return;
    onStep(step);
  }
}

export function ImportProgress({ step, notice }: { step: number; notice?: Notice }) {
  return (
    <section aria-label="Import progress">
      <ol className="grid grid-cols-3 gap-2 py-4 sm:gap-3">
        {steps.map(({ label, icon }, index) => {
          const active = index === step;
          const complete = index < step;
          return (
            <li key={label} aria-current={active ? "step" : undefined}
              data-state={complete ? "complete" : active ? "active" : "pending"}
              className={`flex min-w-0 flex-col items-center gap-2.5 text-center text-xs leading-snug transition-colors duration-300 motion-reduce:transition-none ${complete ? "text-accent" : "text-muted"}`}>
              <div className={`relative grid size-14 place-items-center rounded-full transition-colors duration-300 sm:size-16 motion-reduce:transition-none ${complete ? "bg-highlight" : "bg-card"}`}>
                <svg viewBox="0 0 64 64" className="absolute inset-0 size-full" fill="none" aria-hidden="true">
                  <circle cx="32" cy="32" r="29" stroke="currentColor" strokeWidth="2.5" className="text-edge" />
                  {(active || complete) && (
                    <circle cx="32" cy="32" r="29" pathLength="100" stroke="currentColor" strokeWidth="2.5"
                      strokeLinecap="round" transform="rotate(-90 32 32)"
                      className={active ? "import-ring text-accent" : "text-accent"}
                      style={active ? { animationDuration: `${stepDuration}ms` } : undefined} />
                  )}
                </svg>
                <svg viewBox="0 0 24 24" className="size-6" fill="none" stroke="currentColor" strokeWidth="1.75"
                  strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{icon}</svg>
              </div>
              {label}
              {complete && <span className="sr-only"> complete</span>}
            </li>
          );
        })}
      </ol>
      {step < steps.length
        ? <p role="status" className="sr-only">{steps[step].label}</p>
        : <Status notice={notice ?? { text: "Waiting for import to finish…" }} />}
    </section>
  );
}
