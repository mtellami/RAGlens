import { useEffect, useState, type ReactNode } from "react";
import type { ImportStage } from "./api";

const stepDuration = 1000;
const handoffDelay = 1500;
const steps = [
  {
    id: "reading",
    label: "Read repository files",
    description: "Fetching the repository and selecting files for the snapshot.",
    position: "left-1/2 top-[12.5%]",
    icon: <><path d="M4 6.5h16v12H4z" /><path d="M4 6.5V4h7l2 2.5" /></>,
  },
  {
    id: "indexing",
    label: "Build the indexes",
    description: "Indexing excerpts and symbols so you can search the codebase.",
    position: "left-[87.5%] top-1/2",
    icon: <><circle cx="10.5" cy="10.5" r="5.5" /><path d="m15 15 4.5 4.5" /></>,
  },
  {
    id: "saving",
    label: "Save the snapshot",
    description: "Saving the source files and indexes together for this revision.",
    position: "left-1/2 top-[87.5%]",
    icon: <><path d="M4 7h16v12H4zM3 4h18v3H3zm6 8h6" /></>,
  },
] satisfies { id: ImportStage; label: string; description: string; position: string; icon: ReactNode }[];

function wait(milliseconds: number, signal: AbortSignal) {
  return new Promise<void>((resolve) => {
    if (signal.aborted) {
      resolve();
      return;
    }
    const finish = () => {
      window.clearTimeout(timer);
      signal.removeEventListener("abort", finish);
      resolve();
    };
    const timer = window.setTimeout(finish, milliseconds);
    signal.addEventListener("abort", finish, { once: true });
  });
}

export function animateImportSteps(onStep: (step: number) => void, signal: AbortSignal) {
  const duration = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : stepDuration;
  let displayed = 0;
  let scheduled = 0;
  let started = performance.now();
  let animation = Promise.resolve();

  function waitForCurrentStep() {
    return wait(Math.max(0, duration - (performance.now() - started)), signal);
  }

  return {
    advance(stage?: ImportStage | null) {
      const target = steps.findIndex(({ id }) => id === stage);
      if (target <= scheduled) return;
      scheduled = target;
      animation = animation.then(async () => {
        while (displayed < target && !signal.aborted) {
          await waitForCurrentStep();
          if (signal.aborted) return;
          displayed += 1;
          started = performance.now();
          onStep(displayed);
        }
      });
    },
    async finish() {
      await animation;
      await waitForCurrentStep();
      if (signal.aborted) return;
      onStep(steps.length);
      await wait(handoffDelay, signal);
    },
  };
}

function TypewrittenText({ text }: { text: string }) {
  const [length, setLength] = useState(() => (
    window.matchMedia("(prefers-reduced-motion: reduce)").matches ? text.length : 0
  ));

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let count = 0;
    const timer = window.setInterval(() => {
      count += 1;
      setLength(count);
      if (count === text.length) window.clearInterval(timer);
    }, 14);
    return () => window.clearInterval(timer);
  }, [text]);

  return (
    <div aria-hidden="true" className="relative mt-2 text-sm leading-relaxed text-muted sm:text-base">
      <p className="invisible">{text}</p>
      <p className="absolute inset-x-0 top-0">
        {text.slice(0, length)}
        {length < text.length && <span className="import-caret text-accent">▏</span>}
      </p>
    </div>
  );
}

export function ImportProgress({ step }: { step: number }) {
  const stage = steps[step];
  return (
    <section aria-label="Import progress"
      className="explore-enter grid min-h-[calc(100dvh-4rem)] place-items-center px-4 py-10 sm:px-8">
      <div className="grid w-full max-w-5xl items-center justify-items-center gap-6 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-10">
        <div className="relative aspect-square w-full max-w-[min(28rem,60dvh)]">
          <div aria-hidden="true"
            className="absolute inset-[12.5%] rounded-full border-[3px] border-accent/40" />
          <ol className="absolute inset-0">
            {steps.map(({ id, label, icon, position }, index) => {
              const active = index === step;
              const complete = index < step;
              return (
                <li key={id} aria-current={active ? "step" : undefined}
                  data-state={complete ? "complete" : active ? "active" : "pending"}
                  className={`absolute grid aspect-square w-[24%] -translate-1/2 place-items-center rounded-full bg-panel duration-300 motion-safe:transition-colors ${position} ${active || complete ? "text-accent" : "text-muted"}`}>
                  <svg viewBox="0 0 80 80" className="absolute inset-0 size-full" fill="none" aria-hidden="true">
                    <circle cx="40" cy="40" r="37" stroke="currentColor" strokeWidth="2" className="text-edge" />
                    {(active || complete) && (
                      <circle cx="40" cy="40" r="37" pathLength="100" stroke="currentColor" strokeWidth="2.5"
                        strokeLinecap="round" transform="rotate(-90 40 40)"
                        className={active ? "import-ring" : undefined}
                        style={active ? { animationDuration: `${stepDuration}ms` } : undefined} />
                    )}
                  </svg>
                  <svg viewBox="0 0 24 24" className="size-[38%]" fill="none" stroke="currentColor" strokeWidth="1.6"
                    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{icon}</svg>
                  <span className="sr-only">{label}{complete ? " complete" : ""}</span>
                </li>
              );
            })}
          </ol>
        </div>
        <div className="w-full max-w-md">
          <p role="status" className="sr-only">{stage && `${stage.label}. ${stage.description}`}</p>
          <div className="min-h-36">
            {stage && (
              <div key={stage.id} className="import-callout rounded-xl border border-edge bg-panel px-5 py-4 sm:px-7 sm:py-6">
                <h2 className="text-base font-semibold text-accent sm:text-lg">{stage.label}</h2>
                <TypewrittenText text={stage.description} />
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
