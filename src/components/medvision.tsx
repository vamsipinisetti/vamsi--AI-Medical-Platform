import { Link } from "@tanstack/react-router";
import type { ReactNode } from "react";
import { Activity } from "lucide-react";

const NAV = [
  { to: "/", label: "Home" },
  { to: "/analyze", label: "Analyze" },
  { to: "/datasets", label: "Datasets" },
  { to: "/models", label: "Models" },
  { to: "/history", label: "History" },
  { to: "/about", label: "About" },
] as const;

export function Disclaimer() {
  return (
    <div className="rounded-lg border border-border bg-muted/60 p-4 text-xs text-muted-foreground">
      <p>
        MedVision AI is a research and educational prototype. AI predictions are not medical
        diagnoses and should not replace evaluation by a qualified healthcare professional.
      </p>
      <p className="mt-1">Model confidence is not equivalent to medical certainty.</p>
    </div>
  );
}

export function Layout({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col bg-background">
      <header className="sticky top-0 z-20 border-b border-border bg-card/90 backdrop-blur">
        <nav className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <Link to="/" className="flex items-center gap-2 font-semibold text-primary">
            <Activity className="h-5 w-5" aria-hidden="true" />
            MedVision AI
          </Link>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
            {NAV.map((item) => (
              <Link
                key={item.to}
                to={item.to}
                activeOptions={{ exact: item.to === "/" }}
                className="text-muted-foreground transition-colors hover:text-primary [&.active]:font-medium [&.active]:text-primary"
              >
                {item.label}
              </Link>
            ))}
          </div>
        </nav>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8">{children}</main>

      <footer className="border-t border-border bg-card">
        <div className="mx-auto max-w-6xl px-4 py-6">
          <Disclaimer />
        </div>
      </footer>
    </div>
  );
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <div className={`rounded-xl border border-border bg-card p-5 shadow-sm ${className}`}>
      {children}
    </div>
  );
}

export function Field({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex justify-between gap-4 border-b border-border/60 py-1.5 text-sm last:border-0">
      <span className="text-muted-foreground">{label}</span>
      <span className="text-right font-medium text-foreground">{value ?? "Not Available"}</span>
    </div>
  );
}

export function ProbabilityBars({ probabilities }: { probabilities: Record<string, number> }) {
  return (
    <div className="space-y-2">
      {Object.entries(probabilities).map(([label, value]) => (
        <div key={label}>
          <div className="flex justify-between text-xs font-medium">
            <span>{label}</span>
            <span>{(value * 100).toFixed(2)}%</span>
          </div>
          <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-muted">
            <div
              className="h-full rounded-full bg-primary transition-all"
              style={{ width: `${Math.min(100, value * 100)}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

export function StateMessage({ children }: { children: ReactNode }) {
  return <p className="rounded-lg bg-muted p-4 text-sm text-muted-foreground">{children}</p>;
}
