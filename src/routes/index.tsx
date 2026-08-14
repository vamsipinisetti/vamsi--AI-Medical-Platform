import { createFileRoute, Link } from "@tanstack/react-router";
import { Card, Layout } from "@/components/medvision";
import { CATEGORIES } from "@/lib/api";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "MedVision AI — Advanced AI Medical Intelligence Platform" },
      {
        name: "description",
        content:
          "AI-powered medical image analysis using Deep Learning, Explainable AI and Large Language Models.",
      },
      { property: "og:title", content: "MedVision AI — AI Medical Image Analysis" },
      {
        property: "og:description",
        content: "Chest X-Ray, Skin Lesion and Brain MRI analysis with MobileNetV2 and Grad-CAM.",
      },
    ],
  }),
  component: Home,
});

function Home() {
  return (
    <Layout>
      <section className="rounded-2xl border border-border bg-gradient-to-br from-primary/10 to-accent/40 p-8">
        <h1 className="text-3xl font-bold tracking-tight text-foreground sm:text-4xl">
          MedVision AI
        </h1>
        <p className="mt-2 text-lg font-medium text-primary">
          Advanced AI Medical Intelligence Platform
        </p>
        <p className="mt-3 max-w-2xl text-sm text-muted-foreground">
          AI-powered medical image analysis using Deep Learning, Explainable AI and Large Language
          Models.
        </p>
        <Link
          to="/analyze"
          className="mt-6 inline-flex rounded-md bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90"
        >
          Start Analysis
        </Link>
      </section>

      <div className="mt-8 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
        {CATEGORIES.map((category) => (
          <Card key={category.key}>
            <h2 className="text-lg font-semibold text-foreground">{category.label}</h2>
            <p className="mt-1 text-sm text-muted-foreground">{category.task}</p>
            <p className="mt-3 text-xs font-mono text-primary">MobileNetV2 — {category.model}</p>
            <Link
              to="/analyze"
              search={{ type: category.key }}
              className="mt-4 inline-flex rounded-md border border-primary px-4 py-2 text-sm font-medium text-primary transition-colors hover:bg-primary hover:text-primary-foreground"
            >
              Analyze
            </Link>
          </Card>
        ))}
      </div>
    </Layout>
  );
}
