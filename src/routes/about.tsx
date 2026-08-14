import { createFileRoute } from "@tanstack/react-router";
import { Card, Layout } from "@/components/medvision";

export const Route = createFileRoute("/about")({
  head: () => ({
    meta: [
      { title: "About the Platform — MedVision AI" },
      {
        name: "description",
        content:
          "How MedVision AI works: React frontend, FastAPI backend, MobileNetV2 models, Grad-CAM, OpenAI reports and SQLite storage.",
      },
      { property: "og:title", content: "About MedVision AI" },
      {
        property: "og:description",
        content: "Architecture, technologies and limitations of the MedVision AI prototype.",
      },
    ],
  }),
  component: About,
});

const PIPELINE = [
  "React Frontend",
  "FastAPI Backend",
  "TensorFlow / Keras",
  "Three .keras Models",
  "Prediction + Confidence",
  "Grad-CAM",
  "LLM Report",
  "SQLite Database",
];

function About() {
  return (
    <Layout>
      <h1 className="text-2xl font-bold">About MedVision AI</h1>
      <p className="mt-2 max-w-3xl text-sm text-muted-foreground">
        MedVision AI is a compact end-to-end deep learning project: three MobileNetV2 transfer
        learning models trained on real Kaggle medical imaging datasets, served by a FastAPI
        backend, explained with Grad-CAM, summarised by an LLM and stored in SQLite.
      </p>

      <div className="mt-6 grid gap-5 lg:grid-cols-2">
        <Card>
          <h2 className="text-lg font-semibold">Architecture</h2>
          <ol className="mt-3 space-y-1 text-sm text-muted-foreground">
            {PIPELINE.map((step, index) => (
              <li key={step}>
                {index + 1}. {step}
              </li>
            ))}
          </ol>
        </Card>

        <Card>
          <h2 className="text-lg font-semibold">Technologies</h2>
          <ul className="mt-3 space-y-1 text-sm text-muted-foreground">
            <li>Frontend: React, TypeScript, Vite</li>
            <li>Backend: Python, FastAPI, Uvicorn</li>
            <li>Deep Learning: TensorFlow, Keras, MobileNetV2</li>
            <li>Image processing: Pillow</li>
            <li>Explainable AI: Grad-CAM</li>
            <li>Database: SQLite</li>
            <li>LLM: OpenAI API (server side only)</li>
          </ul>
        </Card>

        <Card>
          <h2 className="text-lg font-semibold">Limitations</h2>
          <ul className="mt-3 space-y-1 text-sm text-muted-foreground">
            <li>Image category validation is not available — the user selects the category.</li>
            <li>Models are binary classifiers trained on public research datasets.</li>
            <li>Metrics, statistics and Grad-CAM are only shown when actually computed.</li>
            <li>Nothing is displayed if the backend or a model file is missing.</li>
          </ul>
        </Card>

        <Card>
          <h2 className="text-lg font-semibold">Medical Disclaimer</h2>
          <p className="mt-3 text-sm text-muted-foreground">
            MedVision AI is a research and educational prototype. AI predictions are not medical
            diagnoses and should not replace evaluation by a qualified healthcare professional.
            Model confidence is not equivalent to medical certainty.
          </p>
        </Card>
      </div>
    </Layout>
  );
}
