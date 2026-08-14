import { createFileRoute } from "@tanstack/react-router";
import { useState } from "react";
import {
  Card,
  Layout,
  ProbabilityBars,
  StateMessage,
} from "@/components/medvision";
import {
  API_URL,
  CATEGORIES,
  RESULT_MESSAGES,
  api,
  percent,
  type PredictionResponse,
} from "@/lib/api";

type Search = { type?: string | undefined };

export const Route = createFileRoute("/analyze")({
  validateSearch: (search: Record<string, unknown>): Search => ({
    type: typeof search['type'] === "string" ? (search['type'] as string) : undefined,
  }),
  head: () => ({
    meta: [
      { title: "Analyze a Medical Image — MedVision AI" },
      {
        name: "description",
        content:
          "Upload a chest X-ray, skin lesion or brain MRI image and run a real TensorFlow model prediction with Grad-CAM.",
      },
      { property: "og:title", content: "Analyze a Medical Image — MedVision AI" },
      {
        property: "og:description",
        content: "Real deep learning inference with confidence, probabilities and Grad-CAM.",
      },
    ],
  }),
  component: Analyze,
});

const MAX_SIZE = 10 * 1024 * 1024;

function Analyze() {
  const search = Route.useSearch();
  const [category, setCategory] = useState<string>(search.type ?? "chest");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const [gradcamUrl, setGradcamUrl] = useState<string | null>(null);
  const [gradcamError, setGradcamError] = useState<string | null>(null);
  const [report, setReport] = useState<string | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);
  const [reportLoading, setReportLoading] = useState(false);

  const reset = () => {
    setResult(null);
    setGradcamUrl(null);
    setGradcamError(null);
    setReport(null);
    setReportError(null);
  };

  const onFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    reset();
    setError(null);
    const selected = event.target.files?.[0] ?? null;
    if (!selected) return setFile(null);

    if (!/\.(jpe?g|png)$/i.test(selected.name)) {
      setFile(null);
      setPreview(null);
      return setError("Invalid file type. Only JPG, JPEG and PNG are allowed.");
    }
    if (selected.size > MAX_SIZE) {
      setFile(null);
      setPreview(null);
      return setError("File is larger than the 10 MB limit.");
    }
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  };

  const analyze = async () => {
    if (!file) return;
    reset();
    setError(null);
    setLoading(true);
    try {
      const prediction = await api.predict(file, category);
      setResult(prediction);

      const explanation = await api.explain(prediction.prediction_id);
      if (explanation.gradcam_available && explanation.gradcam_url) {
        setGradcamUrl(`${API_URL}${explanation.gradcam_url}?t=${Date.now()}`);
      } else {
        setGradcamError("Grad-CAM explanation unavailable.");
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const generateReport = async () => {
    if (!result) return;
    setReportError(null);
    setReportLoading(true);
    try {
      const response = await api.report(result.prediction_id);
      setReport(response.report);
    } catch (caught) {
      setReportError(caught instanceof Error ? caught.message : "Report generation failed.");
    } finally {
      setReportLoading(false);
    }
  };

  const selected = CATEGORIES.find((c) => c.key === category);

  return (
    <Layout>
      <h1 className="text-2xl font-bold text-foreground">Analyze Medical Image</h1>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card>
          <h2 className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">
            1. Select Category
          </h2>
          <div className="mt-3 flex flex-wrap gap-2">
            {CATEGORIES.map((item) => (
              <button
                key={item.key}
                type="button"
                onClick={() => {
                  setCategory(item.key);
                  reset();
                }}
                className={`rounded-md border px-4 py-2 text-sm font-medium transition-colors ${
                  category === item.key
                    ? "border-primary bg-primary text-primary-foreground"
                    : "border-border bg-card text-foreground hover:border-primary"
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
          <p className="mt-3 text-sm">
            <span className="text-muted-foreground">Selected Category: </span>
            <span className="font-semibold text-primary">{selected?.label}</span>
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            Model used: {selected?.model} — Image category validation is not available.
          </p>

          <h2 className="mt-6 text-sm font-semibold uppercase tracking-wide text-muted-foreground">
            2. Upload Image
          </h2>
          <input
            type="file"
            accept=".jpg,.jpeg,.png"
            onChange={onFileChange}
            className="mt-3 block w-full text-sm file:mr-3 file:rounded-md file:border-0 file:bg-primary file:px-4 file:py-2 file:text-sm file:font-medium file:text-primary-foreground"
          />
          <p className="mt-2 text-xs text-muted-foreground">JPG, JPEG or PNG. Maximum 10 MB.</p>

          {file && <p className="mt-2 text-sm">File name: {file.name}</p>}
          {preview && (
            <img
              src={preview}
              alt="Uploaded medical image preview"
              className="mt-3 max-h-64 w-full rounded-lg border border-border object-contain"
            />
          )}

          {error && (
            <p className="mt-4 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
              {error}
            </p>
          )}

          <button
            type="button"
            disabled={!file || loading}
            onClick={analyze}
            className="mt-5 w-full rounded-md bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
          >
            {loading ? "Analyzing…" : "Analyze Image"}
          </button>
        </Card>

        <div className="space-y-6">
          {!result && !loading && (
            <StateMessage>
              Prediction results, Grad-CAM and the AI-assisted report appear here after analysis.
              The backend must be running at {API_URL} with the trained .keras model available.
            </StateMessage>
          )}

          {result && (
            <>
              <Card>
                <h2 className="text-lg font-semibold">Prediction Result</h2>
                <p className="mt-1 text-sm text-muted-foreground">
                  Image Category: {selected?.label}
                </p>
                <p className="mt-3 text-3xl font-bold text-primary">{result.prediction}</p>
                <p className="mt-1 text-sm">
                  {RESULT_MESSAGES[result.image_type]?.[result.prediction] ??
                    "The AI model returned the class above."}
                </p>
                <p className="mt-3 text-sm">
                  Confidence: <span className="font-semibold">{percent(result.confidence)}</span>
                </p>
                <p className="text-sm text-muted-foreground">Model: {result.model}</p>

                {result.low_confidence && (
                  <p className="mt-3 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
                    Low-confidence AI prediction. Professional medical review is recommended.
                  </p>
                )}

                <h3 className="mt-5 text-sm font-semibold">Class Probabilities</h3>
                <div className="mt-2">
                  <ProbabilityBars probabilities={result.probabilities} />
                </div>
              </Card>

              <Card>
                <h2 className="text-lg font-semibold">Grad-CAM Explanation</h2>
                {gradcamUrl ? (
                  <>
                    <div className="mt-3 grid grid-cols-2 gap-3">
                      {preview && (
                        <figure>
                          <img
                            src={preview}
                            alt="Original uploaded medical image"
                            className="rounded-lg border border-border"
                          />
                          <figcaption className="mt-1 text-xs text-muted-foreground">
                            Original Image
                          </figcaption>
                        </figure>
                      )}
                      <figure>
                        <img
                          src={gradcamUrl}
                          alt="Grad-CAM heatmap of the model prediction"
                          className="rounded-lg border border-border"
                        />
                        <figcaption className="mt-1 text-xs text-muted-foreground">
                          Grad-CAM Heatmap
                        </figcaption>
                      </figure>
                    </div>
                    <p className="mt-3 text-xs text-muted-foreground">
                      Grad-CAM highlights regions of the image that contributed to the model
                      prediction.
                    </p>
                  </>
                ) : (
                  <p className="mt-3 text-sm text-muted-foreground">
                    {gradcamError ?? "Generating Grad-CAM…"}
                  </p>
                )}
              </Card>

              <Card>
                <h2 className="text-lg font-semibold">AI-Assisted Report</h2>
                <button
                  type="button"
                  onClick={generateReport}
                  disabled={reportLoading}
                  className="mt-3 rounded-md border border-primary px-4 py-2 text-sm font-medium text-primary transition-colors hover:bg-primary hover:text-primary-foreground disabled:opacity-50"
                >
                  {reportLoading ? "Generating…" : "Generate AI Report"}
                </button>
                {reportError && (
                  <p className="mt-3 text-sm text-destructive">{reportError}</p>
                )}
                {report && (
                  <pre className="mt-4 whitespace-pre-wrap rounded-lg bg-muted p-4 text-sm text-foreground">
                    {report}
                  </pre>
                )}
              </Card>
            </>
          )}
        </div>
      </div>
    </Layout>
  );
}
