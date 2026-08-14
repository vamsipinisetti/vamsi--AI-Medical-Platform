import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Card, Layout, ProbabilityBars, StateMessage } from "@/components/medvision";
import { API_URL, api, percent } from "@/lib/api";

export const Route = createFileRoute("/history")({
  head: () => ({
    meta: [
      { title: "Prediction History — MedVision AI" },
      {
        name: "description",
        content:
          "Every MedVision AI prediction stored in SQLite: date, image type, prediction, confidence, Grad-CAM and report.",
      },
      { property: "og:title", content: "Prediction History — MedVision AI" },
      {
        property: "og:description",
        content: "Browse stored predictions with Grad-CAM heatmaps and AI-assisted reports.",
      },
    ],
  }),
  component: History,
});

function History() {
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const list = useQuery({ queryKey: ["predictions"], queryFn: api.predictions });
  const detail = useQuery({
    queryKey: ["prediction", selectedId],
    queryFn: () => api.prediction(selectedId as number),
    enabled: selectedId !== null,
  });

  return (
    <Layout>
      <h1 className="text-2xl font-bold">Prediction History</h1>

      {list.isLoading && <StateMessage>Loading history…</StateMessage>}
      {list.error && (
        <StateMessage>Backend not reachable: {(list.error as Error).message}</StateMessage>
      )}
      {list.data?.length === 0 && <StateMessage>No predictions stored yet.</StateMessage>}

      {!!list.data?.length && (
        <Card className="mt-6 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-border text-xs uppercase text-muted-foreground">
              <tr>
                <th className="py-2">Date</th>
                <th>Image Type</th>
                <th>Prediction</th>
                <th>Confidence</th>
                <th>Model</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {list.data.map((row) => (
                <tr key={row.id} className="border-b border-border/60 last:border-0">
                  <td className="py-2">{row.created_at.replace("T", " ")}</td>
                  <td className="capitalize">{row.image_type}</td>
                  <td className="font-semibold text-primary">{row.prediction}</td>
                  <td>{percent(row.confidence)}</td>
                  <td className="font-mono text-xs">{row.model_name}</td>
                  <td className="text-right">
                    <button
                      type="button"
                      onClick={() => setSelectedId(row.id)}
                      className="text-primary underline"
                    >
                      View Details
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}

      {selectedId !== null && (
        <Card className="mt-6">
          <h2 className="text-lg font-semibold">Prediction #{selectedId}</h2>
          {detail.isLoading && <p className="mt-2 text-sm text-muted-foreground">Loading…</p>}
          {detail.data && (
            <div className="mt-4 grid gap-6 lg:grid-cols-2">
              <div className="grid grid-cols-2 gap-3">
                <figure>
                  <img
                    src={`${API_URL}${detail.data.image_url}`}
                    alt="Original uploaded medical image"
                    className="rounded-lg border border-border"
                  />
                  <figcaption className="mt-1 text-xs text-muted-foreground">Original</figcaption>
                </figure>
                {detail.data.gradcam_url ? (
                  <figure>
                    <img
                      src={`${API_URL}${detail.data.gradcam_url}`}
                      alt="Grad-CAM heatmap"
                      className="rounded-lg border border-border"
                    />
                    <figcaption className="mt-1 text-xs text-muted-foreground">Grad-CAM</figcaption>
                  </figure>
                ) : (
                  <p className="text-sm text-muted-foreground">Grad-CAM explanation unavailable.</p>
                )}
              </div>

              <div>
                <p className="text-2xl font-bold text-primary">{detail.data.prediction}</p>
                <p className="text-sm">Confidence: {percent(detail.data.confidence)}</p>
                <p className="text-sm text-muted-foreground">Model: {detail.data.model_name}</p>
                <div className="mt-4">
                  <ProbabilityBars probabilities={detail.data.probabilities} />
                </div>
                <h3 className="mt-5 text-sm font-semibold">AI-Assisted Report</h3>
                <pre className="mt-2 whitespace-pre-wrap rounded-lg bg-muted p-4 text-sm">
                  {detail.data.report ?? "Not Available"}
                </pre>
              </div>
            </div>
          )}
        </Card>
      )}
    </Layout>
  );
}
