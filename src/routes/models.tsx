import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { Card, Field, Layout, StateMessage } from "@/components/medvision";
import { api, percent } from "@/lib/api";

export const Route = createFileRoute("/models")({
  head: () => ({
    meta: [
      { title: "Trained Models & Evaluation — MedVision AI" },
      {
        name: "description",
        content:
          "MobileNetV2 chest, skin and brain models: availability status, parameters and real evaluation metrics.",
      },
      { property: "og:title", content: "Trained Models — MedVision AI" },
      {
        property: "og:description",
        content: "Model status, architecture and accuracy/precision/recall/F1 from the test split.",
      },
    ],
  }),
  component: Models,
});

function Models() {
  const { data, isLoading, error } = useQuery({ queryKey: ["models"], queryFn: api.models });

  return (
    <Layout>
      <h1 className="text-2xl font-bold">Models</h1>
      <p className="mt-1 text-sm text-muted-foreground">
        Status is checked against the real .keras files on the backend. Metrics come from
        training/evaluate.py.
      </p>

      {isLoading && <StateMessage>Loading model information…</StateMessage>}
      {error && <StateMessage>Backend not reachable: {(error as Error).message}</StateMessage>}

      <div className="mt-6 space-y-6">
        {data &&
          Object.entries(data).map(([key, model]) => (
            <Card key={key}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-lg font-semibold">
                  {model.label} — <span className="font-mono text-sm">{model.model}</span>
                </h2>
                <span
                  className={`rounded-full px-3 py-1 text-xs font-semibold ${
                    model.available
                      ? "bg-primary/10 text-primary"
                      : "bg-destructive/10 text-destructive"
                  }`}
                >
                  {model.status}
                </span>
              </div>

              <div className="mt-4 grid gap-6 lg:grid-cols-3">
                <div>
                  <h3 className="text-sm font-semibold">Model</h3>
                  <Field label="Architecture" value={model.architecture} />
                  <Field label="Input Shape" value={model.input_shape.join(" × ")} />
                  <Field label="Output Shape" value={model.output_shape.join(" × ")} />
                  <Field label="Classes" value={model.classes.join(", ")} />
                  <Field
                    label="Parameters"
                    value={model.parameters ? model.parameters.toLocaleString() : "Not Available"}
                  />
                  <Field label="Training Status" value={model.training_status} />
                  <Field label="Evaluation Status" value={model.evaluation_status} />
                </div>

                <div>
                  <h3 className="text-sm font-semibold">Evaluation</h3>
                  {model.metrics ? (
                    <>
                      <Field label="Accuracy" value={percent(model.metrics.accuracy)} />
                      <Field label="Precision" value={percent(model.metrics.precision)} />
                      <Field label="Recall" value={percent(model.metrics.recall)} />
                      <Field label="F1 Score" value={percent(model.metrics.f1_score)} />
                      <Field
                        label="AUC"
                        value={
                          model.metrics.auc !== null
                            ? model.metrics.auc.toFixed(4)
                            : "Not Available"
                        }
                      />
                      <Field label="Samples" value={model.metrics.samples_evaluated} />
                      <h4 className="mt-3 text-xs font-semibold uppercase text-muted-foreground">
                        Confusion Matrix
                      </h4>
                      <table className="mt-1 text-sm">
                        <tbody>
                          {model.metrics.confusion_matrix.map((row, index) => (
                            <tr key={index}>
                              <td className="pr-3 text-muted-foreground">
                                {model.metrics?.classes[index]}
                              </td>
                              {row.map((value, column) => (
                                <td key={column} className="px-2 font-mono">
                                  {value}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </>
                  ) : (
                    <p className="mt-2 text-sm text-muted-foreground">Evaluation not available.</p>
                  )}
                </div>

                <div>
                  <h3 className="text-sm font-semibold">Training History</h3>
                  {model.history ? (
                    <div className="mt-2 space-y-1 text-sm">
                      {Object.entries(model.history).map(([metric, values]) => (
                        <Field
                          key={metric}
                          label={`${metric} (final)`}
                          value={values[values.length - 1]?.toFixed(4)}
                        />
                      ))}
                      <p className="pt-2 text-xs text-muted-foreground">
                        {Object.values(model.history)[0]?.length ?? 0} epochs recorded.
                      </p>
                    </div>
                  ) : (
                    <p className="mt-2 text-sm text-muted-foreground">Not Available</p>
                  )}
                </div>
              </div>
            </Card>
          ))}
      </div>
    </Layout>
  );
}
