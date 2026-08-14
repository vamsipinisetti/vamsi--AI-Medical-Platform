import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { Card, Field, Layout, StateMessage } from "@/components/medvision";
import { api } from "@/lib/api";

export const Route = createFileRoute("/datasets")({
  head: () => ({
    meta: [
      { title: "Kaggle Datasets & Training Config — MedVision AI" },
      {
        name: "description",
        content:
          "Chest X-Ray Pneumonia, HAM10000 skin lesion and Brain MRI Kaggle datasets, class mappings and real training statistics.",
      },
      { property: "og:title", content: "Kaggle Datasets — MedVision AI" },
      {
        property: "og:description",
        content: "Dataset sources, class mappings and actual image counts used for training.",
      },
    ],
  }),
  component: Datasets,
});

function Datasets() {
  const { data, isLoading, error } = useQuery({ queryKey: ["datasets"], queryFn: api.datasets });

  return (
    <Layout>
      <h1 className="text-2xl font-bold">Datasets</h1>
      <p className="mt-1 text-sm text-muted-foreground">
        Statistics are computed from the actual dataset folders during training. Values that were
        never computed are shown as “Not Available”.
      </p>

      {isLoading && <StateMessage>Loading dataset information…</StateMessage>}
      {error && <StateMessage>Backend not reachable: {(error as Error).message}</StateMessage>}

      <div className="mt-6 space-y-6">
        {data?.map((dataset) => (
          <Card key={dataset.key}>
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-lg font-semibold">{dataset.label}</h2>
              <a
                href={dataset.url}
                target="_blank"
                rel="noreferrer"
                className="text-sm text-primary underline"
              >
                {dataset.source} dataset
              </a>
            </div>

            <div className="mt-4 grid gap-6 lg:grid-cols-3">
              <div>
                <h3 className="text-sm font-semibold">Dataset</h3>
                <Field label="Name" value={dataset.dataset_name} />
                <Field label="Task" value={dataset.task} />
                <Field label="Original Classes" value={dataset.original_classes.join(", ")} />
                <Field label="Training Classes" value={dataset.training_classes.join(", ")} />
                <Field label="Model" value={dataset.model_file} />
                <p className="mt-2 text-xs text-muted-foreground">
                  Class mapping: {dataset.class_mapping}
                </p>
              </div>

              <div>
                <h3 className="text-sm font-semibold">Statistics</h3>
                {dataset.statistics ? (
                  <>
                    <Field label="Total Images" value={dataset.statistics.total_images} />
                    <Field label="Training Images" value={dataset.statistics.training_images} />
                    <Field label="Validation Images" value={dataset.statistics.validation_images} />
                    <Field label="Test Images" value={dataset.statistics.test_images} />
                    {Object.entries(dataset.statistics.class_distribution).map(([name, count]) => (
                      <Field key={name} label={`Class ${name}`} value={count} />
                    ))}
                  </>
                ) : (
                  <p className="mt-2 text-sm text-muted-foreground">Not Available</p>
                )}
              </div>

              <div>
                <h3 className="text-sm font-semibold">Training Configuration</h3>
                {Object.entries(dataset.training_config).map(([key, value]) => (
                  <Field key={key} label={key.replace(/_/g, " ")} value={String(value)} />
                ))}
              </div>
            </div>
          </Card>
        ))}
      </div>
    </Layout>
  );
}
