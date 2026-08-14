// Small typed API client for the MedVision AI FastAPI backend.
export const API_URL =
  (import.meta.env['VITE_API_URL'] as string | undefined) ?? "http://127.0.0.1:8000";

export type PredictionResponse = {
  prediction_id: number;
  image_type: string;
  prediction: string;
  confidence: number;
  probabilities: Record<string, number>;
  model: string;
  low_confidence: boolean;
  low_confidence_threshold: number;
  category_validation: string;
};

export type DatasetInfo = {
  key: string;
  label: string;
  dataset_name: string;
  source: string;
  url: string;
  task: string;
  original_classes: string[];
  training_classes: string[];
  class_mapping: string;
  model_file: string;
  statistics: {
    total_images: number;
    training_images: number;
    validation_images: number;
    test_images: number;
    class_distribution: Record<string, number>;
  } | null;
  training_config: Record<string, string | number>;
};

export type ModelInfo = {
  model: string;
  available: boolean;
  status: string;
  label: string;
  architecture: string;
  input_shape: number[];
  output_shape: number[];
  classes: string[];
  parameters: number | null;
  training_status: string;
  evaluation_status: string;
  metrics: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    auc: number | null;
    confusion_matrix: number[][];
    classes: string[];
    samples_evaluated: number;
  } | null;
  history: Record<string, number[]> | null;
};

export type PredictionRecord = {
  id: number;
  image_type: string;
  prediction: string;
  confidence: number;
  probabilities: Record<string, number>;
  model_name: string;
  image_path: string | null;
  gradcam_path: string | null;
  report: string | null;
  created_at: string;
  image_url?: string;
  gradcam_url?: string | null;
};

async function handle<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      /* keep default message */
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => fetch(`${API_URL}/health`).then(handle<{ status: string }>),

  datasets: () => fetch(`${API_URL}/api/v1/datasets`).then(handle<DatasetInfo[]>),

  models: () => fetch(`${API_URL}/api/v1/models`).then(handle<Record<string, ModelInfo>>),

  predict: (file: File, imageType: string) => {
    const form = new FormData();
    form.append("image", file);
    form.append("image_type", imageType);
    return fetch(`${API_URL}/api/v1/predict`, { method: "POST", body: form }).then(
      handle<PredictionResponse>,
    );
  },

  explain: (predictionId: number) =>
    fetch(`${API_URL}/api/v1/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prediction_id: predictionId }),
    }).then(
      handle<{
        gradcam_available: boolean;
        gradcam_url?: string;
        explanation?: string;
        message?: string;
      }>,
    ),

  report: (predictionId: number) =>
    fetch(`${API_URL}/api/v1/report`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prediction_id: predictionId }),
    }).then(handle<{ prediction_id: number; report: string }>),

  predictions: () => fetch(`${API_URL}/api/v1/predictions`).then(handle<PredictionRecord[]>),

  prediction: (id: number) =>
    fetch(`${API_URL}/api/v1/predictions/${id}`).then(handle<PredictionRecord>),
};

export const CATEGORIES = [
  { key: "chest", label: "Chest X-Ray", task: "Pneumonia Detection", model: "chest_model.keras" },
  { key: "skin", label: "Skin Lesion", task: "Skin Lesion Detection", model: "skin_model.keras" },
  { key: "brain", label: "Brain MRI", task: "Brain Tumor Detection", model: "brain_model.keras" },
] as const;

export const RESULT_MESSAGES: Record<string, Record<string, string>> = {
  chest: {
    NORMAL: "The AI model classified the uploaded chest X-ray as NORMAL.",
    PNEUMONIA: "The AI model classified the uploaded chest X-ray as PNEUMONIA.",
  },
  skin: {
    BENIGN: "The AI model classified the uploaded skin lesion image as BENIGN.",
    MALIGNANT: "The AI model classified the uploaded skin lesion image as MALIGNANT.",
  },
  brain: {
    NORMAL: "The AI model classified the uploaded brain MRI as NORMAL.",
    TUMOR: "The AI model classified the uploaded brain MRI as TUMOR.",
  },
};

export const percent = (value: number) => `${(value * 100).toFixed(2)}%`;
