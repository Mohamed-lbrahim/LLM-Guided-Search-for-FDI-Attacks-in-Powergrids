import argparse
import json
import os
import pickle
import sys
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader

# Add parent directory to sys.path to allow imports from lstm_pipeline or local directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from lstm_pipeline.dataset import FDIDataset
    from lstm_pipeline.model import FDIModel
except ImportError:
    from dataset import FDIDataset
    from model import FDIModel

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

def compute_metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores).astype(float)
    pred_labels = (scores >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(labels, pred_labels),
        "precision": precision_score(labels, pred_labels, zero_division=0),
        "recall": recall_score(labels, pred_labels, zero_division=0),
        "f1": f1_score(labels, pred_labels, zero_division=0),
    }

    if len(np.unique(labels)) < 2:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    else:
        metrics["roc_auc"] = roc_auc_score(labels, scores)
        metrics["pr_auc"] = average_precision_score(labels, scores)

    metrics["support"] = int(labels.shape[0])
    metrics["pos_rate"] = float(np.mean(labels))

    return metrics

def evaluate_ood():
    parser = argparse.ArgumentParser(description="Evaluate trained LSTM on OOD datasets")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to OOD dataset CSV")
    parser.add_argument("--decision_threshold", type=float, default=0.5, help="Decision threshold for classification")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size for evaluation")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load training configuration and scaler
    config_path = "models/train_config.json"
    scaler_path = "models/scaler.pkl"
    model_path = "models/best_lstm.pth"

    if not os.path.exists(config_path):
        print(f"Error: Train config not found at {config_path}")
        sys.exit(1)
    if not os.path.exists(scaler_path):
        print(f"Error: Scaler not found at {scaler_path}")
        sys.exit(1)
    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at {model_path}")
        sys.exit(1)

    print(f"Loading train config from {config_path}...")
    with open(config_path) as f:
        config = json.load(f)

    print(f"Loading scaler from {scaler_path}...")
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    # Features used by the model
    feature_cols = config["feature_cols"]
    window_size = config.get("window_size", 10)
    label_strategy = config.get("label_strategy", "fraction")
    label_threshold = config.get("label_threshold", 0.5)

    print(f"Model trained with {len(feature_cols)} features, window_size={window_size}, strategy={label_strategy}, threshold={label_threshold}")

    # Load OOD dataset CSV
    print(f"Loading OOD dataset from {args.csv_path}...")
    df = pd.read_csv(args.csv_path)

    # Pre-scale features
    print("Scaling features using saved train scaler...")
    scaled_features = scaler.transform(df[feature_cols])

    # Group into dictionary of series
    print("Structuring series data...")
    series_dict = {}
    
    # We group by series_id to maintain sequence structure
    for sid, group in df.groupby("series_id"):
        group = group.sort_values(by="step")
        indices = group.index
        X_series = scaled_features[indices]
        y_series = group["label"].values
        series_dict[sid] = {
            "X": X_series,
            "y": y_series
        }

    print(f"Total OOD series: {len(series_dict)}")

    # Instantiate PyTorch dataset using the project's canonical class
    dataset = FDIDataset(
        series_dict,
        window_size=window_size,
        label_strategy=label_strategy,
        label_threshold=label_threshold,
        return_meta=True
    )

    print(f"Total windowed samples: {len(dataset)}")
    if len(dataset) == 0:
        print("Error: No samples in dataset, check window_size and series lengths.")
        sys.exit(1)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Instantiate and load LSTM Model
    model = FDIModel(input_size=len(feature_cols)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    all_scores = []
    all_labels = []

    print("Running evaluation inference...")
    with torch.no_grad():
        for batch in loader:
            X_batch, y_batch, _, _, _ = batch
            outputs = model(X_batch.to(device)).cpu().numpy().reshape(-1)
            labels = y_batch.numpy().reshape(-1)
            all_scores.extend(outputs.tolist())
            all_labels.extend(labels.tolist())

    metrics = compute_metrics(all_labels, all_scores, args.decision_threshold)
    print("\n================ OOD EVALUATION RESULTS ================")
    print(f"Dataset:   {args.csv_path}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
    print(f"PR AUC:    {metrics['pr_auc']:.4f}")
    print(f"Support:   {metrics['support']} (pos_rate={metrics['pos_rate']:.4f})")
    print("========================================================\n")

if __name__ == "__main__":
    evaluate_ood()
