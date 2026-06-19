import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

try:
    from .dataset import get_dataloaders
    from .model import FDIModel
except ImportError:
    from dataset import get_dataloaders
    from model import FDIModel

def compute_metrics(labels, scores, threshold):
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

    return metrics, pred_labels


def plot_path(plots_dir, name, split, is_default):
    if is_default:
        return os.path.join(plots_dir, f"{name}.png")
    return os.path.join(plots_dir, f"{name}_{split}.png")


def save_plots(labels, scores, pred_labels, split, plots_dir, is_default):
    cm = confusion_matrix(labels, pred_labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Normal', 'Attack'],
        yticklabels=['Normal', 'Attack'],
    )
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix ({split})')
    plt.savefig(plot_path(plots_dir, "confusion_matrix", split, is_default))
    plt.close()

    if len(np.unique(labels)) < 2:
        print(f"  Skipping ROC/PR curves for {split}: only one class present.")
        return

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = roc_auc_score(labels, scores)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'LSTM (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve ({split})')
    plt.legend()
    plt.savefig(plot_path(plots_dir, "roc_curve", split, is_default))
    plt.close()

    precisions, recalls, _ = precision_recall_curve(labels, scores)
    plt.figure(figsize=(6, 5))
    plt.plot(recalls, precisions, label='LSTM')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve ({split})')
    plt.legend()
    plt.savefig(plot_path(plots_dir, "pr_curve", split, is_default))
    plt.close()


def collect_predictions(loader, model, device):
    all_scores = []
    all_labels = []
    all_series_ids = []
    all_attack_fracs = []
    all_window_starts = []

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 2:
                X_batch, y_batch = batch
                series_ids = None
                start_idx_batch = None
                frac_batch = None
            else:
                X_batch, y_batch, series_ids, start_idx_batch, frac_batch = batch

            outputs = model(X_batch.to(device)).cpu().numpy().reshape(-1)
            labels = y_batch.numpy().reshape(-1)

            all_scores.extend(outputs.tolist())
            all_labels.extend(labels.tolist())

            if series_ids is not None:
                all_series_ids.extend(list(series_ids))
                if start_idx_batch is not None:
                    if isinstance(start_idx_batch, torch.Tensor):
                        all_window_starts.extend(start_idx_batch.numpy().reshape(-1).tolist())
                    else:
                        all_window_starts.extend(np.asarray(start_idx_batch).reshape(-1).tolist())
                if isinstance(frac_batch, torch.Tensor):
                    all_attack_fracs.extend(frac_batch.numpy().reshape(-1).tolist())
                else:
                    all_attack_fracs.extend(np.asarray(frac_batch).reshape(-1).tolist())

    return {
        "scores": np.asarray(all_scores),
        "labels": np.asarray(all_labels),
        "series_ids": all_series_ids,
        "attack_fracs": np.asarray(all_attack_fracs),
        "window_starts": np.asarray(all_window_starts),
    }


def compute_event_metrics(results, series_meta, window_size, threshold):
    series_ids = results.get("series_ids", [])
    window_starts = results.get("window_starts", np.array([]))
    scores = results.get("scores", np.array([]))

    if not series_ids or window_starts.size == 0:
        return None

    series_windows = {}
    for sid, start_idx, score in zip(series_ids, window_starts, scores):
        end_idx = int(start_idx) + window_size - 1
        series_windows.setdefault(sid, []).append((end_idx, float(score)))

    event_labels = []
    event_preds = []
    detection_delays = []
    false_alarms = []
    attack_events = 0
    clean_events = 0

    for sid, windows in series_windows.items():
        meta = series_meta.get(sid, {})
        attack_onset = meta.get("attack_onset")
        windows.sort(key=lambda x: x[0])

        if attack_onset is not None:
            attack_events += 1
            detected = False
            for end_idx, score in windows:
                if end_idx >= attack_onset and score >= threshold:
                    detection_delays.append(end_idx - attack_onset)
                    detected = True
                    break
            event_labels.append(1)
            event_preds.append(1 if detected else 0)
        else:
            clean_events += 1
            has_fp = any(score >= threshold for _, score in windows)
            false_alarms.append(1 if has_fp else 0)
            event_labels.append(0)
            event_preds.append(1 if has_fp else 0)

    event_labels = np.asarray(event_labels)
    event_preds = np.asarray(event_preds)
    detection_delays = np.asarray(detection_delays)
    false_alarms = np.asarray(false_alarms)

    if event_labels.size == 0:
        return None

    metrics = {
        "events": int(event_labels.size),
        "attack_events": int(attack_events),
        "clean_events": int(clean_events),
        "accuracy": accuracy_score(event_labels, event_preds),
        "precision": precision_score(event_labels, event_preds, zero_division=0),
        "recall": recall_score(event_labels, event_preds, zero_division=0),
        "f1": f1_score(event_labels, event_preds, zero_division=0),
        "detection_rate": float(np.mean(event_preds[event_labels == 1])) if attack_events else float("nan"),
        "false_alarm_rate": float(np.mean(false_alarms)) if clean_events else float("nan"),
        "mean_delay": float(np.mean(detection_delays)) if detection_delays.size else float("nan"),
        "median_delay": float(np.median(detection_delays)) if detection_delays.size else float("nan"),
        "p90_delay": float(np.percentile(detection_delays, 90)) if detection_delays.size else float("nan"),
    }

    return metrics


def write_event_metrics(metrics, out_path):
    if metrics is None:
        return
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)


def write_per_recipe_metrics(labels, scores, series_ids, series_meta, threshold, out_path):
    rows = []
    per_recipe = {}

    for label, score, sid in zip(labels, scores, series_ids):
        recipe_id = series_meta.get(sid, {}).get("recipe_id", "unknown")
        attack_type = series_meta.get(sid, {}).get("attack_type", "unknown")
        if recipe_id not in per_recipe:
            per_recipe[recipe_id] = {
                "attack_type": attack_type,
                "labels": [],
                "scores": [],
            }
        per_recipe[recipe_id]["labels"].append(label)
        per_recipe[recipe_id]["scores"].append(score)

    for recipe_id, data in per_recipe.items():
        recipe_labels = np.asarray(data["labels"]).astype(int)
        recipe_scores = np.asarray(data["scores"]).astype(float)
        metrics, _ = compute_metrics(recipe_labels, recipe_scores, threshold)
        rows.append({
            "recipe_id": recipe_id,
            "attack_type": data["attack_type"],
            "support": metrics["support"],
            "pos_rate": f"{metrics['pos_rate']:.4f}",
            "accuracy": f"{metrics['accuracy']:.4f}",
            "precision": f"{metrics['precision']:.4f}",
            "recall": f"{metrics['recall']:.4f}",
            "f1": f"{metrics['f1']:.4f}",
            "roc_auc": f"{metrics['roc_auc']:.4f}" if not np.isnan(metrics["roc_auc"]) else "nan",
            "pr_auc": f"{metrics['pr_auc']:.4f}" if not np.isnan(metrics["pr_auc"]) else "nan",
        })

    if not rows:
        return

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "recipe_id",
                "attack_type",
                "support",
                "pos_rate",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def print_diagnostics(labels, attack_fracs, label_strategy, label_threshold):
    if attack_fracs.size == 0:
        return

    attack_fracs = attack_fracs.astype(float)
    labels = labels.astype(int)

    partial = np.mean((attack_fracs > 0) & (attack_fracs < 1))
    pure_attack = np.mean(attack_fracs == 1)
    pure_clean = np.mean(attack_fracs == 0)
    low_frac = np.mean((attack_fracs > 0) & (attack_fracs < label_threshold))
    attack_with_low_frac = np.mean((labels == 1) & (attack_fracs < label_threshold))

    print("  Window diagnostics:")
    print(f"    pure_clean={pure_clean:.4f}, pure_attack={pure_attack:.4f}, partial={partial:.4f}")
    print(f"    low_attack_frac(<{label_threshold}): {low_frac:.4f}")
    print(f"    labeled_attack_with_low_frac: {attack_with_low_frac:.4f} (strategy={label_strategy})")


def evaluate():
    parser = argparse.ArgumentParser(description="Evaluate LSTM for FDI detection")
    parser.add_argument("--window_size", type=int, default=10, help="Sliding window size used during training")
    parser.add_argument("--batch_size", type=int, default=256, help="Evaluation batch size")
    parser.add_argument("--label_strategy", type=str, default="fraction",
                        choices=["last", "any", "majority", "fraction"],
                        help="Window labeling strategy")
    parser.add_argument("--label_threshold", type=float, default=0.5,
                        help="Attack fraction threshold for fraction/majority labeling")
    parser.add_argument("--split_mode", type=str, default="recipe",
                        choices=["recipe", "day", "zone", "hybrid"], help="Split mode for train/val/test")
    parser.add_argument("--split_seed", type=int, default=42, help="Random seed for split")
    parser.add_argument("--test_size", type=float, default=0.3, help="Fraction of recipes/days for test")
    parser.add_argument("--val_size", type=float, default=0.1, help="Fraction of recipes/days for validation")
    parser.add_argument("--drop_features", type=str, default="",
                        help="Comma-separated feature names to drop (recommended: bdd_residual)")
    parser.add_argument("--eval_split", type=str, default="test",
                        choices=["train", "val", "test", "all"],
                        help="Which split to evaluate")
    parser.add_argument("--decision_threshold", type=float, default=0.5,
                        help="Decision threshold for classifying attacks")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Print window labeling diagnostics")
    parser.add_argument("--event_metrics", action="store_true",
                        help="Report event-level detection metrics")
    parser.add_argument("--csv_path", type=str, default=None,
                        help="Path to dataset CSV")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    default_csv_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "output", "ids_dataset_30days.csv")
    )
    csv_path = os.path.abspath(os.path.expanduser(args.csv_path)) if args.csv_path else default_csv_path
    save_dir = "models"
    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)

    train_loader, val_loader, test_loader, num_features, data_info = get_dataloaders(
        csv_path=csv_path,
        window_size=args.window_size,
        batch_size=args.batch_size,
        save_dir=save_dir,
        label_strategy=args.label_strategy,
        label_threshold=args.label_threshold,
        split_mode=args.split_mode,
        split_seed=args.split_seed,
        test_size=args.test_size,
        val_size=args.val_size,
        drop_features=args.drop_features,
        return_meta=True,
    )

    model = FDIModel(input_size=num_features).to(device)
    model.load_state_dict(
        torch.load(os.path.join(save_dir, "best_lstm.pth"), map_location=device, weights_only=True)
    )
    model.eval()

    split_loaders = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
    splits = ["train", "val", "test"] if args.eval_split == "all" else [args.eval_split]
    is_default = args.eval_split == "test"
    series_meta = data_info.get("series_meta", {})

    for split in splits:
        print(f"\nEvaluating on {split} set...")
        results = collect_predictions(split_loaders[split], model, device)
        labels = results["labels"]
        scores = results["scores"]
        series_ids = results["series_ids"]
        attack_fracs = results["attack_fracs"]

        metrics, pred_labels = compute_metrics(labels, scores, args.decision_threshold)
        print("--- Metrics ---")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
        print(f"PR AUC:    {metrics['pr_auc']:.4f}")
        print(f"Support:   {metrics['support']} (pos_rate={metrics['pos_rate']:.4f})")

        if args.diagnostics:
            print_diagnostics(labels, attack_fracs, args.label_strategy, args.label_threshold)

        save_plots(labels, scores, pred_labels, split, plots_dir, is_default)

        if series_ids and series_meta:
            out_name = "per_recipe_metrics.csv" if is_default and split == "test" else f"per_recipe_metrics_{split}.csv"
            out_path = os.path.join(plots_dir, out_name)
            write_per_recipe_metrics(
                labels,
                scores,
                series_ids,
                series_meta,
                args.decision_threshold,
                out_path,
            )
            print(f"  Per-recipe metrics saved to {out_path}")

        if args.event_metrics:
            event_metrics = compute_event_metrics(
                results,
                series_meta,
                args.window_size,
                args.decision_threshold,
            )
            if event_metrics:
                print("  Event-level metrics:")
                print(
                    "    events={events}, attack={attack_events}, clean={clean_events}".format(**event_metrics)
                )
                print(
                    "    accuracy={accuracy:.4f}, precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}".format(
                        **event_metrics
                    )
                )
                print(
                    "    detection_rate={detection_rate:.4f}, false_alarm_rate={false_alarm_rate:.4f}".format(
                        **event_metrics
                    )
                )
                print(
                    "    delay_mean={mean_delay:.2f}, median={median_delay:.2f}, p90={p90_delay:.2f}".format(
                        **event_metrics
                    )
                )
                event_name = (
                    "event_metrics.csv" if is_default and split == "test" else f"event_metrics_{split}.csv"
                )
                event_path = os.path.join(plots_dir, event_name)
                write_event_metrics(event_metrics, event_path)
                print(f"  Event metrics saved to {event_path}")

    print(f"\nPlots saved to {plots_dir}/")

if __name__ == "__main__":
    evaluate()
