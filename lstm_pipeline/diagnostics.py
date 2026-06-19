import argparse
import os

import numpy as np

try:
    from .dataset import get_dataloaders
except ImportError:
    from dataset import get_dataloaders


def summarize_split(name, loader, label_strategy, label_threshold):
    labels = []
    attack_fracs = []

    for batch in loader:
        if len(batch) < 5:
            continue
        _, y_batch, _, _, frac_batch = batch
        labels.extend(y_batch.numpy().reshape(-1).tolist())
        if hasattr(frac_batch, "numpy"):
            attack_fracs.extend(frac_batch.numpy().reshape(-1).tolist())
        else:
            attack_fracs.extend(np.asarray(frac_batch).reshape(-1).tolist())

    labels = np.asarray(labels).astype(int)
    attack_fracs = np.asarray(attack_fracs).astype(float)

    if labels.size == 0:
        print(f"{name}: no samples")
        return

    partial = np.mean((attack_fracs > 0) & (attack_fracs < 1))
    pure_attack = np.mean(attack_fracs == 1)
    pure_clean = np.mean(attack_fracs == 0)
    low_frac = np.mean((attack_fracs > 0) & (attack_fracs < label_threshold))
    attack_with_low_frac = np.mean((labels == 1) & (attack_fracs < label_threshold))

    print(f"{name}:")
    print(f"  windows={labels.size}, pos_rate={labels.mean():.4f}")
    print(f"  pure_clean={pure_clean:.4f}, pure_attack={pure_attack:.4f}, partial={partial:.4f}")
    print(f"  low_attack_frac(<{label_threshold}): {low_frac:.4f}")
    print(f"  labeled_attack_with_low_frac: {attack_with_low_frac:.4f} (strategy={label_strategy})")


def main():
    parser = argparse.ArgumentParser(description="Window labeling diagnostics")
    parser.add_argument("--window_size", type=int, default=10, help="Sliding window size")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size")
    parser.add_argument("--label_strategy", type=str, default="fraction",
                        choices=["last", "any", "majority", "fraction"],
                        help="Window labeling strategy")
    parser.add_argument("--label_threshold", type=float, default=0.5,
                        help="Attack fraction threshold for fraction/majority labeling")
    parser.add_argument("--split_mode", type=str, default="recipe",
                        choices=["recipe", "day", "zone", "hybrid"], help="Split mode for train/val/test")
    parser.add_argument("--split_seed", type=int, default=42, help="Random seed for split")
    parser.add_argument("--drop_features", type=str, default="",
                        help="Comma-separated feature names to drop (e.g., bdd_residual)")
    parser.add_argument("--csv_path", type=str, default=None,
                        help="Path to dataset CSV")
    args = parser.parse_args()

    default_csv_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "output", "ids_dataset_30days.csv")
    )
    csv_path = os.path.abspath(os.path.expanduser(args.csv_path)) if args.csv_path else default_csv_path
    save_dir = "models"
    os.makedirs(save_dir, exist_ok=True)

    train_loader, val_loader, test_loader, _, _ = get_dataloaders(
        csv_path=csv_path,
        window_size=args.window_size,
        batch_size=args.batch_size,
        save_dir=save_dir,
        label_strategy=args.label_strategy,
        label_threshold=args.label_threshold,
        split_mode=args.split_mode,
        split_seed=args.split_seed,
        drop_features=args.drop_features,
        return_meta=True,
    )

    summarize_split("train", train_loader, args.label_strategy, args.label_threshold)
    summarize_split("val", val_loader, args.label_strategy, args.label_threshold)
    summarize_split("test", test_loader, args.label_strategy, args.label_threshold)


if __name__ == "__main__":
    main()
