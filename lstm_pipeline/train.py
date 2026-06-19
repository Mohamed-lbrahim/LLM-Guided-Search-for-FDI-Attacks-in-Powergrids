import argparse
import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from .dataset import get_dataloaders
    from .model import FDIModel
except ImportError:
    from dataset import get_dataloaders
    from model import FDIModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train():
    parser = argparse.ArgumentParser(description="Train LSTM for FDI detection")
    parser.add_argument("--window_size", type=int, default=10, help="Sliding window size (1 step = 15 mins)")
    parser.add_argument("--batch_size", type=int, default=256, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="L2 weight decay")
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
    parser.add_argument("--seed", type=int, default=42, help="Random seed for training")
    parser.add_argument("--csv_path", type=str, default=None,
                        help="Path to dataset CSV")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    default_csv_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "output", "ids_dataset_30days.csv")
    )
    csv_path = os.path.abspath(os.path.expanduser(args.csv_path)) if args.csv_path else default_csv_path
    save_dir = "models"
    os.makedirs(save_dir, exist_ok=True)
    
    # Hyperparameters
    window_size = args.window_size
    batch_size = args.batch_size
    num_epochs = args.epochs
    learning_rate = args.lr
    patience = args.patience
    
    train_loader, val_loader, test_loader, num_features, data_info = get_dataloaders(
        csv_path=csv_path, 
        window_size=window_size, 
        batch_size=batch_size, 
        save_dir=save_dir,
        label_strategy=args.label_strategy,
        label_threshold=args.label_threshold,
        split_mode=args.split_mode,
        split_seed=args.split_seed,
        test_size=args.test_size,
        val_size=args.val_size,
        drop_features=args.drop_features,
    )
    
    model = FDIModel(input_size=num_features).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=args.weight_decay)
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    history = []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })
        train_config = {
            "csv_path": csv_path,
            "window_size": window_size,
            "batch_size": batch_size,
            "epochs": num_epochs,
            "learning_rate": learning_rate,
            "weight_decay": args.weight_decay,
            "label_strategy": args.label_strategy,
            "label_threshold": args.label_threshold,
            "split_mode": args.split_mode,
            "split_seed": args.split_seed,
            "drop_features": data_info.get("drop_features", []),
            "feature_cols": data_info.get("feature_cols", []),
            "num_features": num_features,
        }
        with open(os.path.join(save_dir, "train_config.json"), "w") as f:
            json.dump(train_config, f, indent=2)

        history_path = os.path.join(save_dir, "training_history.csv")
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
            writer.writeheader()
            writer.writerows(history)

        print(f"Training config saved to {os.path.join(save_dir, 'train_config.json')}")
        print(f"Training history saved to {history_path}")

        # Early stopping and checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best_lstm.pth"))
            print("  -> Model saved!")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

if __name__ == "__main__":
    train()
