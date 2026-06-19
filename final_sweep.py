import argparse
import json
import os
import subprocess
from pathlib import Path

def sweep():
    parser = argparse.ArgumentParser(description="Final sweep for FDI pipeline")
    parser.add_argument("--dataset", type=str, default="output/ids_dataset_30days.csv")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--drop_features", type=str, default="bdd_residual,load_pct")
    args = parser.parse_args()

    kb_path = Path("artifacts/attack_knowledge.json")
    print(f"Reading {kb_path}...")
    with open(kb_path) as f:
        data = json.load(f)
    
    attacks = data.get("attacks", [])
    filtered_attacks = []
    zone_counts = {}

    # Pruning Logic: Balanced per (Zone, Objective)
    for a in attacks:
        zid = a.get("zone_id")
        obj = a.get("objective", "unknown")
        key = (zid, obj)
        zone_counts[key] = zone_counts.get(key, 0) + 1
        
        limit = 2 if zid in [9, 10, 11, 12] else 3
        if zone_counts[key] <= limit:
            filtered_attacks.append(a)
    
    data["attacks"] = filtered_attacks
    with open(kb_path, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"Knowledge Base balanced: {len(filtered_attacks)} recipes remaining.")

    # Step 2: Generate Dataset (Skip if already exists)
    dataset_path = args.dataset
    if not os.path.exists(dataset_path):
        print(f"\n>>> Generating Dataset ({dataset_path})...")
        subprocess.run(["python3", "data/dataset_generator.py", "--days", "30", "--onsets", "5", "--output", dataset_path], check=True)
    else:
        print(f"\n>>> Dataset {dataset_path} found. Skipping generation.")

    # Step 3: Train LSTM
    print("\n>>> Training LSTM (Zone-Stratified)...")
    subprocess.run([
        "python3", "lstm_pipeline/train.py", 
        "--split_mode", "hybrid", 
        "--csv_path", dataset_path,
        "--epochs", str(args.epochs), 
        "--batch_size", str(args.batch_size),
        "--patience", str(args.patience),
        "--drop_features", args.drop_features
    ], check=True)

    # Step 4: Evaluate
    print("\n>>> Evaluating...")
    subprocess.run([
        "python3", "lstm_pipeline/evaluate.py", 
        "--split_mode", "hybrid",
        "--csv_path", dataset_path,
        "--drop_features", args.drop_features
    ], check=True)

    # Step 5: Plot
    print("\n>>> Plotting...")
    subprocess.run(["python3", "lstm_pipeline/plot_results.py"], check=True)

    print("\nALL DONE. Your results and plots are ready in artifacts/ and output/.")

if __name__ == "__main__":
    sweep()
