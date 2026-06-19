import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import os
import json
from datetime import datetime, timezone

class FDIDataset(Dataset):
    def __init__(self, data_dict, window_size=10, label_strategy="fraction", label_threshold=0.5, return_meta=False):
        """
        data_dict: dictionary where keys are series_ids and values are dicts with keys: X, y, meta
        """
        self.window_size = window_size
        self.label_strategy = label_strategy.lower()
        self.label_threshold = label_threshold
        self.return_meta = return_meta
        self.samples = []  # stores (series_id, start_idx)
        self.data = data_dict

        self.validate_label_params()

        for sid, series in self.data.items():
            X = series["X"]
            num_steps = X.shape[0]
            if num_steps >= window_size:
                for i in range(num_steps - window_size + 1):
                    self.samples.append((sid, i))
                    
    def __len__(self):
        return len(self.samples)
        
    def validate_label_params(self):
        valid_strategies = {"last", "any", "majority", "fraction"}
        if self.label_strategy not in valid_strategies:
            raise ValueError(f"label_strategy must be one of {sorted(valid_strategies)}")
        if not (0.0 <= self.label_threshold <= 1.0):
            raise ValueError("label_threshold must be between 0 and 1")

    def label_window(self, y_window):
        if self.label_strategy == "last":
            return int(y_window[-1])
        if self.label_strategy == "any":
            return int(np.any(y_window > 0))
        attack_frac = float(np.mean(y_window))
        return int(attack_frac >= self.label_threshold)

    def __getitem__(self, idx):
        sid, start_idx = self.samples[idx]
        series = self.data[sid]
        X = series["X"]
        y = series["y"]

        X_seq = X[start_idx : start_idx + self.window_size]
        y_window = y[start_idx : start_idx + self.window_size]
        y_label = self.label_window(y_window)
        attack_frac = float(np.mean(y_window))

        X_tensor = torch.tensor(X_seq, dtype=torch.float32)
        y_tensor = torch.tensor(y_label, dtype=torch.float32).unsqueeze(-1)

        if self.return_meta:
            return X_tensor, y_tensor, sid, start_idx, attack_frac

        return X_tensor, y_tensor


def split_by_recipe(df, test_size, val_size, random_state):
    # Get recipe to type mapping
    recipe_types = df[df['recipe_id'] != 'clean'][['recipe_id', 'attack_type']].drop_duplicates()
    
    train_recipes = []
    val_recipes = []
    test_recipes = []
    
    # Stratify by attack type
    for atype in recipe_types['attack_type'].unique():
        atype_recipes = recipe_types[recipe_types['attack_type'] == atype]['recipe_id'].values
        # Ensure at least 30% in test as requested
        if len(atype_recipes) >= 2:
            tr_val, te = train_test_split(atype_recipes, test_size=test_size, random_state=random_state)
        else:
            # Fallback for very small groups
            tr_val, te = atype_recipes, []
        
        val_ratio = val_size / (1.0 - test_size)
        if len(tr_val) >= 2:
            tr, vl = train_test_split(tr_val, test_size=val_ratio, random_state=random_state)
        else:
            tr, vl = tr_val, []
            
        train_recipes.extend(tr)
        val_recipes.extend(vl)
        test_recipes.extend(te)

    # Split clean series evenly across train/val/test
    clean_sids = df[df['recipe_id'] == 'clean']['series_id'].unique()
    train_val_clean, test_clean = train_test_split(
        clean_sids, test_size=test_size, random_state=random_state
    )
    val_ratio = val_size / (1.0 - test_size)
    train_clean, val_clean = train_test_split(
        train_val_clean, test_size=val_ratio, random_state=random_state
    )

    train_sids = np.concatenate([
        df[df['recipe_id'].isin(train_recipes)]['series_id'].unique(),
        train_clean
    ])
    val_sids = np.concatenate([
        df[df['recipe_id'].isin(val_recipes)]['series_id'].unique(),
        val_clean
    ])
    test_sids = np.concatenate([
        df[df['recipe_id'].isin(test_recipes)]['series_id'].unique(),
        test_clean
    ])

    split_info = {
        "train_recipes": list(train_recipes),
        "val_recipes": list(val_recipes),
        "test_recipes": list(test_recipes),
    }
    return train_sids, val_sids, test_sids, split_info


def split_by_zone(df, random_state):
    """
    Groups recipes by (zone_id, attack_type). 
    For each (zone, objective) pair, picks 2 recipes for training and 1 for testing.
    Ensures 'Unseen Objective Variant in Known Zone' validation.
    """
    # Get recipe to (zone, objective) mapping (excluding clean)
    recipe_meta = df[df['recipe_id'] != 'clean'][['recipe_id', 'zone_id', 'attack_type']].drop_duplicates()
    
    train_recipes = []
    val_recipes = []
    test_recipes = []
    
    # Iterate through unique (zone, objective) pairs
    for (zone, obj), group in recipe_meta.groupby(['zone_id', 'attack_type']):
        z_obj_recipes = group['recipe_id'].values
        np.random.seed(random_state)
        np.random.shuffle(z_obj_recipes)
        
        if len(z_obj_recipes) >= 3:
            # Standard: 2 train, 1 test
            test_recipes.append(z_obj_recipes[0])
            train_recipes.extend(z_obj_recipes[1:3])
            # If there are leftovers (>3), put them in train
            if len(z_obj_recipes) > 3:
                train_recipes.extend(z_obj_recipes[3:])
        elif len(z_obj_recipes) == 2:
            # 1 train, 1 test
            test_recipes.append(z_obj_recipes[0])
            train_recipes.append(z_obj_recipes[1])
        else:
            # 1 recipe: must go to train
            train_recipes.append(z_obj_recipes[0])

    # For validation, we will split the TRAIN recipes into train/val by day
    # but for simplicity in this function, we'll keep val_recipes empty 
    # and let the main get_dataloaders handle the val_size.
    val_recipes = [] 

    # Split clean series evenly
    clean_sids = df[df['recipe_id'] == 'clean']['series_id'].unique()
    train_val_clean, test_clean = train_test_split(
        clean_sids, test_size=0.2, random_state=random_state
    )
    train_clean, val_clean = train_test_split(
        train_val_clean, test_size=0.1, random_state=random_state
    )

    train_sids = np.concatenate([
        df[df['recipe_id'].isin(train_recipes)]['series_id'].unique(),
        train_clean
    ])
    val_sids = np.concatenate([
        df[df['recipe_id'].isin(val_recipes)]['series_id'].unique(),
        val_clean
    ])
    test_sids = np.concatenate([
        df[df['recipe_id'].isin(test_recipes)]['series_id'].unique(),
        test_clean
    ])

    split_info = {
        "train_recipes": list(train_recipes),
        "val_recipes": list(val_recipes),
        "test_recipes": list(test_recipes),
        "mode": "objective-zone-stratified"
    }
    return train_sids, val_sids, test_sids, split_info


def split_by_day(df, test_size, val_size, random_state):
    days = df['day'].unique()
    train_val_days, test_days = train_test_split(
        days, test_size=test_size, random_state=random_state
    )
    val_ratio = val_size / (1.0 - test_size)
    train_days, val_days = train_test_split(
        train_val_days, test_size=val_ratio, random_state=random_state
    )

    train_sids = df[df['day'].isin(train_days)]['series_id'].unique()
    val_sids = df[df['day'].isin(val_days)]['series_id'].unique()
    test_sids = df[df['day'].isin(test_days)]['series_id'].unique()

    split_info = {
        "train_days": train_days,
        "val_days": val_days,
        "test_days": test_days,
    }
    return train_sids, val_sids, test_sids, split_info


def split_hybrid(df, test_size, val_size, random_state):
    """
    Gold-standard hybrid split: Zone-stratified recipes × Day-disjoint baselines.

    Train = train_recipes × train_days
    Val   = train_recipes × val_days
    Test  = test_recipes  × test_days

    Cross-combinations (train recipes on test days, test recipes on train/val
    days) are discarded to guarantee that the test set contains BOTH unseen
    recipe variants AND unseen operational conditions.
    """
    # ── Step 1: Split recipes by (zone_id, attack_type) ──
    recipe_meta = df[df['recipe_id'] != 'clean'][
        ['recipe_id', 'zone_id', 'attack_type']
    ].drop_duplicates()

    train_recipes = []
    test_recipes = []

    for (zone, obj), group in recipe_meta.groupby(['zone_id', 'attack_type']):
        z_obj_recipes = group['recipe_id'].values
        np.random.seed(random_state)
        np.random.shuffle(z_obj_recipes)

        if len(z_obj_recipes) >= 3:
            test_recipes.append(z_obj_recipes[0])
            train_recipes.extend(z_obj_recipes[1:])
        elif len(z_obj_recipes) == 2:
            test_recipes.append(z_obj_recipes[0])
            train_recipes.append(z_obj_recipes[1])
        else:
            train_recipes.append(z_obj_recipes[0])

    train_recipe_set = set(train_recipes)
    test_recipe_set = set(test_recipes)

    # ── Step 2: Split days ──
    days = df['day'].unique()
    train_val_days, test_days = train_test_split(
        days, test_size=test_size, random_state=random_state
    )
    val_ratio = val_size / (1.0 - test_size)
    train_days, val_days = train_test_split(
        train_val_days, test_size=val_ratio, random_state=random_state
    )

    train_day_set = set(train_days)
    val_day_set = set(val_days)
    test_day_set = set(test_days)

    # ── Step 3: Assign series to splits ──
    series_info = df.groupby('series_id').first()[['recipe_id', 'day']].reset_index()

    train_sids = []
    val_sids = []
    test_sids = []
    discarded = 0

    for _, row in series_info.iterrows():
        sid, rid, day = row['series_id'], row['recipe_id'], row['day']

        if rid == 'clean':
            # Clean series split purely by day
            if day in train_day_set:
                train_sids.append(sid)
            elif day in val_day_set:
                val_sids.append(sid)
            elif day in test_day_set:
                test_sids.append(sid)
        elif rid in train_recipe_set:
            if day in train_day_set:
                train_sids.append(sid)
            elif day in val_day_set:
                val_sids.append(sid)
            else:
                discarded += 1  # train recipe on test day → discard
        elif rid in test_recipe_set:
            if day in test_day_set:
                test_sids.append(sid)
            else:
                discarded += 1  # test recipe on train/val day → discard

    print(f"Hybrid split: discarded {discarded} cross-combination series")

    split_info = {
        "train_recipes": list(train_recipes),
        "test_recipes": list(test_recipes),
        "train_days": sorted(train_day_set),
        "val_days": sorted(val_day_set),
        "test_days": sorted(test_day_set),
        "discarded_series": discarded,
        "mode": "hybrid-zone-day",
    }

    return np.array(train_sids), np.array(val_sids), np.array(test_sids), split_info


def get_dataloaders(
    csv_path,
    window_size=10,
    batch_size=256,
    test_size=0.15,
    val_size=0.15,
    save_dir="models",
    label_strategy="fraction",
    label_threshold=0.5,
    split_mode="recipe",
    split_seed=42,
    drop_features=None,
    return_meta=False,
):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Identify feature columns
    exclude_cols = ['day', 'step', 'series_id', 'recipe_id', 'zone_id', 'attack_type', 'label']
    if isinstance(drop_features, str):
        drop_features = [f.strip() for f in drop_features.split(",") if f.strip()]
    else:
        drop_features = [f.strip() for f in (drop_features or []) if f.strip()]
    drop_set = set(drop_features)
    missing_drops = sorted([f for f in drop_set if f not in df.columns])
    if missing_drops:
        print(f"Warning: drop_features not found in CSV: {missing_drops}")
    feature_cols = [c for c in df.columns if c not in exclude_cols and c not in drop_set]
    
    print(f"Using {len(feature_cols)} features including BDD and load_pct.")
    print_leakage_risk(feature_cols, split_mode, label_strategy, drop_set)
    
    # Split series into train/val/test
    split_mode = split_mode.lower()
    if split_mode == "recipe":
        train_sids, val_sids, test_sids, split_info = split_by_recipe(
            df, test_size, val_size, random_state=split_seed
        )
        print(
            f"Recipe split: {len(split_info['train_recipes'])} train, "
            f"{len(split_info['val_recipes'])} val, {len(split_info['test_recipes'])} test"
        )
    elif split_mode == "day":
        train_sids, val_sids, test_sids, split_info = split_by_day(
            df, test_size, val_size, random_state=split_seed
        )
        print(
            f"Day split: {len(split_info['train_days'])} train, "
            f"{len(split_info['val_days'])} val, {len(split_info['test_days'])} test"
        )
    elif split_mode == "zone":
        train_sids_all, _, test_sids, split_info = split_by_zone(
            df, random_state=split_seed
        )
        # Redistribute train_sids_all into train and val based on val_size
        train_sids, val_sids = train_test_split(
            train_sids_all, test_size=val_size, random_state=split_seed
        )
        print(
            f"Zone split: {len(split_info['train_recipes'])} train recipes, "
            f"{len(split_info['test_recipes'])} test recipes"
        )
    elif split_mode == "hybrid":
        train_sids, val_sids, test_sids, split_info = split_hybrid(
            df, test_size, val_size, random_state=split_seed
        )
        print(
            f"Hybrid split: {len(split_info['train_recipes'])} train recipes × "
            f"{len(split_info['train_days'])} train days, "
            f"{len(split_info['test_recipes'])} test recipes × "
            f"{len(split_info['test_days'])} test days"
        )
    else:
        raise ValueError("split_mode must be 'recipe', 'day', 'zone', or 'hybrid'")
    
    print(f"Series split: {len(train_sids)} train, {len(val_sids)} val, {len(test_sids)} test")
    print(f"Labeling: strategy={label_strategy}, threshold={label_threshold}")
    if drop_features:
        print(f"Dropped features: {drop_features}")
    
    # Fit scaler on training data only
    train_df = df[df['series_id'].isin(train_sids)]
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols])
    
    # Save the scaler for inference later
    os.makedirs(save_dir, exist_ok=True)
    with open(f"{save_dir}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    
    # Process each series into a dict
    series_meta = {}
    train_dict, val_dict, test_dict = {}, {}, {}
    train_set = set(train_sids)
    val_set = set(val_sids)
    test_set = set(test_sids)

    for sid, s_df in df.groupby("series_id"):
        s_df = s_df.sort_values(by="step")
        y_full = s_df["label"].values
        attack_indices = np.where(y_full == 1)[0]
        if attack_indices.size:
            attack_onset = int(attack_indices[0])
            attack_end = int(attack_indices[-1])
        else:
            attack_onset = None
            attack_end = None
            
        series_meta[sid] = {
            "recipe_id": s_df["recipe_id"].iloc[0],
            "attack_type": s_df["attack_type"].iloc[0],
            "day": int(s_df["day"].iloc[0]),
            "length": int(len(y_full)),
            "attack_onset": attack_onset,
            "attack_end": attack_end,
        }

        # Data extraction
        X = scaler.transform(s_df[feature_cols])
        entry = {"X": X, "y": y_full, "meta": series_meta[sid]}
        
        if sid in train_set:
            train_dict[sid] = entry
        elif sid in val_set:
            val_dict[sid] = entry
        elif sid in test_set:
            test_dict[sid] = entry
    
    # Create PyTorch datasets
    train_ds = FDIDataset(
        train_dict,
        window_size,
        label_strategy=label_strategy,
        label_threshold=label_threshold,
        return_meta=return_meta,
    )
    val_ds = FDIDataset(
        val_dict,
        window_size,
        label_strategy=label_strategy,
        label_threshold=label_threshold,
        return_meta=return_meta,
    )
    test_ds = FDIDataset(
        test_dict,
        window_size,
        label_strategy=label_strategy,
        label_threshold=label_threshold,
        return_meta=return_meta,
    )
    
    print(f"Windowed samples: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    
    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    data_info = {
        "feature_cols": feature_cols,
        "split_mode": split_mode,
        "split_seed": split_seed,
        "label_strategy": label_strategy,
        "label_threshold": label_threshold,
        "drop_features": drop_features,
        "split_info": split_info,
        "series_meta": series_meta,
    }

    split_manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "csv_path": os.path.abspath(os.path.expanduser(csv_path)),
        "split_mode": split_mode,
        "split_seed": split_seed,
        "window_size": window_size,
        "label_strategy": label_strategy,
        "label_threshold": label_threshold,
        "drop_features": drop_features,
        "feature_cols": feature_cols,
        "train_series_ids": sorted([str(x) for x in train_sids]),
        "val_series_ids": sorted([str(x) for x in val_sids]),
        "test_series_ids": sorted([str(x) for x in test_sids]),
        "split_info": json_safe(split_info),
        "counts": {
            "train_series": int(len(train_sids)),
            "val_series": int(len(val_sids)),
            "test_series": int(len(test_sids)),
            "train_windows": int(len(train_ds)),
            "val_windows": int(len(val_ds)),
            "test_windows": int(len(test_ds)),
        },
    }
    with open(os.path.join(save_dir, "split_manifest.json"), "w") as f:
        json.dump(split_manifest, f, indent=2)
    print(f"Split manifest saved to {os.path.join(save_dir, 'split_manifest.json')}")

    return train_loader, val_loader, test_loader, len(feature_cols), data_info


def print_leakage_risk(feature_cols, split_mode, label_strategy, drop_set):
    risks = []
    if "bdd_residual" in feature_cols and "bdd_residual" not in drop_set:
        risks.append("bdd_residual is present; drop it or ensure dataset was generated with bdd_mode=true_state")
    if split_mode.lower() == "recipe":
        risks.append("recipe split can share day/baseline conditions across splits")
    if label_strategy.lower() in {"last", "any"}:
        risks.append(f"label_strategy={label_strategy} can amplify boundary/ramp leakage")

    if len(risks) >= 2:
        level = "HIGH"
    elif risks:
        level = "MEDIUM"
    else:
        level = "LOW"

    print(f"Leakage risk: {level}")
    for risk in risks:
        print(f"  - {risk}")
    if risks:
        print("  Recommended: --drop_features bdd_residual --split_mode hybrid --label_strategy fraction")


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [json_safe(v) for v in list(value)]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value
