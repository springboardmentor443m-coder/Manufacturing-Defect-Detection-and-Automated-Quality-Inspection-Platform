from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from .dataset import discover_samples

def create_manifests(data_root, category, output_dir, seed=42):
    """
    Custom supervised protocol:
    - official train/good: 85% train, 15% validation
    - official test defect samples: 60% train, 20% validation, 20% held-out test
    - official test/good: held-out test only
    Defect masks must exist for every defect image.
    """
    all_df = discover_samples(data_root, category)
    if all_df.empty:
        raise FileNotFoundError(f"No images found for category '{category}' under {data_root}")
    good_train = all_df[(all_df.official_split == "train") & (all_df.label == 0)].copy()
    good_test = all_df[(all_df.official_split == "test") & (all_df.label == 0)].copy()
    defects = all_df[(all_df.official_split == "test") & (all_df.label == 1)].copy()
    if len(defects) == 0:
        raise ValueError("No defect images found in test/<defect_type>.")
    missing = defects[defects.mask_path == ""]
    if len(missing):
        raise FileNotFoundError(f"{len(missing)} defect images have no matching ground-truth mask.")

    good_tr, good_val = train_test_split(good_train, test_size=0.15, random_state=seed)
    defect_tr, defect_tmp = train_test_split(defects, test_size=0.40, random_state=seed, stratify=defects.defect_type)
    defect_val, defect_test = train_test_split(defect_tmp, test_size=0.50, random_state=seed, stratify=defect_tmp.defect_type)

    train_df = pd.concat([good_tr, defect_tr]).sample(frac=1, random_state=seed)
    val_df = pd.concat([good_val, defect_val]).sample(frac=1, random_state=seed)
    test_df = pd.concat([good_test, defect_test]).sample(frac=1, random_state=seed)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        df.to_csv(out / f"{category}_{name}.csv", index=False)
    return train_df, val_df, test_df
