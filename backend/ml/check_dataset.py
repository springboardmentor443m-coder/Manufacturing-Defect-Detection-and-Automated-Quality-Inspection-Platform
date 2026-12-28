
from pathlib import Path
import pandas as pd
from PIL import Image
import numpy as np

DATASET_DIR = Path("backend/models/dataset")

for filename in ["train.csv", "validation.csv"]:
    df = pd.read_csv(DATASET_DIR / filename)

    print(f"\n========== {filename} ==========")

    for _, row in df.iterrows():
        image = Image.open(row["image_path"]).convert("RGB")

        if row["label"] == 0:
            if row["mask_path"] and not pd.isna(row["mask_path"]):
                raise ValueError("Normal image unexpectedly has a mask path.")
        else:
            mask_path = Path(row["mask_path"])

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            mask = np.array(Image.open(mask_path).convert("L"))

            if mask.max() == 0:
                raise ValueError(f"Empty defect mask: {mask_path}")

    print("Images checked:", len(df))
    print("Normal images:", (df["label"] == 0).sum())
    print("Defective images:", (df["label"] == 1).sum())

print("\nAll dataset and mask checks passed!")
