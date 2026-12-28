
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "backend" / "models" / "dataset" / "train.csv"

df = pd.read_csv(CSV_PATH)

print("\n========== DEFECT PIXEL ANALYSIS ==========")

for product in ["bottle", "cable", "hazelnut", "metal_nut"]:

    product_df = df[
        (df["product"] == product) &
        (df["label"] == 1)
    ]

    percentages = []

    for _, row in product_df.iterrows():

        mask = np.array(
            Image.open(row["mask_path"]).convert("L")
        )

        defect_pixels = np.count_nonzero(mask > 0)
        total_pixels = mask.size

        percentage = (
            defect_pixels / total_pixels
        ) * 100

        percentages.append(percentage)

    print(f"\nProduct: {product}")
    print("Defective images:", len(percentages))
    print("Mean defect area (%):", round(np.mean(percentages), 4))
    print("Median defect area (%):", round(np.median(percentages), 4))
    print("Minimum defect area (%):", round(np.min(percentages), 4))
    print("Maximum defect area (%):", round(np.max(percentages), 4))

print("\nAnalysis completed!")
