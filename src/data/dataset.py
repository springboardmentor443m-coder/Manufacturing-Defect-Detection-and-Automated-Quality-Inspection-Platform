from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

def discover_samples(data_root, category):
    """Return rows for official train/good and test images with paired masks."""
    base = Path(data_root) / category
    rows = []
    for p in sorted((base / "train" / "good").glob("*")):
        if p.suffix.lower() in IMAGE_EXTS:
            rows.append({"image_path": str(p), "mask_path": "", "label": 0,
                         "defect_type": "good", "official_split": "train"})
    for defect_dir in sorted((base / "test").iterdir()):
        if not defect_dir.is_dir():
            continue
        defect = defect_dir.name
        for p in sorted(defect_dir.glob("*")):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            mask = ""
            if defect != "good":
                candidate = base / "ground_truth" / defect / f"{p.stem}_mask.png"
                if candidate.exists():
                    mask = str(candidate)
            rows.append({"image_path": str(p), "mask_path": mask,
                         "label": int(defect != "good"), "defect_type": defect,
                         "official_split": "test"})
    return pd.DataFrame(rows)

class MVTecManifestDataset(Dataset):
    def __init__(self, manifest, image_size=256, augment=False):
        self.df = manifest.reset_index(drop=True)
        self.image_size = int(image_size)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row.image_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR)
        if row.mask_path and Path(row.mask_path).exists():
            mask = Image.open(row.mask_path).convert("L").resize(
                (self.image_size, self.image_size), Image.Resampling.NEAREST)
        else:
            import numpy as np
            mask = Image.fromarray(np.zeros((self.image_size, self.image_size), dtype="uint8"))
        if self.augment and torch.rand(()) < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        if self.augment and torch.rand(()) < 0.5:
            image, mask = TF.vflip(image), TF.vflip(mask)
        x = TF.to_tensor(image)
        x = TF.normalize(x, mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
        y = (TF.to_tensor(mask) > 0.5).float()
        return {"image": x, "mask": y, "label": torch.tensor(float(row.label)),
                "image_path": row.image_path, "defect_type": row.defect_type}
