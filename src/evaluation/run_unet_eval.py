from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from src.data.dataset import MVTecManifestDataset
from src.models.unet import UNet
from src.evaluation.metrics import compute_metrics

def evaluate_unet(test_csv, checkpoint="artifacts/unet_best.pt", batch_size=8, threshold=0.5):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=torch.load(checkpoint,map_location=device,weights_only=False)
    ds=MVTecManifestDataset(pd.read_csv(test_csv),ckpt.get("image_size",256),False)
    dl=DataLoader(ds,batch_size=batch_size,shuffle=False)
    model=UNet().to(device); model.load_state_dict(ckpt["model_state"]); model.eval()
    labels=[]; scores=[]; masks=[]; maps=[]
    with torch.no_grad():
        for b in dl:
            x=b["image"].to(device); logits=model(x); p=torch.sigmoid(logits)[:,0].cpu().numpy()
            labels.extend(b["label"].numpy().tolist())
            scores.extend(p.reshape(len(p),-1).max(1).tolist())
            masks.extend(b["mask"][:,0].numpy())
            maps.extend(p)
    return compute_metrics(labels,scores,np.asarray(masks),np.asarray(maps),threshold)
