from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from .unet import UNet, dice_loss
from src.data.dataset import MVTecManifestDataset

def train_unet(train_csv, val_csv, image_size=256, batch_size=8, epochs=15,
               lr=3e-4, num_workers=0, artifact_dir="artifacts", device="auto"):
    device = torch.device("cuda" if device=="auto" and torch.cuda.is_available()
                          else "cpu" if device=="auto" else device)
    import pandas as pd
    train_ds=MVTecManifestDataset(pd.read_csv(train_csv),image_size,augment=True)
    val_ds=MVTecManifestDataset(pd.read_csv(val_csv),image_size,augment=False)
    train_dl=DataLoader(train_ds,batch_size=batch_size,shuffle=True,num_workers=num_workers)
    val_dl=DataLoader(val_ds,batch_size=batch_size,shuffle=False,num_workers=num_workers)
    model=UNet().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr)
    bce=nn.BCEWithLogitsLoss()
    best=float("inf"); Path(artifact_dir).mkdir(parents=True,exist_ok=True)
    history=[]
    for epoch in range(epochs):
        model.train(); train_loss=0
        for batch in tqdm(train_dl,desc=f"Epoch {epoch+1}/{epochs}"):
            x=batch["image"].to(device); y=batch["mask"].to(device)
            optimizer.zero_grad(); logits=model(x)
            loss=bce(logits,y)+dice_loss(logits,y)
            loss.backward(); optimizer.step(); train_loss+=loss.item()
        model.eval(); val_loss=0
        with torch.no_grad():
            for batch in val_dl:
                x=batch["image"].to(device); y=batch["mask"].to(device)
                val_loss+=(bce(model(x),y)+dice_loss(model(x),y)).item()
        train_loss/=max(1,len(train_dl)); val_loss/=max(1,len(val_dl))
        history.append({"epoch":epoch+1,"train_loss":train_loss,"val_loss":val_loss})
        print(f"epoch={epoch+1} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss<best:
            best=val_loss
            torch.save({"model_state":model.state_dict(),"image_size":image_size},Path(artifact_dir)/"unet_best.pt")
    return history
