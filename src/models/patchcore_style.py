"""
PatchCore-style memory-bank anomaly detector.
Uses pretrained ResNet18 intermediate feature maps, spatial patch embeddings,
a normal-only memory bank, and nearest-neighbour distances.
This is an educational baseline, not the official Anomalib PatchCore implementation.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader
from src.data.dataset import MVTecManifestDataset

class PatchCoreStyle:
    def __init__(self, device="auto", bank_size=12000, image_size=256):
        self.device=torch.device("cuda" if device=="auto" and torch.cuda.is_available()
                                 else "cpu" if device=="auto" else device)
        weights=ResNet18_Weights.DEFAULT
        net=resnet18(weights=weights)
        self.backbone=torch.nn.Sequential(*list(net.children())[:-3]).to(self.device).eval()
        for p in self.backbone.parameters(): p.requires_grad=False
        self.bank_size=bank_size; self.image_size=image_size; self.nn=None
    @torch.no_grad()
    def _features(self,x):
        f=self.backbone(x)
        # Flatten spatial feature vectors into patch descriptors.
        return f.permute(0,2,3,1).reshape(-1,f.shape[1]).cpu().numpy()
    def fit(self, normal_csv, batch_size=8, num_workers=0):
        import pandas as pd
        df=pd.read_csv(normal_csv)
        df=df[df.label==0]
        ds=MVTecManifestDataset(df,self.image_size,False)
        dl=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=num_workers)
        chunks=[]
        for b in dl: chunks.append(self._features(b["image"].to(self.device)))
        feats=np.concatenate(chunks,axis=0)
        rng=np.random.default_rng(42)
        if len(feats)>self.bank_size:
            feats=feats[rng.choice(len(feats),self.bank_size,replace=False)]
        self.memory_bank=feats.astype("float32")
        self.nn=NearestNeighbors(n_neighbors=1,algorithm="auto").fit(self.memory_bank)
        return self
    @torch.no_grad()
    def predict(self, image_tensor):
        f=self.backbone(image_tensor.to(self.device))
        b,c,h,w=f.shape
        patches=f.permute(0,2,3,1).reshape(-1,c).cpu().numpy()
        distances,_=self.nn.kneighbors(patches)
        maps=distances.reshape(b,1,h,w)
        maps=torch.tensor(maps,dtype=torch.float32,device=self.device)
        maps=F.interpolate(maps,size=(self.image_size,self.image_size),mode="bilinear",align_corners=False)
        return maps[:,0].cpu().numpy()
    def save(self,path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,memory_bank=self.memory_bank,image_size=self.image_size,bank_size=self.bank_size)
    def load(self,path):
        data=np.load(path); self.memory_bank=data["memory_bank"]
        self.nn=NearestNeighbors(n_neighbors=1).fit(self.memory_bank)
        return self
