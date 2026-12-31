from pathlib import Path
import cv2,numpy as np
from PIL import Image
from app.core.config import settings

def save_artifacts(image_path,score_map,mask,inspection_id):
 root=Path(settings.artifact_dir)/str(inspection_id); root.mkdir(parents=True,exist_ok=True)
 img=cv2.imread(str(image_path)); score=cv2.resize(score_map,(img.shape[1],img.shape[0])); m=cv2.resize(mask,(img.shape[1],img.shape[0]),interpolation=cv2.INTER_NEAREST)
 heat=cv2.applyColorMap(cv2.normalize(score,None,0,255,cv2.NORM_MINMAX).astype('uint8'),cv2.COLORMAP_JET)
 overlay=cv2.addWeighted(img,.62,heat,.38,0); sel=m>0
 if sel.any():
  red=np.zeros_like(overlay); red[...,2]=255
  overlay[sel]=(overlay[sel].astype('float32')*.45+red[sel].astype('float32')*.55).astype('uint8')
 paths={}
 for name,array in [('heatmap',heat),('mask',m*255),('overlay',overlay)]:
  p=root/f'{name}.png'; cv2.imwrite(str(p),array); paths[name]=str(p)
 return paths
