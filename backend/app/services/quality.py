import cv2, numpy as np


def mask_confidence(score_map, threshold=.5):
    """Confidence proxy for a probability map: mean probability inside the mask."""
    arr = np.asarray(score_map, dtype='float32')
    selected = arr >= float(threshold)
    if not selected.any():
        return 0.0
    return float(np.clip(arr[selected].mean() * 100.0, 0.0, 100.0))


def anomaly_confidence(score, threshold):
    """Confidence proxy for PatchCore distances relative to the operating threshold.

    This is a heuristic routing score, not a calibrated probability.
    """
    threshold = float(threshold)
    if threshold <= 0:
        return 50.0
    ratio = float(score) / threshold
    return float(np.clip(50.0 + 300.0 * (ratio - 1.0), 0.0, 100.0))


def assess_mask(raw_mask,location_score=50,type_score=50,confidence_score=50):
    raw=(np.asarray(raw_mask)>0).astype('uint8'); h,w=raw.shape
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(raw,8)
    # Exclude tiny isolated threshold speckles (e.g. feature-map border artifacts)
    # so they do not inflate defect area or severity. Size is relative to image.
    min_area=max(4,int(round(h*w*0.001)))
    mask=np.zeros_like(raw); regions=[]
    for i in range(1,n):
      x,y,bw,bh,a=stats[i]
      if a>=min_area:
        mask[labels==i]=1
        regions.append({'x':int(x),'y':int(y),'width':int(bw),'height':int(bh),'area_pixels':int(a)})
    area=int(mask.sum()); pct=100*area/(h*w)
    size_score=min(100,pct*10); severity_score=.30*size_score+.25*location_score+.25*type_score+.20*confidence_score
    severity='critical' if severity_score>=80 else 'high' if severity_score>=60 else 'medium' if severity_score>=40 else 'low'
    if pct==0: decision='pass'
    elif confidence_score<70: decision='manual_review'
    elif severity_score>=80: decision='reject'
    elif severity_score>=60: decision='rework'
    else: decision='review'
    return mask,pct,severity_score,severity,decision,regions

def assess(score_map,threshold=.5,location_score=50,type_score=50,confidence_score=None):
    arr=np.asarray(score_map,dtype='float32')
    mask=(arr>=threshold).astype('uint8')
    if confidence_score is None:
        confidence_score=mask_confidence(arr,threshold)
    return assess_mask(mask,location_score,type_score,confidence_score)
