import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from skimage.measure import label as cc_label, regionprops

def safe_auc(y_true, scores):
    y_true=np.asarray(y_true).ravel(); scores=np.asarray(scores).ravel()
    return float(roc_auc_score(y_true,scores)) if len(np.unique(y_true))==2 else float("nan")

def compute_metrics(image_labels, image_scores, masks, anomaly_maps, threshold=0.5):
    image_labels=np.asarray(image_labels).astype(int)
    image_scores=np.asarray(image_scores)
    masks=np.asarray(masks).astype(bool)
    maps=np.asarray(anomaly_maps)
    pred=maps>=threshold
    intersection=(pred&masks).sum()
    dice=(2*intersection)/(pred.sum()+masks.sum()+1e-8)
    iou=intersection/((pred|masks).sum()+1e-8)
    return {
        "image_auroc":safe_auc(image_labels,image_scores),
        "image_average_precision":float(average_precision_score(image_labels,image_scores)) if len(np.unique(image_labels))==2 else float("nan"),
        "pixel_auroc":safe_auc(masks,maps),
        "pixel_average_precision":float(average_precision_score(masks.ravel(),maps.ravel())) if len(np.unique(masks))==2 else float("nan"),
        "dice_at_threshold":float(dice),"iou_at_threshold":float(iou),
        "normal_false_alarm_rate":float(np.mean((image_scores[image_labels==0]>0))) if np.any(image_labels==0) else float("nan")
    }

def components(mask):
    lab=cc_label(mask.astype(bool))
    return [{"area":int(r.area),"bbox":[int(v) for v in r.bbox]} for r in regionprops(lab)]
