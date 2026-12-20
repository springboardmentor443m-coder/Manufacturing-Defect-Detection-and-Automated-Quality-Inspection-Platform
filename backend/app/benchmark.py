"""Compare a lightweight Isolation Forest patch baseline without changing deployed models.

Usage: python -m app.benchmark ../datasets/mvtec_anomaly_detection metal_nut
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, confusion_matrix

from .model import load_image, patches, paths, preprocess, valid_name


def benchmark(source: Path):
    normal=paths(source/'train'/'good')
    if len(normal)<5: raise ValueError('At least five normal training images are required.')
    rng=np.random.default_rng(42)
    if len(normal)>180: normal=[normal[i] for i in sorted(rng.choice(len(normal),180,replace=False))]
    split=max(3,int(len(normal)*.8))
    started=time.perf_counter()
    features=[patches(preprocess(load_image(path.read_bytes()))) for path in normal]
    bank=np.concatenate(features[:split])
    mean=bank.mean(axis=0)
    scale=np.maximum(bank.std(axis=0),.025)
    forest=IsolationForest(n_estimators=100,max_samples=256,n_jobs=1,random_state=42)
    forest.fit((bank-mean)/scale)
    def score(feature):
        return float((-forest.score_samples((feature-mean)/scale)).max())
    threshold=float(np.quantile([score(f) for f in features[split:]],.95))
    training_seconds=round(time.perf_counter()-started,2)
    truth=[];predicted=[];scores=[];times=[]
    for path in paths(source/'test'):
        started=time.perf_counter()
        value=score(patches(preprocess(load_image(path.read_bytes()))))
        times.append((time.perf_counter()-started)*1000)
        truth.append(int(path.parent.name!='good'))
        predicted.append(int(value>threshold))
        scores.append(value)
    tn,fp,fn,tp=confusion_matrix(truth,predicted,labels=[0,1]).ravel()
    return {'method':'patch-isolation-forest','training_images':len(normal),'test_images':len(truth),
            'threshold_calibration':'95th percentile of held-out normal image maxima',
            'accuracy':float(accuracy_score(truth,predicted)),'f1':float(f1_score(truth,predicted,zero_division=0)),
            'image_average_precision':float(average_precision_score(truth,scores)),
            'confusion_matrix':{'true_negative':int(tn),'false_positive':int(fp),'false_negative':int(fn),'true_positive':int(tp)},
            'mean_processing_ms':float(np.mean(times)),'training_seconds':training_seconds}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('category',type=valid_name)
    args=parser.parse_args()
    print(json.dumps({'category':args.category,**benchmark(args.dataset/args.category)},indent=2))


if __name__=='__main__': main()
