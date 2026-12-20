import argparse, json, time, datetime as dt
from pathlib import Path
import joblib
from .db import db,init,run
from .model import train_category,evaluate,valid_name,train_defect_classifier
def main():
    p=argparse.ArgumentParser(description='Train and evaluate a category from the extracted MVTec AD data.')
    p.add_argument('dataset',type=Path,help='MVTec AD root directory')
    p.add_argument('category',help='Category directory, e.g. metal_nut')
    p.add_argument('--models',type=Path,default=Path('data/models'))
    p.add_argument('--feature-version',type=int,choices=(1,2,3),default=1,help='Patch feature representation for new anomaly training.')
    p.add_argument('--patch-size',type=int,choices=(8,16),default=16,help='Patch side length for new anomaly training.')
    p.add_argument('--no-register',action='store_true',help='Skip database registry writes; use a separate --models directory for experiments.')
    p.add_argument('--evaluate-only',action='store_true')
    p.add_argument('--classifier-only',action='store_true',help='Fit a labeled image-level classifier with a held-out validation split.')
    a=p.parse_args()
    if a.evaluate_only and a.classifier_only: p.error('Choose only one of --evaluate-only and --classifier-only.')
    category=valid_name(a.category)
    source=a.dataset/category
    metadata_path=a.models/(category+'.json')
    previous=json.loads(metadata_path.read_text(encoding='utf-8')) if (a.evaluate_only or a.classifier_only) and metadata_path.exists() else {}
    if a.classifier_only:
        if not previous: raise ValueError('Evaluate the anomaly model before training the classifier.')
        model=joblib.load(a.models/(category+'.joblib'))
        started=time.perf_counter()
        classification=train_defect_classifier(source,model)
        if classification['status']=='evaluated':
            destination=a.models/(category+'.joblib')
            temporary=destination.with_suffix('.joblib.tmp')
            joblib.dump(model,temporary)
            temporary.replace(destination)
        metadata=dict(previous)
        metadata.update({'category':category,'method':model['method'],'training_images':model['training_images'],
                         'classification':classification,'classifier_training_seconds':round(time.perf_counter()-started,2),
                         'classification_evaluated_at':dt.datetime.now(dt.timezone.utc).isoformat()})
    else:
        started=time.perf_counter()
        model=joblib.load(a.models/(category+'.joblib')) if a.evaluate_only else train_category(source,a.models,category,a.feature_version,a.patch_size)
        training_seconds=None if a.evaluate_only else round(time.perf_counter()-started,2)
        evaluated=time.perf_counter()
        metrics=evaluate(source,model)
        metrics['evaluation_seconds']=round(time.perf_counter()-evaluated,2)
        metadata={
            'category':category,'method':model['method'],'feature_version':model.get('feature_version',1),'patch_size':model.get('patch_size',16),'training_images':model['training_images'],
            'trained_at':previous.get('trained_at') if a.evaluate_only else dt.datetime.now(dt.timezone.utc).isoformat(),
            'training_seconds':previous.get('training_seconds') if a.evaluate_only else training_seconds,
            'evaluated_at':dt.datetime.now(dt.timezone.utc).isoformat(),
            'evaluation_dataset':f'{a.dataset.name} independent test split',
            'metrics':metrics,
        }
        if a.evaluate_only:
            for key in ('classification','classifier_training_seconds','classification_evaluated_at'):
                if key in previous: metadata[key]=previous[key]
    metadata_path.parent.mkdir(parents=True,exist_ok=True)
    temporary=metadata_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    temporary.replace(metadata_path)
    if not a.no_register:
        init()
        with db() as conn:
            run(conn,'INSERT INTO model_registry (category,metadata,updated_at) VALUES (?,?,?) ON CONFLICT(category) DO UPDATE SET metadata=excluded.metadata, updated_at=excluded.updated_at',
                (category,json.dumps(metadata),metadata.get('classification_evaluated_at') or metadata['evaluated_at']))
    print(json.dumps(metadata,indent=2))
if __name__=='__main__': main()
