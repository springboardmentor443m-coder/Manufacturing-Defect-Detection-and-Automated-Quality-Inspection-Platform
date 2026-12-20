"""Exercise every installed MVTec model through the API using an isolated database.

Run from backend/: python -m app.category_smoke ../datasets/mvtec_anomaly_detection
"""
import json
import os
from pathlib import Path
import sys
import tempfile


def main():
    dataset=Path(sys.argv[1] if len(sys.argv)>1 else '../datasets/mvtec_anomaly_detection').resolve()
    models=Path(sys.argv[2] if len(sys.argv)>2 else 'data/models').resolve()
    with tempfile.TemporaryDirectory() as directory:
        os.environ['VISION_DATA']=directory
        os.environ.pop('DATABASE_URL',None)
        os.environ.pop('PGHOST',None)
        from fastapi.testclient import TestClient
        from . import main as service
        service.MODELS=models
        results=[]
        with TestClient(service.app) as client:
            account=client.post('/api/register',json={'name':'Category Check','email':'category@example.test','password':'TemporaryTest99!'})
            if account.status_code!=201: raise RuntimeError(account.text)
            auth={'Authorization':'Bearer '+account.json()['token']}
            listed={item['category'] for item in client.get('/api/models',headers=auth).json()}
            for category in sorted(p.name for p in dataset.iterdir() if (p/'test').is_dir()):
                if category not in listed: raise AssertionError(f'Missing registered model: {category}')
                row={'category':category,'samples':[]}
                for kind in ('good','defect'):
                    folder=dataset/category/'test'
                    options=sorted(folder.glob('good/*')) if kind=='good' else sorted(p for p in folder.glob('*/*') if p.parent.name!='good')
                    if not options: raise AssertionError(f'No {kind} sample: {category}')
                    path=options[0]
                    response=client.post('/api/inspect',headers=auth,data={'category':category},
                        files=[('files',(path.name,path.read_bytes(),'image/png'))])
                    if response.status_code!=200 or len(response.json().get('results',[]))!=1:
                        raise AssertionError(f'{category}/{kind}: {response.status_code} {response.text[:300]}')
                    item=response.json()['results'][0]
                    if item['decision'] not in ('PASS','FAIL','REVIEW') or item['category']!=category:
                        raise AssertionError(f'{category}/{kind}: invalid decision or category')
                    for defect in item['defects']:
                        weighted=.30*defect['size_score']+.25*defect['location_score']+.25*defect['type_score']+.20*defect['confidence']
                        if abs(weighted-defect['severity'])>.05 or len(defect['box'])!=4:
                            raise AssertionError(f'{category}/{kind}: invalid severity or localization')
                    for variant in ('original','marked','heatmap','segmentation'):
                        if client.get(f"/api/inspections/{item['id']}/image/{variant}",headers=auth).status_code!=200:
                            raise AssertionError(f'{category}/{kind}: missing {variant}')
                    row['samples'].append({'actual':kind,'decision':item['decision'],
                                           'detected':bool(item['defects']),'response_ms':item['inspection_response_ms']})
                results.append(row)
            history=client.get('/api/inspections',headers=auth).json()
            if len(history)!=len(results)*2: raise AssertionError('Inspection history count mismatch.')
        print(json.dumps({'categories':len(results),'saved_inspections':len(history),'results':results},indent=2))


if __name__=='__main__': main()
