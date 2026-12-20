"""Run: python -m unittest discover -s tests -v (from backend)."""
import os,tempfile,unittest,io,json,contextlib
from pathlib import Path
from unittest.mock import patch
from PIL import Image
temp=tempfile.TemporaryDirectory()
os.environ['VISION_DATA']=temp.name
os.environ.pop('DATABASE_URL',None)
os.environ['SUPERVISOR_EMAIL']='supervisor@example.test'
os.environ['SUPERVISOR_PASSWORD']='SupervisorTest99!'
from fastapi.testclient import TestClient
from app.main import app
from app.model import demo_image,jpeg,fit_images,analyze,load_image,train_category,evaluate,train_defect_classifier
from app.train import main as train_main
from app.db import db,run

class SystemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx=TestClient(app)
        cls.client=cls.ctx.__enter__()
        def create(name):
            r=cls.client.post('/api/register',json={'name':name,'email':name+'@example.test','password':'EngineerTest99!'})
            assert r.status_code==201,r.text
            assert r.json()['user']['role']=='engineer'
            return {'Authorization':'Bearer '+r.json()['token']}
        cls.a=create('engineerA');cls.b=create('engineerB')
        response=cls.client.post('/api/login',json={'email':'supervisor@example.test','password':'SupervisorTest99!'})
        assert response.status_code==200
        cls.sup={'Authorization':'Bearer '+response.json()['token']}
    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None,None,None)
        temp.cleanup()
    def test_auth_permissions(self):
        c=self.client
        self.assertEqual(c.get('/api/inspections').status_code,401)
        self.assertEqual(c.get('/api/users',headers=self.a).status_code,403)
        self.assertEqual(c.get('/api/users',headers=self.sup).status_code,200)
        self.assertEqual(c.get('/api/audit',headers=self.a).status_code,403)
        self.assertEqual(c.post('/api/register',json={'name':'Engineer A','email':'engineerA@example.test','password':'EngineerTest99!'}).status_code,409)
        self.assertEqual(c.post('/api/login',json={'email':'engineera@example.test','password':'bad'}).status_code,401)
        for _ in range(4):
            self.assertEqual(c.post('/api/login',json={'email':'engineera@example.test','password':'bad'}).status_code,401)
        self.assertEqual(c.post('/api/login',json={'email':'engineera@example.test','password':'bad'}).status_code,429)
        other=next(u for u in c.get('/api/users',headers=self.sup).json() if u['email']=='engineerb@example.test')
        self.assertEqual(c.patch('/api/users/'+other['id'],headers=self.sup,json={'role':'supervisor'}).status_code,200)
        self.assertEqual(c.patch('/api/users/'+other['id'],headers=self.sup,json={'role':'engineer'}).status_code,200)
        self.assertTrue(any(e['action']=='role_changed' and e['target_id']==other['id'] for e in c.get('/api/audit',headers=self.sup).json()))
    def test_demo_pipeline(self):
        c=self.client
        r=c.post('/api/demo/good',headers=self.a)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()['decision'],'PASS')
        r=c.post('/api/demo/crack',headers=self.a)
        self.assertEqual(r.status_code,200,r.text)
        item=r.json();self.assertGreater(len(item['defects']),0)
        self.assertGreaterEqual(item['inspection_response_ms'],item['duration_ms'])
        for d in item['defects']:
            self.assertAlmostEqual(d['severity'],.3*d['size_score']+.25*d['location_score']+.25*d['type_score']+.2*d['confidence'],delta=.05)
        key=item['id']
        self.assertEqual(c.get('/api/inspections/'+key,headers=self.b).status_code,404)
        self.assertEqual(c.get('/api/inspections/'+key+'/image/marked',headers=self.a).status_code,200)
        self.assertEqual(c.get('/api/inspections/'+key+'/image/segmentation',headers=self.a).status_code,200)
        self.assertEqual(c.get('/api/inspections/'+key+'/image/marked',headers=self.b).status_code,404)
        with db() as conn:
            stored=run(conn,'SELECT COUNT(*) AS n FROM inspection_images WHERE inspection_id=?',(key,)).fetchone()
        self.assertEqual(stored['n'],4)
        path='/api/inspections/'+key+'/review'
        self.assertEqual(c.patch(path,headers=self.a,json={'decision':'FAIL','note':'test'}).status_code,403)
        r=c.patch(path,headers=self.sup,json={'decision':'FAIL','note':'Supervisor confirmed defect'})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()['effective_decision'],'FAIL')
        events=c.get('/api/audit',headers=self.sup).json()
        self.assertTrue(any(e['action']=='inspection_reviewed' and e['target_id']==key for e in events))
        self.assertGreaterEqual(c.get('/api/analytics',headers=self.a).json()['total'],2)
        self.assertIn('Final decision',c.get('/api/report.csv',headers=self.a).text)
    def test_batch_validation(self):
        c=self.client
        r=c.post('/api/inspect',headers=self.a,data={'category':'demo-metal','source':'upload'},files=[
            ('files',('sample.jpg',jpeg(demo_image('scratch',123)),'image/jpeg')),
            ('files',('wrong.jpg',b'not an image','image/jpeg'))])
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(len(r.json()['results']),1)
        self.assertEqual(len(r.json()['errors']),1)
        self.assertEqual(c.post('/api/inspect',headers=self.a,data={'category':'../bad'},files=[('files',('x.jpg',b'invalid','image/jpeg'))]).status_code,400)
        self.assertEqual(c.post('/api/inspect',headers=self.a,data={'category':'demo-metal'},files=[('files',(f'{i}.jpg',jpeg(demo_image()),'image/jpeg')) for i in range(11)]).status_code,400)
        self.assertEqual(c.post('/api/inspect',headers=self.a,data={'category':'demo-metal','source':'invalid'},files=[('files',('x.jpg',jpeg(demo_image()),'image/jpeg'))]).status_code,400)
        self.assertEqual(c.post('/api/inspect',headers=self.a,data={'category':'missing'},files=[('files',('x.jpg',jpeg(demo_image()),'image/jpeg'))]).status_code,404)
        self.assertEqual(c.get('/api/inspections/missing',headers=self.a).status_code,404)
        self.assertEqual(c.get('/api/inspections/missing/image/marked',headers=self.a).status_code,404)
    def test_training_layout(self):
        root=Path(temp.name)/'testdata'/'sample'
        for d in ['train/good','test/good','test/scratch']:(root/d).mkdir(parents=True)
        for i in range(10):demo_image(seed=i).save(root/'train/good'/f'{i}.png')
        demo_image(seed=123).save(root/'test/good'/'0.png')
        demo_image('scratch',123).save(root/'test/scratch'/'0.png')
        model=train_category(root,Path(temp.name)/'trained','sample')
        metrics=evaluate(root,model)
        self.assertEqual(metrics['samples'],2)
        self.assertEqual(metrics['accuracy'],1.0)
        self.assertEqual(metrics['confusion_matrix']['true_positive'],1)
        self.assertEqual(metrics['false_negative_rate'],0)
        self.assertTrue((Path(temp.name)/'trained/sample.joblib').exists())
        trained=Path(temp.name)/'trained'
        with patch('sys.argv',['train',str(root.parent),'sample','--models',str(trained),'--evaluate-only']):
            with contextlib.redirect_stdout(io.StringIO()): train_main()
        metadata=json.loads((trained/'sample.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['metrics']['samples'],2)
        self.assertEqual(metadata['evaluation_dataset'],'testdata independent test split')
        with db() as conn:
            stored=run(conn,'SELECT metadata FROM model_registry WHERE category=?',('sample',)).fetchone()
        self.assertEqual(json.loads(stored['metadata'])['metrics']['samples'],2)
        model_dir=Path(temp.name)/'models'
        model_dir.mkdir(exist_ok=True)
        (model_dir/'sample.joblib').write_bytes((trained/'sample.joblib').read_bytes())
        (model_dir/'sample.json').write_bytes((trained/'sample.json').read_bytes())
        models=self.client.get('/api/models',headers=self.a).json()
        sample=next(m for m in models if m['category']=='sample')
        self.assertEqual(sample['evaluation']['samples'],2)
    def test_classifier_split(self):
        root=Path(temp.name)/'classifier'
        for folder in ('train/good','test/scratch','test/crack'):(root/folder).mkdir(parents=True)
        for i in range(10):demo_image(seed=i).save(root/'train/good'/f'{i}.png')
        for i in range(8):
            demo_image('scratch',i).save(root/'test/scratch'/f'{i}.png')
            demo_image('crack',i).save(root/'test/crack'/f'{i}.png')
        model=train_category(root,Path(temp.name)/'classifier_models','classifier')
        measured=train_defect_classifier(root,model)
        self.assertEqual(measured['status'],'evaluated')
        self.assertEqual(measured['validation_samples'],4)
        result,_,_,_=analyze(demo_image('scratch',99),model)
        self.assertIsNotNone(result['classification'])
    def test_feature_version_compatibility(self):
        candidate=fit_images([demo_image(seed=i) for i in range(8)],'candidate',feature_version=2)
        self.assertEqual(candidate['feature_version'],2)
        result,_,_,mask=analyze(demo_image('scratch',99),candidate)
        self.assertEqual(mask.shape,(16,16))
        self.assertIn(result['decision'],('PASS','FAIL','REVIEW'))
        smaller=fit_images([demo_image(seed=i) for i in range(8)],'smaller',patch_size=8)
        _,_,_,smaller_mask=analyze(demo_image('scratch',99),smaller)
        self.assertEqual(smaller_mask.shape,(32,32))

if __name__=='__main__': unittest.main()
