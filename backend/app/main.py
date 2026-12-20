import os, json, io, csv, secrets, re, datetime as dt, time, threading
import numpy as np
from PIL import Image
from collections import Counter
from pathlib import Path
from contextlib import asynccontextmanager
import jwt, joblib
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Response, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .db import BASE,db,run,init,hash_password,verify_password,POSTGRES
from .model import load_image,jpeg,analyze,valid_name,ensure_demo,demo_image,MAX_BYTES,RES
MODELS=BASE/'models'; IMAGES=BASE/'images'
MODELS.mkdir(exist_ok=True); IMAGES.mkdir(exist_ok=True)
SECRET=os.getenv('JWT_SECRET')
if not SECRET:
    secret_path=BASE/'.jwt-secret'
    if not secret_path.exists():
        secret_path.write_text(secrets.token_urlsafe(64)); secret_path.chmod(0o600)
    SECRET=secret_path.read_text().strip()
if len(SECRET)<32: raise RuntimeError('JWT_SECRET must be at least 32 characters.')
model_cache={}; lock=threading.Lock()
login_failures={}; login_lock=threading.Lock()
def get_model(category):
    try: valid_name(category)
    except ValueError: raise HTTPException(400,'Invalid model category.')
    path=MODELS/(category+'.joblib')
    if not path.exists(): raise HTTPException(404,'Model not found. Train it first.')
    with lock:
        stamp=path.stat().st_mtime_ns
        if category not in model_cache or model_cache[category][0]!=stamp:
            model_cache[category]=(stamp,joblib.load(path))
        return model_cache[category][1]
@asynccontextmanager
async def lifespan(app):
    init(); ensure_demo(MODELS); yield
app=FastAPI(title='VisionInspect AI API',version='1.0.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:5173,http://127.0.0.1:5173').split(','),allow_methods=['GET','POST','PATCH'],allow_headers=['Authorization','Content-Type'])
bearer=HTTPBearer(auto_error=False)
def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def audit(conn, actor_id, action, target_id, detail):
    run(conn,'INSERT INTO audit_events (id,created_at,actor_id,action,target_id,detail) VALUES (?,?,?,?,?,?)',
        (secrets.token_hex(16),now(),actor_id,action,target_id,json.dumps(detail)))
def public(user): return {k:user[k] for k in ('id','name','email','role')}
def user_from_token(credentials:HTTPAuthorizationCredentials|None=Depends(bearer)):
    if not credentials: raise HTTPException(401,'Sign in required.')
    try:
        claims=jwt.decode(credentials.credentials,SECRET,algorithms=['HS256'],options={'require':['sub','exp']})
        with db() as conn: user=run(conn,'SELECT * FROM users WHERE id=?',(claims['sub'],)).fetchone()
        if not user: raise ValueError()
    except (jwt.PyJWTError,ValueError,KeyError): raise HTTPException(401,'Session expired or invalid.')
    return dict(user)
def supervisor(user=Depends(user_from_token)):
    if user['role']!='supervisor': raise HTTPException(403,'Supervisor access required.')
    return user
def token(user):
    return {'token':jwt.encode({'sub':user['id'],'exp':dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=8)},SECRET,algorithm='HS256'),'user':public(user)}
class Account(BaseModel):
    name:str=Field(min_length=2,max_length=80)
    email:str=Field(min_length=4,max_length=254)
    password:str=Field(min_length=10,max_length=128)
class Login(BaseModel):
    email:str=Field(max_length=254)
    password:str=Field(max_length=128)
class Review(BaseModel):
    decision:str
    note:str=Field(min_length=3,max_length=500)
class Role(BaseModel):
    role:str
@app.get('/api/health')
def health(): return {'status':'ok','database':'PostgreSQL' if POSTGRES else 'SQLite'}
@app.post('/api/register',status_code=201)
def register(a:Account):
    email=a.email.strip().lower()
    if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',email) or len(a.name.strip())<2:
        raise HTTPException(400,'Enter a valid name and email.')
    u={'id':secrets.token_hex(16),'name':a.name.strip(),'email':email,'role':'engineer'}
    try:
        with db() as conn:
            run(conn,'INSERT INTO users (id,name,email,password,role) VALUES (?,?,?,?,?)',
                (u['id'],u['name'],email,hash_password(a.password),u['role']))
    except Exception as e:
        if 'unique' in str(e).lower(): raise HTTPException(409,'Email already registered.')
        raise
    return token(u)
@app.post('/api/login')
def login(a:Login, request:Request):
    email=a.email.strip().lower()
    key=(request.client.host if request.client else 'unknown',email)
    timestamp=time.monotonic()
    with login_lock:
        recent=[t for t in login_failures.get(key,[]) if timestamp-t<300]
        login_failures[key]=recent
        if len(recent)>=5: raise HTTPException(429,'Too many sign-in attempts. Try again in five minutes.')
    with db() as conn: u=run(conn,'SELECT * FROM users WHERE email=?',(a.email.strip().lower(),)).fetchone()
    if not u or not verify_password(a.password,u['password']):
        with login_lock:
            login_failures.setdefault(key,[]).append(timestamp)
            if len(login_failures)>10000:
                login_failures.clear()
        raise HTTPException(401,'Incorrect email or password.')
    with login_lock: login_failures.pop(key,None)
    return token(dict(u))
@app.get('/api/me')
def me(u=Depends(user_from_token)): return public(u)
@app.get('/api/users')
def users(u=Depends(supervisor)):
    with db() as conn: return [public(x) for x in run(conn,'SELECT * FROM users ORDER BY name').fetchall()]
@app.patch('/api/users/{uid}')
def change_role(uid:str,body:Role,u=Depends(supervisor)):
    if uid==u['id']: raise HTTPException(400,'You cannot change your own role.')
    if body.role not in ('engineer','supervisor'): raise HTTPException(400,'Unknown role.')
    with db() as conn:
        previous=run(conn,'SELECT role FROM users WHERE id=?',(uid,)).fetchone()
        if not previous: raise HTTPException(404,'User not found.')
        if previous['role']!=body.role:
            run(conn,'UPDATE users SET role=? WHERE id=?',(body.role,uid))
            audit(conn,u['id'],'role_changed',uid,{'from':previous['role'],'to':body.role})
    return {'ok':True}
@app.get('/api/audit')
def audit_events(u=Depends(supervisor)):
    with db() as conn:
        rows=run(conn,'SELECT id,created_at,actor_id,action,target_id,detail FROM audit_events ORDER BY created_at DESC LIMIT 200').fetchall()
    return [{**dict(row),'detail':json.loads(row['detail'])} for row in rows]
@app.get('/api/models')
def models(u=Depends(user_from_token)):
    result=[]
    with db() as conn:
        registered={row['category']:row['metadata'] for row in run(conn,'SELECT category,metadata FROM model_registry').fetchall()}
    for p in sorted(MODELS.glob('*.joblib')):
        item={'category':p.stem,'demo':p.stem=='demo-metal','evaluation':None}
        metadata=p.with_suffix('.json')
        if p.stem in registered or metadata.exists():
            try:
                saved=json.loads(registered[p.stem] if p.stem in registered else metadata.read_text(encoding='utf-8'))
                if saved.get('category')==p.stem:
                    item.update({key:saved.get(key) for key in ('method','training_images','trained_at','training_seconds','evaluated_at','evaluation_dataset','classification','classifier_training_seconds','classification_evaluated_at')})
                    item['evaluation']=saved.get('metrics')
            except (OSError,ValueError):
                pass
        result.append(item)
    return result
def record(row):
    d=dict(row); d.update(json.loads(d.pop('result')))
    d['effective_decision']=d['final_decision'] or d['decision']
    return d
def owned_rows(u):
    with db() as conn:
        if u['role']=='supervisor': rs=run(conn,'SELECT * FROM inspections ORDER BY created_at DESC').fetchall()
        else: rs=run(conn,'SELECT * FROM inspections WHERE user_id=? ORDER BY created_at DESC',(u['id'],)).fetchall()
    return [record(r) for r in rs]
def owned_record(ident,u):
    with db() as conn: r=run(conn,'SELECT * FROM inspections WHERE id=?',(ident,)).fetchone()
    if not r or (u['role']!='supervisor' and r['user_id']!=u['id']): raise HTTPException(404,'Inspection not found.')
    return record(r)
def inspect_one(data,filename,category,source,u):
    started=time.perf_counter()
    try: im=load_image(data)
    except ValueError as e: raise HTTPException(400,str(e))
    model=get_model(category)
    result,marked,heat,mask=analyze(im,model)
    ident=secrets.token_hex(16)
    patch_size=RES//mask.shape[0]
    mask_image=Image.fromarray((np.repeat(np.repeat(mask,patch_size,axis=0),patch_size,axis=1)*255).astype('uint8'))
    encoded={key:jpeg(img) for key,img in [('original',im),('marked',marked),('heatmap',heat),('segmentation',mask_image)]}
    result['model_method']=model['method']
    result['segmentation_available']=True
    result['inspection_response_ms']=round((time.perf_counter()-started)*1000,1)
    with db() as conn:
        run(conn,'INSERT INTO inspections (id,user_id,filename,category,created_at,source,result) VALUES (?,?,?,?,?,?,?)',
            (ident,u['id'],Path(filename).name[:200],category,now(),source,json.dumps(result)))
        for variant,data in encoded.items():
            run(conn,'INSERT INTO inspection_images (inspection_id,variant,data) VALUES (?,?,?)',(ident,variant,data))
    return owned_record(ident,u)
@app.post('/api/inspect')
def inspect(files:list[UploadFile]=File(...),category:str=Form(...),source:str=Form('upload'),u=Depends(user_from_token)):
    if not 1<=len(files)<=10: raise HTTPException(400,'Select 1–10 images per batch.')
    if source not in ('upload','camera'): raise HTTPException(400,'Invalid source.')
    get_model(category)
    results=[]; errors=[]
    for f in files:
        try:
            b=f.file.read(MAX_BYTES+1)
            results.append(inspect_one(b,f.filename or 'image',category,source,u))
        except HTTPException as e: errors.append({'filename':f.filename,'error':e.detail})
        finally: f.file.close()
    return {'results':results,'errors':errors}
@app.post('/api/demo/{kind}')
def demo(kind:str,u=Depends(user_from_token)):
    if kind not in ('good','scratch','crack','contamination','dent'): raise HTTPException(404,'Unknown sample.')
    return inspect_one(jpeg(demo_image(kind,seed=99)),kind+'.jpg','demo-metal','simulation',u)
@app.get('/api/inspections')
def inspections(u=Depends(user_from_token)): return owned_rows(u)
@app.get('/api/inspections/{ident}')
def inspection(ident:str,u=Depends(user_from_token)): return owned_record(ident,u)
@app.get('/api/inspections/{ident}/image/{variant}')
def image(ident:str,variant:str,u=Depends(user_from_token)):
    owned_record(ident,u)
    if variant not in ('original','marked','heatmap','segmentation'): raise HTTPException(404)
    path=IMAGES/(ident+'-'+variant+'.jpg')
    with db() as conn:
        stored=run(conn,'SELECT data FROM inspection_images WHERE inspection_id=? AND variant=?',(ident,variant)).fetchone()
    if stored: return Response(content=stored['data'],media_type='image/jpeg')
    if path.exists(): return FileResponse(path,media_type='image/jpeg')
    raise HTTPException(404,'Image unavailable.')
@app.patch('/api/inspections/{ident}/review')
def review(ident:str,body:Review,u=Depends(supervisor)):
    previous=owned_record(ident,u)
    if body.decision not in ('PASS','FAIL','REVIEW') or len(body.note.strip())<3: raise HTTPException(400,'Select valid decision and note.')
    with db() as conn:
        run(conn,'UPDATE inspections SET final_decision=?, review_note=?, reviewed_by=?, reviewed_at=? WHERE id=?',
            (body.decision,body.note.strip(),u['id'],now(),ident))
        audit(conn,u['id'],'inspection_reviewed',ident,{'from':previous['effective_decision'],'to':body.decision,'note':body.note.strip()})
    return owned_record(ident,u)
@app.get('/api/analytics')
def analytics(u=Depends(user_from_token)):
    rows=owned_rows(u); decisions=Counter(r['effective_decision'] for r in rows); kinds=Counter(d['type'] for r in rows for d in r['defects'])
    days={}
    for r in reversed(rows):
        day=r['created_at'][:10]; days.setdefault(day,{'day':day,'PASS':0,'FAIL':0,'REVIEW':0})
        days[day][r['effective_decision']]+=1
    return {'total':len(rows),'decisions':{k:decisions[k] for k in ('PASS','FAIL','REVIEW')},'defect_types':dict(kinds),'trend':list(days.values())[-30:],
            'mean_ms':round(sum(r['duration_ms'] for r in rows)/max(1,len(rows)),1),
            'mean_response_ms':round(sum(r.get('inspection_response_ms',r['duration_ms']) for r in rows)/max(1,len(rows)),1),
            'simulation_count':sum(r['source']=='simulation' or r['category']=='demo-metal' for r in rows)}
@app.get('/api/report.csv')
def report(u=Depends(user_from_token)):
    out=io.StringIO(); w=csv.writer(out)
    w.writerow(['Inspection ID','Date (UTC)','File','Category','Source','Model decision','Final decision','Defects','Max severity','Processing time (ms)','Inspection response (ms)','Review note'])
    def safe(x): return "'"+x if isinstance(x,str) and x.startswith(('=','+','-','@','\t','\r')) else x
    for r in owned_rows(u):
        w.writerow([safe(v) for v in [r['id'],r['created_at'],r['filename'],r['category'],r['source'],r['decision'],r['effective_decision'],len(r['defects']),max([d['severity'] for d in r['defects']],default=0),r['duration_ms'],r.get('inspection_response_ms',r['duration_ms']),r['review_note'] or '']])
    return Response(out.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="visioninspect-report.csv"'})
DIST=Path(__file__).resolve().parents[2]/'frontend'/'dist'
if Path('/app/frontend/dist').exists(): DIST=Path('/app/frontend/dist')
if DIST.exists(): app.mount('/',StaticFiles(directory=DIST,html=True),name='frontend')
