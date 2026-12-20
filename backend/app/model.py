"""CPU-friendly patch nearest-neighbor anomaly detector.
Only normal training images are used. The demo model is not industrially validated.
"""
from pathlib import Path
import io, re, time
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from scipy import ndimage as ndi
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score
import joblib
try:
    import cv2
except ImportError:
    cv2 = None

RES = 256
PATCH = 16
SUFFIXES = {'.png','.jpg','.jpeg','.bmp','.tiff','.tif','.webp'}
MAX_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 25_000_000

def valid_name(value):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}', value):
        raise ValueError('Invalid category.')
    return value

def load_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Image must be between 1 byte and 10 MB.')
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in {'PNG','JPEG','BMP','TIFF','WEBP'}:
                raise ValueError('Unsupported image format.')
            if im.width * im.height > 25_000_000 or min(im.size) < 32:
                raise ValueError('Image must have dimensions of at least 32 px and at most 25 megapixels.')
            im.load()
            return ImageOps.exif_transpose(im).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Unreadable or unsafe image.') from exc

def jpeg(im):
    buf = io.BytesIO()
    im.convert('RGB').save(buf, 'JPEG', quality=89)
    return buf.getvalue()

def preprocess(im):
    resized = np.asarray(im.resize((RES, RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    if cv2 is not None:
        clean = cv2.GaussianBlur(resized, (3,3), 0.55)
    else:
        clean = ndi.gaussian_filter(resized, (0.55,0.55,0))
    return np.asarray(clean, dtype=np.float32)

def patches(a, version=1, patch_size=PATCH):
    grid_size=RES//patch_size
    gray = a.mean(2)
    dy, dx = np.gradient(gray)
    edge = np.sqrt(dx*dx + dy*dy)
    def blocks(x):
        if x.ndim == 2: x = x[:,:,None]
        return x.reshape(grid_size,patch_size,grid_size,patch_size,-1).transpose(0,2,1,3,4).reshape(grid_size*grid_size,patch_size*patch_size,-1)
    b, e = blocks(a), blocks(edge)
    basic=np.concatenate([b.mean(1), b.std(1), e.mean(1), e.max(1)],axis=1)
    if version==1: return basic.astype('float32')
    if version not in (2,3): raise ValueError('Unsupported patch feature version.')
    luminance=blocks(gray)[:,:,0]
    # Histogram and gradient orientation retain local structure lost by mean/std.
    histogram=np.stack([((luminance>=low/8)&(luminance<(low+1)/8)).mean(1) for low in range(8)],axis=1)
    direction=(np.arctan2(dy,dx)+np.pi) % np.pi
    directions=blocks(direction)[:,:,0]
    magnitudes=e[:,:,0]
    orientation=np.stack([((directions>=low*np.pi/4)&(directions<(low+1)*np.pi/4))*magnitudes for low in range(4)],axis=2).mean(1)
    enhanced=np.concatenate([basic,histogram,orientation],axis=1)
    if version==3:
        yy,xx=np.meshgrid((np.arange(grid_size)+.5)/grid_size,(np.arange(grid_size)+.5)/grid_size,indexing='ij')
        enhanced=np.concatenate([enhanced,np.stack([xx.ravel(),yy.ravel()],axis=1)],axis=1)
    return enhanced.astype('float32')

def paths(root):
    return sorted(p for p in root.rglob('*') if p.suffix.lower() in SUFFIXES)

def fit_images(images, category='demo-metal', feature_version=1, patch_size=PATCH):
    if len(images) < 5:
        raise ValueError('At least five normal training images are required.')
    if patch_size not in (8,16): raise ValueError('Patch size must be 8 or 16.')
    features = [patches(preprocess(im),feature_version,patch_size) for im in images]
    # Deterministic calibration holdout; cap training bank for low-memory CPUs.
    split = max(3, int(len(features)*.8))
    bank = np.concatenate(features[:split])
    rng = np.random.default_rng(42)
    if len(bank)>10000: bank = bank[rng.choice(len(bank),10000,replace=False)]
    scale = np.maximum(np.std(bank,axis=0), .025)
    if feature_version==3: scale[-2:]=.25
    mean = np.mean(bank,axis=0)
    nn = NearestNeighbors(n_neighbors=3, algorithm='kd_tree').fit((bank-mean)/scale)
    model = {'category':category,'mean':mean,'scale':scale,'nn':nn,'training_images':len(images),'method':'patch-kNN','feature_version':feature_version,'patch_size':patch_size,'threshold':1.0}
    scores = np.concatenate([patch_scores(f,model).ravel() for f in features[split:]])
    model['threshold'] = float(max(.60,np.quantile(scores,.998)*1.3))
    return model

def patch_scores(f, model):
    d, _ = model['nn'].kneighbors((f-model['mean'])/model['scale'])
    grid_size=RES//model.get('patch_size',PATCH)
    return d.mean(axis=1).reshape(grid_size,grid_size)

def classification_features(features, grid):
    # Image-level label features use the most anomalous patches plus global context.
    selected=features[np.argsort(grid.ravel())[-16:]]
    return np.concatenate([selected.mean(0),selected.std(0),features.mean(0),features.std(0),
                           np.array([grid.max(),grid.mean(),grid.std()],dtype=np.float32)]).astype('float32')

def train_defect_classifier(source, model):
    samples=[p for p in paths(source/'test') if p.parent.name!='good']
    labels=[p.parent.name for p in samples]
    kinds=sorted(set(labels))
    if len(kinds)<2 or min(labels.count(kind) for kind in kinds)<2:
        return {'status':'unavailable','reason':'At least two defect classes with two images each are required.'}
    train_paths,val_paths,train_labels,val_labels=train_test_split(samples,labels,test_size=.25,random_state=42,stratify=labels)
    def extract(items):
        rows=[]
        for path in items:
            features=patches(preprocess(load_image(path.read_bytes())),model.get('feature_version',1),model.get('patch_size',PATCH))
            rows.append(classification_features(features,patch_scores(features,model)))
        return np.asarray(rows,dtype=np.float32)
    train_x,val_x=extract(train_paths),extract(val_paths)
    classifier=RandomForestClassifier(n_estimators=120,max_depth=10,min_samples_leaf=2,n_jobs=1,random_state=42)
    classifier.fit(train_x,train_labels)
    predicted=classifier.predict(val_x)
    model['classifier']=classifier
    return {'status':'evaluated','train_samples':len(train_paths),'validation_samples':len(val_paths),
            'labels':kinds,'accuracy':float(accuracy_score(val_labels,predicted)),
            'macro_f1':float(f1_score(val_labels,predicted,average='macro',zero_division=0)),
            'confusion_matrix':confusion_matrix(val_labels,predicted,labels=kinds).tolist(),
            'split':'Stratified 75/25 split of labeled defect images in MVTec test folders. Validation images were not used for classifier fitting.'}

def demo_image(kind='good', seed=0):
    """Synthetic brushed metal plate, deliberately distinct from MVTec AD."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0,2.0,(RES,RES,1))
    brushed = rng.normal(0, 2,(1,RES,1))
    x = np.linspace(-8,8,RES)[None,:,None]
    a = np.clip(np.array([139,149,154])+noise+brushed+x,0,255).astype('uint8')
    im = Image.fromarray(a)
    draw = ImageDraw.Draw(im)
    if kind == 'scratch':
        draw.line([(45,103),(191,117)], fill=(229,232,235), width=5)
    elif kind == 'crack':
        draw.line([(82,32),(101,82),(91,130),(150,165),(172,212)], fill=(34,39,42), width=8)
    elif kind == 'contamination':
        draw.ellipse((95,100,166,167), fill=(122,68,38))
    elif kind == 'dent':
        draw.ellipse((85,82,154,152), fill=(86,94,99), outline=(200,205,208),width=3)
    return im

def ensure_demo(model_dir):
    path = model_dir/'demo-metal.joblib'
    if not path.exists():
        model_dir.mkdir(parents=True,exist_ok=True)
        joblib.dump(fit_images([demo_image(seed=i) for i in range(30)]), path)

def analyze(im, model):
    start=time.perf_counter()
    a=preprocess(im)
    patch_size=model.get('patch_size',PATCH)
    grid_size=RES//patch_size
    features=patches(a,model.get('feature_version',1),patch_size)
    grid=patch_scores(features,model)
    threshold=model['threshold']
    active=grid>threshold
    labels, n=ndi.label(active,structure=np.ones((3,3)))
    defects=[]
    for i in range(1,n+1):
        ys,xs=np.where(labels==i)
        x1,y1=int(xs.min()*patch_size),int(ys.min()*patch_size)
        x2,y2=int((xs.max()+1)*patch_size),int((ys.max()+1)*patch_size)
        region=a[y1:y2,x1:x2]
        pixels=region.reshape(-1,3)
        area=len(xs)/(grid_size*grid_size)
        aspect=max(x2-x1,y2-y1)/max(1,min(x2-x1,y2-y1))
        chrom=float(np.quantile(np.ptp(pixels,axis=1),.97))
        dark=float(np.quantile(pixels.mean(1),.02))
        bright=float(np.quantile(pixels.mean(1),.98))
        if chrom>.20: kind, type_score='Contamination',65
        elif dark<.24: kind,type_score='Crack-like',95
        elif aspect>2 or bright>.80: kind,type_score='Scratch-like',45
        else: kind,type_score='Surface anomaly',65
        size_score=min(100, area*500)
        # Center-zone proxy; replace with masks from engineering drawings.
        cx,cy=(x1+x2)/2/RES,(y1+y2)/2/RES
        loc_score=90 if .25<=cx<=.75 and .25<=cy<=.75 else 45
        peak=float(grid[ys,xs].max())
        confidence=float(np.clip(50+30*(peak/threshold-1),50,99))
        severity=round(.30*size_score+.25*loc_score+.25*type_score+.20*confidence,2)
        level='Critical' if severity>=80 else 'High' if severity>=60 else 'Medium' if severity>=40 else 'Low'
        defects.append({'type':kind,'severity':severity,'level':level,'confidence':round(confidence,1),
                        'confidence_kind':'heuristic','detection_score':round(peak,3),
                        'area_percent':round(100*area,2),'size_score':round(size_score,2),'location_score':loc_score,'type_score':type_score,
                        'box':[x1/RES,y1/RES,x2/RES,y2/RES]})
    defects.sort(key=lambda d:d['severity'],reverse=True)
    if not defects: decision, action='PASS','No anomaly detected above model threshold.'
    elif any(d['level']=='Critical' and d['confidence']>=70 for d in defects):
        decision,action='FAIL','Reject and escalate to quality supervisor.'
    elif any(d['confidence']<70 for d in defects):
        decision,action='REVIEW','Low confidence: manual inspection required.'
    elif defects[0]['level']=='High': decision,action='FAIL','Hold product for repair or rework.'
    elif defects[0]['level']=='Medium': decision,action='REVIEW','Review defect with quality engineer.'
    else: decision,action='PASS','Minor detected anomaly; confirm cosmetic acceptance.'
    preview=im.resize((RES,RES))
    draw=ImageDraw.Draw(preview)
    for d in defects:
        xy=tuple(round(float(v)*RES) for v in d['box'])
        draw.rectangle(xy,outline='#ff433d',width=3)
    heat=np.clip(ndi.zoom(grid/threshold, patch_size, order=1),0,3)/3
    red=np.zeros((RES,RES,3),dtype=np.float32); red[:,:,0]=1; red[:,:,1]=.18
    blend=np.asarray(im.resize((RES,RES)),dtype=np.float32)/255
    alpha=(np.clip((heat-.25)*1.5,0,.75))[:,:,None]
    overlay=Image.fromarray(np.uint8(np.clip(blend*(1-alpha)+red*alpha,0,1)*255))
    gray=a.mean(2)
    classification=None
    if defects and 'classifier' in model:
        sample=classification_features(features,grid).reshape(1,-1)
        classifier=model['classifier']
        probabilities=classifier.predict_proba(sample)[0]
        classification={'type':str(classifier.classes_[int(np.argmax(probabilities))]),
                        'score':round(float(np.max(probabilities))*100,1),
                        'score_kind':'uncalibrated classifier score',
                        'scope':'closest known category-specific label; unknown defect types are unsupported'}
    return {'decision':decision,'recommendation':action,'anomaly_score':round(float(grid.max()),3),
            'threshold':round(threshold,3),'defects':defects,'classification':classification,'quality':{'width':im.width,'height':im.height,
            'brightness':round(float(gray.mean())*100,1),'contrast':round(float(gray.std())*100,1),
            'sharpness':round(float(ndi.laplace(gray).var())*10000,2)},
            'duration_ms':round((time.perf_counter()-start)*1000,1)},preview,overlay,active

def train_category(source, target, category, feature_version=1, patch_size=PATCH):
    images=paths(source/'train'/'good')
    if not images: raise ValueError(f'No training images in {source}/train/good')
    rng=np.random.default_rng(42)
    if len(images)>180: images=[images[i] for i in sorted(rng.choice(len(images),180,replace=False))]
    model=fit_images([load_image(p.read_bytes()).resize((RES,RES)) for p in images],category,feature_version,patch_size)
    target.mkdir(parents=True,exist_ok=True)
    destination=target/(valid_name(category)+'.joblib')
    temporary=destination.with_suffix('.joblib.tmp')
    joblib.dump(model,temporary)
    temporary.replace(destination)
    return model

def evaluate(source, model):
    true=[]; pred=[]; scores=[]; ious=[]; processing=[]
    for p in paths(source/'test'):
        actual=p.parent.name!='good'
        result,_,_,mask=analyze(load_image(p.read_bytes()),model)
        true.append(int(actual)); pred.append(int(bool(result['defects']))); scores.append(result['anomaly_score'])
        processing.append(result['duration_ms'])
        gt=source/'ground_truth'/p.parent.name/(p.stem+'_mask.png')
        if actual and gt.exists():
            expected=np.asarray(Image.open(gt).convert('L').resize((RES,RES),Image.Resampling.NEAREST))>127
            patch_size=model.get('patch_size',PATCH)
            predicted=np.repeat(np.repeat(mask,patch_size,axis=0),patch_size,axis=1)
            union=np.logical_or(expected,predicted).sum()
            if union: ious.append(float(np.logical_and(expected,predicted).sum()/union))
    if not true: raise ValueError('No test images found.')
    p,r,f,_=precision_recall_fscore_support(true,pred,average='binary',zero_division=0)
    tn,fp,fn,tp=confusion_matrix(true,pred,labels=[0,1]).ravel()
    return {'samples':len(true),'accuracy':float(accuracy_score(true,pred)),'precision':float(p),'recall':float(r),
            'f1':float(f),'image_average_precision':float(average_precision_score(true,scores)) if any(true) else None,
            'image_auroc':float(roc_auc_score(true,scores)) if len(set(true))==2 else None,
            'confusion_matrix':{'true_negative':int(tn),'false_positive':int(fp),'false_negative':int(fn),'true_positive':int(tp)},
            'false_positive_rate':float(fp/max(1,tn+fp)),'false_negative_rate':float(fn/max(1,fn+tp)),
            'mean_mask_iou':float(np.mean(ious)) if ious else None,'mean_processing_ms':float(np.mean(processing))}
