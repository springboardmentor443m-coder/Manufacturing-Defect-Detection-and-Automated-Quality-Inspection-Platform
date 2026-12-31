import sys
sys.path.insert(0,'backend')
import numpy as np
from app.services.quality import assess, mask_confidence, anomaly_confidence
def test_clean_image_passes():
 m,p,s,sev,d,r=assess(np.zeros((32,32),dtype=np.float32),.5)
 assert p==0 and d=='pass'
def test_defect_mask_measured():
 a=np.zeros((32,32),dtype=np.float32); a[10:20,10:20]=.9
 m,p,s,sev,d,r=assess(a,.5)
 assert p>0 and len(r)==1 and d in ('review','rework','reject','manual_review')
def test_borderline_confidence_goes_to_manual_review():
 a=np.zeros((50,50),dtype=np.float32); a[10:20,10:20]=.6
 _,_,_,_,d,_=assess(a,.5)
 assert d=='manual_review'
def test_confident_large_defect_gets_severity_action():
 a=np.zeros((100,100),dtype=np.float32); a[10:70,10:70]=.95
 _,_,sev,_,d,_=assess(a,.5)
 assert d=='rework' and sev>=60
def test_confidence_proxies_are_bounded():
 assert mask_confidence(np.zeros((8,8),dtype=np.float32),.5)==0
 assert 0<=anomaly_confidence(28.0,26.8)<=100
 assert anomaly_confidence(30.53,26.8)>=70
 assert anomaly_confidence(27.0,26.8)<70
