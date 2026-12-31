import React,{useEffect,useMemo,useState}from'react';
import{Activity,Boxes,ClipboardList,Upload,LogOut,ShieldCheck,RefreshCw,FileText,AlertTriangle,CheckCircle2,LayoutDashboard,Users,Search,ChartNoAxesCombined,PackageCheck,Clock3,ArrowUpRight,Image as ImageIcon}from'lucide-react';
import{ResponsiveContainer,BarChart,Bar,XAxis,YAxis,Tooltip,CartesianGrid,AreaChart,Area}from'recharts';
import AdvancedQualityAnalytics from'./components/analytics/AdvancedQualityAnalytics';
import api from'./lib/api';

const cats=['bottle','metal_nut','hazelnut','carpet','toothbrush','leather','wood'];
const pretty=s=>(s||'').replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase());

const PIPELINES=[
 {id:'unet',label:'U-Net Segmentation',short:'Segment',summary:'Mask, heatmap and overlay',description:'Pixel-level defect mask, heatmap and overlay',icon:ImageIcon,availability:'unet_available'},
 {id:'patchcore',label:'PatchCore Anomaly',short:'Anomaly',summary:'Normal-only anomaly detection',description:'Normal-only anomaly detection and localization',icon:Activity,availability:'patchcore_available'},
 {id:'classifier',label:'Defect Classification',short:'Classify',summary:'Category + defect prediction',description:'ResNet18 semantic defect-type classification',icon:Boxes,availability:'classifier_available'},
];

export default function App(){
 const[token,setToken]=useState(localStorage.getItem('vi_token'));
 const[user,setUser]=useState(null);
 const[page,setPage]=useState('overview');
 const[health,setHealth]=useState('checking');
 const[stats,setStats]=useState(null);
 const[history,setHistory]=useState([]);
 const[models,setModels]=useState(null);
 const[trends,setTrends]=useState([]);
 const[error,setError]=useState('');
 const[result,setResult]=useState(null);
 const[busy,setBusy]=useState(false);
 const[authMode,setAuthMode]=useState('login');
 const[search,setSearch]=useState('');
 const[batchResults,setBatchResults]=useState([]);
 const[users,setUsers]=useState([]);
 const[files,setFiles]=useState([]);
 const[previews,setPreviews]=useState([]);
 const[progress,setProgress]=useState('');
 const[activeModel,setActiveModel]=useState('unet');
 const[category,setCategory]=useState('bottle');

 async function load(){
  try{
   const[h,s,i,m,t,me]=await Promise.all([api.get('/health'),api.get('/analytics/overview'),api.get('/inspections'),api.get('/models'),api.get('/analytics/trends'),api.get('/auth/me')]);
   setHealth('online');setStats(s.data);setHistory(i.data);setModels(m.data);setTrends(t.data);setUser(me.data);setError('');
  }catch(e){
   setHealth('offline');setError(e.response?.data?.detail||e.message||'Unable to connect to the API');
  }
 }

 useEffect(()=>{if(token)load();else setHealth('offline')},[token]);
 useEffect(()=>()=>{previews.forEach(p=>URL.revokeObjectURL(p.url))},[previews]);
 useEffect(()=>{
  if(token&&page==='users'&&user?.role==='admin')api.get('/users').then(r=>setUsers(r.data)).catch(e=>setError(e.response?.data?.detail||'Unable to load users'));
 },[token,page,user?.role]);

 async function changeRole(id,role){
  try{await api.patch(`/users/${id}/role`,{role});const r=await api.get('/users');setUsers(r.data)}
  catch(e){setError(e.response?.data?.detail||'Unable to update role')}
 }

 async function authenticate(e){
  e.preventDefault();setBusy(true);setError('');
  try{
   if(authMode==='register'){
    await api.post('/auth/register',{email:e.target.email.value,full_name:e.target.full_name.value,password:e.target.password.value});
    setAuthMode('login');setError('Account created. Sign in with your credentials.');
   }else{
    const f=new URLSearchParams();f.append('username',e.target.email.value);f.append('password',e.target.password.value);
    const r=await api.post('/auth/login',f);localStorage.setItem('vi_token',r.data.access_token);setToken(r.data.access_token);
   }
  }catch(x){setError(x.response?.data?.detail||'Authentication failed')}
  finally{setBusy(false)}
 }

 function pickFiles(e){
  const selected=Array.from(e.target.files||[]);
  setFiles(selected);
  setPreviews(selected.map(f=>({name:f.name,url:URL.createObjectURL(f)})));
  setResult(null);setBatchResults([]);setProgress('');setError('');
  e.target.value='';
 }
 function clearFiles(){setFiles([]);setPreviews([]);setResult(null);setBatchResults([]);setError('')}

 function choosePipeline(id){
  if(id===activeModel)return;
  setActiveModel(id);setResult(null);setBatchResults([]);setError('');
 }

 function openPipeline(id){
  setActiveModel(id);setResult(null);setBatchResults([]);setError('');setPage('inspect');
 }

 async function inspect(e){
  e.preventDefault();
  if(!files.length){setError('Select at least one image first.');return}
  setBusy(true);setError('');setResult(null);setBatchResults([]);
  const outputs=[];
  try{
   for(let i=0;i<files.length;i++){
    setProgress(files.length>1?`Inspecting image ${i+1} of ${files.length}...`:'Running inference...');
    const f=new FormData();if(activeModel!=='classifier')f.append('category',category);f.append('model_name',activeModel);f.append('file',files[i]);
    const r=await api.post('/inspections',f);
    outputs.push(r.data);setBatchResults([...outputs]);if(files.length===1)setResult(r.data);
   }
   setProgress('');load();
  }catch(x){setError(x.response?.data?.detail||x.message||'Inspection failed')}
  finally{setProgress('');setBusy(false)}
 }

 function logout(){localStorage.removeItem('vi_token');setToken(null);setUser(null)}

 async function openProtected(path){
  try{
   const r=await api.get(path,{responseType:'blob'});const u=URL.createObjectURL(r.data);
   const a=document.createElement('a');a.href=u;a.target='_blank';a.rel='noopener';a.click();
   setTimeout(()=>URL.revokeObjectURL(u),60000);
  }catch(e){setError(e.response?.data?.detail||'Could not open file')}
 }

 const selectedModelInfo=models?.categories?.find(m=>m.category===category);
 const activePipeline=PIPELINES.find(p=>p.id===activeModel)||PIPELINES[0];
 const classifierInfo=models?.classifier;
 const classifierReady=!!classifierInfo?.available;
 function pipelineStatus(id){
  if(id==='classifier'){
   if(!models)return{ok:false,text:'Checking...'};
   return classifierReady?{ok:true,text:`${classifierInfo?.num_classes||0} classes ready`}:{ok:false,text:'Not configured'};
  }
  const key=PIPELINES.find(p=>p.id===id)?.availability;
  if(!selectedModelInfo)return{ok:false,text:'Checking...'};
  const ok=!!selectedModelInfo[key];
  return{ok,text:ok?'Ready':'Missing checkpoint'};
 }
 function overallStatus(id){
  if(id==='classifier'){
   if(!models)return{ok:false,text:'Checking...'};
   return classifierReady?{ok:true,text:`${classifierInfo?.num_classes||0} classes ready`}:{ok:false,text:'Not configured'};
  }
  const key=PIPELINES.find(p=>p.id===id)?.availability;
  const total=models?.categories?.length||0;
  const available=models?.categories?.filter(m=>m[key]).length||0;
  return{ok:total>0&&available===total,text:total?`${available}/${total} categories ready`:'Checking...'};
 }

 const filtered=useMemo(()=>history.filter(x=>[x.filename,x.category,x.model,x.inspection_result,x.qc_decision].join(' ').toLowerCase().includes(search.toLowerCase())),[history,search]);
 const shownResults=batchResults.length?batchResults:(result?[result]:[]);
 const totalInspections=Number(stats?.total_inspections||0);
 const acceptedCount=Number(stats?.pass_count||0);
 const attentionCount=Number(stats?.review_count||0)+Number(stats?.rework_count||0);
 const rejectedCount=Number(stats?.reject_count||0);
 const passRate=totalInspections?Math.round(acceptedCount*100/totalInspections):0;
 const attentionShare=totalInspections?Math.round(attentionCount*100/totalInspections):0;
 const rejectShare=totalInspections?Math.round(rejectedCount*100/totalInspections):0;
 const categoryCounts=Object.fromEntries((stats?.by_category||[]).map(x=>[x.category,Number(x.count||0)]));
 const maxCategoryCount=Math.max(1,...cats.map(c=>categoryCounts[c]||0));
 const latestTrend=trends[trends.length-1]||null;
 const trendMax=Math.max(1,...trends.map(t=>Math.max(Number(t.inspections||0),Number(t.defects||0))));
 const readyPipelineCount=PIPELINES.filter(p=>overallStatus(p.id).ok).length;

 if(!token)return (
  <div className="auth-shell">
   <div className="auth-art">
    <div className="auth-brand"><div className="brandmark">VI</div><span>VISIONINSPECT <b>AI</b></span></div>
    <div className="auth-copy">
     <span className="kicker">INDUSTRIAL QUALITY INTELLIGENCE</span>
     <h1>Precision inspection.<br/><em>Confident decisions.</em></h1>
     <p>AI-powered visual quality control for modern manufacturing operations.</p>
     <div className="auth-points">
      <span><ShieldCheck/> Secure role-based access</span>
      <span><Activity/> AI-assisted defect analysis</span>
      <span><ChartNoAxesCombined/> Production quality insights</span>
     </div>
    </div>
    <div className="auth-foot">VISIONINSPECT AI - RESEARCH PROTOTYPE</div>
   </div>
   <div className="auth-panel">
    <form className="auth-card" onSubmit={authenticate}>
     <span className="kicker">WELCOME TO VISIONINSPECT</span>
     <h2>{authMode==='login'?'Sign in to your workspace':'Create your account'}</h2>
     <p>Access inspections, reports and quality analytics.</p>
     {authMode==='register'&&<label>Full name<input name="full_name" placeholder="Your full name" required/></label>}
     <label>Work email<input name="email" type="email" placeholder="name@company.com" required/></label>
     <label>Password<input name="password" type="password" placeholder="At least 8 characters" minLength="8" required/></label>
     <button className="primary full" disabled={busy}>{busy?'Please wait...':authMode==='login'?'Sign in securely':'Create account'}</button>
     {error&&<div className="notice">{error}</div>}
     <div className="auth-switch">
      {authMode==='login'?<>New to VisionInspect? <button type="button" onClick={()=>{setAuthMode('register');setError('')}}>Create account</button></>:<>Already registered? <button type="button" onClick={()=>{setAuthMode('login');setError('')}}>Sign in</button></>}
     </div>
     <small>First registered account receives administrator access. Subsequent public registrations receive engineer access.</small>
    </form>
   </div>
  </div>
 );

 const nav=[['overview','Overview',LayoutDashboard],['inspect','New inspection',Upload],['history','Inspection history',ClipboardList],['models','AI model registry',Boxes],['analytics','Quality analytics',ChartNoAxesCombined],['users','User management',Users]];
 const pageTitles={overview:'Operations overview',inspect:'New inspection',history:'Inspection history',models:'AI model registry',analytics:'Quality analytics',users:'User management'};
 const pageSubtitles={overview:'Monitor inspection throughput, quality outcomes and model readiness.',inspect:'Run U-Net, PatchCore or ResNet18 classification on product images.',history:'Search, audit and export every recorded inspection.',models:'Check which trained artifacts are loaded and ready for inference.',analytics:'Explore KPIs, inspection trends, defect mix, category performance and model statistics.',users:'Manage workspace access, roles and team permissions.'};

 return (
  <div className="app-shell">
   <aside className="sidebar">
    <div className="brand"><div className="brandmark">VI</div><div><b>VisionInspect <i>AI</i></b><small>QUALITY INTELLIGENCE</small></div></div>
    <div className="workspace"><span className="workspace-icon">M</span><div><b>Manufacturing</b><small>Quality workspace</small></div></div>
    <div className="nav-label">WORKSPACE</div>
    <nav>{nav.filter(([id])=>id!=='users'||user?.role==='admin').map(([id,label,Icon])=><button className={page===id?'active':''} onClick={()=>setPage(id)} key={id}><Icon size={17}/><span>{label}</span>{id==='inspect'&&<b className="nav-plus">+</b>}</button>)}</nav>
    <div className="sidebar-bottom">
     <div className="system-status"><span className={'pulse '+health}></span><div><b>System {health==='online'?'operational':health}</b><small>API connection</small></div></div>
     <div className="profile"><div className="avatar">{(user?.full_name||'U').slice(0,1).toUpperCase()}</div><div className="profile-info"><b>{user?.full_name||'User'}</b><small>{pretty(user?.role||'engineer')}</small></div><button title="Sign out" onClick={logout}><LogOut size={16}/></button></div>
    </div>
   </aside>
   <main className="main">
    <header className="topbar">
     <div className="topbar-title"><div className="breadcrumbs">Workspace <span>/</span> {pretty(page)}</div><h1>{pageTitles[page]}</h1><p>{pageSubtitles[page]}</p></div>
     <div className="top-actions"><div className="live-pill"><span className={'pulse '+health}></span>{health==='online'?'All systems live':'API offline'}</div><button className="icon-button" onClick={load} title="Refresh data"><RefreshCw size={17}/></button><div className="top-avatar">{(user?.full_name||'U').slice(0,1).toUpperCase()}</div></div>
    </header>
    {error&&<div className="error-banner"><AlertTriangle size={17}/><span>{error}</span><button onClick={()=>setError('')} aria-label="Dismiss error">x</button></div>}

    {page==='overview'&&<>
     <div className="hero-band">
      <div className="hero-copy">
       <span className="hero-kicker"><span className="pulse online"/> Operations brief / {new Date().toLocaleDateString(undefined,{weekday:'long',month:'short',day:'numeric'})}</span>
       <h2>Good {new Date().getHours()<12?'morning':new Date().getHours()<18?'afternoon':'evening'}, {user?.full_name?.split(' ')[0]||'there'}.</h2>
       <p>{totalInspections?`${passRate}% of recorded inspections passed quality checks. ${attentionCount} record${attentionCount===1?'':'s'} currently need attention or review.`:'No inspections recorded yet. Open a model workspace and run your first image to populate the quality dashboard.'}</p>
       <div className="hero-actions"><button className="primary" onClick={()=>setPage('inspect')}><Upload size={16}/> Start inspection</button><button className="hero-link" onClick={()=>setPage('models')}>View model health <ArrowUpRight size={15}/></button></div>
      </div>
      <div className="hero-stats">
       <div><small>Pass rate</small><b>{passRate}%</b></div>
       <div><small>Needs attention</small><b>{attentionCount}</b></div>
       <div><small>Models ready</small><b>{readyPipelineCount}/3</b></div>
      </div>
     </div>
     <div className="metric-grid">
      {[
       ['Total inspections',totalInspections,ClipboardList,'All recorded inspections',null],
       ['Accepted products',acceptedCount,CheckCircle2,`${passRate}% pass rate`,passRate],
       ['Needs attention',attentionCount,AlertTriangle,'Review or rework',attentionShare],
       ['Rejected products',rejectedCount,ShieldCheck,'Failed quality checks',rejectShare],
      ].map(([label,val,Icon,sub,pct],i)=><div className={'metric-card metric-'+['blue','green','amber','red'][i]} key={label}><div className="metric-top"><span>{label}</span><div className={'metric-icon tone-'+i}><Icon size={18}/></div></div><div className="metric-value-row"><strong>{val}</strong>{pct!=null&&<span className="metric-share">{pct}%</span>}</div><small>{sub}</small><div className="metric-bar"><i style={{width:`${pct==null?100:Math.max(val>0?6:0,pct)}%`}}/></div></div>)}
     </div>
     <div className="dashboard-grid">
      <section className="surface chart-surface">
       <div className="section-head"><div><h3>Inspection activity</h3><p>Daily inspection volume and defect findings</p></div><span className="subtle-tag">RECENT ACTIVITY</span></div>
       {trends.length>1?<div className="chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={trends} margin={{top:8,right:8,left:-14,bottom:0}}><defs><linearGradient id="inspectionFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#2f4bff" stopOpacity={.22}/><stop offset="100%" stopColor="#2f4bff" stopOpacity={0}/></linearGradient></defs><CartesianGrid strokeDasharray="3 5" vertical={false} stroke="#e9ecf2"/><XAxis dataKey="date" tick={{fontSize:10,fill:'#7b8193'}} axisLine={false} tickLine={false}/><YAxis tick={{fontSize:10,fill:'#7b8193'}} axisLine={false} tickLine={false} allowDecimals={false}/><Tooltip contentStyle={{borderRadius:12,border:'1px solid #e6e8ef',boxShadow:'0 14px 32px rgba(16,24,40,.12)',fontSize:12}} cursor={{stroke:'#dfe4f4'}}/><Area type="monotone" dataKey="inspections" name="Inspections" stroke="#2f4bff" fill="url(#inspectionFill)" strokeWidth={2.5} dot={{r:3,fill:'#2f4bff',stroke:'#fff',strokeWidth:2}} activeDot={{r:5}}/><Area type="monotone" dataKey="defects" name="Defect / review" stroke="#ff6b2c" fill="transparent" strokeWidth={2.2} dot={{r:3,fill:'#ff6b2c',stroke:'#fff',strokeWidth:2}} activeDot={{r:5}}/></AreaChart></ResponsiveContainer></div>:<div className="chart-snapshot">
        <div className="snapshot-hero"><span>Latest recorded day</span><b>{latestTrend?.date?new Date(latestTrend.date+'T00:00:00').toLocaleDateString(undefined,{month:'short',day:'numeric'}):'No data yet'}</b><small>{latestTrend?'A single active day is recorded. The trend line appears once inspections span multiple dates.':'Run your first inspection to populate activity.'}</small></div>
        <div className="snapshot-meters">
         <div className="snapshot-meter"><div><span>Inspections</span><b>{latestTrend?.inspections||0}</b></div><div className="snap-track"><i style={{width:`${latestTrend&&latestTrend.inspections?Math.max(6,latestTrend.inspections/trendMax*100):0}%`}}/></div></div>
         <div className="snapshot-meter orange"><div><span>Defect / review findings</span><b>{latestTrend?.defects||0}</b></div><div className="snap-track"><i style={{width:`${latestTrend&&latestTrend.defects?Math.max(6,latestTrend.defects/trendMax*100):0}%`}}/></div></div>
        </div>
       </div>}
       <div className="chart-legend"><span><i className="legend-teal"/> Inspections</span><span><i className="legend-amber"/> Defect / review findings</span></div>
      </section>
      <section className="surface category-surface">
       <div className="section-head"><div><h3>Product categories</h3><p>Inspection volume by enabled category</p></div><Boxes size={18}/></div>
       <div className="category-list">{cats.map((c,i)=>{const count=categoryCounts[c]||0;return <div className="category-row" key={c}><span className="category-index">0{i+1}</span><div className="category-info"><div className="category-top"><span>{pretty(c)}</span><b>{count} <small>run{count===1?'':'s'}</small></b></div><div className="category-bar"><i style={{width:`${count?Math.max(6,count/maxCategoryCount*100):0}%`}}/></div></div></div>})}</div>
      </section>
     </div>
     <section className="surface">
      <div className="section-head"><div><h3>Model workspaces</h3><p>Dedicated workspaces for each independent AI pipeline</p></div><span className="subtle-tag">3 PIPELINES</span></div>
      <div className="pipeline-cards">
       {PIPELINES.map(p=>{const Icon=p.icon;const st=overallStatus(p.id);return <button className="pipeline-card" key={p.id} onClick={()=>openPipeline(p.id)}><div className="pipeline-card-top"><span className="pipeline-card-icon"><Icon size={20}/></span><span className="pipeline-card-arrow"><ArrowUpRight size={16}/></span></div><b>{p.label}</b><small>{p.description}</small><em className={st.ok?'tab-status ok':'tab-status missing'}>{st.text}</em></button>})}
      </div>
     </section>
     <section className="surface"><div className="section-head"><div><h3>Recent inspections</h3><p>Latest quality inspection records</p></div><button className="text-action" onClick={()=>setPage('history')}>View all inspections <ArrowUpRight size={15}/></button></div><History rows={history.slice(0,6)}/></section>
    </>}

    {page==='inspect'&&<>
     <div className="page-intro"><div><h2>Choose an inspection pipeline</h2><p>Each pipeline is an independent model workspace. Select a tab, pick a product category and upload images.</p></div></div>
     <div className="pipeline-tabs" role="tablist" aria-label="Inspection pipelines">
      {PIPELINES.map(p=>{const Icon=p.icon;const st=pipelineStatus(p.id);return <button type="button" role="tab" aria-selected={activeModel===p.id} className={'pipeline-tab '+(activeModel===p.id?'active':'')} key={p.id} onClick={()=>choosePipeline(p.id)}><span className="pipeline-tab-icon"><Icon size={18}/></span><span className="pipeline-tab-copy"><b>{p.label}</b><small>{p.description}</small></span><em className={st.ok?'tab-status ok':'tab-status missing'}>{st.text}</em></button>})}
     </div>
     <div className="inspect-layout">
      <section className="surface upload-surface">
       <div className="section-head"><div><span className="kicker">IMAGE ACQUISITION</span><h3>{activePipeline.label} inspection</h3><p>{activeModel==='classifier'?'Upload a product image; the ResNet18 classifier automatically predicts its category and defect class.':'Upload one or multiple product images for AI-assisted analysis.'}</p></div><div className="upload-icon">{React.createElement(activePipeline.icon)}</div></div>
       {activeModel==='classifier'&&!classifierReady?<div className="classifier-empty">
        <div className="classifier-empty-icon"><Boxes size={26}/></div>
        <h3>{models?'Defect classification pipeline is not configured':'Checking classifier availability...'}</h3>
        <p>{models?<>The backend did not find a compatible ResNet18 classifier artifact. U-Net and PatchCore are still available; semantic defect names are never guessed when the classifier is unavailable.</>:'Reading the classifier registry from the backend.'}</p>
        {classifierInfo?.error&&<div className="classifier-error">{classifierInfo.error}</div>}
        <div className="classifier-steps"><span>01</span><div><b>Add classifier checkpoint</b><small>Place a ResNet18 checkpoint with fc.weight under trained_models/classifier.</small></div><span>02</span><div><b>Provide the label map</b><small>Embed class_to_idx in the checkpoint or add a labels JSON file.</small></div><span>03</span><div><b>Restart the backend</b><small>The model registry will mark this workspace ready automatically.</small></div></div>
        <button className="primary" type="button" onClick={()=>choosePipeline('unet')}>Open U-Net segmentation tab</button>
       </div>:<form className="inspection-form" onSubmit={inspect}>
        <div className="form-row single-row">
         {activeModel==='classifier'?<div className="active-model-box"><small>Prediction mode</small><b>Automatic classification</b><span>Category + defect predicted</span></div>:<label>Product category<select name="category" value={category} onChange={e=>setCategory(e.target.value)}>{cats.map(c=><option value={c} key={c}>{pretty(c)}</option>)}</select></label>}
         <div className="active-model-box"><small>Active model</small><b>{activePipeline.label}</b><span>{activePipeline.summary}</span></div>
        </div>
        {activeModel==='classifier'&&classifierReady&&<div className="classifier-ready"><Boxes size={17}/><div><b>{classifierInfo.checkpoint_name}</b><span>{classifierInfo.num_classes} labeled classes / confidence threshold {Math.round(Number(classifierInfo.confidence_threshold)*100)}% / low-confidence results route to manual review</span></div></div>}
        <label className={'file-drop '+(files.length?'has-files':'')}>
         <input name="files" type="file" accept="image/png,image/jpeg,image/webp,image/bmp" multiple onChange={pickFiles}/>
         <div className="file-drop-inner">
          <div className="upload-cloud"><Upload size={22}/></div>
          {files.length?<><b>{files.length} image{files.length>1?'s':''} selected</b><span>{files.map(f=>f.name).join(', ')}</span><small>Click to choose a different set of images.</small></>:<><b>Drop product images here or browse files</b><span>PNG, JPG, WEBP or BMP - Multiple files supported</span><small>Camera acquisition can be simulated by capturing an image with your device and selecting it here.</small></>}
         </div>
        </label>
        {previews.length>0&&<div className="selected-files-head"><b>Selected images</b><button type="button" onClick={clearFiles}>Clear all</button></div>}
        {previews.length>0&&<div className="upload-previews">{previews.map((p,i)=><figure key={p.url} className="upload-preview"><img src={p.url} alt={p.name}/><figcaption>{p.name}{shownResults[i]&&<span> - {pretty(shownResults[i].decision||shownResults[i].inspection_result)}</span>}</figcaption></figure>)}</div>}
        <div className="form-footer"><div className="secure-note"><ShieldCheck size={16}/> Files are validated before processing</div><button className="primary" disabled={busy||!files.length}>{busy?<><span className="spinner"/> {progress||'Processing...'}</>:<><Activity size={16}/> Run inspection</>}</button></div>
       </form>}
       <div className="model-note"><b>Separate model pipelines</b><span>U-Net, PatchCore and the ResNet18 classifier run independently from their own trained artifacts. Classifier labels come from the checkpoint label map; low-confidence predictions are routed to manual review without inventing a semantic defect name.</span></div>
      </section>
      <section className="surface guidance">
       {shownResults.length>0?<div className="results-stack">{shownResults.map((r,idx)=>{
        const resultLabel=r.inspection_result||(Number(r.defect_area_percent)>0?'Defective':'Normal');
        const defective=resultLabel==='Defective';
        const classifier=r.model_id==='classifier';
        const unet=r.model_id==='unet'||String(r.model||'').toLowerCase().includes('u-net');
        const cls=r.classification||{};
        const modelName=classifier?'Defect Classification':unet?'U-Net':'PatchCore';
        const preview=previews[idx];
        const conf=Number(cls.confidence??r.anomaly_score??0);
        const threshold=Number(cls.confidence_threshold??0.6);
        const predictedClass=cls.class_label?pretty(cls.class_label):null;
        const predictedCategory=cls.uncertain?null:cls.predicted_category;
        const candidate=cls.candidate_label?pretty(cls.candidate_label):null;
        const topK=cls.top_k||[];
        return <div className="result-card" key={r.id}>
         <div className="result-head">
          <div>
           <div className="result-heading"><CheckCircle2 size={18}/><b>Inspection completed</b></div>
           <h2 className={defective?'result-bad':'result-good'}>{resultLabel}</h2>
           <p>{r.filename} / {pretty(r.category)} / {modelName} / {r.model_version}</p>
          </div>
          <button type="button" className="ghost-btn" onClick={()=>openProtected(`/reports/inspections/${r.id}.pdf`)}><FileText size={14}/> PDF report</button>
         </div>
         {classifier&&<div className="classification-panel">
          <div className="classification-primary">
           <span>Predicted class</span>
           <b className={predictedClass?'':'condition-bad'}>{predictedClass||(cls.uncertain?'Uncertain - manual review':'Not available')}</b>
           <small>{predictedClass?`Confidence ${(conf*100).toFixed(1)}%${cls.is_normal?' / normal class':' / defect class'}`:candidate?`Top candidate: ${candidate} (${(conf*100).toFixed(1)}%) / below ${(threshold*100).toFixed(0)}% confidence threshold`:`Confidence ${(conf*100).toFixed(1)}%`}</small>
          </div>
          {topK.length>0&&<div className="class-probs">
           {topK.slice(0,5).map(item=><div className="class-prob-row" key={item.label}><span>{pretty(item.label)}</span><div className="prob-track"><i style={{width:`${Math.max(2,Number(item.probability)*100)}%`}}/></div><b>{(Number(item.probability)*100).toFixed(1)}%</b></div>)}
          </div>}
          {cls.note&&<p className="classifier-note">{cls.note}</p>}
         </div>}
         <div className={'result-gallery '+(classifier?'classifier-gallery':'')}>
          {preview?<button type="button" className="result-thumb" onClick={()=>window.open(preview.url,'_blank','noopener')} title={preview.name}><img src={preview.url} alt={preview.name}/><span>Original image</span></button>:<AuthImage path={r.artifacts?.original} label="Original image"/>}
          {!classifier&&(unet?<>
           {r.artifacts?.mask&&<AuthImage path={r.artifacts.mask} label="Predicted segmentation mask" mask/>}
           {r.artifacts?.heatmap&&<AuthImage path={r.artifacts.heatmap} label="Segmentation heatmap"/>}
           {r.artifacts?.overlay&&<AuthImage path={r.artifacts.overlay} label="Overlay"/>}
          </>:<>
           {r.artifacts?.overlay&&<AuthImage path={r.artifacts.overlay} label="PatchCore analysis"/>}
           {r.artifacts?.heatmap&&<AuthImage path={r.artifacts.heatmap} label="Anomaly heatmap"/>}
           {r.artifacts?.mask&&<AuthImage path={r.artifacts.mask} label={defective?'Defect localization':'Defect localization - No defect detected'} mask/>}
          </>)}
         </div>
         <div className="result-metrics">
          {classifier?<>
           <div><small>Classification result</small><b className={defective?'condition-bad':'condition-good'}>{resultLabel}</b></div>
           <div><small>Predicted class</small><b>{predictedClass||'Uncertain'}</b></div>
           <div><small>Confidence</small><b>{(conf*100).toFixed(1)}%</b></div>
           <div><small>Predicted category</small><b>{predictedCategory?pretty(predictedCategory):'Uncertain'}</b></div>
           <div><small>QC routing</small><b>{pretty(r.qc_decision)}</b></div>
           <div><small>Inference time</small><b>{Math.round(Number(r.latency_ms||0))} ms</b></div>
          </>:<>
           <div><small>Inspection result</small><b className={defective?'condition-bad':'condition-good'}>{resultLabel}</b></div>
           <div><small>{unet?'Max defect probability':'Anomaly score'}</small><b>{Number(r.anomaly_score).toFixed(4)}</b></div>
           <div><small>Defect area</small><b>{Number(r.defect_area_percent).toFixed(2)}%</b></div>
           <div><small>Severity</small><b>{pretty(r.severity)}</b></div>
           <div><small>Inference time</small><b>{Math.round(Number(r.latency_ms||0))} ms</b></div>
           <div><small>Regions found</small><b>{(r.regions||[]).length}</b></div>
          </>}
         </div>
         <div className="artifact-actions">
          {Object.entries(r.artifacts||{}).map(([k,v])=><button key={k} onClick={()=>openProtected(v)}>{pretty(k)}</button>)}
          {r.qc_decision&&<span className={'decision decision-'+r.qc_decision}>QC routing: {pretty(r.qc_decision)}</span>}
         </div>
        </div>
       })}</div>:<div className="result-placeholder"><div className="upload-cloud"><ImageIcon size={22}/></div><b>Your inspection result will appear here</b><span>Upload an image and run the selected pipeline to see the original image, mask, heatmap, overlay or classifier class probabilities.</span></div>}
      </section>
     </div>
    </>}

    {page==='history'&&<section className="surface"><div className="section-head"><div><h3>Inspection records</h3><p>Search and review previously processed products.</p></div><div className="search-box"><Search size={15}/><input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search records..."/></div></div><History rows={filtered}/></section>}

    {page==='models'&&<section className="surface">
     <div className="section-head"><div><h3>Model availability</h3><p>Registry status is based on files detected by the backend.</p></div><span className="subtle-tag">7 CATEGORIES / 3 PIPELINES</span></div>
     <div className="model-summary">
      <div><b>PatchCore</b><span>Normal-only anomaly detection</span></div>
      <div><b>U-Net</b><span>Supervised pixel segmentation</span></div>
      <div><b>ResNet18</b><span>{classifierReady?`${classifierInfo.checkpoint_name} / ${classifierInfo.num_classes} classes`:'Optional defect-type classifier'}</span></div>
     </div>
     <div className="table-wrap"><table><thead><tr><th>Product category</th><th>PatchCore memory bank</th><th>U-Net checkpoint</th><th>Classifier</th></tr></thead><tbody>{(models?.categories||[]).map(m=><tr key={m.category}><td><b>{pretty(m.category)}</b></td><td><Status ok={m.patchcore_available}/></td><td><Status ok={m.unet_available}/></td><td><Status ok={m.classifier_available}/>{m.classifier_available&&<small className="table-sub">{m.classifier_classes} classes</small>}</td></tr>)}</tbody></table></div>
     {classifierReady?<div className="notice notice-good"><CheckCircle2 size={17}/><span>ResNet18 defect classifier is available ({classifierInfo.checkpoint_name}, {classifierInfo.num_classes} classes, label source: {classifierInfo.label_source}). Predictions use the checkpoint label map; confidence below {Math.round(Number(classifierInfo.confidence_threshold)*100)}% or a category mismatch is routed to manual review without assigning a semantic defect label.</span></div>:<div className="notice"><AlertTriangle size={17}/><span>{classifierInfo?.error||'Defect-type classification requires a compatible trained classifier and label map. When those are absent, the system reports classification as unavailable instead of inventing a defect label.'}</span></div>}
     <div className="model-actions"><button className="primary" onClick={()=>openPipeline('unet')}><ImageIcon size={16}/> U-Net segmentation</button><button className="secondary" onClick={()=>openPipeline('patchcore')}><Activity size={16}/> PatchCore anomaly</button><button className="secondary" onClick={()=>openPipeline('classifier')}><Boxes size={16}/> Defect classification</button></div>
    </section>}

    {page==='analytics'&&<AdvancedQualityAnalytics onOpenHistory={()=>setPage('history')}/>}

    {page==='users'&&<section className="surface">
     <div className="section-head"><div><h3>User management</h3><p>Manage workspace accounts and role-based access.</p></div><span className="subtle-tag">ADMINISTRATOR</span></div>
     <div className="notice"><ShieldCheck size={17}/><span>Role changes are restricted to administrator accounts. Available roles: Administrator, Factory Supervisor and Quality Engineer.</span></div>
     <div className="table-wrap"><table><thead><tr><th>User</th><th>Email</th><th>Current role</th><th>Change access</th></tr></thead><tbody>{users.map(u=><tr key={u.id}><td><b>{u.full_name}</b></td><td>{u.email}</td><td>{pretty(u.role)}</td><td><select className="role-select" value={u.role} onChange={e=>changeRole(u.id,e.target.value)} disabled={u.id===user?.id}><option value="engineer">Quality Engineer</option><option value="supervisor">Factory Supervisor</option><option value="admin">Administrator</option></select></td></tr>)}</tbody></table></div>
    </section>}

    <footer className="app-footer"><span>VisionInspect AI {new Date().getFullYear()}</span><span>Manufacturing quality intelligence - Research prototype - Not safety-certified</span></footer>
   </main>
  </div>
 );
}

function Status({ok}){
 return <span className={ok?'status-good':'status-missing'}><i/>{ok?'Available':'Missing'}</span>;
}

function AuthImage({path,label,mask}){
 const[url,setUrl]=useState('');
 useEffect(()=>{
  let active=true;let created='';setUrl('');if(!path)return;
  api.get(path,{responseType:'blob'}).then(r=>{if(!active)return;created=URL.createObjectURL(r.data);setUrl(created)}).catch(()=>{if(active)setUrl('')});
  return()=>{active=false;if(created)URL.revokeObjectURL(created)};
 },[path]);
 function view(){if(url)window.open(url,'_blank','noopener')}
 return <button type="button" className={'result-thumb '+(mask?'mask-thumb':'')} onClick={view} disabled={!url} title={label}>{url?<img src={url} alt={label}/>:<span className="thumb-loading">Loading...</span>}<span>{label}</span></button>;
}

function History({rows}){
 if(!rows?.length)return <div className="empty-state"><ClipboardList size={28}/><b>No inspection records yet</b><span>Completed inspections will appear here.</span></div>;
 return <div className="table-wrap"><table>
  <thead><tr><th>Inspection</th><th>Category</th><th>Model</th><th>Result</th><th>Score</th><th>Area</th><th>Severity</th><th>QC routing</th><th>Timestamp</th></tr></thead>
  <tbody>{rows.map(r=>{
   const result=r.inspection_result||(Number(r.defect_area_percent)>0?'Defective':'Normal');
   const qc=r.qc_decision||r.decision;
   const classifier=r.model_id==='classifier';
   const cls=r.classification||{};
   const stamp=new Date(r.created_at).toLocaleString(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'});
   return <tr key={r.id}>
    <td><b>VI-{String(r.id).padStart(5,'0')}</b><small className="table-sub">{r.filename}</small></td>
    <td>{pretty(r.category)}</td>
    <td><span className="model-label">{r.model||pretty(r.model_id)}</span></td>
    <td><span className={result==='Defective'?'result-pill bad':'result-pill good'}>{result}</span>{classifier&&<small className="table-sub">{r.defect_type?pretty(r.defect_type):'No label / uncertain'}</small>}</td>
    <td>{classifier?`${(Number(r.anomaly_score)*100).toFixed(1)}%`:Number(r.anomaly_score).toFixed(3)}</td>
    <td>{classifier?'-':`${Number(r.defect_area_percent).toFixed(2)}%`}</td>
    <td>{classifier?'-':pretty(r.severity)}</td>
    <td><span className={'decision decision-'+qc}>{pretty(qc)}</span></td>
    <td><span className="date-cell" title={new Date(r.created_at).toLocaleString()}><Clock3 size={13}/>{stamp}</span></td>
   </tr>;
  })}</tbody>
 </table></div>;
}
