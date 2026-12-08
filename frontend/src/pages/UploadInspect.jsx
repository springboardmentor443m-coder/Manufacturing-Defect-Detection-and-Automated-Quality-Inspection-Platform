import React, { useState } from 'react'
import { api } from '../services/api'

export default function UploadInspect() {
  const [file, setFile] = useState(null);
  const [uploaded, setUploaded] = useState(null);
  const [result, setResult] = useState(null);
  const [msg, setMsg] = useState('');
  const [error, setError] = useState('');

  const doUpload = async (run) => {
    if (!file) return; setError(''); setMsg(''); setResult(null);
    try {
      const u = await api.upload(file);
      setUploaded(u); setMsg(`Uploaded image #${u.id}`);
      if (run) {
        const r = await api.inspect(u.id);
        setResult(r); setMsg(`Inspection #${r.id} completed`);
      }
    } catch (e) { setError('Upload/inspection failed. Check permissions and backend.'); }
  };

  return (
    <div>
      <h2>Image Upload & Inspection</h2>
      <div className="panel">
        <h3>Single Upload</h3>
        <p>Supported: jpg, png, bmp. Camera integration simulated via file upload.</p>
        <input type="file" accept="image/*" onChange={e=>setFile(e.target.files[0])} />
        <div style={{marginTop:8}}>
          <button onClick={()=>doUpload(false)}>Upload</button>{' '}
          <button onClick={()=>doUpload(true)}>Upload & Run Inspection</button>
        </div>
        {uploaded && <div style={{marginTop:8}}>Stored: {uploaded.file_path} ({uploaded.width}x{uploaded.height})</div>}
      </div>
      {msg && <div className="panel">{msg}</div>}
      {error && <div className="panel error">{error}</div>}
      {result && (
        <div className="panel">
          <h3>Inspection Result</h3>
          <div>Decision: <strong>{result.decision}</strong></div>
          <div>Severity: {result.overall_severity_level ? <span className={`badge ${result.overall_severity_level}`}>{result.overall_severity_level} ({result.overall_severity_score})</span> : 'N/A'}</div>
          <p>{result.summary}</p>
        </div>
      )}
      <div className="panel">
        <h3>Batch Upload</h3>
        <p>Use API <code>POST /images/batch-upload</code> (multiple files) or extend this UI to queue and run batch inspections.</p>
      </div>
    </div>
  );
}
