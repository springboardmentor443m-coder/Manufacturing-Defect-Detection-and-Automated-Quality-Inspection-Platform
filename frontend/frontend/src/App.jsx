import React, { useEffect, useState } from 'react'
import { Routes, Route, Navigate, Link, useLocation, useNavigate } from 'react-router-dom'
import Dashboard from './pages/Dashboard'
import UploadInspect from './pages/UploadInspect'
import Login from './pages/Login'
import { getToken, clearToken, api } from './services/api'

function Layout({ user, onLogout, children }) {
  const loc = useLocation();
  const nav = (p, label) => <Link className={loc.pathname===p?'active':''} to={p}>{label}</Link>;
  return (
    <div className="layout">
      <aside className="sidebar">
        <h3>VisionInspect AI</h3>
        {nav('/dashboard','Dashboard')}
        {nav('/upload','Upload / Inspect')}
        <div style={{marginTop:16,fontSize:12}}>Role: {user?.role}</div>
      </aside>
      <main className="main">
        <div className="topbar"><div>{user?.full_name}</div><button className="secondary" onClick={onLogout}>Logout</button></div>
        {children}
      </main>
    </div>
  );
}

export default function App() {
  const [user, setUser] = useState(null);
  const loc = useLocation();
  const navigate = useNavigate();

  useEffect(() => {
    const t = getToken();
    if (!t) { setUser(null); return; }
    api.me().then(setUser).catch(()=>clearToken());
  }, [loc.pathname]);

  const logout = () => { clearToken(); setUser(null); navigate('/'); };

  return (
    <Routes>
      <Route path="/" element={user ? <Navigate to="/dashboard"/> : <Login/>} />
      <Route path="/dashboard" element={user ? <Layout user={user} onLogout={logout}><Dashboard/></Layout> : <Navigate to="/"/>} />
      <Route path="/upload" element={user ? <Layout user={user} onLogout={logout}><UploadInspect/></Layout> : <Navigate to="/"/>} />
      <Route path="*" element={user ? <Navigate to="/dashboard"/> : <Navigate to="/"/>} />
    </Routes>
  );
}
