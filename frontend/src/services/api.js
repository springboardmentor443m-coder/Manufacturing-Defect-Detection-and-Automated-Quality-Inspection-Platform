const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

export function getToken() { return localStorage.getItem('token'); }
export function setToken(t) { localStorage.setItem('token', t); }
export function clearToken() { localStorage.removeItem('token'); }

async function request(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  const token = getToken();
  if (token) headers['Authorization'] = `Bearer ${token}`;
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!res.ok) throw new Error(await res.text() || res.statusText);
  const ct = res.headers.get('content-type') || '';
  return ct.includes('application/json') ? res.json() : res.text();
}

async function loginRequest(email, password) {
  const res = await fetch(`${API_BASE}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok || !data || !data.access_token) {
    throw new Error((data && data.detail) || res.statusText || 'Login failed');
  }
  setToken(data.access_token);
  return data;
}

export const api = {
  me: () => request('/auth/me'),
  login: loginRequest,
  dashboard: () => request('/dashboard/summary'),
  inspections: () => request('/inspections'),
  upload: (file) => { const fd = new FormData(); fd.append('file', file); return request('/images/upload', { method: 'POST', body: fd }); },
  inspect: (imageId) => request('/inspections', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({image_id: imageId}) }),
};
