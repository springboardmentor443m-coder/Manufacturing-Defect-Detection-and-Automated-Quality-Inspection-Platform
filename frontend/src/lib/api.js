import axios from 'axios';
// Default to a same-origin /api path so the Vite dev/preview proxy (or a production
// reverse proxy) can reach the backend from any host. VITE_API_URL overrides it when
// the frontend and backend are deployed on different origins.
const api=axios.create({baseURL:import.meta.env.VITE_API_URL||'/api'});
api.interceptors.request.use(c=>{const t=localStorage.getItem('vi_token'); if(t)c.headers.Authorization=`Bearer ${t}`; return c;});
api.interceptors.response.use(r=>r,e=>{
  if(e.response?.status===401&&localStorage.getItem('vi_token')&&!String(e.config?.url||'').includes('/auth/login')){
    localStorage.removeItem('vi_token');
    if(typeof window!=='undefined')window.location.reload();
  }
  return Promise.reject(e);
});
export default api;
