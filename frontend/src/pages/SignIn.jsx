import { useState } from 'react'
import { Factory, Lock, Mail } from 'lucide-react'

export default function SignIn() {
  const [form, setForm] = useState({ email: '', password: '', remember: false })

  function submit(e) {
    e.preventDefault()
    // Presentational page only — no authentication backend is wired up.
  }

  return <div className="flex min-h-screen items-center justify-center bg-[#f4f7fb] px-4 text-slate-800">
    <div className="w-full max-w-sm">
      <div className="mb-8 flex items-center justify-center gap-3">
        <div className="rounded-xl bg-blue-500 p-2"><Factory size={22} className="text-white"/></div>
        <div><div className="font-bold tracking-wide text-slate-900">VisionInspect <span className="text-blue-600">AI</span></div><div className="text-[10px] uppercase tracking-[.2em] text-slate-400">Quality intelligence</div></div>
      </div>
      <div className="rounded-xl border border-slate-200 bg-white p-8 shadow-sm">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Sign in</h1>
        <p className="mt-1 text-sm text-slate-500">Sign in to your VisionInspect AI workspace.</p>
        <form onSubmit={submit} className="mt-6 space-y-4">
          <label className="block text-sm font-semibold">Email
            <span className="relative mt-2 block"><Mail size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400"/><input type="email" required autoComplete="email" placeholder="you@company.com" value={form.email} onChange={e=>setForm({...form,email:e.target.value})} className="w-full rounded-lg border border-slate-200 p-3 pl-9 text-sm font-normal outline-none focus:border-blue-500"/></span>
          </label>
          <label className="block text-sm font-semibold">Password
            <span className="relative mt-2 block"><Lock size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400"/><input type="password" required autoComplete="current-password" placeholder="Enter your password" value={form.password} onChange={e=>setForm({...form,password:e.target.value})} className="w-full rounded-lg border border-slate-200 p-3 pl-9 text-sm font-normal outline-none focus:border-blue-500"/></span>
          </label>
          <div className="flex items-center justify-between text-sm">
            <label className="flex items-center gap-2 font-normal text-slate-600"><input type="checkbox" checked={form.remember} onChange={e=>setForm({...form,remember:e.target.checked})} className="h-4 w-4 rounded border-slate-300"/>Remember me</label>
            <a href="#" className="font-semibold text-blue-700 hover:underline">Forgot password?</a>
          </div>
          <button type="submit" className="w-full rounded-lg bg-blue-700 px-4 py-3 font-semibold text-white transition hover:bg-blue-800">Sign in</button>
        </form>
      </div>
      <p className="mt-4 text-center text-xs text-slate-400">Demo page · authentication backend is not wired up</p>
    </div>
  </div>
}
