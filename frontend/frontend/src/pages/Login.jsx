import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../services/api'

export default function Login() {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const navigate = useNavigate()

  const doLogin = async (e) => {
    e.preventDefault()
    setError(''); setBusy(true)
    try {
      await api.login(email, password)
      navigate('/dashboard', { replace: true })
    } catch (err) {
      setError(err.message || 'Login failed')
    } finally { setBusy(false) }
  }

  return (
    <div className="panel">
      <h2>Sign in</h2>
      <p>Sign in to continue to VisionInspect AI</p>
      <form onSubmit={doLogin}>
        <label htmlFor="email">Email</label>
        <input id="email" type="email" required value={email} onChange={e => setEmail(e.target.value)} />
        <label htmlFor="password">Password</label>
        <input id="password" type="password" required value={password} onChange={e => setPassword(e.target.value)} />
        <div style={{ marginTop: 8 }}>
          <button type="submit" disabled={busy}>{busy ? 'Signing in...' : 'Sign In'}</button>
        </div>
      </form>
      {error && <div className="error" style={{ marginTop: 8 }}>{error}</div>}
    </div>
  )
}
