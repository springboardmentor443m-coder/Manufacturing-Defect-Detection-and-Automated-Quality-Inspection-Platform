import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { ApiError, api, getToken, setToken } from './api'

const AuthContext = createContext(null)

export const ROLE_LABELS = {
  admin: 'Platform owner',
  quality_engineer: 'Quality Engineer',
  supervisor: 'Factory Supervisor',
}

// Mirrors backend/app/core/deps.py
export const can = {
  manageUsers: (u) => u?.role === 'admin',
  inspect: (u) => u?.role === 'admin' || u?.role === 'quality_engineer',
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(!!getToken())
  const [offline, setOffline] = useState(false)

  const logout = useCallback(() => { setToken(null); setUser(null) }, [])

  /** Restore the session. Only a real 401 ends it — a backend restart or network blip must not log people out. */
  const restore = useCallback(async () => {
    if (!getToken()) { setLoading(false); return }
    setLoading(true); setOffline(false)
    for (let attempt = 0; attempt < 5; attempt++) {
      try {
        setUser(await api.me())
        setLoading(false)
        return
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) { logout(); setLoading(false); return }
        await sleep(800 * (attempt + 1)) // server starting / unreachable: back off and retry
      }
    }
    setOffline(true)
    setLoading(false)
  }, [logout])

  useEffect(() => {
    restore()
    window.addEventListener('vi:logout', logout)
    return () => window.removeEventListener('vi:logout', logout)
  }, [restore, logout])

  const login = async (email, password) => {
    const { access_token } = await api.login(email, password)
    setToken(access_token)
    setUser(await api.me())
    setOffline(false)
  }

  return <AuthContext.Provider value={{ user, loading, offline, login, logout, retry: restore }}>{children}</AuthContext.Provider>
}

export const useAuth = () => useContext(AuthContext)
