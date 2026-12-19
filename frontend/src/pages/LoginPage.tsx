import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Navigate } from 'react-router-dom'
import { api } from '../lib/api'
import { useAuth } from '../lib/auth'

type PublicConfig = { google_client_id: string | null }

type GoogleId = {
  accounts: {
    id: {
      initialize: (opts: { client_id: string; callback: (r: { credential: string }) => void }) => void
      renderButton: (el: HTMLElement, opts: Record<string, unknown>) => void
    }
  }
}

function loadGoogleScript(): Promise<GoogleId> {
  const w = window as unknown as { google?: GoogleId }
  if (w.google) return Promise.resolve(w.google)
  return new Promise((resolve, reject) => {
    const s = document.createElement('script')
    s.src = 'https://accounts.google.com/gsi/client'
    s.async = true
    s.onload = () => resolve((window as unknown as { google: GoogleId }).google)
    s.onerror = () => reject(new Error('Could not load Google sign-in'))
    document.head.appendChild(s)
  })
}

export default function LoginPage() {
  const { user, login, register, loginWithGoogle } = useAuth()
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [name, setName] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [googleId, setGoogleId] = useState<string | null>(null)
  const googleBtn = useRef<HTMLDivElement>(null)

  useEffect(() => {
    api<PublicConfig>('/config')
      .then((c) => setGoogleId(c.google_client_id))
      .catch(() => setGoogleId(null))
  }, [])

  useEffect(() => {
    if (!googleId || !googleBtn.current) return
    loadGoogleScript()
      .then((g) => {
        g.accounts.id.initialize({
          client_id: googleId,
          callback: (r) => loginWithGoogle(r.credential).catch((e: Error) => setError(e.message)),
        })
        if (googleBtn.current) {
          g.accounts.id.renderButton(googleBtn.current, { theme: 'filled_black', size: 'large', width: 320 })
        }
      })
      .catch((e: Error) => setError(e.message))
  }, [googleId, loginWithGoogle])

  if (user) return <Navigate to="/avatar" replace />

  async function submit(e: FormEvent) {
    e.preventDefault()
    setError(null)
    setBusy(true)
    try {
      if (mode === 'login') await login(email, password)
      else await register(email, password, name)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="auth-wrap">
      <form className="card stack auth-card" onSubmit={submit}>
        <div>
          <img src="/logo.svg" alt="" className="logo-big" />
          <h1>
            Wear<span className="brand"><b>lens</b></span>
          </h1>
          <p className="muted">Spot a garment, snap it, see it on your own 3D avatar.</p>
        </div>
        {mode === 'register' && (
          <label>
            Name
            <input value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" />
          </label>
        )}
        <label>
          Email
          <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" />
        </label>
        <label>
          Password
          <input
            type="password"
            required
            minLength={8}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
          />
        </label>
        {error && <p className="err">{error}</p>}
        <button type="submit" disabled={busy}>
          {mode === 'login' ? 'Log in' : 'Create account'}
        </button>
        <button type="button" className="ghost" onClick={() => setMode(mode === 'login' ? 'register' : 'login')}>
          {mode === 'login' ? 'New here? Create an account' : 'Have an account? Log in'}
        </button>
        {/* (Google sign-in only once GOOGLE_CLIENT_ID is set in backend/.env) */}
        {googleId && (
          <>
            <div className="divider">or</div>
            <div ref={googleBtn} className="row" style={{ justifyContent: 'center' }} />
          </>
        )}
      </form>
    </div>
  )
}
