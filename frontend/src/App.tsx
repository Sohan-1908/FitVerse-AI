import { lazy, Suspense } from 'react'
import { Navigate, NavLink, Outlet, Route, Routes } from 'react-router-dom'
import NavIcon, { type NavIconName } from './components/NavIcon'
import { useAuth } from './lib/auth'
import LoginPage from './pages/LoginPage'

// Heavy pages load on demand, so phones don't download three.js and MediaPipe just to log in.
const AvatarPage = lazy(() => import('./pages/AvatarPage'))
const ImportAvatar = lazy(() => import('./pages/ImportAvatar'))
const SystemCheck = lazy(() => import('./pages/SystemCheck'))
const CaptureGarment = lazy(() => import('./pages/CaptureGarment'))
const TryOnPage = lazy(() => import('./pages/TryOnPage'))
const LooksPage = lazy(() => import('./pages/LooksPage'))
const AccountPage = lazy(() => import('./pages/AccountPage'))

const NAV: { to: string; label: string; icon: NavIconName }[] = [
  { to: '/avatar', label: 'Avatar', icon: 'avatar' },
  { to: '/capture', label: 'Capture', icon: 'capture' },
  { to: '/try-on', label: 'Try-on', icon: 'try-on' },
  { to: '/looks', label: 'Looks', icon: 'looks' },
]

function Shell() {
  const { user, logout } = useAuth()
  return (
    <div className="shell">
      <header className="topbar">
        <span className="brand">
          <img src="/logo.svg" alt="" className="logo" />
          Wear<b>lens</b>
        </span>
        {/* icons, each named in a tooltip on hover or focus (and to screen readers) */}
        <nav className="nav-desktop">
          {[...NAV, { to: '/system', label: 'System', icon: 'system' as const }].map((n) => (
            <NavLink key={n.to} to={n.to} aria-label={n.label} data-label={n.label}>
              <NavIcon name={n.icon} />
            </NavLink>
          ))}
        </nav>
        <div className="user">
          <NavLink to="/account" className="muted" title="Your data and privacy">
            {user?.name || user?.email}
          </NavLink>
          <NavLink to="/account" className="phone-only small">
            Your data
          </NavLink>
          <button className="ghost" onClick={logout}>
            Log out
          </button>
        </div>
      </header>
      <main className="content">
        <Suspense fallback={<div className="center muted">Loading…</div>}>
          <Outlet />
        </Suspense>
      </main>
      <nav className="nav-mobile">
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to}>
            <span className="icon">
              <NavIcon name={n.icon} size={21} />
            </span>
            {n.label}
          </NavLink>
        ))}
      </nav>
    </div>
  )
}

function RequireAuth() {
  const { user, loading } = useAuth()
  if (loading) return <div className="center muted">Loading…</div>
  if (!user) return <Navigate to="/login" replace />
  return <Shell />
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route element={<RequireAuth />}>
        <Route path="/avatar" element={<AvatarPage />} />
        {/* Avatars are made on Avaturn; the old photo capture (pages/CreateAvatar) is no longer offered. */}
        <Route path="/avatar/create" element={<Navigate to="/avatar/import" replace />} />
        <Route path="/avatar/import" element={<ImportAvatar />} />
        <Route path="/capture" element={<CaptureGarment />} />
        <Route path="/try-on" element={<TryOnPage />} />
        <Route path="/try-on/:id" element={<TryOnPage />} />
        <Route path="/stylist" element={<Navigate to="/try-on" replace />} /> {/* (the looks are on the try-on) */}
        <Route path="/looks" element={<LooksPage />} />
        <Route path="/account" element={<AccountPage />} />
        <Route path="/system" element={<SystemCheck />} />
        <Route path="*" element={<Navigate to="/avatar" replace />} />
      </Route>
    </Routes>
  )
}
