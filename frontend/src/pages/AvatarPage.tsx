import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import AvatarViewer, { type Focus } from '../components/AvatarViewer'
import { api, ApiError, type Avatar } from '../lib/api'
import { useAuth } from '../lib/auth'

export default function AvatarPage() {
  const { user } = useAuth()
  const navigate = useNavigate()
  const [avatar, setAvatar] = useState<Avatar | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [focus, setFocus] = useState<Focus>('body')
  const [others, setOthers] = useState<Avatar[]>([])
  const [latest, setLatest] = useState<Avatar | null>(null) // the newest upload, while it's built or if it failed
  const [tick, setTick] = useState(0)

  useEffect(() => {
    api<Avatar>('/avatars/active')
      .then(setAvatar)
      .catch((e) => {
        if (!(e instanceof ApiError && e.status === 404)) setError((e as Error).message)
      })
      .finally(() => setLoading(false))
    // Earlier avatars that can be switched back to (built here or imported from Avaturn).
    api<Avatar[]>('/avatars').then(
      (list) => {
        setOthers(list.filter((a) => !a.is_active && a.model_url && (a.status === 'approved' || a.status === 'review')))
        const newest = [...list].sort((a, b) => b.id - a.id)[0]
        setLatest(newest && (newest.status === 'processing' || newest.status === 'failed') ? newest : null)
      },
      () => {},
    )
  }, [tick])

  // An upload becomes the avatar by itself once it's built (about a minute): check until then.
  useEffect(() => {
    if (latest?.status !== 'processing') return
    const timer = window.setTimeout(() => setTick((t) => t + 1), 3000)
    return () => window.clearTimeout(timer)
  }, [latest])

  async function use(a: Avatar) {
    try {
      setAvatar(await api<Avatar>(`/avatars/${a.id}/approve`, { method: 'POST' }))
      setTick((t) => t + 1)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function remove() {
    if (!avatar || !confirm('Delete your saved avatar? This cannot be undone.')) return
    try {
      await api(`/avatars/${avatar.id}`, { method: 'DELETE' })
      setAvatar(null)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const m = avatar?.measurements_cm
  return (
    <div className="avatar-layout">
      <div className="viewer">
        <AvatarViewer url={avatar?.model_url} focus={focus} />
        {avatar && (
          <div className="viewer-toggle">
            <button className={focus === 'body' ? '' : 'ghost'} onClick={() => setFocus('body')}>
              Full body
            </button>
            <button className={focus === 'face' ? '' : 'ghost'} onClick={() => setFocus('face')}>
              Face
            </button>
          </div>
        )}
      </div>
      <section className="card stack">
        <div className="row">
          <h2>Your avatar</h2>
          <span className="badge">{avatar ? 'Saved' : loading ? '…' : latest?.status === 'processing' ? 'Preparing' : 'Not created'}</span>
        </div>
        {latest?.status === 'processing' && (
          <div className="row">
            <div className="spinner" aria-hidden />
            <p className="muted">Preparing your {avatar ? 'new ' : ''}avatar from Avaturn. About a minute.</p>
          </div>
        )}
        {latest?.status === 'failed' && (
          <p className="err">
            Your last upload didn’t work: {latest.error} <Link to="/avatar/import">Try again</Link>
          </p>
        )}
        {loading ? (
          <p className="muted">Loading…</p>
        ) : avatar ? (
          <>
            <p className="muted">
              Hi {user?.name || 'there'} — this is your saved avatar. It loads automatically every visit; garments you
              photograph will be tried on it.
            </p>
            {m && (
              <p className="muted small">
                {Math.round(m.height)} cm · chest ≈ {Math.round(m.chest_circumference)} cm · waist ≈{' '}
                {Math.round(m.waist_circumference)} cm · hips ≈ {Math.round(m.hip_circumference)} cm
              </p>
            )}
            <div className="row">
              <button onClick={() => navigate('/capture')}>Try on a garment</button>
              <button className="ghost" onClick={() => navigate('/avatar/import')}>
                Edit avatar
              </button>
              <button className="ghost" onClick={remove}>
                Delete
              </button>
            </div>
          </>
        ) : latest?.status === 'processing' ? null : (
          <>
            <p className="muted">
              Hi {user?.name || 'there'}. Make your 3D avatar once on Avaturn from a few selfies; garments you photograph
              are then tried on it.
            </p>
            <div className="row">
              <button onClick={() => navigate('/avatar/import')}>Create my avatar</button>
            </div>
          </>
        )}
        {avatar?.source === 'avaturn' && (
          <p className="muted small">Your avatar from Avaturn. A garment you photograph replaces the matching piece of its outfit.</p>
        )}
        {others.length > 0 && (
          <div className="stack tight">
            <span className="muted small">Your other avatars</span>
            <ul className="saved-avatars">
              {others.map((a) => (
                <li key={a.id}>
                  <span className="small">
                    {a.source === 'avaturn' ? 'From Avaturn' : 'Built in Wearlens'} ·{' '}
                    {new Date(a.created_at).toLocaleDateString()}
                    {a.height_cm ? ` · ${Math.round(a.height_cm)} cm` : ''}
                  </span>
                  <button className="chip" onClick={() => use(a)}>
                    Use this one
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
        {error && <p className="err">{error}</p>}
        <p className="muted small">Drag to rotate, scroll or pinch to zoom.</p>
      </section>
    </div>
  )
}
