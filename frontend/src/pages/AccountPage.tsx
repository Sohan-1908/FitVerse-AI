import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type Account } from '../lib/api'
import { useAuth } from '../lib/auth'

// What each recorded consent was for, in the words the user agreed to.
const CONSENTS: Record<string, string> = {
  avatar_import: 'Storing your avatar, a likeness of you, to show garments on it',
  avatar_capture: 'Processing your face and body photos to make your avatar',
}

const CONFIRM = 'DELETE'

/** Each kind of consent once (one is recorded per avatar made): [kind, latest date, how many times]. */
function agreed(a: Account): [string, string, number][] {
  const by = new Map<string, [string, string, number]>()
  for (const c of a.consents) {
    if (!c.granted) continue
    const seen = by.get(c.kind)
    by.set(c.kind, [c.kind, c.created_at, (seen?.[2] ?? 0) + 1]) // the list is oldest first
  }
  return [...by.values()]
}

export default function AccountPage() {
  const { logout } = useAuth()
  const [a, setA] = useState<Account | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [typed, setTyped] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => {
    api<Account>('/account').then(setA, (e) => setError((e as Error).message))
  }, [])
  async function remove() {
    setBusy(true)
    setError(null)
    try {
      await api('/account', { method: 'DELETE', body: JSON.stringify({ confirm: typed }) })
      await logout()
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }
  if (!a) return error ? <p className="err">{error}</p> : <div className="center muted">Loading…</div>
  return (
    <div className="stack narrow">
      <section className="card stack">
        <h2>Your data</h2>
        <p className="muted small">
          Signed in as <b>{a.email}</b> since {new Date(a.created_at).toLocaleDateString()}.
        </p>
        <div className="data-counts">
          <div>
            <b>{a.avatars}</b>
            <span className="muted small">avatars</span>
          </div>
          <div>
            <b>{a.tryons}</b>
            <span className="muted small">try-ons</span>
          </div>
          <div>
            <b>{a.saved_looks}</b>
            <span className="muted small">saved looks</span>
          </div>
          <div>
            <b>{a.stored_mb} MB</b>
            <span className="muted small">of files</span>
          </div>
        </div>
        <div className="stack tight small">
          <b>What Wearlens keeps</b>
          <ul className="how-to">
            <li>
              Your avatar: the files you exported from Avaturn (a likeness of you) and the models made from them. Delete
              an avatar on the <Link to="/avatar">Avatar</Link> page.
            </li>
            <li>
              Each try-on: the garment cut out of your photo and the models of your avatar wearing it. The store photo
              itself is deleted as soon as the garment is cut out, since it may show other people. Delete a try-on on
              its page.
            </li>
            <li>Your saved looks, and the consents below. Nothing is shared with anyone else.</li>
          </ul>
        </div>
        <div className="stack tight small">
          <b>What you agreed to</b>
          {a.consents.length ? (
            <ul className="how-to">
              {agreed(a).map(([kind, last, n]) => (
                <li key={kind}>
                  {CONSENTS[kind] ?? kind}{' '}
                  <span className="muted">
                    ({n > 1 ? `${n} times, last ` : ''}
                    {new Date(last).toLocaleDateString()})
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <span className="muted">Nothing yet: you’re asked before your avatar is stored.</span>
          )}
          <span className="muted">Withdraw it by deleting your avatar, or your whole account below.</span>
        </div>
        <div className="row">
          <a className="btn" href="/api/account/export" download="fitverse-data.zip">
            Download my data
          </a>
          <span className="muted small">A zip of your account, avatars, try-ons and saved looks.</span>
        </div>
      </section>
      <section className="card stack danger">
        <h3>Delete my account</h3>
        <p className="muted small">
          Deletes your account and everything above: avatars, Avaturn files, try-ons, saved looks and consents. It
          can’t be undone.
        </p>
        <label className="stack tight small">
          <span>
            Type <b>{CONFIRM}</b> to confirm
          </span>
          <input value={typed} onChange={(e) => setTyped(e.target.value)} autoComplete="off" />
        </label>
        {error && <p className="err small">{error}</p>}
        <div className="row">
          <button className="danger-btn" disabled={busy || typed !== CONFIRM} onClick={remove}>
            {busy ? 'Deleting…' : 'Delete my account'}
          </button>
        </div>
      </section>
    </div>
  )
}
