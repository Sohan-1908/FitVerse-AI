import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import AvatarViewer from '../components/AvatarViewer'
import { api, inWords, type SavedLook, type TryOn } from '../lib/api'

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

/** What goes with the garment, in words: "white football jersey + black running trainers". */
function withWhat(s: SavedLook): string {
  if (!s.pieces.length) return 'with what your avatar already wears'
  return s.pieces.map((p) => `${p.colour_name} ${p.name.toLowerCase()}`).join(' + ')
}

function how(s: SavedLook): string {
  return [s.tucked ? 'tucked in' : '', s.rolled ? 'sleeves rolled up' : ''].filter(Boolean).join(', ')
}

/** The user's saved looks, asked again every few seconds while one is being dressed again. */
function useSaved() {
  const [list, setList] = useState<SavedLook[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tick, setTick] = useState(0)
  const refresh = useCallback(() => setTick((n) => n + 1), [])
  useEffect(() => {
    let alive = true
    let timer: number | undefined
    const load = () =>
      api<SavedLook[]>('/saved').then(
        (r) => {
          if (!alive) return
          setList(r)
          setError(null)
          if (r.some((s) => s.building)) timer = window.setTimeout(load, 4000)
        },
        (e) => alive && setError((e as Error).message),
      )
    load()
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [tick])
  return { list, setList, error, refresh }
}

function SavedCard({
  s,
  picked,
  onPick,
  onChange,
}: {
  s: SavedLook
  picked: boolean
  onPick: () => void
  onChange: () => void
}) {
  const navigate = useNavigate()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  async function run(f: () => Promise<void>) {
    setBusy(true)
    setError(null)
    try {
      await f()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const wear = () =>
    run(async () => {
      const t = await api<TryOn>(`/saved/${s.id}/wear`, { method: 'POST' })
      navigate(`/try-on/${t.id}`)
    })
  const redress = () =>
    run(async () => {
      await api(`/saved/${s.id}/redress`, { method: 'POST' })
      onChange()
    })
  const remove = () =>
    run(async () => {
      if (!confirm('Remove this saved look?')) return
      await api(`/saved/${s.id}`, { method: 'DELETE' })
      onChange()
    })
  const extra = how(s)
  return (
    <article className={picked ? 'saved-card on' : 'saved-card'}>
      <button className="saved-picture" onClick={onPick} disabled={!s.available} aria-pressed={picked}
        title={s.available ? (picked ? 'Remove from the comparison' : 'Add to the comparison') : ''}>
        {s.picture_url ? (
          <img src={s.picture_url} alt={`Your avatar in the ${s.title.toLowerCase()} look`} />
        ) : (
          <span className="saved-missing">{s.building ? <span className="spinner small" aria-hidden /> : 'Not built'}</span>
        )}
        {s.available && <span className="saved-check">{picked ? '✓ Comparing' : 'Compare'}</span>}
      </button>
      <div className="stack tight">
        <div className="row between">
          <b>{s.title === 'Basics' ? 'With basics' : s.title}</b>
          <span className="muted small">{new Date(s.created_at).toLocaleDateString()}</span>
        </div>
        <span className="small">
          {s.garment_name}
          {extra && <span className="muted"> ({extra})</span>}
        </span>
        <span className="muted small">
          {s.pieces.map((p) => (
            <span key={p.slot} className="swatch" style={{ background: p.colour_hex }} aria-hidden />
          ))}{' '}
          {cap(withWhat(s))}.
        </span>
        {s.extras.length > 0 && <span className="muted small">Finish it with {inWords(s.extras)}.</span>}
        <div className="row">
          {s.available ? (
            <button onClick={wear} disabled={busy}>
              Wear it
            </button>
          ) : (
            <button onClick={redress} disabled={busy || s.building}>
              {s.building ? 'Dressing…' : 'Dress again'}
            </button>
          )}
          <button className="ghost" onClick={remove} disabled={busy}>
            Remove
          </button>
        </div>
        {error && <p className="err small">{error}</p>}
      </div>
    </article>
  )
}

// Two saved looks side by side, each in 3D: turn them to compare.
function Compare({ a, b, close }: { a: SavedLook; b: SavedLook; close: () => void }) {
  return (
    <section className="card stack">
      <div className="row between">
        <h2>Compare</h2>
        <button className="ghost" onClick={close}>
          Close
        </button>
      </div>
      <div className="compare">
        {[a, b].map((s) => (
          <div key={s.id} className="stack tight">
            <div className="viewer compare-viewer">
              <AvatarViewer url={s.model_url} subject="this look" />
            </div>
            <b>{s.title === 'Basics' ? 'With basics' : s.title}</b>
            <span className="muted small">
              {s.garment_name}, {withWhat(s)}.
            </span>
          </div>
        ))}
      </div>
    </section>
  )
}

export default function LooksPage() {
  const { list, error, refresh } = useSaved()
  const [picked, setPicked] = useState<number[]>([])
  if (error) return <p className="err">{error}</p>
  if (!list) return <div className="center muted">Loading…</div>
  const shown = list.filter((s) => picked.includes(s.id) && s.available)
  function pick(id: number) {
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-2)))
  }
  if (!list.length)
    return (
      <section className="card stack narrow">
        <h2>Saved looks</h2>
        <p className="muted">
          Looks you save from a try-on are kept here, to see again on a later visit and compare side by side. Open a
          try-on and tap <b>Save this look</b>.
        </p>
        <div className="row">
          <Link to="/try-on" className="btn">
            Go to your try-ons
          </Link>
        </div>
      </section>
    )
  return (
    <div className="stack">
      {shown.length === 2 && <Compare a={shown[0]} b={shown[1]} close={() => setPicked([])} />}
      <section className="card stack">
        <div className="row between">
          <h2>Saved looks</h2>
          <span className="muted small">
            {shown.length === 2 ? 'Comparing two looks' : `Pick ${2 - shown.length} to compare side by side`}
          </span>
        </div>
        <div className="saved-grid">
          {list.map((s) => (
            <SavedCard key={s.id} s={s} picked={picked.includes(s.id)} onPick={() => pick(s.id)} onChange={refresh} />
          ))}
        </div>
      </section>
    </div>
  )
}
