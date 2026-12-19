import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import AvatarViewer, { type Bubble, type Focus } from '../components/AvatarViewer'
import { BELT, PIECES } from '../lib/accessories'
import { api, type Looks, type SavedLook, type TryOn, type GarmentAttributes } from '../lib/api'

type Kind = { kind: string; label: string }

/** Where on the body a garment kind sits, for the close-up camera. */
function areaOf(kind: string | null): Exclude<Focus, 'body' | 'face'> {
  if (kind === 'boots' || kind === 'flats' || kind === 'trainers') return 'feet'
  if (kind === 'trousers' || kind === 'shorts' || kind === 'skirt') return 'bottom'
  if (kind === 'dress') return 'dress'
  return 'top'
}

function usePolledTryOn(id: number) {
  const [t, setT] = useState<TryOn | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tick, setTick] = useState(0)
  const refresh = useCallback(() => setTick((n) => n + 1), [])
  useEffect(() => {
    let alive = true
    let timer: number | undefined
    const load = () =>
      api<TryOn>(`/tryons/${id}`)
        .then((x) => {
          if (!alive) return
          setT(x)
          setError(null)
          if (x.status === 'processing') timer = window.setTimeout(load, 2000)
        })
        .catch((e) => alive && setError((e as Error).message))
    load()
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [id, tick])
  return { t, setT, error, refresh }
}

function KindPicker({ t, onPicked }: { t: TryOn; onPicked: (x: TryOn) => void }) {
  const [kinds, setKinds] = useState<Kind[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    api<{ kinds: Kind[] }>(`/tryons/kinds?tryon_id=${t.id}`).then((r) => setKinds(r.kinds), () => {})
  }, [t.id])
  async function pick(kind: string) {
    setBusy(true)
    setError(null)
    try {
      onPicked(await api<TryOn>(`/tryons/${t.id}/kind`, { method: 'POST', body: JSON.stringify({ kind }) }))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="stack tight">
      <span className="muted small">{t.status === 'failed' ? 'If it is one of these, pick it:' : 'Not right? It’s a:'}</span>
      <div className="chips">
        {kinds.map((k) => (
          <button
            key={k.kind}
            className={k.kind === t.kind ? 'chip on' : 'chip'}
            disabled={busy || k.kind === t.kind}
            onClick={() => pick(k.kind)}
          >
            {k.label}
          </button>
        ))}
      </div>
      {error && <p className="err small">{error}</p>}
    </div>
  )
}

// ---- Complete the look ----

/** The stylist's looks for a try-on, asked again every few seconds while their pictures are made. */
function useLooks(t: TryOn) {
  const [data, setData] = useState<Looks | null>(null)
  const active = t.status === 'ready' || t.pending_look != null
  useEffect(() => {
    if (!active) return
    let alive = true
    let timer: number | undefined
    const load = () =>
      api<Looks>(`/tryons/${t.id}/looks`).then(
        (r) => {
          if (!alive) return
          setData(r)
          if (r.preparing) timer = window.setTimeout(load, 5000)
        },
        () => alive && setData(null),
      )
    load()
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [t.id, active, t.model_url, t.kept])
  return active ? data : null
}

// best: the look the AI judged best and whether it is best tucked in: put on that way.
function useWear(t: TryOn, onWear: (x: TryOn) => void, best: { n: number; tucked: boolean } | null = null) {
  const [busy, setBusy] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  async function wear(n: number) {
    setBusy(n)
    setError(null)
    try {
      let x = await api<TryOn>(`/tryons/${t.id}/looks/${n}`, { method: 'POST' })
      if (best && n === best.n && x.status === 'ready' && x.tucked !== best.tucked)
        x = await api<TryOn>(`/tryons/${t.id}/tuck`, { method: 'POST', body: JSON.stringify({ tucked: best.tucked }) })
      onWear(x)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }
  return { wear, busy, error, working: t.status !== 'ready' || busy !== null, dressing: busy ?? t.pending_look }
}

type Wear = ReturnType<typeof useWear>

/** Width the look strip takes on the right of the 3D view (see .look-strip in index.css). */
// Small pictures of the avatar in each look, in a row under the 3D view (never over the figure):
// tap one to wear it.
function LookStrip({ data, w, onLike }: { data: Looks; w: Wear; onLike: (n: number) => void }) {
  const last = useRef<{ n: number; t: number } | null>(null)
  // One tap wears the look; a second soon after likes it too (a double tap, as on a photo).
  function tap(n: number) {
    const now = performance.now()
    const p = last.current
    if (p && p.n === n && now - p.t < 400) {
      last.current = null
      onLike(n)
      return
    }
    last.current = { n, t: now }
    if (!w.working && data.wearing !== n) w.wear(n)
  }
  const items = [
    { n: 0, title: 'Basics', picture: data.basics_picture_url },
    ...data.looks.map((l) => ({ n: l.n, title: `Look ${l.n}`, picture: l.picture_url, best: Boolean(l.best) })),
  ]
  return (
    <div className="look-strip" role="group" aria-label="Looks">
      {items.map((it) => (
        <button
          key={it.n}
          className={[data.wearing === it.n ? 'on' : '', 'best' in it && it.best ? 'best' : ''].join(' ').trim()}
          aria-disabled={w.working || data.wearing === it.n}
          aria-pressed={data.wearing === it.n}
          title={`${it.n ? `${it.title}: ${data.looks[it.n - 1].title}` : 'With plain basics'}${'best' in it && it.best ? ` · the AI’s best look${data.best_tucked == null ? '' : data.best_tucked ? ', tucked in' : ', not tucked in'}` : ''} · double-tap to like`}
          onClick={() => tap(it.n)}
        >
          {it.picture ? (
            <img src={it.picture} alt="" />
          ) : data.preparing || w.dressing === it.n ? (
            <span className="spinner small" aria-hidden />
          ) : (
            <span className="look-strip-empty">Tap to dress</span>
          )}
          <span className="look-strip-label">{w.dressing === it.n ? 'Dressing…' : it.title}</span>
        </button>
      ))}
    </div>
  )
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

// What the garment analysis read from the photo (only what it was sure enough of).
const ATTRIBUTE_NAMES: [string, string][] = [
  ['category', 'Type'],
  ['primary_colour', 'Colour'],
  ['secondary_colour', 'Second colour'],
  ['pattern', 'Pattern'],
  ['sleeves', 'Sleeves'],
  ['length', 'Length'],
  ['collar', 'Neckline'],
  ['fabric', 'Fabric'],
  ['fit', 'Fit'],
  ['style', 'Style'],
  ['formality', 'Formality'],
]
const words = (v: string) => v.replace(/_/g, ' ')

function Analysis({ a }: { a: GarmentAttributes }) {
  const rows = ATTRIBUTE_NAMES.filter(([k]) => typeof a[k] === 'string' && !['unknown', 'not_applicable'].includes(a[k] as string))
  const local = a.source !== 'fashion-siglip'
  return (
    <details className="small">
      <summary>What Wearlens sees in your photo</summary>
      <dl className="attributes">
        {rows.map(([k, label]) => {
          const c = a.confidence?.[k]
          return (
            <div key={k}>
              <dt>{label}</dt>
              <dd>
                {words(a[k] as string)}
                {c != null && <span className="muted"> · {Math.round(c * 100)}%</span>}
              </dd>
            </div>
          )
        })}
        {a.occasions?.length ? (
          <div>
            <dt>Occasions</dt>
            <dd>{a.occasions.join(', ')}</dd>
          </div>
        ) : null}
      </dl>
      <span className="muted">
        {local ? 'Read on this computer by Qwen3-VL; anything it wasn’t sure of is left out.' : 'Read by FashionSigLIP (the local vision model is off or unavailable).'}
      </span>
    </details>
  )
}

// The AI's accessories. On an avatar wearing them, nothing here: tapping one on the avatar says what it
// is and why, in a bubble beside it. Otherwise their names; one tapped says what it is and why.
function Accessories({ t, picked, onPick }: { t: TryOn; picked: string | null; onPick: (id: string | null) => void }) {
  const card = useRef<HTMLDivElement>(null)
  const picked_ = t.accessories.find((a) => a.id === picked) ?? null
  const x = picked_ && !picked_.on_avatar ? picked_ : null // (one on the avatar: its bubble there)
  useEffect(() => {
    if (x) card.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
    // on a phone the avatar is above the chips: bring it into sight, with the bubble on it
    else if (picked_) document.querySelector('.viewer')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [x, picked_])
  if (!t.accessories.length) return null
  // On an avatar wearing them, each is tapped there and said in its bubble: no list. Only what it
  // doesn't wear (the belt with the top over it) is named, in a line.
  if (t.accessories.some((a) => a.on_avatar)) {
    const off = t.accessories.filter((a) => !a.on_avatar)
    if (!off.length) return null
    return (
      <p className="muted small">
        Also goes with it:{' '}
        {off.map((a, i) => (
          <span key={a.id}>
            {i ? ', ' : ''}
            {a.name.toLowerCase()}
            {a.note ? ` (${a.note.charAt(0).toLowerCase()}${a.note.slice(1)})` : ''}
          </span>
        ))}
        .
      </p>
    )
  }
  return (
    <div className="stack tight">
      <h3>Accessories</h3>
      <div className="accessory-chips" role="group" aria-label="Accessories">
        {t.accessories.map((a) => (
          <button
            key={a.id}
            className={`accessory-chip${a.id === picked ? ' on' : ''}`}
            aria-pressed={a.id === picked}
            onClick={() => onPick(a.id === picked ? null : a.id)}
          >
            {a.on_avatar && <span className="worn-dot" aria-hidden="true" />}
            {a.name}
          </button>
        ))}
      </div>
      {x ? (
        <div className="accessory-card" ref={card}>
          <span>
            <b>{x.name}</b> <span className="muted small">· {x.material}</span>
          </span>
          <span className="small">{x.reason}</span>
          <span className="muted small">{x.on_avatar ? 'On your avatar' : x.note}</span>
        </div>
      ) : (
        <p className="muted small">
          {picked_ ? 'Shown on your avatar.' : 'Tap one, or tap it on your avatar, to see why it suits this garment.'}
        </p>
      )}
    </div>
  )
}

// When the try-on's generated files go (12 hours after it was made); saved looks keep their recipe.
function Expiry({ t }: { t: TryOn }) {
  const [now] = useState(() => Date.now()) // (when the page opened: near enough for "in days")
  if (t.expired)
    return <p className="muted small">This try-on’s generated files have expired. Looks you saved can be dressed again from Your looks.</p>
  if (!t.expires_at) return null
  const at = new Date(t.expires_at.endsWith('Z') || t.expires_at.includes('+') ? t.expires_at : `${t.expires_at}Z`)
  if (at.getTime() - now > 7 * 24 * 3600 * 1000) return null // (kept: not on a clock)
  return (
    <p className="muted small">
      The generated looks and your photo’s cut-out are deleted at{' '}
      {at.toLocaleString(undefined, { weekday: 'short', hour: '2-digit', minute: '2-digit' })}. Looks you save can be dressed again
      later; your avatar is never deleted.
    </p>
  )
}

// Like (save) what the avatar wears now (this look, tucked or not, sleeves rolled or not) to see again
// later: the button, a double tap on the avatar, or a double tap on a look's picture (which puts that
// look on first, then likes it once it's on).
function useLike(t: TryOn, looks: Looks | null, onPicked: (x: TryOn) => void, wear: (n: number) => Promise<void>) {
  const [savedFor, setSavedFor] = useState<string | null>(null) // the model saved, so a new one can be
  const [title, setTitle] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [burst, setBurst] = useState(0) // the heart shown over the avatar, once per like
  const [kept, setKept] = useState<number | null>(null) // looks deleted when keeping this one
  const [pending, setPending] = useState<number | null>(null) // a look double-tapped, liked once it's on
  const changed = looks != null && looks.wearing == null // an older look: pick it again first
  const done = savedFor === t.model_url
  const wearing = t.look ?? 0
  async function save() {
    if (busy || done || changed || t.status !== 'ready') return
    setBusy(true)
    setError(null)
    setBurst((b) => b + 1)
    try {
      const s = await api<SavedLook>('/saved', { method: 'POST', body: JSON.stringify({ tryon_id: t.id }) })
      setTitle(s.title === 'Basics' ? 'With basics' : s.title)
      setSavedFor(t.model_url)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  async function keep() {
    const n = looks?.others ?? 0
    const others = n === 1 ? 'the 1 other generated look' : `the ${n} other generated looks`
    if (!confirm(`Keep this look and delete ${others}? Looks you saved and your Avaturn avatar aren’t touched.`)) return
    setBusy(true)
    setError(null)
    try {
      const r = await api<{ saved: SavedLook; deleted: string[]; failed: string[] }>('/saved/keep', {
        method: 'POST',
        body: JSON.stringify({ tryon_id: t.id }),
      })
      setTitle(r.saved.title === 'Basics' ? 'With basics' : r.saved.title)
      setSavedFor(t.model_url)
      setKept(r.deleted.filter((f) => f.endsWith('.glb')).length)
      onPicked(await api<TryOn>(`/tryons/${t.id}`))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  /** A look's picture double-tapped: like it, putting it on first if it isn't worn. */
  function likeLook(n: number) {
    if (n === wearing && !changed) return void save()
    setPending(n)
    setBurst((b) => b + 1)
    if (t.status === 'ready' && n !== wearing) void wear(n)
  }
  // the double-tapped look is on (and its looks list caught up): like it now
  const ready = pending != null && t.status === 'ready' && wearing === pending && looks?.wearing === pending
  useEffect(() => {
    if (!ready) return
    const id = window.setTimeout(() => {
      setPending(null)
      void save()
    }, 0)
    return () => window.clearTimeout(id)
  }, [ready]) // eslint-disable-line react-hooks/exhaustive-deps -- (save as it is when the look is on)
  return { save, keep, likeLook, busy, error, done, changed, title, kept, burst }
}

type Like = ReturnType<typeof useLike>

function SaveLook({ t, looks, like }: { t: TryOn; looks: Looks | null; like: Like }) {
  const { save, keep, busy, error, done, changed, title, kept } = like
  return (
    <div className="stack tight">
      <div className="row">
        <button onClick={save} disabled={busy || done || changed || t.status !== 'ready'} title="Or double-tap your avatar">
          {done ? '♥ Liked' : busy ? 'Saving…' : '♡ Like this look'}
        </button>
        {!changed && (looks?.others ?? 0) > 0 && t.status === 'ready' && (
          <button className="ghost" onClick={keep} disabled={busy}>
            Keep only this look
          </button>
        )}
        {done && (
          <Link to="/looks" className="small">
            {title} saved{kept != null ? ` · ${kept} other look${kept === 1 ? '' : 's'} deleted` : ''} · see your looks
          </Link>
        )}
      </div>
      {changed && <span className="muted small">This look has changed since: pick it again to like it.</span>}
      {error && <p className="err small">{error}</p>}
    </div>
  )
}

function History({ current }: { current: number }) {
  const [list, setList] = useState<TryOn[]>([])
  useEffect(() => {
    api<TryOn[]>('/tryons').then(setList, () => {})
  }, [current])
  const others = list.filter((x) => x.photo_url)
  if (others.length < 2) return null
  return (
    <div className="stack tight">
      <span className="muted small">Recent try-ons</span>
      <div className="tryon-history">
        {others.map((x) => (
          <Link key={x.id} to={`/try-on/${x.id}`} className={x.id === current ? 'on' : ''} title={x.garment_name ?? ''}>
            <img src={x.photo_url!} alt={x.garment_name ?? 'garment'} />
          </Link>
        ))}
      </div>
    </div>
  )
}

function Detail({ id }: { id: number }) {
  const navigate = useNavigate()
  const { t, setT, error, refresh } = usePolledTryOn(id)
  const onPicked = (x: TryOn) => {
    setT(x)
    refresh()
  }
  async function remove() {
    if (!t || !confirm('Delete this try-on?')) return
    await api(`/tryons/${t.id}`, { method: 'DELETE' })
    navigate('/try-on', { replace: true })
  }
  if (error) return <p className="err">{error}</p>
  if (!t) return <div className="center muted">Loading…</div>
  return <DetailOf t={t} onPicked={onPicked} remove={remove} />
}

// Tuck the top into the bottom, or wear it over (the default): the avatar is dressed again that way.
// How the top is worn: tucked in or over the bottom, sleeves down or rolled up. Each way is built
// once and kept, so switching back is instant.
function WearSwitch({
  t,
  onPicked,
  path,
  field,
  label,
}: {
  t: TryOn
  onPicked: (x: TryOn) => void
  path: 'tuck' | 'sleeves'
  field: 'tucked' | 'rolled'
  label: string
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  async function set(on: boolean) {
    setBusy(true)
    setError(null)
    try {
      onPicked(await api<TryOn>(`/tryons/${t.id}/${path}`, { method: 'POST', body: JSON.stringify({ [field]: on }) }))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="stack tight">
      <label className="consent">
        <input
          type="checkbox"
          checked={t[field]}
          disabled={busy || t.status !== 'ready'}
          onChange={(e) => set(e.target.checked)}
        />
        <span>{label}</span>
      </label>
      {error && <p className="err small">{error}</p>}
    </div>
  )
}

function DetailOf({ t, onPicked, remove }: { t: TryOn; onPicked: (x: TryOn) => void; remove: () => void }) {
  const navigate = useNavigate()
  const [closeUpPick, setCloseUpPick] = useState<boolean | null>(null) // null: the default for the garment
  const [accessory, setAccessory] = useState<string | null>(null) // the accessory shown in detail
  const looks = useLooks(t)
  const bestN = looks?.looks.find((l) => l.best)?.n
  const w = useWear(t, onPicked, bestN != null && looks?.best_tucked != null ? { n: bestN, tucked: looks.best_tucked } : null)
  const like = useLike(t, looks, onPicked, w.wear)
  const picked = t.accessories.find(
    (a) => a.on_avatar && (a.id === accessory || (accessory === BELT && a.category === 'belt')),
  )
  // The trousers or shoes of the look being worn, tapped: what they are and why they go.
  const wornLook = looks?.wearing ? looks.looks.find((l) => l.n === looks.wearing) : undefined
  const slot = Object.keys(PIECES).find((k) => PIECES[k] === accessory)
  const piece = slot ? wornLook?.pieces.find((p) => p.slot === slot) : undefined
  const bubble: Bubble | null = picked
    ? { id: accessory!, title: picked.name, detail: picked.material, body: picked.reason, foot: picked.note }
    : piece && wornLook && piece.reason
      ? {
          id: accessory!,
          title: cap(`${piece.colour_name} ${piece.name.toLowerCase()}`),
          detail: `Look ${wornLook.n} · ${wornLook.title}`,
          body: piece.reason,
          foot: slot === 'bottom' && wornLook.picked_by === 'ai' ? 'Picked by the AI for your garment' : null,
        }
      : null
  const hasLooks = Boolean(looks?.looks.length)
  const pct = t.confidence != null ? Math.round(t.confidence * 100) : null
  const area = areaOf(t.kind)
  const closeUp = closeUpPick ?? area === 'feet' // shoes are small in the whole-body view
  const setCloseUp = (on: boolean) => setCloseUpPick(on)
  return (
    <div className="avatar-layout">
      <div className="viewer-col">
        <div className="viewer">
          {t.status === 'ready' && t.model_url ? (
            <>
              <AvatarViewer
                url={t.model_url}
                subject="your try-on"
                focus={closeUp ? area : 'body'}
                onPickAccessory={setAccessory}
                bubble={bubble}
                onCloseBubble={() => setAccessory(null)}
                onDoubleTap={like.save}
              />
              {like.burst > 0 && (
                <span key={like.burst} className="like-burst" aria-hidden>
                  ♥
                </span>
              )}
              <div className="viewer-toggle">
                <button className={closeUp ? 'ghost' : ''} onClick={() => setCloseUp(false)}>
                  Whole outfit
                </button>
                <button className={closeUp ? '' : 'ghost'} onClick={() => setCloseUp(true)}>
                  Close-up
                </button>
              </div>
            </>
          ) : (
            <div className="viewer-overlay" role="status">
              {t.status === 'processing' ? (
                <>
                  <div className="spinner" aria-hidden />
                  <span>
                    {t.pending_look != null
                      ? 'Dressing your avatar in this look… about 15 seconds.'
                      : 'Recognising the garment and dressing your avatar… about 20–30 seconds.'}
                  </span>
                </>
              ) : (
                <span>{t.error}</span>
              )}
            </div>
          )}
        </div>
        {looks && hasLooks && <LookStrip data={looks} w={w} onLike={like.likeLook} />}
        {looks?.preparing && <p className="muted small center">Dressing your avatar in each look…</p>}
        {w.error && <p className="err small center">{w.error}</p>}
      </div>
      <section className="card stack">
        <div className="row between">
          <h2>{t.garment_name ?? 'Try-on'}</h2>
          <span className="badge">{t.status === 'processing' ? 'Working…' : t.status === 'ready' ? 'On your avatar' : 'Not tried on'}</span>
        </div>
        <div className="tryon-summary">
          {t.photo_url ? <img src={t.photo_url} alt="The garment you photographed" /> : <div className="tryon-ph" />}
          <div className="stack tight">
            {t.label && (
              <span>
                Looks like: <b>{t.label}</b>
                {pct != null && !t.kind_from_user && <span className="muted small"> ({pct}% sure)</span>}
              </span>
            )}
            {t.kind_from_user && t.kind_label && <span className="muted small">You picked: {t.kind_label}</span>}
            {t.colour_hex && (
              <span className="row tight-row">
                Colour <span className="swatch" style={{ background: t.colour_hex }} aria-hidden />{' '}
                <span className="muted small">{t.colour_hex}</span>
              </span>
            )}
          </div>
        </div>
        {t.status === 'ready' && (
          <p className="muted small">
            Your avatar wears the closest garment Wearlens has, in your photo’s colour
            {t.pattern === 'patterned' ? (t.printed ? ', with its print' : '; this print couldn’t be copied') : ''}.
            {t.look ? ' The rest is the stylist’s look.' : ' The rest is what your avatar already wears; try the stylist’s looks.'}
          </p>
        )}
        {t.status === 'ready' && t.error && <p className="err small">{t.error}</p>}
        {t.can_tuck && t.status !== 'failed' && (
          <WearSwitch t={t} onPicked={onPicked} path="tuck" field="tucked" label="Tuck the top in" />
        )}
        {t.can_roll && t.status !== 'failed' && (
          <WearSwitch t={t} onPicked={onPicked} path="sleeves" field="rolled" label="Roll up the sleeves" />
        )}
        {t.status === 'ready' && <SaveLook t={t} looks={looks} like={like} />}
        {t.status !== 'processing' && <Accessories t={t} picked={accessory} onPick={setAccessory} />}
        {t.attributes && t.status !== 'processing' && <Analysis a={t.attributes} />}
        {t.status === 'ready' && <Expiry t={t} />}
        {t.status !== 'processing' && <KindPicker t={t} onPicked={onPicked} />}
        <div className="row">
          <button onClick={() => navigate('/capture')}>Photograph another</button>
          {t.status !== 'processing' && (
            <button className="ghost" onClick={remove}>
              Delete
            </button>
          )}
        </div>
        <History current={t.id} />
      </section>
    </div>
  )
}

export default function TryOnPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [empty, setEmpty] = useState(false)
  useEffect(() => {
    if (id) return
    api<TryOn[]>('/tryons').then(
      (list) => (list.length ? navigate(`/try-on/${list[0].id}`, { replace: true }) : setEmpty(true)),
      () => setEmpty(true),
    )
  }, [id, navigate])
  if (id) return <Detail key={id} id={Number(id)} />
  if (!empty) return <div className="center muted">Loading…</div>
  return (
    <section className="card stack narrow">
      <h2>Virtual try-on</h2>
      <p className="muted">
        Photograph a garment in the store and it appears on your avatar here. Tops, trousers, shorts, skirts, dresses
        and shoes work.
      </p>
      <div className="row">
        <button onClick={() => navigate('/capture')}>Photograph a garment</button>
      </div>
    </section>
  )
}
