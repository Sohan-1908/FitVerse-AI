import { useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import AvatarViewer, { type Focus } from '../components/AvatarViewer'
import GuidedCamera from '../components/GuidedCamera'
import { api, type Avatar } from '../lib/api'
import type { Shot } from '../lib/captureChecks'

type Step = 'intro' | Shot | 'check' | 'building' | 'review'
const SHOTS: Shot[] = ['face', 'front', 'side']
const LABEL: Record<Shot, string> = { face: 'Face', front: 'Front', side: 'Side' }
const MEASURE_LABELS: [string, string][] = [
  ['height', 'Height'],
  ['shoulder_width', 'Shoulders'],
  ['chest_circumference', 'Chest (est.)'],
  ['waist_circumference', 'Waist (est.)'],
  ['hip_circumference', 'Hips (est.)'],
]

// One object URL per photo blob. Only a handful of photos exist per session, so they are not
// revoked (revoking inside effects breaks under React StrictMode's double effect run).
const thumbUrls = new WeakMap<Blob, string>()
function thumbUrl(blob: Blob): string {
  let u = thumbUrls.get(blob)
  if (!u) {
    u = URL.createObjectURL(blob)
    thumbUrls.set(blob, u)
  }
  return u
}

function Thumb({ blob }: { blob: Blob }) {
  return <img src={thumbUrl(blob)} alt="" className="thumb" />
}

export default function CreateAvatar() {
  const navigate = useNavigate()
  const [step, setStep] = useState<Step>('intro')
  const [consent, setConsent] = useState(false)
  const [height, setHeight] = useState('')
  const [bodyType, setBodyType] = useState<'male' | 'female' | null>(null)
  const [photos, setPhotos] = useState<Partial<Record<Shot, Blob>>>({})
  const [retakeOnly, setRetakeOnly] = useState(false)
  const [avatar, setAvatar] = useState<Avatar | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [focus, setFocus] = useState<Focus>('body')

  const heightNum = Number(height)
  const heightOk = heightNum >= 100 && heightNum <= 230

  // Stable per-shot capture handler (GuidedCamera restarts the camera if this changes).
  const onCapture = useCallback(
    (blob: Blob) => {
      if (step === 'intro' || step === 'check' || step === 'building' || step === 'review') return
      setPhotos((p) => ({ ...p, [step]: blob }))
      const next = SHOTS[SHOTS.indexOf(step) + 1]
      setStep(retakeOnly || !next ? 'check' : next)
    },
    [step, retakeOnly],
  )

  // Poll the build until it leaves "processing".
  useEffect(() => {
    if (step !== 'building' || !avatar) return
    const t = setInterval(async () => {
      try {
        const a = await api<Avatar>(`/avatars/${avatar.id}`)
        if (a.status !== 'processing') {
          setAvatar(a)
          setStep(a.status === 'failed' ? 'check' : 'review')
          if (a.status === 'failed') setError(a.error)
        }
      } catch (e) {
        setError((e as Error).message)
      }
    }, 1500)
    return () => clearInterval(t)
  }, [step, avatar])

  async function submit() {
    setError(null)
    setBusy(true)
    try {
      const fd = new FormData()
      fd.append('height_cm', String(heightNum))
      fd.append('consent', String(consent))
      fd.append('body_type', bodyType ?? 'male')
      for (const s of SHOTS) if (photos[s]) fd.append(s, photos[s]!, `${s}.jpg`)
      setAvatar(await api<Avatar>('/avatars', { method: 'POST', body: fd }))
      setStep('building')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function approve() {
    if (!avatar) return
    setBusy(true)
    try {
      await api(`/avatars/${avatar.id}/approve`, { method: 'POST' })
      navigate('/avatar')
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }

  async function discard() {
    if (avatar) await api(`/avatars/${avatar.id}`, { method: 'DELETE' }).catch(() => {})
    setAvatar(null)
    setPhotos({})
    setRetakeOnly(false)
    setStep('face')
  }

  const progress = (
    <ol className="steps">
      {(['Details', ...SHOTS.map((s) => LABEL[s]), 'Build', 'Review'] as string[]).map((label, i) => {
        const order = ['intro', 'face', 'front', 'side', 'check', 'review']
        const cur = order.indexOf(step === 'building' ? 'check' : step)
        return (
          <li key={label} className={i === cur ? 'current' : i < cur ? 'done' : ''}>
            {label}
          </li>
        )
      })}
    </ol>
  )

  if (step === 'intro') {
    return (
      <div className="stack narrow">
        {progress}
        <section className="card stack">
          <h2>Create your avatar</h2>
          <p className="muted">
            We'll take three photos: a face close-up, then your full body from the front and the side. It takes about
            two minutes. Wear fitted clothes, stand in even light, and use a plain background if you can.
          </p>
          <label>
            Your height (cm)
            <input
              inputMode="decimal"
              placeholder="e.g. 172"
              value={height}
              onChange={(e) => setHeight(e.target.value.replace(/[^0-9.]/g, ''))}
            />
          </label>
          <div className="field">
            <span>Body type</span>
            <div className="seg" role="radiogroup" aria-label="Body type">
              {(['male', 'female'] as const).map((b) => (
                <button
                  key={b}
                  type="button"
                  role="radio"
                  aria-checked={bodyType === b}
                  className={bodyType === b ? '' : 'ghost'}
                  onClick={() => setBodyType(b)}
                >
                  {b === 'male' ? 'Male' : 'Female'}
                </button>
              ))}
            </div>
            <span className="muted small">Picks the base body your measurements are fitted to.</span>
          </div>
          <label className="consent">
            <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
            <span>
              I agree that Wearlens may process my face and body photos to build my avatar. Photos are processed on
              this server, the originals are deleted as soon as the avatar is built, they are never used to train
              models, and I can delete my avatar at any time.
            </span>
          </label>
          <p className="muted small">
            Your avatar is a visual preview, not an exact body measurement. Always try garments on before buying.
          </p>
          <div className="row">
            <button className="ghost" onClick={() => navigate('/avatar')}>
              Cancel
            </button>
            <button disabled={!consent || !heightOk || !bodyType} onClick={() => setStep('face')}>
              Start capture
            </button>
          </div>
        </section>
      </div>
    )
  }

  if (step === 'face' || step === 'front' || step === 'side') {
    const prev = SHOTS[SHOTS.indexOf(step) - 1]
    return (
      <div className="stack narrow">
        {progress}
        <GuidedCamera
          key={step}
          shot={step}
          onCapture={onCapture}
          onBack={() => setStep(retakeOnly ? 'check' : prev ?? 'intro')}
        />
        {step === 'side' && !retakeOnly && (
          <button className="ghost" onClick={() => setStep('check')}>
            Skip side photo (less accurate)
          </button>
        )}
      </div>
    )
  }

  if (step === 'check' || step === 'building') {
    return (
      <div className="stack narrow">
        {progress}
        <section className="card stack">
          <h2>{step === 'building' ? 'Building your avatar…' : 'Check your photos'}</h2>
          {step === 'building' ? (
            <p className="muted">
              Measuring your body, reading skin, hair and eye colour, and shaping your 3D avatar. This usually
              takes 20–40 seconds.
            </p>
          ) : (
            <p className="muted">Retake any photo that is blurry, dark or cut off.</p>
          )}
          <div className="thumbs">
            {SHOTS.map((s) => (
              <div key={s} className="thumb-cell">
                {photos[s] ? <Thumb blob={photos[s]!} /> : <div className="thumb empty">No photo</div>}
                <span className="muted small">{LABEL[s]}</span>
                {step === 'check' && (
                  <button
                    className="ghost small-btn"
                    onClick={() => {
                      setRetakeOnly(true)
                      setStep(s)
                    }}
                  >
                    {photos[s] ? 'Retake' : 'Take'}
                  </button>
                )}
              </div>
            ))}
          </div>
          {error && <p className="err">{error}</p>}
          {step === 'building' ? (
            <div className="spinner" aria-label="Building" />
          ) : (
            <div className="row">
              <button disabled={busy || !photos.face || !photos.front} onClick={submit}>
                Build my avatar
              </button>
            </div>
          )}
        </section>
      </div>
    )
  }

  // review
  const m = avatar?.measurements_cm ?? {}
  return (
    <div className="stack">
      {progress}
      <div className="avatar-layout">
        <div className="viewer">
          <AvatarViewer url={avatar?.model_url} focus={focus} />
          <div className="viewer-toggle">
            <button className={focus === 'body' ? '' : 'ghost'} onClick={() => setFocus('body')}>
              Full body
            </button>
            <button className={focus === 'face' ? '' : 'ghost'} onClick={() => setFocus('face')}>
              Face
            </button>
          </div>
        </div>
        <section className="card stack">
          <h2>Does this look like you?</h2>
          <p className="muted">Rotate and zoom to check. Approve it to save it to your profile.</p>
          <table className="measure">
            <tbody>
              {MEASURE_LABELS.filter(([k]) => m[k] != null).map(([k, label]) => (
                <tr key={k}>
                  <td className="muted">{label}</td>
                  <td>{Math.round(m[k])} cm</td>
                </tr>
              ))}
              {avatar?.skin_tone && (
                <tr>
                  <td className="muted">Skin tone</td>
                  <td>
                    <span className="swatch" style={{ background: avatar.skin_tone }} /> {avatar.skin_tone}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
          {avatar?.warnings.map((w) => (
            <p key={w} className="warn small">
              {w}
            </p>
          ))}
          {error && <p className="err">{error}</p>}
          <div className="row">
            <button disabled={busy} onClick={approve}>
              Approve & save
            </button>
            <button className="ghost" disabled={busy} onClick={discard}>
              Retake photos
            </button>
          </div>
        </section>
      </div>
    </div>
  )
}
