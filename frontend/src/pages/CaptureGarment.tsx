import { type ChangeEvent, useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, ApiError, type Avatar, type TryOn } from '../lib/api'

// Where the garment should be, as fractions of the picture: drawn on the camera view and sent with
// the photo so the server knows where to look.
const BOX = { x0: 0.1, y0: 0.07, x1: 0.9, y1: 0.93 }
const ASPECT = 3 / 4 // the camera view's shape (width / height)
const WHOLE = { x0: 0.03, y0: 0.03, x1: 0.97, y1: 0.97 } // uploads: the garment can be anywhere

type Shot = { blob: Blob; url: string; box: typeof BOX }

/** The part of the video frame the user actually sees (object-fit: cover), as a JPEG. */
function grab(video: HTMLVideoElement): Promise<Blob> {
  const vw = video.videoWidth
  const vh = video.videoHeight
  let cw = vw
  let ch = vh
  if (vw / vh > ASPECT) cw = Math.round(vh * ASPECT)
  else ch = Math.round(vw / ASPECT)
  const scale = Math.min(1, 1600 / ch)
  const c = document.createElement('canvas')
  c.width = Math.round(cw * scale)
  c.height = Math.round(ch * scale)
  c.getContext('2d')!.drawImage(video, (vw - cw) / 2, (vh - ch) / 2, cw, ch, 0, 0, c.width, c.height)
  return new Promise((resolve, reject) =>
    c.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not take the photo'))), 'image/jpeg', 0.9),
  )
}

function GuideBox({ box }: { box: typeof BOX }) {
  return (
    <div
      className="garment-guide"
      style={{
        left: `${box.x0 * 100}%`,
        top: `${box.y0 * 100}%`,
        width: `${(box.x1 - box.x0) * 100}%`,
        height: `${(box.y1 - box.y0) * 100}%`,
      }}
    />
  )
}

export default function CaptureGarment() {
  const navigate = useNavigate()
  const videoRef = useRef<HTMLVideoElement>(null)
  const [avatar, setAvatar] = useState<Avatar | null | undefined>(undefined)
  const [camera, setCamera] = useState<'starting' | 'live' | 'error'>('starting')
  const [shot, setShot] = useState<Shot | null>(null)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [preparing, setPreparing] = useState(false) // an upload is still being built into the avatar
  const [tick, setTick] = useState(0)

  useEffect(() => {
    api<Avatar>('/avatars/active')
      .then(setAvatar)
      .catch(() => setAvatar(null))
    api<Avatar[]>('/avatars').then(
      (list) => setPreparing(list.some((a) => a.status === 'processing')),
      () => setPreparing(false),
    )
  }, [tick])

  // Waiting for the avatar: check again until it's ready, then the camera starts.
  useEffect(() => {
    if (!preparing) return
    const timer = window.setTimeout(() => setTick((t) => t + 1), 3000)
    return () => window.clearTimeout(timer)
  }, [preparing])

  const ready = Boolean(avatar && avatar.status === 'approved')
  useEffect(() => {
    if (!ready || shot) return
    let stream: MediaStream | null = null
    let cancelled = false
    setCamera('starting')
    ;(async () => {
      try {
        if (!window.isSecureContext) throw new Error('The camera needs HTTPS (or localhost). Use "Upload photo".')
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 1440 }, height: { ideal: 1920 } },
          audio: false,
        })
        if (cancelled) return
        const v = videoRef.current!
        v.srcObject = stream
        await v.play()
        setCamera('live')
      } catch (e) {
        if (cancelled) return
        const err = e as DOMException
        setCamera('error')
        setError(
          err.name === 'NotAllowedError'
            ? 'Camera access was blocked. Allow the camera in your browser settings, or use "Upload photo".'
            : err.name === 'NotFoundError'
              ? 'No camera found. Use "Upload photo" instead.'
              : err.message || 'Camera unavailable',
        )
      }
    })()
    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [ready, shot])

  useEffect(
    () => () => {
      if (shot) URL.revokeObjectURL(shot.url)
    },
    [shot],
  )

  async function takePhoto() {
    try {
      const blob = await grab(videoRef.current!)
      setError(null)
      setShot({ blob, url: URL.createObjectURL(blob), box: BOX })
    } catch (e) {
      setError((e as Error).message)
    }
  }

  function upload(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]
    e.target.value = ''
    if (!f) return
    if (f.size > 12 * 1024 * 1024) return setError('That photo is larger than 12 MB.')
    setError(null)
    setShot({ blob: f, url: URL.createObjectURL(f), box: WHOLE })
  }

  async function send() {
    if (!shot) return
    setSending(true)
    setError(null)
    const form = new FormData()
    form.append('photo', shot.blob, 'garment.jpg')
    form.append('box', [shot.box.x0, shot.box.y0, shot.box.x1, shot.box.y1].join(','))
    try {
      const t = await api<TryOn>('/tryons', { method: 'POST', body: form })
      navigate(`/try-on/${t.id}`)
    } catch (e) {
      setError(e instanceof ApiError ? e.message : 'Upload failed. Check your connection and try again.')
      setSending(false)
    }
  }

  if (avatar === undefined) return <div className="center muted">Loading…</div>
  if (!ready && preparing) {
    return (
      <section className="card stack narrow">
        <h2>Photograph a garment</h2>
        <div className="row">
          <div className="spinner" aria-hidden />
          <p className="muted">Your avatar is almost ready. The camera opens here in about a minute.</p>
        </div>
      </section>
    )
  }
  if (!ready) {
    return (
      <section className="card stack narrow">
        <h2>Photograph a garment</h2>
        <p className="muted">Garments are tried on your avatar, so you need one first.</p>
        <div className="row">
          <Link className="btn" to="/avatar/import">
            Create my avatar
          </Link>
        </div>
      </section>
    )
  }

  return (
    <div className="stack narrow">
      <div className="row between">
        <h2>Photograph a garment</h2>
        <Link to="/try-on" className="muted small">
          My try-ons
        </Link>
      </div>
      <p className="muted small">
        Hang it up or hold it flat, fill the box with the whole garment, and keep other clothes out of the box.
      </p>
      <div className="camera camera-body">
        {shot ? (
          <img className="camera-still" src={shot.url} alt="Your garment photo" />
        ) : (
          <video ref={videoRef} playsInline muted />
        )}
        {(shot ? shot.box === BOX : camera === 'live') && <GuideBox box={BOX} />}
        {!shot && camera === 'starting' && <div className="camera-msg muted">Starting camera…</div>}
        {!shot && camera === 'error' && <div className="camera-msg muted">{error}</div>}
      </div>
      {error && camera !== 'error' && <p className="err">{error}</p>}
      <div className="row center-row">
        {shot ? (
          <>
            <button onClick={send} disabled={sending}>
              {sending ? 'Sending…' : 'Try it on'}
            </button>
            <button className="ghost" onClick={() => setShot(null)} disabled={sending}>
              Retake
            </button>
          </>
        ) : (
          <>
            <button className="shutter" onClick={takePhoto} disabled={camera !== 'live'} aria-label="Take photo">
              <span />
            </button>
            <label className="ghost-btn">
              Upload photo
              <input type="file" accept="image/*" hidden onChange={upload} />
            </label>
          </>
        )}
      </div>
    </div>
  )
}
