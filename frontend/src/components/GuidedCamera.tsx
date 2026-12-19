import type { FaceLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision'
import { useEffect, useRef, useState, type ChangeEvent } from 'react'
import { checkFace, checkFront, checkSide, SHOT_INFO, type CheckResult, type Shot } from '../lib/captureChecks'
import { createFaceLandmarker, createPoseLandmarker } from '../lib/mediapipe'

const HOLD_MS = 900 // pose must stay correct this long before the countdown starts
const COUNTDOWN = 3

type Props = {
  shot: Shot
  onCapture: (photo: Blob) => void
  onBack?: () => void
}

function frameBrightness(video: HTMLVideoElement, scratch: HTMLCanvasElement): number {
  const ctx = scratch.getContext('2d', { willReadFrequently: true })!
  scratch.width = 32
  scratch.height = 24
  ctx.drawImage(video, 0, 0, 32, 24)
  const d = ctx.getImageData(0, 0, 32, 24).data
  let sum = 0
  for (let i = 0; i < d.length; i += 4) sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]
  return sum / (d.length / 4)
}

function grabFrame(video: HTMLVideoElement): Promise<Blob> {
  const c = document.createElement('canvas')
  c.width = video.videoWidth
  c.height = video.videoHeight
  c.getContext('2d')!.drawImage(video, 0, 0) // un-mirrored: the server sees the real image
  return new Promise((resolve, reject) =>
    c.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not capture photo'))), 'image/jpeg', 0.92),
  )
}

export default function GuidedCamera({ shot, onCapture, onBack }: Props) {
  const info = SHOT_INFO[shot]
  const videoRef = useRef<HTMLVideoElement>(null)
  const scratchRef = useRef<HTMLCanvasElement>(document.createElement('canvas'))
  const [facing, setFacing] = useState<'user' | 'environment'>(info.camera)
  const [status, setStatus] = useState<'starting' | 'live' | 'error'>('starting')
  const [error, setError] = useState<string | null>(null)
  const [check, setCheck] = useState<CheckResult>({ ok: false, hints: [] })
  const [count, setCount] = useState<number | null>(null)
  const capturedRef = useRef(false)

  useEffect(() => {
    let stream: MediaStream | null = null
    let raf = 0
    let cancelled = false
    let detector: PoseLandmarker | FaceLandmarker | null = null
    let okSince = 0
    let countdownStart = 0
    let brightness = 128
    let frame = 0
    capturedRef.current = false

    async function start() {
      try {
        if (!window.isSecureContext) throw new Error('The camera needs HTTPS (or localhost).')
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: facing,
            width: { ideal: shot === 'face' ? 1280 : 1080 },
            height: { ideal: shot === 'face' ? 720 : 1920 },
          },
          audio: false,
        })
        if (cancelled) return
        const video = videoRef.current!
        video.srcObject = stream
        await video.play()
        detector = shot === 'face' ? await createFaceLandmarker() : await createPoseLandmarker()
        if (cancelled) return
        setStatus('live')
        loop()
      } catch (e) {
        const err = e as DOMException
        setStatus('error')
        setError(
          err.name === 'NotAllowedError'
            ? 'Camera access was blocked. Allow the camera in your browser settings, or use "Upload photo".'
            : err.name === 'NotFoundError'
              ? 'No camera found. Use "Upload photo" instead.'
              : err.message || 'Camera unavailable',
        )
      }
    }

    function loop() {
      const video = videoRef.current
      if (!video || !detector || cancelled) return
      if (video.readyState >= 2) {
        const now = performance.now()
        if (frame++ % 10 === 0) brightness = frameBrightness(video, scratchRef.current)
        const aspect = video.videoWidth / video.videoHeight
        let res: CheckResult
        if (shot === 'face') {
          const r = (detector as FaceLandmarker).detectForVideo(video, now)
          res = checkFace(r.faceLandmarks[0], brightness)
        } else {
          const r = (detector as PoseLandmarker).detectForVideo(video, now)
          res = shot === 'front' ? checkFront(r.landmarks[0], aspect) : checkSide(r.landmarks[0], aspect)
        }
        setCheck(res)

        if (res.ok) {
          okSince ||= now
          if (!countdownStart && now - okSince > HOLD_MS) countdownStart = now
        } else {
          okSince = 0
          countdownStart = 0
        }
        if (countdownStart) {
          const left = COUNTDOWN - Math.floor((now - countdownStart) / 1000)
          setCount(left > 0 ? left : 0)
          if (left <= 0 && !capturedRef.current) {
            capturedRef.current = true
            grabFrame(video).then(onCapture, (e: Error) => setError(e.message))
            return
          }
        } else {
          setCount(null)
        }
      }
      raf = requestAnimationFrame(loop)
    }

    start()
    return () => {
      cancelled = true
      cancelAnimationFrame(raf)
      detector?.close()
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [shot, facing, onCapture])

  async function captureNow() {
    if (!videoRef.current || capturedRef.current) return
    capturedRef.current = true
    onCapture(await grabFrame(videoRef.current))
  }

  function upload(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]
    if (f) onCapture(f)
  }

  return (
    <div className="stack">
      <div>
        <h2>{info.title}</h2>
        <p className="muted">{info.instruction}</p>
      </div>
      <div className={`camera ${shot === 'face' ? 'camera-face' : 'camera-body'}`}>
        <video ref={videoRef} playsInline muted style={{ transform: facing === 'user' ? 'scaleX(-1)' : undefined }} />
        <div className={`guide guide-${shot} ${check.ok ? 'guide-ok' : ''}`} />
        {count !== null && <div className="countdown">{count || '📸'}</div>}
        {status === 'starting' && <div className="camera-msg">Starting camera…</div>}
        {status === 'live' && (
          <div className={`hint ${check.ok ? 'hint-ok' : ''}`}>{check.ok ? 'Perfect — hold still' : check.hints[0] ?? '…'}</div>
        )}
        {status === 'error' && <div className="camera-msg err">{error}</div>}
      </div>
      <div className="row">
        {onBack && (
          <button className="ghost" onClick={onBack}>
            Back
          </button>
        )}
        <button
          className="ghost"
          onClick={() => {
            setStatus('starting')
            setCount(null)
            setFacing(facing === 'user' ? 'environment' : 'user')
          }}
        >
          Switch camera
        </button>
        <button className="ghost" onClick={captureNow} disabled={status !== 'live'}>
          Take photo now
        </button>
        <label className="btn ghost-btn">
          Upload photo
          <input type="file" accept="image/*" hidden onChange={upload} />
        </label>
      </div>
    </div>
  )
}
