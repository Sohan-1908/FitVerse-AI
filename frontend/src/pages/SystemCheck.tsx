import { DrawingUtils, PoseLandmarker } from '@mediapipe/tasks-vision'
import { useEffect, useRef, useState } from 'react'
import { api, type Health } from '../lib/api'
import { createPoseLandmarker } from '../lib/mediapipe'

type Status = 'pending' | 'ok' | 'fail'
const mark = (s: Status) => (s === 'ok' ? '✓' : s === 'fail' ? '✕' : '…')
const cls = (s: Status) => (s === 'ok' ? 'ok' : s === 'fail' ? 'err' : 'muted')

function hasWebGL2() {
  try {
    return !!document.createElement('canvas').getContext('webgl2')
  } catch {
    return false
  }
}

export default function SystemCheck() {
  const [health, setHealth] = useState<Health | null>(null)
  const [backend, setBackend] = useState<Status>('pending')
  const [camera, setCamera] = useState<Status>('pending')
  const [pose, setPose] = useState<Status>('pending')
  const [fps, setFps] = useState(0)
  const [landmarks, setLandmarks] = useState(0)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const stopRef = useRef<() => void>(() => {})

  useEffect(() => {
    api<Health>('/health')
      .then((h) => {
        setHealth(h)
        setBackend('ok')
      })
      .catch(() => setBackend('fail'))
    return () => stopRef.current()
  }, [])

  async function start() {
    setError(null)
    setRunning(true)
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 640, height: 480 } })
      setCamera('ok')
    } catch (e) {
      setCamera('fail')
      setError(`Camera: ${(e as Error).message}`)
      setRunning(false)
      return
    }
    const video = videoRef.current!
    video.srcObject = stream
    await video.play()

    let landmarker: PoseLandmarker
    try {
      landmarker = await createPoseLandmarker()
      setPose('ok')
    } catch (e) {
      setPose('fail')
      setError(`Pose model: ${(e as Error).message}`)
      stream.getTracks().forEach((t) => t.stop())
      setRunning(false)
      return
    }

    const canvas = canvasRef.current!
    const ctx = canvas.getContext('2d')!
    const draw = new DrawingUtils(ctx)
    let raf = 0
    let frames = 0
    let last = performance.now()

    const loop = () => {
      if (video.readyState >= 2) {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
        const now = performance.now()
        const res = landmarker.detectForVideo(video, now)
        ctx.clearRect(0, 0, canvas.width, canvas.height)
        const lm = res.landmarks[0]
        setLandmarks(lm ? lm.filter((p) => (p.visibility ?? 1) > 0.5).length : 0)
        if (lm) {
          draw.drawConnectors(lm, PoseLandmarker.POSE_CONNECTIONS, { color: '#7c9cff', lineWidth: 3 })
          draw.drawLandmarks(lm, { color: '#b48cff', radius: 3 })
        }
        frames++
        if (now - last > 1000) {
          setFps(Math.round((frames * 1000) / (now - last)))
          frames = 0
          last = now
        }
      }
      raf = requestAnimationFrame(loop)
    }
    loop()

    stopRef.current = () => {
      cancelAnimationFrame(raf)
      landmarker.close()
      stream.getTracks().forEach((t) => t.stop())
    }
  }

  function stop() {
    stopRef.current()
    stopRef.current = () => {}
    setRunning(false)
  }

  const secure = window.isSecureContext
  const webgl = hasWebGL2()

  return (
    <div className="stack">
      <section className="card stack">
        <h2>System check</h2>
        <ul className="check-list">
          <li className={cls(backend)}>
            {mark(backend)} Backend API {health && <span className="muted">v{health.version} · db {health.database}</span>}
          </li>
          <li className={secure ? 'ok' : 'err'}>
            {secure ? '✓' : '✕'} Secure context (HTTPS) — required for the camera on phones
          </li>
          <li className={webgl ? 'ok' : 'err'}>{webgl ? '✓' : '✕'} WebGL2 — required for the 3D viewer</li>
          <li className={cls(camera)}>{mark(camera)} Camera access</li>
          <li className={cls(pose)}>
            {mark(pose)} MediaPipe Pose in the browser{' '}
            {pose === 'ok' && (
              <span className="muted">
                · {fps} fps · {landmarks}/33 landmarks visible
              </span>
            )}
          </li>
          {health && (
            <li className={health.google_sign_in ? 'ok' : 'warn'}>
              {health.google_sign_in ? '✓' : '!'} Google sign-in {health.google_sign_in ? 'configured' : 'not configured'}
            </li>
          )}
        </ul>
        {error && <p className="err">{error}</p>}
        <div className="row">
          {!running ? <button onClick={start}>Start camera test</button> : <button className="ghost" onClick={stop}>Stop</button>}
        </div>
        <p className="muted">Stand back so your whole body is in frame. Nothing is uploaded — this runs on your device.</p>
      </section>
      <div className="check-video" style={{ display: running ? 'block' : 'none' }}>
        <video ref={videoRef} playsInline muted style={{ transform: 'scaleX(-1)' }} />
        <canvas ref={canvasRef} style={{ transform: 'scaleX(-1)' }} />
      </div>
    </div>
  )
}
