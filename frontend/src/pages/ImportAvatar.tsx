import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import AvatarViewer, { type Focus } from '../components/AvatarViewer'
import { api, type Avatar } from '../lib/api'

const AVATURN = 'https://avaturn.me/'

// Every avatar is made on avaturn.me: this page opens Avaturn in a new tab, and when the user comes
// back with the GLB file Avaturn downloaded, one tap picks it and it is uploaded straight away (a web
// page can't read the Downloads folder by itself). FitVerse doesn't talk to Avaturn; the file is
// stored with the user's other avatar data, and the avatar is theirs once they confirm it.
export default function ImportAvatar() {
  const navigate = useNavigate()
  const picker = useRef<HTMLInputElement>(null)
  const [opened, setOpened] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [bodyType, setBodyType] = useState<'male' | 'female' | null>(null)
  const [consent, setConsent] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [avatar, setAvatar] = useState<Avatar | null>(null)
  const [focus, setFocus] = useState<Focus>('body')

  // The avatar is prepared from the file in the background (about a minute): ask until it's done.
  useEffect(() => {
    if (avatar?.status !== 'processing') return
    const timer = window.setTimeout(
      () => api<Avatar>(`/avatars/${avatar.id}`).then(setAvatar, (e) => setError((e as Error).message)),
      3000,
    )
    return () => window.clearTimeout(timer)
  }, [avatar])

  // One file (the avatar), or two: the avatar and the same avatar exported without clothes, which
  // gives garments a truer fit. The server tells them apart.
  async function upload(files: File[]) {
    if (!bodyType || !consent || !files.length) return
    if (files.length > 2 || files.some((f) => !/\.glb$/i.test(f.name))) {
      setError('Upload only the two .glb files from Avaturn: “Avatar with animation” and “Body only (T-pose)”.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('model', files[0])
      if (files[1]) fd.append('body', files[1])
      fd.append('body_type', bodyType)
      fd.append('consent', String(consent))
      setAvatar(await api<Avatar>('/avatars/import', { method: 'POST', body: fd }))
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
  }

  function openAvaturn() {
    window.open(AVATURN, '_blank', 'noopener')
    setOpened(true)
  }

  if (avatar?.status === 'processing') {
    return (
      <section className="card stack narrow">
        <h2>Building your avatar…</h2>
        <div className="row">
          <div className="spinner" aria-hidden />
          <p className="muted">
            Getting your Avaturn avatar ready for Wearlens: standing it in a relaxed pose and preparing it for
            try-ons. About a minute.
          </p>
        </div>
      </section>
    )
  }

  if (avatar?.status === 'failed') {
    return (
      <section className="card stack narrow">
        <h2>That didn’t work</h2>
        <p className="err">{avatar.error}</p>
        <div className="row">
          <button onClick={() => setAvatar(null)}>Try again</button>
        </div>
      </section>
    )
  }

  if (avatar) {
    return (
      <div className="avatar-layout">
        <div className="viewer">
          <AvatarViewer url={avatar.model_url} focus={focus} subject="your Avaturn avatar" />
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
          <h2>Is this you?</h2>
          <p className="muted">
            Your avatar from Avaturn{avatar.height_cm ? `, ${Math.round(avatar.height_cm)} cm tall` : ''}. Garments you
            photograph replace its clothes piece by piece: a top its top, trousers its trousers. Turn it around and
            zoom in; if it looks right, make it your avatar.
          </p>
          <div className="row">
            <button disabled={busy} onClick={approve}>
              Use this avatar
            </button>
            <button className="ghost" disabled={busy} onClick={discard}>
              Choose another file
            </button>
          </div>
          {error && <p className="err">{error}</p>}
        </section>
      </div>
    )
  }

  const ready = Boolean(bodyType && consent)
  return (
    <section
      className={dragging ? 'card stack narrow dropping' : 'card stack narrow'}
      onDragOver={(e) => {
        if (!ready) return
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        const fs = Array.from(e.dataTransfer.files ?? [])
        if (fs.length && ready) upload(fs)
      }}
    >
      <h2>Create your avatar</h2>
      <p className="muted">Made on Avaturn from a few selfies, in about five minutes.</p>

      <div className="stack tight">
        <b>1. About you</b>
        <span className="muted small">Body type</span>
        <div className="chips">
          {(['female', 'male'] as const).map((b) => (
            <button key={b} className={bodyType === b ? 'chip on' : 'chip'} onClick={() => setBodyType(b)}>
              {b === 'female' ? 'Female' : 'Male'}
            </button>
          ))}
        </div>
        <label className="consent">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          <span>Wearlens may keep my avatar, a likeness of me, to show clothes on it. I can delete it any time.</span>
        </label>
      </div>

      <div className="stack tight">
        <b>2. Make it on Avaturn</b>
        <ol className="how-to">
          <li>
            Dress it in a <b>grey hoodie</b>, <b>blue jeans</b> and <b>white sneakers</b>.
          </li>
          <li>
            Export and download <b>Avatar with animation</b> and <b>Body only (T-pose)</b>.
          </li>
        </ol>
        <div className="row">
          <button className={opened ? 'ghost' : ''} disabled={!ready} onClick={openAvaturn}>
            {opened ? 'Open Avaturn again' : 'Open Avaturn'}
          </button>
        </div>
        <p className="muted small">Avaturn handles your selfies; Wearlens only gets the files you upload.</p>
      </div>

      <div className="stack tight">
        <b>3. Bring it here</b>
        <input
          ref={picker}
          type="file"
          accept=".glb,model/gltf-binary,application/octet-stream"
          hidden
          multiple
          onChange={(e) => {
            const fs = Array.from(e.target.files ?? [])
            e.target.value = ''
            if (fs.length) upload(fs)
          }}
        />
        <div className="row">
          <button className={opened ? '' : 'ghost'} disabled={!ready || busy} onClick={() => picker.current?.click()}>
            {busy ? 'Uploading…' : 'Upload the two files'}
          </button>
          <button className="ghost" onClick={() => navigate('/avatar')}>
            Cancel
          </button>
        </div>
        <p className="muted small">
          Select both at once<span className="desktop-only">, or drop them here</span>.
        </p>
      </div>
      {!ready && <p className="muted small">Pick a body type and tick the box to start.</p>}
      {error && <p className="err">{error}</p>}
    </section>
  )
}
