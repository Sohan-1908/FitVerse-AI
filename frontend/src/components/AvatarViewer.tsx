import { ContactShadows, Environment, Lightformer, OrbitControls, useGLTF, useProgress } from '@react-three/drei'
import { Canvas, type ThreeEvent, useFrame, useThree } from '@react-three/fiber'
import { Component, type PointerEvent as ReactPointerEvent, type ReactNode, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AnimationMixer,
  Box3,
  CanvasTexture,
  type DirectionalLight,
  type Mesh,
  type MeshStandardMaterial,
  type Object3D,
  PCFShadowMap,
  type PerspectiveCamera,
  type SkinnedMesh,
  type Texture,
  Vector3,
} from 'three'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import { BELT, PIECES } from '../lib/accessories'

// What the camera frames: the whole body, the face, or a close-up of one garment's area (try-on).
export type Focus = 'body' | 'face' | 'top' | 'bottom' | 'dress' | 'feet'

// Close-ups, as fractions of the model's height: where the camera looks, how high it stands, and
// how far away (metres) and to the side it is.
const CLOSE_UPS: Record<'top' | 'bottom' | 'dress' | 'feet', { look: number; eye: number; dist: number; side: number }> = {
  // straight on, the top of the head to just below the waist filling the height (the view's 36°
  // shows 0.9 m at this distance)
  top: { look: 0.76, eye: 0.77, dist: 1.4, side: 0 },
  bottom: { look: 0.33, eye: 0.42, dist: 1.9, side: 0.4 },
  dress: { look: 0.55, eye: 0.6, dist: 2.3, side: 0.4 },
  feet: { look: 0.08, eye: 0.3, dist: 1.4, side: 0.5 },
}

// Outfit colours; the avatar file names its garments "shirt" and "shorts" so we can recolour them here.
// White (first) means "as made": the garment's own colours.
const ORIGINAL = '#ffffff'
const SHIRT_COLOURS = [ORIGINAL, '#1f2229', '#2f3f63', '#a3302f', '#5d6b45', '#9aa3ad']
const SHORTS_COLOURS = [ORIGINAL, '#343f5c', '#1f2229', '#b49a72', '#6b7079']
const OUTFIT_KEY = 'fv-outfit-2'
type Outfit = { shirt: string; shorts: string }

function loadOutfit(): Outfit {
  try {
    const o = JSON.parse(localStorage.getItem(OUTFIT_KEY) ?? '')
    if (typeof o?.shirt === 'string' && typeof o?.shorts === 'string') return o
  } catch {
    /* first visit */
  }
  return { shirt: SHIRT_COLOURS[0], shorts: SHORTS_COLOURS[0] }
}

// Placeholder mannequin shown before the user has an avatar.
function Mannequin({ skin = '#c8a38a' }: { skin?: string }) {
  const mat = <meshStandardMaterial color={skin} roughness={0.6} />
  return (
    <group>
      <mesh position={[0, 1.62, 0]}>
        <sphereGeometry args={[0.12, 32, 32]} />
        {mat}
      </mesh>
      <mesh position={[0, 1.47, 0]}>
        <cylinderGeometry args={[0.05, 0.06, 0.1, 16]} />
        {mat}
      </mesh>
      <mesh position={[0, 1.17, 0]}>
        <capsuleGeometry args={[0.17, 0.38, 8, 24]} />
        {mat}
      </mesh>
      {[-1, 1].map((s) => (
        <group key={`limb${s}`}>
          <mesh position={[s * 0.25, 1.15, 0]} rotation={[0, 0, s * 0.12]}>
            <capsuleGeometry args={[0.045, 0.52, 8, 16]} />
            {mat}
          </mesh>
          <mesh position={[s * 0.095, 0.5, 0]}>
            <capsuleGeometry args={[0.07, 0.72, 8, 16]} />
            {mat}
          </mesh>
        </group>
      ))}
    </group>
  )
}

// The avatar's shadow on the floor, as a light fixed in the room throws it: from the front left,
// high up, so it falls behind him to his left and stays on the floor as he's turned. The light
// only casts (its own light is next to nothing: the three-point lights light him), and the floor
// is invisible but for the shadow. Contact shadows add the darker touch right under the feet.
function GroundShadow() {
  const light = useRef<DirectionalLight>(null)
  const { scene } = useThree()
  useEffect(() => {
    const l = light.current
    if (!l) return
    l.target.position.set(0, 0, 0)
    scene.add(l.target)
    return () => {
      scene.remove(l.target)
    }
  }, [scene])
  return (
    <>
      <directionalLight
        ref={light}
        position={[-1.6, 4.5, 2.4]}
        intensity={0.001}
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-camera-left={-1.6}
        shadow-camera-right={1.6}
        shadow-camera-top={2.2}
        shadow-camera-bottom={-1.2}
        shadow-camera-near={0.5}
        shadow-camera-far={10}
        shadow-bias={-0.0004}
        shadow-radius={6}
      />
      {/* (not hit by taps: a tap on the floor is a tap on the background, which closes a bubble) */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.001, 0]} receiveShadow raycast={() => null}>
        <planeGeometry args={[8, 8]} />
        <shadowMaterial transparent opacity={0.28} />
      </mesh>
    </>
  )
}

const BODY_DIST = 3.4 // metres from the middle of the body
const BODY_TILT = (14 * Math.PI) / 180 // above it

// Points the camera at the whole body or at the face, based on the model's real height.
// `reset` changes when the user asks to reset the view.
function CameraRig({ focus, height, reset }: { focus: Focus; height: number; reset: number }) {
  const { camera, controls, invalidate } = useThree()
  useEffect(() => {
    void reset
    const c = controls as unknown as OrbitControlsImpl | null
    const faceY = height - 0.11
    if (focus === 'face') {
      camera.position.set(0, faceY, 0.75)
      c?.target.set(0, faceY, 0)
    } else if (focus !== 'body') {
      const k = CLOSE_UPS[focus]
      camera.position.set(k.side, height * k.eye, k.dist)
      c?.target.set(0, height * k.look, 0)
    } else {
      // The whole body seen a little from above (BODY_TILT over its middle, BODY_DIST away): the
      // floor and the shadow read as ground, and the figure stands on it.
      camera.position.set(0, height * 0.5 + BODY_DIST * Math.sin(BODY_TILT), BODY_DIST * Math.cos(BODY_TILT))
      c?.target.set(0, height * 0.5, 0)
    }
    c?.update()
    invalidate()
  }, [focus, height, reset, camera, controls, invalidate])
  return null
}

// Centres the picture in the part of the canvas left of `right` pixels (kept free for overlays such
// as the look pictures): the camera renders a window of a wider view.
// Overlays cover the view's right side or bottom: render a larger virtual view and show the part
// that keeps the figure centred (and fitted) in the space left.
function Insets({ right, bottom }: { right: number; bottom: number }) {
  const { camera, size, invalidate } = useThree()
  useEffect(() => {
    const cam = camera as PerspectiveCamera
    if (right > 0 || bottom > 0) {
      cam.aspect = (size.width + right) / (size.height + bottom)
      cam.setViewOffset(size.width + right, size.height + bottom, right, bottom, size.width, size.height)
      // The figure is centred in the height left above a bottom overlay: widen the view so it shows
      // there what the whole canvas showed without it (smaller, but whole).
      cam.zoom = bottom > 0 ? Math.max(0.3, (size.height - bottom) / (size.height + bottom)) : 1
    } else {
      cam.aspect = size.width / size.height
      cam.clearViewOffset()
      cam.zoom = 1
    }
    cam.updateProjectionMatrix()
    invalidate()
  }, [camera, size, right, bottom, invalidate])
  return null
}

// Catches a model that fails to load or parse, so the rest of the page keeps working.
class ModelBoundary extends Component<{ onError: () => void; children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  componentDidCatch() {
    this.props.onError()
  }
  render() {
    return this.state.failed ? null : this.props.children
  }
}

// Download/parse progress for the overlay (drei tracks every three.js loader).
function LoadingOverlay({ subject }: { subject: string }) {
  const { progress } = useProgress()
  return (
    <div className="viewer-overlay" role="status">
      <div className="spinner" aria-hidden />
      <span>
        Loading {subject}… {Math.round(progress)}%
      </span>
    </div>
  )
}

// A grey copy of a garment texture: keeps folds and stitching but not the original hue, so a picked
// colour shows true instead of being mixed with (say) blue denim.
const greyMaps = new WeakMap<Texture, Texture>()
function greyOf(tex: Texture): Texture {
  const cached = greyMaps.get(tex)
  if (cached) return cached
  const img = tex.image as HTMLImageElement | ImageBitmap
  const c = document.createElement('canvas')
  c.width = img.width
  c.height = img.height
  const ctx = c.getContext('2d')!
  ctx.drawImage(img, 0, 0)
  const d = ctx.getImageData(0, 0, c.width, c.height)
  const p = d.data
  let sum = 0
  let n = 0
  for (let i = 0; i < p.length; i += 4) {
    const l = 0.2126 * p[i] + 0.7152 * p[i + 1] + 0.0722 * p[i + 2]
    if (l > 12) {
      sum += l
      n++
    }
  }
  const k = n ? (0.92 * 255) / (sum / n) : 1 // average brightness ~92% so dark colours stay rich, not black
  for (let i = 0; i < p.length; i += 4) {
    const l = Math.min(255, (0.2126 * p[i] + 0.7152 * p[i + 1] + 0.0722 * p[i + 2]) * k)
    p[i] = p[i + 1] = p[i + 2] = l
  }
  ctx.putImageData(d, 0, 0)
  const g = new CanvasTexture(c)
  g.flipY = tex.flipY
  g.colorSpace = tex.colorSpace
  g.wrapS = tex.wrapS
  g.wrapT = tex.wrapT
  g.channel = tex.channel
  greyMaps.set(tex, g)
  return g
}

function garmentOf(o: Object3D): keyof Outfit | null {
  if (!(o as Mesh).isMesh) return null
  const name = (o.name || o.parent?.name || '').toLowerCase()
  return name === 'shirt' || name === 'shorts' ? name : null
}

// Three-point lighting, riding with the camera so whichever side the avatar is turned to is lit the
// same way (fixed in the room, the back of a dark top went black): the key in front, a little to the
// viewer's left and above, so the face is lit and folds show; the fill from the front right, softer,
// so the shadow side isn't dull; the rim behind the avatar, its outline picked out from the grey.
// Each: [metres to the viewer's right, up, towards the viewer (from the avatar), strength, colour].
const POINTS: [number, number, number, number, string][] = [
  [-1.4, 1.2, 2.6, 2.4, '#fff3e6'], // key
  [1.8, 0.3, 2.2, 1.0, '#f2f5ff'], // fill
  [0.4, 1.4, -2.6, 2.0, '#ffffff'], // rim
]
const RIGHT = new Vector3()
const BACK = new Vector3()
function ThreePoint({ height }: { height: number }) {
  const lights = useRef<(DirectionalLight | null)[]>([])
  const { scene } = useThree()
  useEffect(() => {
    const ls = lights.current.filter((l): l is DirectionalLight => !!l)
    for (const l of ls) scene.add(l.target)
    return () => {
      for (const l of ls) scene.remove(l.target)
    }
  }, [scene])
  useFrame(({ camera }) => {
    RIGHT.setFromMatrixColumn(camera.matrixWorld, 0).setY(0).normalize()
    BACK.set(camera.position.x, 0, camera.position.z).normalize() // from the avatar towards the viewer
    const chest = height * 0.7
    POINTS.forEach(([r, u, b], i) => {
      const l = lights.current[i]
      if (!l) return
      l.target.position.set(0, chest, 0)
      l.position.set(0, chest + u, 0).addScaledVector(RIGHT, r).addScaledVector(BACK, b)
    })
  })
  return (
    <>
      {POINTS.map(([, , , strength, colour], i) => (
        <directionalLight
          key={i}
          ref={(l) => {
            lights.current[i] = l
          }}
          intensity={strength}
          color={colour}
        />
      ))}
    </>
  )
}

// The accessory a part of the model belongs to: FitVerse's accessories are named "acc_<id>" (a
// multi-material one: its parts below that node); the trousers and shoes (named by their slot)
// are said like them (PIECES).
function accessoryOf(o: Object3D | null): string | null {
  if (o && isBelt(o)) return BELT
  for (; o; o = o.parent) {
    const m = /^acc_(.+?)(_\d+)?$/.exec(o.name)
    if (m) return m[1]
    const piece = /^(bottom|shoes)(_\d+)?$/.exec(o.name)
    if (piece) return PIECES[piece[1]]
  }
  return null
}

// The belt the avatar wears is its own Avaturn belt, joined to the trousers: of a dyed garment, the
// one part not in the dyed material ("bottom_dyed") is the belt, which keeps its own colours.
const materialName = (o: Object3D) => {
  const m = (o as Mesh).material
  return (Array.isArray(m) ? m[0] : m)?.name ?? ''
}
function isBelt(o: Object3D): boolean {
  if (!(o as Mesh).isMesh || !o.parent || materialName(o).endsWith('_dyed')) return false
  const dyed = o.parent.children.some((c) => c !== o && (c as Mesh).isMesh && /^(top|bottom)_dyed$/.test(materialName(c)))
  return dyed && /^bottom/.test(o.parent.name || o.name)
}

// Where an accessory is on screen, each frame: x, y in the canvas's pixels; null when it isn't in view.
export type Anchor = { x: number; y: number; w: number; h: number } | null

// Where a vertex of a (skinned) mesh is now, in the world.
function placed(mesh: Mesh, index: number, out: Vector3): Vector3 {
  out.fromBufferAttribute(mesh.geometry.attributes.position, index)
  if ((mesh as SkinnedMesh).isSkinnedMesh) (mesh as SkinnedMesh).applyBoneTransform(index, out)
  return mesh.localToWorld(out)
}

type Target = { id: string; mesh: Mesh; index: number }

// One point on each accessory to point at: the front-most vertex of its mesh near the height of
// its middle (a bracelet's, ring's or belt's middle is inside the wrist, finger or waist; its
// front faces the viewer), followed through the skinning (the idle clip moves the arms).
function targetsOf(scene: Object3D): Target[] {
  const out: Target[] = []
  const seen = new Set<string>()
  const v = new Vector3()
  scene.updateMatrixWorld(true)
  scene.traverse((o) => {
    const id = (o as Mesh).isMesh ? accessoryOf(o) : null
    if (!id || seen.has(id)) return
    const mesh = o as Mesh
    const n = mesh.geometry.attributes.position?.count ?? 0
    if (!n) return
    seen.add(id)
    // It moves with the idle clip: three.js hit-tests a skinned mesh within bounds worked out at the
    // first test, which the hand had since left (a tap on the ring missed it). Work them out anew
    // at each test, where the clip has it now.
    if ((mesh as SkinnedMesh).isSkinnedMesh) {
      const skinned = mesh as SkinnedMesh
      const raycast = skinned.raycast.bind(skinned)
      skinned.raycast = (caster, hits) => {
        skinned.computeBoundingSphere()
        skinned.computeBoundingBox()
        raycast(caster, hits)
      }
    }
    const pts: Vector3[] = []
    for (let i = 0; i < n; i++) pts.push(placed(mesh, i, v).clone())
    const midY = pts.reduce((a, p) => a + p.y, 0) / n
    let best = 0
    let score = -Infinity
    pts.forEach((p, i) => {
      const s = p.z - 0.3 * Math.abs(p.y - midY) // (the front, near the middle's height)
      if (s > score) {
        score = s
        best = i
      }
    })
    out.push({ id, mesh, index: best })
  })
  return out
}

function AvatarModel({
  url,
  outfit,
  onLoaded,
  onPickAccessory,
  onMiss,
  track,
  onAnchor,
}: {
  url: string
  outfit: Outfit
  onLoaded: (height: number, hasOutfit: boolean) => void
  onPickAccessory?: (id: string) => void
  onMiss?: () => void // a tap on the avatar away from anything said in a bubble
  track?: string | null // the accessory to follow on screen
  onAnchor?: (a: Anchor) => void
}) {
  const { scene, animations } = useGLTF(url)
  const invalidate = useThree((st) => st.invalidate)
  const targets = useMemo(() => targetsOf(scene as Object3D), [scene])
  const target = useMemo(() => targets.find((x) => x.id === track) ?? null, [targets, track])
  const point = useMemo(() => new Vector3(), [])
  const get = useThree((st) => st.get)
  // Where each accessory is on screen now (for a tap near a small one: a ring is a few pixels).
  const onScreen = (x: Target) => {
    const { camera, size } = get()
    placed(x.mesh, x.index, point).project(camera)
    return point.z < 1 ? { x: ((point.x + 1) / 2) * size.width, y: ((1 - point.y) / 2) * size.height } : null
  }
  useEffect(() => {
    if (!target) onAnchor?.(null)
    invalidate() // (draw once, so the tracker places the bubble even with no animation playing)
  }, [target, onAnchor, invalidate])
  useFrame(({ camera, size }) => {
    if (!target || !onAnchor) return
    placed(target.mesh, target.index, point).project(camera)
    const inView = point.z < 1 && Math.abs(point.x) <= 1 && Math.abs(point.y) <= 1
    onAnchor(
      inView
        ? { x: ((point.x + 1) / 2) * size.width, y: ((1 - point.y) / 2) * size.height, w: size.width, h: size.height }
        : null,
    )
  })
  // A little life: the avatar file's idle clip (Avaturn's own breathing and sway), on a loop. The
  // canvas draws on demand, so while it plays each frame asks for the next one.
  const mixer = useMemo(() => {
    const still = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    return animations.length && !still ? new AnimationMixer(scene) : null
  }, [scene, animations])
  useEffect(() => {
    if (!mixer) return
    mixer.clipAction(animations[0]).play()
    invalidate()
    return () => {
      mixer.stopAllAction()
      mixer.uncacheRoot(scene)
    }
  }, [mixer, animations, scene, invalidate])
  useFrame((_, delta) => {
    if (!mixer) return
    mixer.update(Math.min(delta, 0.1))
    invalidate()
  })
  useEffect(() => {
    const box = new Box3().setFromObject(scene as Object3D)
    let garments = 0
    scene.traverse((o) => {
      if (garmentOf(o)) garments++
    })
    onLoaded(box.max.y, garments > 0)
  }, [scene, onLoaded])
  useEffect(() => {
    // Hair cards: a hard alpha cut-out avoids the sorting glitches of alpha blending on overlapping
    // strands. (Alpha-to-coverage left a pale halo.) Brows and lashes are thin, so blending suits them.
    // Every part casts the shadow on the floor; none receives one (shadows on the body, from a light
    // that doesn't light it, would be dark patches).
    scene.traverse((o) => {
      if ((o as Mesh).isMesh) {
        o.castShadow = true
        o.receiveShadow = false
      }
      if ((o as Mesh).isMesh && o.name.toLowerCase() === 'hair') {
        const m = (o as Mesh).material as MeshStandardMaterial
        m.transparent = false
        m.alphaTest = 0.5
        m.depthWrite = true
        m.needsUpdate = true
      }
    })
  }, [scene])
  useEffect(() => {
    // Each avatar file is loaded for this viewer only, so its garment materials can be recoloured in place.
    scene.traverse((o) => {
      const g = garmentOf(o)
      if (!g) return
      const m = (o as Mesh).material as MeshStandardMaterial
      const orig = (m.userData.originalMap ??= m.map) as Texture | null
      const plain = outfit[g].toLowerCase() === ORIGINAL
      if (orig) {
        const map = plain ? orig : greyOf(orig)
        if (m.map !== map) {
          m.map = map
          m.needsUpdate = true
        }
      }
      m.color.set(outfit[g]) // sRGB hex -> linear by three.js
    })
    invalidate() // the canvas only redraws on demand
  }, [scene, outfit, invalidate])
  // A tap on an accessory (not a drag to turn the view) picks it; the pointer says which can be tapped.
  // The accessory tapped: the one hit, or else one within a fingertip of the tap.
  const hit = (e: ThreeEvent<PointerEvent | MouseEvent>) => {
    if (!onPickAccessory) return null
    const id = accessoryOf(e.object)
    if (id) return id
    const tx = e.nativeEvent.offsetX
    const ty = e.nativeEvent.offsetY
    let near: string | null = null
    let best = 24
    for (const x of targets) {
      const p = onScreen(x)
      const d = p ? Math.hypot(p.x - tx, p.y - ty) : Infinity
      if (d < best) {
        best = d
        near = x.id
      }
    }
    return near
  }
  return (
    <primitive
      object={scene}
      onClick={(e: ThreeEvent<MouseEvent>) => {
        if (e.delta > 6) return // (a drag: turning the avatar)
        const id = hit(e)
        e.stopPropagation()
        if (id) onPickAccessory?.(id)
        else onMiss?.()
      }}
      onPointerMove={(e: ThreeEvent<PointerEvent>) => {
        document.body.style.cursor = hit(e) ? 'pointer' : ''
      }}
      onPointerOut={() => {
        document.body.style.cursor = ''
      }}
    />
  )
}

function Swatches({ label, colours, value, onPick }: { label: string; colours: string[]; value: string; onPick: (c: string) => void }) {
  return (
    <div className="swatch-row">
      <span>{label}</span>
      {colours.map((c) => (
        <button
          key={c}
          className={c === value ? 'swatch-btn on' : 'swatch-btn'}
          style={{ background: c }}
          aria-label={c === ORIGINAL ? `${label}: original colours` : `${label} colour ${c}`}
          title={c === ORIGINAL ? 'Original' : undefined}
          onClick={() => onPick(c)}
        />
      ))}
    </div>
  )
}

type Status = 'loading' | 'ready' | 'error' | 'lost'

// A see-through speech bubble beside the avatar, its line pointing at the accessory it is about. It is
// moved every frame by writing its style (no re-render), as the avatar sways and the view turns.
export type Bubble = { id: string; title: string; detail?: string | null; body: string; foot?: string | null }

function AccessoryBubble({ bubble, onClose, bind }: { bubble: Bubble; onClose: () => void; bind: (f: (a: Anchor) => void) => void }) {
  const box = useRef<HTMLDivElement>(null)
  const line = useRef<SVGLineElement>(null)
  const dot = useRef<SVGCircleElement>(null)
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    bind((a) => {
      const el = box.current
      if (!el || !root.current || !line.current || !dot.current) return
      root.current.style.visibility = a ? 'visible' : 'hidden'
      if (!a) return
      const pad = 10
      const most = Math.min(90, a.w * 0.12) // (clear of the arm it points at)
      const least = 28
      const full = Math.min(230, a.w * 0.42)
      const narrowest = 140
      // On the accessory's side of the figure (a watch on the right: on the right), out from it, not
      // over the body: as wide as fits there, down to `narrowest`; the other side only if even that
      // doesn't fit.
      const space = (right: boolean) => (right ? a.w - pad - a.x : a.x - pad) - least
      let right = a.x >= a.w / 2
      if (space(right) < narrowest && space(!right) > space(right)) right = !right
      const bw = Math.max(narrowest, Math.min(full, space(right)))
      el.style.width = `${bw}px`
      const bh = el.offsetHeight
      const room = (right ? a.w - pad - bw - a.x : a.x - pad - bw)
      const gap = Math.max(Math.min(most, room), Math.min(least, room))
      const x = Math.max(pad, Math.min(a.w - bw - pad, right ? a.x + gap : a.x - gap - bw))
      const y = Math.max(pad, Math.min(a.h - bh - pad - 48, a.y - bh * 0.6))
      el.style.transform = `translate(${x}px, ${y}px)`
      el.dataset.side = right ? 'right' : 'left'
      const ex = right ? x : x + bw // the bubble's edge nearest the accessory, at its tail
      const ey = Math.min(y + bh - 16, Math.max(y + 16, a.y))
      el.style.setProperty('--tail-y', `${ey - y}px`)
      line.current.setAttribute('x1', String(ex))
      line.current.setAttribute('y1', String(ey))
      line.current.setAttribute('x2', String(a.x))
      line.current.setAttribute('y2', String(a.y))
      dot.current.setAttribute('cx', String(a.x))
      dot.current.setAttribute('cy', String(a.y))
    })
    return () => bind(() => {})
  }, [bind])
  return (
    <div className="acc-pop" ref={root} style={{ visibility: 'hidden' }}>
      <svg className="acc-pop-line" aria-hidden>
        <line ref={line} />
        <circle ref={dot} r="4" />
      </svg>
      <div className="acc-pop-bubble" ref={box} role="dialog" aria-label={bubble.title}>
        <button className="acc-pop-close" aria-label="Close" onClick={onClose}>
          ×
        </button>
        <b>{bubble.title}</b>
        {bubble.detail && <span className="acc-pop-detail">{bubble.detail}</span>}
        <span>{bubble.body}</span>
        {bubble.foot && <span className="acc-pop-detail">{bubble.foot}</span>}
      </div>
    </div>
  )
}

/** Two taps close together in time and place (a phone's double tap, or a double click), not a drag. */
function useDoubleTap(onDouble?: () => void) {
  const last = useRef<{ t: number; x: number; y: number } | null>(null)
  const down = useRef<{ x: number; y: number } | null>(null)
  return {
    onPointerDown: (e: ReactPointerEvent) => {
      down.current = { x: e.clientX, y: e.clientY }
    },
    onPointerUp: (e: ReactPointerEvent) => {
      if (!onDouble || !down.current) return
      if (Math.hypot(e.clientX - down.current.x, e.clientY - down.current.y) > 8) return // (a drag)
      const now = performance.now()
      const p = last.current
      if (p && now - p.t < 350 && Math.hypot(e.clientX - p.x, e.clientY - p.y) < 30) {
        last.current = null
        onDouble()
      } else last.current = { t: now, x: e.clientX, y: e.clientY }
    },
  }
}

export default function AvatarViewer({
  url,
  focus = 'body',
  subject = 'your avatar',
  rightInset = 0,
  bottomInset = 0,
  onPickAccessory,
  bubble,
  onCloseBubble,
  onDoubleTap,
}: {
  url?: string | null
  focus?: Focus
  subject?: string // what is loading, for the overlay text
  onPickAccessory?: (id: string) => void // an accessory on the avatar was tapped
  bubble?: Bubble | null // what to say about the accessory picked, beside it on the avatar
  onCloseBubble?: () => void
  onDoubleTap?: () => void // the avatar was double-tapped (try-on: like this look)
  rightInset?: number // pixels on the right covered by overlays: the figure is centred in the rest
  bottomInset?: number // the same, along the bottom
}) {
  const [height, setHeight] = useState(1.75)
  const [hasOutfit, setHasOutfit] = useState(false)
  const [outfit, setOutfit] = useState<Outfit>(loadOutfit)
  const [status, setStatus] = useState<Status>('loading')
  const [attempt, setAttempt] = useState(0) // remounts the canvas after an error or a lost GPU context
  const [bust, setBust] = useState(0) // after a failed load, fetch again past the browser cache
  const [reset, setReset] = useState(0)
  const [pickerOpen, setPickerOpen] = useState(false) // phones only; desktop always shows the swatches
  const [prevUrl, setPrevUrl] = useState(url)
  if (url !== prevUrl) {
    setPrevUrl(url)
    setStatus('loading')
    setBust(0)
  }
  const onLoaded = useCallback((h: number, o: boolean) => {
    setHeight(h)
    setHasOutfit(o)
    setStatus('ready')
  }, [])
  const onError = useCallback(() => setStatus('error'), [])
  const retry = () => {
    if (status === 'error') setBust((b) => b + 1)
    setStatus('loading')
    setAttempt((a) => a + 1)
  }
  const modelUrl = url && bust ? `${url}${url.includes('?') ? '&' : '?'}retry=${bust}` : url
  const pick = (part: keyof Outfit) => (c: string) => {
    const next = { ...outfit, [part]: c }
    setOutfit(next)
    localStorage.setItem(OUTFIT_KEY, JSON.stringify(next))
  }
  const showModel = Boolean(url)
  // The bubble's placement, handed from the 3D scene's frame loop straight to the bubble.
  const place = useRef<(a: Anchor) => void>(() => {})
  const bind = useCallback((f: (a: Anchor) => void) => {
    place.current = f
  }, [])
  const onAnchor = useCallback((a: Anchor) => place.current(a), [])
  const taps = useDoubleTap(onDoubleTap)
  return (
    <>
      <Canvas
        key={attempt}
        {...taps}
        // Draw only when something changes (orbiting, loading, recolouring): saves battery on phones.
        frameloop="demand"
        // A tap on the background closes the bubble (R3F calls this only for a click that moved
        // at most 2 pixels: turning the avatar by dragging leaves it open).
        onPointerMissed={() => bubble && onCloseBubble?.()}
        shadows={{ type: PCFShadowMap }} // (soft-edged by the light's shadow-radius)
        camera={{ position: [0, 1.05, 3.4], fov: 36 }}
        dpr={[1, 2]}
        onCreated={({ gl }) => {
          // Mobile browsers drop the GPU context when the tab is backgrounded or memory runs low.
          gl.domElement.addEventListener('webglcontextlost', (e) => {
            e.preventDefault()
            setStatus('lost')
          })
        }}
      >
        {/* a soft grey studio all round, no downloads: an even base for skin and cloth to reflect
            (no light from overhead only: it left the face in shadow under the brow) */}
        <Environment resolution={256} frames={1}>
          <Lightformer form="rect" intensity={1.2} position={[0, 1.6, 3.5]} scale={[6, 3, 1]} target={[0, 1.4, 0]} />
          <Lightformer form="rect" intensity={0.8} position={[-3.5, 1.6, 0]} scale={[3, 4, 1]} target={[0, 1.2, 0]} />
          <Lightformer form="rect" intensity={0.8} position={[3.5, 1.6, 0]} scale={[3, 4, 1]} target={[0, 1.2, 0]} />
          <Lightformer form="rect" intensity={1.2} position={[0, 2, -3.5]} scale={[6, 3, 1]} target={[0, 1.2, 0]} />
          <Lightformer form="rect" intensity={0.4} position={[0, -1, 2]} scale={[6, 1, 1]} target={[0, 1, 0]} />
        </Environment>
        <hemisphereLight args={['#ffffff', '#6f6f6f', 0.45]} />
        <ThreePoint height={height} />
        <GroundShadow />
        {showModel ? (
          <ModelBoundary key={modelUrl} onError={onError}>
            <Suspense fallback={null}>
              <AvatarModel
                url={modelUrl!}
                outfit={outfit}
                onLoaded={onLoaded}
                onPickAccessory={onPickAccessory}
                onMiss={() => bubble && onCloseBubble?.()}
                track={bubble?.id ?? null}
                onAnchor={onAnchor}
              />
            </Suspense>
          </ModelBoundary>
        ) : (
          <Mannequin />
        )}
        <ContactShadows position={[0, 0.003, 0]} opacity={0.55} scale={1.6} blur={2.2} far={1} />
        <OrbitControls makeDefault enablePan={false} minDistance={0.35} maxDistance={5} />
        <CameraRig focus={focus} height={height} reset={reset} />
        <Insets right={rightInset} bottom={bottomInset} />
      </Canvas>
      {bubble && status === 'ready' && (
        <AccessoryBubble key={bubble.id} bubble={bubble} onClose={() => onCloseBubble?.()} bind={bind} />
      )}
      {/* Load state for automated checks (read by browser tests). */}
      <span hidden data-viewer-status={showModel ? status : 'empty'} />
      {showModel && status === 'loading' && <LoadingOverlay subject={subject} />}
      {status === 'error' && (
        <div className="viewer-overlay" role="alert">
          <span>Couldn't load {subject}.</span>
          <button onClick={retry}>Retry</button>
        </div>
      )}
      {status === 'lost' && (
        <div className="viewer-overlay" role="alert">
          <span>The 3D view was paused by your browser.</span>
          <button onClick={retry}>Reload 3D view</button>
        </div>
      )}
      {status === 'ready' && (
        <button className="viewer-reset" aria-label="Reset view" title="Reset view" onClick={() => setReset((r) => r + 1)}>
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <path d="M3 12a9 9 0 1 0 3-6.7" />
            <path d="M3 4v5h5" />
          </svg>
        </button>
      )}
      {hasOutfit && status === 'ready' && focus === 'body' && (
        <div className={pickerOpen ? 'outfit-picker open' : 'outfit-picker'}>
          <button
            className="outfit-toggle"
            aria-expanded={pickerOpen}
            onClick={() => setPickerOpen((o) => !o)}
          >
            {pickerOpen ? 'Done' : 'Outfit colours'}
          </button>
          <Swatches label="T-shirt" colours={SHIRT_COLOURS} value={outfit.shirt} onPick={pick('shirt')} />
          <Swatches label="Shorts" colours={SHORTS_COLOURS} value={outfit.shorts} onPick={pick('shorts')} />
        </div>
      )}
    </>
  )
}
