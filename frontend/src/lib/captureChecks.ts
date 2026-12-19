// Live guidance rules for each capture shot. They mirror the server-side checks so a photo
// that passes here is very likely to be accepted by the avatar pipeline.

import type { NormalizedLandmark } from '@mediapipe/tasks-vision'

export type Shot = 'face' | 'front' | 'side'

export type CheckResult = { ok: boolean; hints: string[] }

const NOSE = 0
const L_SH = 11, R_SH = 12, L_WR = 15, R_WR = 16
const L_HIP = 23, R_HIP = 24, L_KN = 25, R_KN = 26, L_AN = 27, R_AN = 28
const FACE_L = 234, FACE_R = 454, FACE_NOSE = 1, FACE_TOP = 10, FACE_CHIN = 152

const vis = (p?: NormalizedLandmark) => p?.visibility ?? 0

export function checkFace(lm: NormalizedLandmark[] | undefined, brightness: number): CheckResult {
  if (!lm) return { ok: false, hints: ['Look at the camera so we can see your face'] }
  const hints: string[] = []
  const w = Math.abs(lm[FACE_R].x - lm[FACE_L].x)
  const cx = (lm[FACE_R].x + lm[FACE_L].x) / 2
  const cy = (lm[FACE_TOP].y + lm[FACE_CHIN].y) / 2
  if (w < 0.3) hints.push('Move closer')
  else if (w > 0.7) hints.push('Move back a little')
  if (Math.abs(cx - 0.5) > 0.12 || Math.abs(cy - 0.5) > 0.15) hints.push('Centre your face in the oval')
  const nose = (lm[FACE_NOSE].x - lm[FACE_L].x) / (w || 1)
  if (nose < 0.4 || nose > 0.6) hints.push('Look straight at the camera')
  if (brightness < 70) hints.push('Find brighter, even light')
  else if (brightness > 215) hints.push('Too bright — avoid direct light behind or on you')
  return { ok: hints.length === 0, hints }
}

function fullBodyHints(lm: NormalizedLandmark[]): string[] {
  const hints: string[] = []
  const anklesY = Math.max(lm[L_AN].y, lm[R_AN].y)
  if (lm[NOSE].y < 0.07) hints.push('Leave space above your head')
  if (anklesY > 0.96 || Math.max(vis(lm[L_AN]), vis(lm[R_AN])) < 0.5) hints.push('Step back so your feet are in view')
  else if (anklesY - lm[NOSE].y < 0.55) hints.push('Come a little closer — fill more of the frame')
  return hints
}

export function checkFront(lm: NormalizedLandmark[] | undefined, aspect: number): CheckResult {
  if (!lm) return { ok: false, hints: ['Stand in front of the camera, whole body in view'] }
  const hints = fullBodyHints(lm)
  const needed = [NOSE, L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN]
  if (needed.some((i) => vis(lm[i]) < 0.5)) hints.push('Make sure your whole body is visible')
  const shW = Math.abs(lm[L_SH].x - lm[R_SH].x) * aspect
  const torsoH = Math.abs((lm[L_HIP].y + lm[R_HIP].y) / 2 - (lm[L_SH].y + lm[R_SH].y) / 2) || 1e-6
  if (shW / torsoH < 0.5) hints.push('Face the camera squarely')
  const hipW = Math.abs(lm[L_HIP].x - lm[R_HIP].x)
  const armOut =
    Math.abs(lm[L_WR].x - lm[L_HIP].x) > hipW * 0.6 && Math.abs(lm[R_WR].x - lm[R_HIP].x) > hipW * 0.6
  if (!armOut) hints.push('Hold your arms slightly away from your body')
  return { ok: hints.length === 0, hints }
}

export function checkSide(lm: NormalizedLandmark[] | undefined, aspect: number): CheckResult {
  if (!lm) return { ok: false, hints: ['Stand side-on to the camera, whole body in view'] }
  const hints = fullBodyHints(lm)
  const shW = Math.abs(lm[L_SH].x - lm[R_SH].x) * aspect
  const torsoH = Math.abs((lm[L_HIP].y + lm[R_HIP].y) / 2 - (lm[L_SH].y + lm[R_SH].y) / 2) || 1e-6
  if (shW / torsoH > 0.25) hints.push('Turn 90° so your side faces the camera')
  return { ok: hints.length === 0, hints }
}

export const SHOT_INFO: Record<Shot, { title: string; instruction: string; camera: 'user' | 'environment' }> = {
  face: {
    title: 'Face close-up',
    instruction: 'Hold the phone at eye level, look straight ahead with a neutral expression. Remove glasses or hats.',
    camera: 'user',
  },
  front: {
    title: 'Full body — front',
    instruction:
      'Prop the phone up about 2–3 m away (or ask a friend). Stand straight, feet hip-width apart, arms slightly out. Fitted clothes work best.',
    camera: 'user',
  },
  side: {
    title: 'Full body — side',
    instruction: 'Same spot, turn 90° to your right. Arms relaxed by your sides, look ahead.',
    camera: 'user',
  },
}
