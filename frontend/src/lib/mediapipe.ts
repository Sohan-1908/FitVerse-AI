import { FaceLandmarker, FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision'

// WASM runtime is served from /public (see scripts/copy-mediapipe.mjs).
// Model files come from Google's official MediaPipe model bucket (Apache-2.0).
const WASM_PATH = '/mediapipe/wasm'
export const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task'
export const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task'

type Delegate = 'GPU' | 'CPU'

async function withFallback<T>(make: (d: Delegate) => Promise<T>): Promise<T> {
  try {
    return await make('GPU')
  } catch {
    // Some phones/browsers lack the WebGL features the GPU delegate needs.
    return make('CPU')
  }
}

export async function createPoseLandmarker(): Promise<PoseLandmarker> {
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH)
  return withFallback((delegate) =>
    PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate },
      runningMode: 'VIDEO',
      numPoses: 1,
    }),
  )
}

export async function createFaceLandmarker(): Promise<FaceLandmarker> {
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH)
  return withFallback((delegate) =>
    FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate },
      runningMode: 'VIDEO',
      numFaces: 1,
    }),
  )
}
