// Thin fetch wrapper. Auth uses an httpOnly session cookie set by the backend,
// so no token is ever stored in JavaScript.

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

type ValidationIssue = { loc?: (string | number)[]; msg?: string }

// FastAPI returns either a string or a list of validation issues; turn both into one readable line.
function formatDetail(detail: unknown): string | null {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d: ValidationIssue) => {
        const field = d.loc?.filter((p) => p !== 'body').join('.')
        const msg = (d.msg ?? 'Invalid value').replace(/^Value error, /, '')
        return field ? `${field}: ${msg}` : msg
      })
      .join(' · ')
  }
  return null
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const isForm = init.body instanceof FormData // browser sets the multipart boundary itself
  const res = await fetch(`/api${path}`, {
    credentials: 'same-origin',
    ...init,
    headers: { ...(isForm ? {} : { 'Content-Type': 'application/json' }), ...(init.headers ?? {}) },
  })
  if (!res.ok) {
    let message = res.statusText
    try {
      const body = await res.json()
      message = formatDetail(body.detail) ?? message
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, message)
  }
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

export type User = {
  id: number
  email: string
  name: string | null
  has_password: boolean
  has_google: boolean
}

export type Health = {
  status: string
  version: string
  database: string
  google_sign_in: boolean
  avatar_engine: 'makehuman' | 'basic'
}

export type Avatar = {
  id: number
  status: 'processing' | 'review' | 'approved' | 'failed'
  is_active: boolean
  height_cm: number | null
  body_type: 'male' | 'female' | null
  skin_tone: string | null
  error: string | null
  measurements_cm: Record<string, number> | null
  warnings: string[]
  model_url: string | null
  created_at: string
  outfit_colours?: Record<string, string> // what the avatar wears as it is (Avaturn): {top: '#8b8b8c', ...}
  source: 'avaturn' | 'capture'
}

// A garment from the internal 3D library that photographed garments are matched against.
export type Garment = {
  id: string
  name: string
  category: 'tops' | 'bottoms' | 'dresses' | 'shoes'
  fits: ('male' | 'female')[]
  colour: string
  pattern: string
  tags: string[]
  author: string
  license: string
  ready: boolean
  thumb_url: string | null
  model_url: string | null
}

// One photographed garment tried on the user's avatar.
export type TryOn = {
  id: number
  status: 'processing' | 'ready' | 'failed'
  error: string | null
  label: string | null // what the photo looked like, e.g. "hoodie"
  kind: string | null
  kind_label: string | null
  kind_from_user: boolean
  confidence: number | null
  colour_hex: string | null
  pattern: 'plain' | 'patterned' | null
  printed: boolean // the photo's print is on the garment
  garment_name: string | null
  model_url: string | null
  photo_url: string | null // the garment cut out of the photo
  created_at: string
  look: number | null // stylist look being worn; null: plain basics
  pending_look: number | null // look being built (status "processing"); 0: back to basics
  tucked: boolean // the top is tucked into the bottom (untucked by default)
  can_tuck: boolean // a top that tucks in, or a bottom: the switch is offered
  rolled: boolean // the top's sleeves are rolled up (down to the wrist by default)
  can_roll: boolean // a long-sleeved top: the sleeves switch is offered
  attributes: GarmentAttributes | null // what the garment analysis read from the photo
  accessories: Accessory[] // from the accessory catalogue
  kept: boolean // the user kept one look; the others' files were deleted
  expires_at: string | null // when its generated files are deleted (saved looks are kept)
  expired: boolean
}

// The garment analysis: each field a value from a fixed list, "unknown" when it isn't sure enough;
// confidence: the model's probability for each (null: not measured).
export type GarmentAttributes = {
  source: string // the local model's file name, or "fashion-siglip" (the fallback)
  note?: string
  confidence?: Record<string, number | null>
  occasions?: string[]
  [field: string]: unknown
}

// An accessory from the catalogue, picked for the garment.
export type Accessory = {
  id: string
  category: string
  name: string
  material: string
  colour: string
  reason: string
  source: string // the local model, or "rules"
  has_3d: boolean // the avatar can wear it (FitVerse models watches, bracelets, rings and chains; the belt)
  on_avatar: boolean // the model on screen shows it
  note: string | null // why not, if not
}

export type LookPiece = { slot: string; name: string; colour_name: string; colour_hex: string; reason?: string }
export type Look = {
  n: number
  title: string
  reason: string
  pieces: LookPiece[]
  extras: string[] // accessories to finish it with, e.g. "a sports watch"
  picked_by?: 'ai' | 'rules' // 'ai': the local model chose what it pairs with the garment, and said why
  best?: boolean // the look the local model judged best of the finished looks (a green ring)
  ready: boolean
  picture_url: string | null // the avatar wearing it, once built
}
export type Looks = {
  looks: Look[]
  wearing: number | null // 0: plain basics
  basics_picture_url: string | null
  preparing: boolean // pictures still being made: ask again
  others: number // generated looks deleted if the user keeps the one worn now
  best_tucked?: boolean | null // the AI’s best look is best with the top tucked in (null: not judged so)
}

// A look the user saved from a try-on (Compare & save).
export type SavedLook = {
  id: number
  tryon_id: number
  title: string // Sporty | Casual | Smart-casual | Smart | Basics
  garment_name: string
  pieces: LookPiece[]
  extras: string[]
  tucked: boolean
  rolled: boolean
  created_at: string
  available: boolean // its model and picture are there
  building: boolean // being dressed again
  picture_url: string | null
  model_url: string | null
  photo_url: string | null
}

// "Your data": what FitVerse keeps for the user.
export type Account = {
  email: string
  name: string | null
  created_at: string
  avatars: number
  tryons: number
  saved_looks: number
  stored_mb: number
  consents: { kind: string; granted: boolean; created_at: string }[]
}

/** ["a", "b", "c"] → "a, b and c". */
export function inWords(xs: string[]): string {
  return xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`
}
