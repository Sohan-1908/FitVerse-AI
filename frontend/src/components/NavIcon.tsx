import type { ReactNode } from 'react'

// The top bar's page icons: drawn here as line icons (24×24, stroked in the text colour), no
// icon library.
export type NavIconName = 'avatar' | 'capture' | 'try-on' | 'looks' | 'system'

const PATHS: Record<NavIconName, ReactNode> = {
  // a figure: head and shoulders
  avatar: (
    <>
      <circle cx="12" cy="7.5" r="3.6" />
      <path d="M4.8 20.5c0-4 3.2-7 7.2-7s7.2 3 7.2 7" />
    </>
  ),
  // a camera: photograph a garment
  capture: (
    <>
      <path d="M4 7.5h3.2l1.7-2.5h6.2l1.7 2.5H20a1.5 1.5 0 0 1 1.5 1.5v9a1.5 1.5 0 0 1-1.5 1.5H4A1.5 1.5 0 0 1 2.5 18V9A1.5 1.5 0 0 1 4 7.5z" />
      <circle cx="12" cy="13.2" r="3.6" />
    </>
  ),
  // a T-shirt: put it on
  'try-on': (
    <path d="M8.6 3.5 3.8 5.9 2.2 10.4l3.3 1.3v8.8h13V11.7l3.3-1.3-1.6-4.5-4.8-2.4c-.5 1.6-1.8 2.6-3.4 2.6s-2.9-1-3.4-2.6z" />
  ),
  // a hanger: saved looks
  looks: (
    <>
      <path d="M10 6a2 2 0 1 1 2 2v1.5" />
      <path d="M12 9.5 3.2 15.8c-.9.6-.4 2 .6 2h16.4c1 0 1.5-1.4.6-2L12 9.5z" />
    </>
  ),
  // a pulse: the system check
  system: <path d="M2.5 12.5h4l2.5-6.5 5 13 2.5-6.5h5" />,
}

export default function NavIcon({ name, size = 22 }: { name: NavIconName; size?: number }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      {PATHS[name]}
    </svg>
  )
}
