// Wearlens' service worker: what makes the site installable as a phone app. It keeps the app's
// page and built files for when the connection drops (the page then says it's offline); the API,
// avatars and pictures always come from the server (they're private and change).
const CACHE = 'wearlens-v1'
const SHELL = ['/', '/manifest.webmanifest', '/icons/icon-192.png', '/icons/icon-512.png']

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()))
})

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  )
})

self.addEventListener('fetch', (e) => {
  const req = e.request
  const url = new URL(req.url)
  if (req.method !== 'GET' || url.origin !== location.origin || url.pathname.startsWith('/api/')) return
  if (req.mode === 'navigate') {
    // the newest page when online; the kept one (which then shows the app's own errors) when not
    e.respondWith(
      fetch(req)
        .then((r) => {
          const copy = r.clone()
          caches.open(CACHE).then((c) => c.put('/', copy))
          return r
        })
        .catch(() => caches.match('/').then((r) => r || offline())),
    )
    return
  }
  if (url.pathname.startsWith('/assets/') || url.pathname.startsWith('/icons/')) {
    // built files have their content's hash in their name: once fetched, they never change
    e.respondWith(
      caches.match(req).then(
        (hit) =>
          hit ||
          fetch(req).then((r) => {
            if (r.ok) {
              const copy = r.clone()
              caches.open(CACHE).then((c) => c.put(req, copy))
            }
            return r
          }),
      ),
    )
  }
})

function offline() {
  return new Response(
    '<!doctype html><meta name="viewport" content="width=device-width"><body style="background:#0f1115;color:#e8e8ee;font-family:system-ui;display:grid;place-items:center;height:100vh;margin:0"><p>Wearlens is offline. Check your connection and try again.</p>',
    { headers: { 'Content-Type': 'text/html' } },
  )
}
