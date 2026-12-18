// Service worker yoyoAI: nu pastreaza niciodata date private (/api/ trece mereu prin retea).
const V = 'yoyoai-v1';
const ASSETS = ['/pwa/offline.html', '/pwa/icon-192.png', '/pwa/icon-512.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(V).then(c => c.addAll(ASSETS)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k !== V).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', e => {
  const r = e.request, u = new URL(r.url);
  if (r.method !== 'GET' || u.origin !== location.origin || u.pathname.startsWith('/api/')) return;
  if (r.mode === 'navigate') {
    e.respondWith(fetch(r).catch(() => caches.match('/pwa/offline.html')));
    return;
  }
  if (u.pathname.startsWith('/pwa/')) {
    e.respondWith(
      fetch(r).then(res => { const c = res.clone(); caches.open(V).then(x => x.put(r, c)); return res; })
        .catch(() => caches.match(r))
    );
  }
});
