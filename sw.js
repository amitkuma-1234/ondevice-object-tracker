// Service worker: after the first visit the model and runtime are cached, so the
// tracker starts instantly and keeps working offline.
const CACHE = 'tracker-v1';
const IMMUTABLE = [/\.onnx$/, /cdn\.jsdelivr\.net\/npm\/onnxruntime-web@/];

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (e) => {
  const { request } = e;
  if (request.method !== 'GET') return;
  const immutable = IMMUTABLE.some((re) => re.test(request.url));
  e.respondWith(immutable ? cacheFirst(request) : networkFirst(request));
});

async function cacheFirst(req) {
  const hit = await caches.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok) (await caches.open(CACHE)).put(req, res.clone());
  return res;
}

async function networkFirst(req) {
  try {
    const res = await fetch(req);
    if (res.ok && new URL(req.url).origin === location.origin) (await caches.open(CACHE)).put(req, res.clone());
    return res;
  } catch {
    const hit = await caches.match(req);
    if (hit) return hit;
    throw new Error('offline');
  }
}
