/**
 * SHOTTO.GG — Zero-Wait PWA Service Worker
 *
 * - Cache-First for heavy immutable ML & art assets (`/models/`, `/ort-rt/`, `/assets/weapon/`, `/brand/`)
 *   so relaunching in piazzetta loads in < 1s without re-downloading 11-23 MB over 4G!
 * - Network-First with Cache Fallback for app shell (`/`, `index.html`, Vite JS/CSS bundles, manifest).
 * - Network-Only bypass for WebSocket signaling (`/ws/`), live API endpoints (`/api/`), and `/healthz`.
 */

const CACHE_STATIC = 'shotto-static-v2';
const CACHE_SHELL = 'shotto-shell-v2';

const CACHE_FIRST_PREFIXES = ['/models/', '/ort-rt/', '/assets/weapon/', '/brand/'];
const NETWORK_ONLY_PREFIXES = ['/ws/', '/api/', '/healthz'];

self.addEventListener('install', (event) => {
  event.waitUntil(self.skipWaiting());
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k !== CACHE_STATIC && k !== CACHE_SHELL)
            .map((k) => caches.delete(k)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  const pathname = url.pathname;
  if (NETWORK_ONLY_PREFIXES.some((p) => pathname.startsWith(p))) {
    return;
  }

  // 1. Cache-First for heavy ONNX models, ORT WASM runtimes, pistol sprites & brand icons
  if (CACHE_FIRST_PREFIXES.some((p) => pathname.startsWith(p))) {
    event.respondWith(
      caches.open(CACHE_STATIC).then(async (cache) => {
        const cached = await cache.match(req);
        if (cached) return cached;
        const fresh = await fetch(req);
        if (fresh && fresh.ok && fresh.status === 200) {
          cache.put(req, fresh.clone()).catch(() => {});
        }
        return fresh;
      }),
    );
    return;
  }

  // 2. Network-First with Cache Fallback for app shell & Vite bundles
  event.respondWith(
    caches.open(CACHE_SHELL).then(async (cache) => {
      try {
        const fresh = await fetch(req);
        if (fresh && fresh.ok && fresh.status === 200) {
          cache.put(req, fresh.clone()).catch(() => {});
        }
        return fresh;
      } catch {
        const cached = await cache.match(req);
        if (cached) return cached;
        if (req.mode === 'navigate') {
          const indexFallback = await cache.match('/');
          if (indexFallback) return indexFallback;
        }
        throw new Error('Offline and resource not cached');
      }
    }),
  );
});
