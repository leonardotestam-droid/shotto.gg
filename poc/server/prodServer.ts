import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { WebSocketServer } from 'ws';
import { SignalingRoomHub } from './signalingCore';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// When bundled to `poc/dist/server.mjs`, `__dirname` IS `poc/dist`.
const distDir = fs.existsSync(path.join(__dirname, 'index.html'))
  ? __dirname
  : path.resolve(__dirname, '../dist');

const PORT = Number(process.env.PORT) || 4173;
const HOST = '0.0.0.0';

const MIME_TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.map': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

function applySecurityHeaders(res: http.ServerResponse, pathname: string): void {
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  res.setHeader('Cross-Origin-Embedder-Policy', 'credentialless');
  if (
    pathname.startsWith('/ort-rt/') ||
    pathname.startsWith('/assets/') ||
    pathname.startsWith('/models/')
  ) {
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
  }
}

function sendStaticFile(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  filePath: string,
  pathname: string,
): void {
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_TYPES[ext] ?? 'application/octet-stream';

  applySecurityHeaders(res, pathname);
  res.setHeader('Content-Type', contentType);
  res.setHeader('Content-Length', String(stat.size));

  if (ext === '.html' || pathname === '/sw.js') {
    res.setHeader('Cache-Control', 'no-cache');
    if (pathname === '/sw.js') {
      res.setHeader('Service-Worker-Allowed', '/');
    }
  } else if (
    pathname.startsWith('/assets/') ||
    pathname.startsWith('/models/') ||
    pathname.startsWith('/ort-rt/') ||
    pathname.startsWith('/brand/')
  ) {
    res.setHeader('Cache-Control', 'public, max-age=86400');
  }

  res.statusCode = 200;
  if (req.method === 'HEAD') {
    res.end();
    return;
  }
  fs.createReadStream(filePath).pipe(res);
}

const server = http.createServer((req, res) => {
  const rawUrl = req.url || '/';
  let pathname = '/';
  try {
    pathname = decodeURIComponent(new URL(rawUrl, 'http://localhost').pathname);
  } catch {
    res.statusCode = 400;
    res.end('Bad Request');
    return;
  }

  if (pathname === '/healthz') {
    res.statusCode = 200;
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Cache-Control', 'no-store');
    res.end(JSON.stringify({ ok: true, rooms: hub.getRoomCount() }));
    return;
  }

  if (pathname === '/api/lan-info') {
    res.statusCode = 200;
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Cache-Control', 'no-store');
    res.end(JSON.stringify({ lanIps: [], primaryLanIp: null }));
    return;
  }

  if (pathname === '/api/ice-config') {
    const stunUrls = ['stun:stun.l.google.com:19302', 'stun:stun1.l.google.com:19302'];
    const turnUrl = (process.env.TURN_URL || '').trim();
    const turnUsername = (process.env.TURN_USERNAME || '').trim();
    const turnCredential = (process.env.TURN_CREDENTIAL || '').trim();
    const turnServer =
      turnUrl.length > 0
        ? { urls: turnUrl, username: turnUsername, credential: turnCredential }
        : null;
    res.statusCode = 200;
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Cache-Control', 'no-store');
    res.end(JSON.stringify({ stunUrls, turnServer }));
    return;
  }

  // Resolve requested static file safely inside `distDir`
  const relPath = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
  const resolved = path.resolve(distDir, relPath);
  if (!resolved.startsWith(distDir)) {
    res.statusCode = 403;
    res.end('Forbidden');
    return;
  }

  if (fs.existsSync(resolved) && fs.statSync(resolved).isFile()) {
    sendStaticFile(req, res, resolved, pathname);
    return;
  }

  // Fallback to index.html for root/SPA navigation (e.g., /?room=XXXX)
  if (!path.extname(pathname)) {
    const indexPath = path.join(distDir, 'index.html');
    if (fs.existsSync(indexPath)) {
      sendStaticFile(req, res, indexPath, '/');
      return;
    }
  }

  res.statusCode = 404;
  res.setHeader('Content-Type', 'text/plain; charset=utf-8');
  res.end('Not Found');
});

const hub = new SignalingRoomHub();
const wss = new WebSocketServer({ noServer: true });

server.on('upgrade', (req, socket, head) => {
  const rawUrl = req.url || '/';
  let pathname = '/';
  try {
    pathname = new URL(rawUrl, 'http://localhost').pathname;
  } catch {
    socket.destroy();
    return;
  }

  if (pathname !== '/ws/signal') {
    socket.destroy();
    return;
  }

  wss.handleUpgrade(req, socket, head, (ws) => {
    ws.on('message', (data) => {
      hub.handleRawMessage(ws, typeof data === 'string' ? data : data.toString('utf8'));
    });
    ws.on('close', () => hub.handleDisconnect(ws));
    ws.on('error', () => hub.handleDisconnect(ws));
  });
});

// Keep-alive ping so cloud reverse proxies (Render) never drop idle lobby WebSockets
const heartbeat = setInterval(() => {
  for (const client of wss.clients) {
    if (client.readyState === 1) {
      try {
        client.ping();
      } catch {
        // ignore closed socket
      }
    }
  }
}, 25_000);
heartbeat.unref();

server.listen(PORT, HOST, () => {
  console.log(`SHOTTO.GG production server listening on http://${HOST}:${PORT} (dist: ${distDir})`);
});

for (const sig of ['SIGINT', 'SIGTERM'] as const) {
  process.on(sig, () => {
    clearInterval(heartbeat);
    wss.close();
    server.close(() => process.exit(0));
  });
}
