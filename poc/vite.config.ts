import fs from 'node:fs';
import type { IncomingMessage } from 'node:http';
import os from 'node:os';
import path from 'node:path';
import type { Duplex } from 'node:stream';
import { defineConfig, type Plugin } from 'vite';
import basicSsl from '@vitejs/plugin-basic-ssl';
import { WebSocketServer } from 'ws';
import { SignalingRoomHub } from './server/signalingCore';

function getLanIpv4Addresses(): string[] {
  const nets = os.networkInterfaces();
  const preferred: string[] = [];
  const fallback: string[] = [];
  for (const [ifaceName, addrs] of Object.entries(nets)) {
    if (!addrs) continue;
    const lowerName = ifaceName.toLowerCase();
    const isVirtual =
      lowerName.includes('vethernet') ||
      lowerName.includes('wsl') ||
      lowerName.includes('docker') ||
      lowerName.includes('vbox') ||
      lowerName.includes('vmware') ||
      lowerName.includes('tailscale');
    for (const info of addrs) {
      if (info.family !== 'IPv4' || info.internal) continue;
      if (info.address.startsWith('169.254.')) continue;
      if (
        !isVirtual &&
        (info.address.startsWith('192.168.') ||
          info.address.startsWith('10.') ||
          info.address.startsWith('172.20.10.'))
      ) {
        preferred.push(info.address);
      } else {
        fallback.push(info.address);
      }
    }
  }
  return [...preferred, ...fallback];
}

/**
 * Integrated lightweight WebSocket Signaling Server (`/ws/signal`) + LAN IP discovery (`/api/lan-info`)
 * attached to Vite's own HTTPS/HTTP server so iPhone Safari reuses the exact same TLS certificate
 * and connects in <10s via QR Code without any second security prompt.
 */
function signalingServerPlugin(): Plugin {
  const hub = new SignalingRoomHub();

  const attachUpgrade = (httpServer: {
    on(event: 'upgrade', listener: (req: IncomingMessage, socket: Duplex, head: Buffer) => void): void;
  }) => {
    const wss = new WebSocketServer({ noServer: true });
    httpServer.on('upgrade', (req: IncomingMessage, socket: Duplex, head: Buffer) => {
      const rawUrl = req.url || '/';
      let pathname = '/';
      try {
        pathname = new URL(rawUrl, 'http://localhost').pathname;
      } catch {
        return;
      }
      // Strictly scope to /ws/signal so Vite HMR WebSockets remain untouched
      if (pathname !== '/ws/signal') return;

      wss.handleUpgrade(req, socket, head, (ws) => {
        ws.on('message', (data) => {
          hub.handleRawMessage(ws, typeof data === 'string' ? data : data.toString('utf8'));
        });
        ws.on('close', () => hub.handleDisconnect(ws));
        ws.on('error', () => hub.handleDisconnect(ws));
      });
    });
  };

  const apiMiddleware = (
    req: { url?: string },
    res: { statusCode: number; setHeader: (k: string, v: string) => void; end: (b?: Buffer | string) => void },
    next: () => void,
  ) => {
    const rawUrl = req.url || '';
    if (rawUrl.startsWith('/api/lan-info')) {
      const lanIps = getLanIpv4Addresses();
      res.statusCode = 200;
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache');
      res.end(JSON.stringify({ lanIps, primaryLanIp: lanIps[0] ?? null }));
      return;
    }
    if (rawUrl.startsWith('/api/ice-config')) {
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
    next();
  };

  return {
    name: 'ar-fps-webrtc-signaling',
    configureServer(server) {
      server.middlewares.use(apiMiddleware);
      if (server.httpServer) {
        attachUpgrade(server.httpServer);
      }
    },
    configurePreviewServer(server) {
      server.middlewares.use(apiMiddleware);
      if (server.httpServer) {
        attachUpgrade(server.httpServer);
      }
    },
  };
}

/**
 * Serves onnxruntime-web WASM/MJS runtime artifacts from `/ort-runtime/` directly out of
 * node_modules in dev/preview (avoiding Vite 6's `/public` dynamic import restriction)
 * and copies them into `dist/ort-runtime/` on production build.
 */
function ortRuntimePlugin(): Plugin {
  const ortDistDir = path.resolve(__dirname, 'node_modules/onnxruntime-web/dist');

  const middleware = (
    req: { url?: string },
    res: NodeJS.WritableStream & {
      statusCode: number;
      setHeader: (k: string, v: string) => void;
      end: (b?: Buffer | string) => void;
    },
    next: () => void,
  ) => {
    const rawUrl = req.url || '';
    if (!rawUrl.startsWith('/ort-rt/')) {
      next();
      return;
    }
    const cleanRel = rawUrl.slice('/ort-rt/'.length).split('?')[0];
    if (!cleanRel || cleanRel.includes('..') || cleanRel.includes('/') || cleanRel.includes('\\')) {
      res.statusCode = 400;
      res.end('Bad request');
      return;
    }
    const fullPath = path.join(ortDistDir, cleanRel);
    if (!fs.existsSync(fullPath)) {
      res.statusCode = 404;
      res.end('Not found');
      return;
    }
    const stat = fs.statSync(fullPath);
    if (cleanRel.endsWith('.wasm')) {
      res.setHeader('Content-Type', 'application/wasm');
    } else if (cleanRel.endsWith('.mjs') || cleanRel.endsWith('.js')) {
      res.setHeader('Content-Type', 'text/javascript; charset=utf-8');
    }
    res.setHeader('Content-Length', String(stat.size));
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'credentialless');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader('Cache-Control', 'public, max-age=86400');
    fs.createReadStream(fullPath).pipe(res);
  };

  const modelCacheMiddleware = (
    req: { url?: string },
    res: { setHeader: (k: string, v: string) => void },
    next: () => void,
  ) => {
    if ((req.url || '').startsWith('/models/')) {
      res.setHeader('Cache-Control', 'public, max-age=86400');
    }
    next();
  };

  return {
    name: 'ort-runtime-serve',
    configureServer(server) {
      server.middlewares.use(modelCacheMiddleware);
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(modelCacheMiddleware);
      server.middlewares.use(middleware);
    },
    closeBundle() {
      const outDir = path.resolve(__dirname, 'dist/ort-rt');
      fs.mkdirSync(outDir, { recursive: true });
      for (const file of fs.readdirSync(ortDistDir)) {
        if (file.startsWith('ort-wasm') && (file.endsWith('.wasm') || file.endsWith('.mjs'))) {
          fs.copyFileSync(path.join(ortDistDir, file), path.join(outDir, file));
        }
      }
    },
  };
}

export default defineConfig(({ mode }) => {
  const httpOnly = mode === 'http';

  return {
    plugins: httpOnly
      ? [ortRuntimePlugin(), signalingServerPlugin()]
      : [basicSsl(), ortRuntimePlugin(), signalingServerPlugin()],
    server: {
      host: true,
      allowedHosts: true,
      port: 5173,
      headers: {
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'credentialless',
      },
    },
    preview: {
      host: true,
      allowedHosts: true,
      port: 4173,
      headers: {
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'credentialless',
      },
    },
    optimizeDeps: {
      exclude: ['onnxruntime-web', 'onnxruntime-web/wasm', 'onnxruntime-web/webgpu'],
    },
    worker: {
      format: 'es',
    },
    build: {
      target: 'es2022',
      sourcemap: true,
    },
  };
});
