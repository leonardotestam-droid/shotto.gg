import type { RoomPeerInfo, ServerSignalMessage } from '../../server/signalingCore';
import {
  PKT_TYPE_CLOCK_SYNC,
  PKT_TYPE_HIT_CONFIRM,
  PKT_TYPE_KINEMATIC_TELEMETRY,
  PKT_TYPE_REID_SIGNATURE,
  PKT_TYPE_SHOT_EVENT,
  PKT_TYPE_STATE_SYNC,
  SIZE_CLOCK_SYNC,
  SIZE_HIT_CONFIRM,
  SIZE_KINEMATIC_TELEMETRY,
  SIZE_REID_SIGNATURE,
  SIZE_SHOT_EVENT,
  SIZE_STATE_SYNC,
  WEBRTC_DATAGRAM_OVERHEAD_BYTES,
  decodeBinaryPacket,
  encodeClockSync,
  encodeHitConfirm,
  encodeKinematicTelemetry,
  encodeReIdSignature,
  encodeShotEvent,
  encodeStateSync,
  type ClockSyncPacket,
  type HitConfirmPacket,
  type KinematicTelemetryPacket,
  type ReIdSignaturePacket,
  type ShotEventPacket,
  type StateSyncPacket,
} from './binaryProtocol';
import { ClockSynchronizer } from './clockSync';

export type IcePathType = 'LAN_HOST' | 'STUN_SRFLX' | 'TURN_RELAY' | 'CONNECTING';

export interface IceConfig {
  stunUrls: string[];
  turnServer?: {
    urls: string;
    username: string;
    credential: string;
  };
  /** Prioritize direct LAN `host` ICE candidates for this duration before flushing STUN/TURN fallback. */
  hostPriorityTimeoutMs: number;
}

export interface NetworkStatsSnapshot {
  connectedPeers: number;
  icePath: IcePathType;
  rttMs: number;
  clockOffsetMs: number;
  clockSynced: boolean;
  upstreamBytesPerSec: number;
  downstreamBytesPerSec: number;
  packetsSent: number;
  packetsRecv: number;
}

export interface WebRtcTransportCallbacks {
  onRoomJoined?: (info: {
    roomCode: string;
    localPeerId: number;
    role: 'host' | 'guest';
    hostPeerId: number;
    peers: RoomPeerInfo[];
  }) => void;
  onPeerJoined?: (peer: RoomPeerInfo) => void;
  onPeerLeft?: (peerId: number, wasHost: boolean, newHostPeerId: number | null) => void;
  onPeerConnected?: (peerId: number) => void;
  onPeerReconnecting?: (peerId: number) => void;
  onPeerDisconnected?: (peerId: number) => void;
  onTelemetry?: (pkt: KinematicTelemetryPacket) => void;
  onShotEvent?: (pkt: ShotEventPacket, channel: 'unreliable' | 'reliable') => void;
  onHitConfirm?: (pkt: HitConfirmPacket) => void;
  onStateSync?: (pkt: StateSyncPacket) => void;
  onReIdSignature?: (pkt: ReIdSignaturePacket) => void;
  onStats?: (stats: NetworkStatsSnapshot) => void;
  onError?: (message: string) => void;
}

interface PeerConnectionEntry {
  peerId: number;
  callsign: string;
  role: 'host' | 'guest';
  pc: RTCPeerConnection;
  dcUnreliable: RTCDataChannel | null;
  dcReliable: RTCDataChannel | null;
  connected: boolean;
  icePath: IcePathType;
  bufferedFallbackIce: RTCIceCandidateInit[];
  fallbackFlushed: boolean;
  fallbackTimer: number | null;
  iceRestartTimer: number | null;
  disconnectGraceTimer: number | null;
  iceRestartAttempts: number;
  lastIceRestartMs: number;
  remoteDescSet: boolean;
  pendingRemoteIce: RTCIceCandidateInit[];
}

export const DEFAULT_ICE_CONFIG: IceConfig = {
  stunUrls: ['stun:stun.l.google.com:19302', 'stun:stun1.l.google.com:19302'],
  hostPriorityTimeoutMs: 700,
};

/**
 * Dual-Path ICE + Auto ICE-Restart + Dual Binary DataChannel WebRTC Transport.
 *
 * Piazzetta Reliability Upgrades:
 *  - Auto-loads `/api/ice-config` (STUN + optional TURN env vars on Render for pure 4G/5G duels!)
 *  - Automatic WebRTC `iceRestart: true` when `iceConnectionState` stays `disconnected` > 2.5 s or `failed`,
 *    preserving live match scores and HP across Wi-Fi/hotspot hiccups!
 *  - 2 Hz `PKT_STATE_SYNC` authoritative reconciliation heartbeat + `triggerClockResyncBurst()` (4 pings in 200 ms).
 */
export class WebRtcMeshTransport {
  private ws: WebSocket | null = null;
  private wsConnectPromise: Promise<void> | null = null;
  private wsPingTimer: number | null = null;
  private wsReconnectTimer: number | null = null;
  private peers = new Map<number, PeerConnectionEntry>();
  private clockSync = new ClockSynchronizer();
  private iceConfig: IceConfig = { ...DEFAULT_ICE_CONFIG };
  private iceConfigLoaded = false;

  private roomCode: string | null = null;
  private localPeerId = 0;
  private hostPeerId = 1;
  private localRole: 'host' | 'guest' = 'host';
  private intentionalDisconnect = false;

  // Zero-GC reusable send buffers
  private telemetryBuf = new ArrayBuffer(SIZE_KINEMATIC_TELEMETRY);
  private shotBuf = new ArrayBuffer(SIZE_SHOT_EVENT);
  private hitBuf = new ArrayBuffer(SIZE_HIT_CONFIRM);
  private reidBuf = new ArrayBuffer(SIZE_REID_SIGNATURE);
  private clockBuf = new ArrayBuffer(SIZE_CLOCK_SYNC);
  private stateSyncBuf = new ArrayBuffer(SIZE_STATE_SYNC);

  // Rolling wire bandwidth counters
  private bytesUpWindow = 0;
  private bytesDownWindow = 0;
  private lastUpBps = 0;
  private lastDownBps = 0;
  private packetsSent = 0;
  private packetsRecv = 0;
  private hostIceRttMs = 0;
  private statsTimer: number | null = null;
  private clockSyncTimer: number | null = null;
  private lastResyncBurstMs = 0;

  constructor(private callbacks: WebRtcTransportCallbacks) {}

  public setIceConfig(cfg: Partial<IceConfig>): void {
    this.iceConfig = {
      ...this.iceConfig,
      ...cfg,
    };
  }

  public getIceConfig(): IceConfig {
    return { ...this.iceConfig };
  }

  /** Loads server-provided STUN/TURN configuration from `/api/ice-config` (silent fallback to Google STUN). */
  public async loadRemoteIceConfig(): Promise<IceConfig> {
    if (this.iceConfigLoaded || typeof fetch !== 'function') return this.getIceConfig();
    this.iceConfigLoaded = true;
    try {
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
      const timer = controller ? window.setTimeout(() => controller.abort(), 1600) : 0;
      const res = await fetch('/api/ice-config', {
        cache: 'no-store',
        signal: controller?.signal,
      });
      if (timer) window.clearTimeout(timer);
      if (res.ok) {
        const data = (await res.json()) as {
          stunUrls?: string[];
          turnServer?: { urls: string; username: string; credential: string } | null;
        };
        if (Array.isArray(data.stunUrls) && data.stunUrls.length > 0) {
          this.iceConfig.stunUrls = data.stunUrls;
        }
        if (data.turnServer?.urls) {
          this.iceConfig.turnServer = data.turnServer;
        }
      }
    } catch {
      // Keep default STUN configuration
    }
    return this.getIceConfig();
  }

  public getRoomCode(): string | null {
    return this.roomCode;
  }

  public getLocalPeerId(): number {
    return this.localPeerId;
  }

  public getHostPeerId(): number {
    return this.hostPeerId;
  }

  public isHost(): boolean {
    return this.localRole === 'host';
  }

  public getClockSync(): ClockSynchronizer {
    return this.clockSync;
  }

  /** Synchronized timestamp in the shared Host clock domain (ms). */
  public getSyncedNowMs(): number {
    const localNow = performance.now();
    return this.isHost() ? localNow : this.clockSync.toHostTime(localNow);
  }

  /**
   * Fires an immediate 4-ping ClockSync burst over 200 ms (0, 60, 120, 180 ms)
   * after mobile OS pause drift or Host resync request so Guest never stalls!
   */
  public triggerClockResyncBurst(): void {
    if (this.isHost()) return;
    const now = performance.now();
    if (now - this.lastResyncBurstMs < 250) return;
    this.lastResyncBurstMs = now;
    this.clockSync.prepareFastResync();
    this.sendClockSyncPingIfGuest(true);
    window.setTimeout(() => this.sendClockSyncPingIfGuest(false), 60);
    window.setTimeout(() => this.sendClockSyncPingIfGuest(true), 120);
    window.setTimeout(() => this.sendClockSyncPingIfGuest(false), 180);
  }

  public getConnectedPeerIds(): number[] {
    const ids: number[] = [];
    for (const [id, entry] of this.peers) {
      if (entry.connected) ids.push(id);
    }
    return ids;
  }

  public getPeerCallsign(peerId: number): string {
    return this.peers.get(peerId)?.callsign ?? `P${peerId}`;
  }

  public async createRoom(callsign = 'HOST-1', maxPeers = 2): Promise<void> {
    this.intentionalDisconnect = false;
    await this.loadRemoteIceConfig();
    await this.ensureSignalingConnected();
    this.sendSignal({ type: 'create_room', callsign, maxPeers });
  }

  public async joinRoom(roomCode: string, callsign = 'PLAYER-2'): Promise<void> {
    this.intentionalDisconnect = false;
    await this.loadRemoteIceConfig();
    await this.ensureSignalingConnected();
    this.sendSignal({ type: 'join_room', roomCode: roomCode.trim().toUpperCase(), callsign });
  }

  public disconnect(): void {
    this.intentionalDisconnect = true;
    if (this.statsTimer !== null) {
      window.clearInterval(this.statsTimer);
      this.statsTimer = null;
    }
    if (this.clockSyncTimer !== null) {
      window.clearInterval(this.clockSyncTimer);
      this.clockSyncTimer = null;
    }
    if (this.wsPingTimer !== null) {
      window.clearInterval(this.wsPingTimer);
      this.wsPingTimer = null;
    }
    if (this.wsReconnectTimer !== null) {
      window.clearTimeout(this.wsReconnectTimer);
      this.wsReconnectTimer = null;
    }
    this.wsConnectPromise = null;

    for (const entry of this.peers.values()) {
      this.disposePeerEntry(entry);
    }
    this.peers.clear();

    if (this.ws) {
      try {
        if (this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({ type: 'leave_room' }));
        }
        this.ws.close();
      } catch {
        // ignore close race
      }
      this.ws = null;
    }

    this.roomCode = null;
    this.localPeerId = 0;
    this.clockSync.reset();
  }

  /** Broadcasts 44-byte PKT_KINEMATIC_TELEMETRY over `telemetry-unreliable` @ 20 Hz. */
  public broadcastTelemetry(pkt: Omit<KinematicTelemetryPacket, 'type'>): void {
    if (this.peers.size === 0) return;
    const encoded = encodeKinematicTelemetry(pkt, this.telemetryBuf);
    for (const entry of this.peers.values()) {
      this.sendBinaryOnChannel(entry.dcUnreliable, encoded);
    }
  }

  /** Dual-Send PKT_SHOT_EVENT (48 bytes) on Unreliable + Reliable. */
  public sendShotEventDual(pkt: Omit<ShotEventPacket, 'type'>, targetPeerId?: number): void {
    const encoded = encodeShotEvent(pkt, this.shotBuf);
    const recipients = targetPeerId
      ? ([this.peers.get(targetPeerId)].filter(Boolean) as PeerConnectionEntry[])
      : Array.from(this.peers.values());

    for (const entry of recipients) {
      this.sendBinaryOnChannel(entry.dcUnreliable, encoded);
      this.sendBinaryOnChannel(entry.dcReliable, encoded);
    }
  }

  /** Dual-Send 24-byte PKT_HIT_CONFIRM over Unreliable + Reliable for sub-25ms Guest damage popups (zero SCTP HOL stall). */
  public sendHitConfirm(pkt: Omit<HitConfirmPacket, 'type'>, targetPeerId?: number): void {
    const encoded = encodeHitConfirm(pkt, this.hitBuf);
    const recipients = targetPeerId
      ? ([this.peers.get(targetPeerId)].filter(Boolean) as PeerConnectionEntry[])
      : Array.from(this.peers.values());

    for (const entry of recipients) {
      this.sendBinaryOnChannel(entry.dcUnreliable, encoded);
      this.sendBinaryOnChannel(entry.dcReliable, encoded);
    }
  }

  /** Broadcasts 24-byte PKT_STATE_SYNC over `events-reliable` (or unreliable fallback) at 2 Hz. */
  public broadcastStateSync(pkt: Omit<StateSyncPacket, 'type'>, reliable = true): void {
    if (this.peers.size === 0) return;
    const encoded = encodeStateSync(pkt, this.stateSyncBuf);
    for (const entry of this.peers.values()) {
      const ch = reliable ? (entry.dcReliable ?? entry.dcUnreliable) : (entry.dcUnreliable ?? entry.dcReliable);
      this.sendBinaryOnChannel(ch, encoded);
    }
  }

  /** Broadcasts 80-byte PKT_REID_SIGNATURE over `events-reliable`. */
  public broadcastReIdSignature(pkt: Omit<ReIdSignaturePacket, 'type'>): void {
    const encoded = encodeReIdSignature(pkt, this.reidBuf);
    for (const entry of this.peers.values()) {
      this.sendBinaryOnChannel(entry.dcReliable, encoded);
    }
  }

  /** Triggers an explicit ICE Restart for a connected/stalled peer (used by auto-recovery and tests). */
  public async restartPeerIce(peerId: number): Promise<boolean> {
    const entry = this.peers.get(peerId);
    if (!entry) return false;
    return this.attemptIceRestart(entry);
  }

  public getStatsSnapshot(): NetworkStatsSnapshot {
    let connectedPeers = 0;
    let icePath: IcePathType = 'CONNECTING';
    for (const entry of this.peers.values()) {
      if (entry.connected) {
        connectedPeers++;
        icePath = entry.icePath;
      }
    }
    return {
      connectedPeers,
      icePath,
      rttMs: this.isHost() ? this.hostIceRttMs : this.clockSync.getRttMs(),
      clockOffsetMs: this.isHost() ? 0 : this.clockSync.getOffsetMs(),
      clockSynced: this.isHost() ? true : this.clockSync.isSynced(),
      upstreamBytesPerSec: this.lastUpBps,
      downstreamBytesPerSec: this.lastDownBps,
      packetsSent: this.packetsSent,
      packetsRecv: this.packetsRecv,
    };
  }

  private async ensureSignalingConnected(): Promise<void> {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) return;
    if (this.wsConnectPromise) return this.wsConnectPromise;

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${window.location.host}/ws/signal`;

    this.wsConnectPromise = new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(url);
      this.ws = ws;

      const timeout = window.setTimeout(() => {
        this.wsConnectPromise = null;
        try {
          ws.close();
        } catch {
          // ignore
        }
        reject(new Error('Timeout connessione server di signaling (/ws/signal).'));
      }, 6000);

      ws.onopen = () => {
        window.clearTimeout(timeout);
        this.wsConnectPromise = null;
        this.startBackgroundLoops();
        resolve();
      };

      ws.onerror = () => {
        window.clearTimeout(timeout);
        this.wsConnectPromise = null;
        reject(new Error('Impossibile raggiungere il server di signaling WebSocket.'));
      };

      ws.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          this.handleSignalMessage(ev.data);
        }
      };

      ws.onclose = () => {
        this.wsConnectPromise = null;
        // Silently schedule signaling socket reconnect if we are still in an active room
        // so ICE Restart remains available if Wi-Fi/hotspot drops later!
        if (!this.intentionalDisconnect && this.roomCode && this.wsReconnectTimer === null) {
          this.wsReconnectTimer = window.setTimeout(() => {
            this.wsReconnectTimer = null;
            if (!this.intentionalDisconnect && this.roomCode) {
              void this.ensureSignalingConnected().catch(() => {});
            }
          }, 3000);
        }
      };
    });

    return this.wsConnectPromise;
  }

  private startBackgroundLoops(): void {
    if (this.statsTimer === null) {
      this.statsTimer = window.setInterval(() => {
        this.lastUpBps = this.bytesUpWindow;
        this.lastDownBps = this.bytesDownWindow;
        this.bytesUpWindow = 0;
        this.bytesDownWindow = 0;
        void this.pollIceStats();
        this.callbacks.onStats?.(this.getStatsSnapshot());
      }, 1000);
    }

    if (this.clockSyncTimer === null) {
      let tickCount = 0;
      this.clockSyncTimer = window.setInterval(() => {
        tickCount++;
        if (!this.clockSync.isSynced()) {
          this.sendClockSyncPingIfGuest(tickCount % 2 === 1);
        } else if (tickCount % 7 === 0) {
          this.sendClockSyncPingIfGuest(false);
        }
      }, 300);
    }

    if (this.wsPingTimer === null) {
      this.wsPingTimer = window.setInterval(() => {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
          this.sendSignal({ type: 'ping', ts: Date.now() });
        }
      }, 10000);
    }
  }

  private sendClockSyncPingIfGuest(preferReliable = false): void {
    if (this.isHost()) return;
    const hostEntry = this.peers.get(this.hostPeerId);
    if (!hostEntry) return;
    const ch =
      preferReliable && hostEntry.dcReliable?.readyState === 'open'
        ? hostEntry.dcReliable
        : hostEntry.dcUnreliable?.readyState === 'open'
          ? hostEntry.dcUnreliable
          : hostEntry.dcReliable?.readyState === 'open'
            ? hostEntry.dcReliable
            : null;
    if (!ch) return;
    const encoded = encodeClockSync(
      {
        senderId: this.localPeerId,
        syncSeq: this.clockSync.nextSequence(),
        t1ClientSendMs: performance.now(),
        t2HostRecvMs: 0,
      },
      this.clockBuf,
    );
    this.sendBinaryOnChannel(ch, encoded);
  }

  private sendSignal(payload: Record<string, unknown>): void {
    const wsOpenState = typeof WebSocket !== 'undefined' ? WebSocket.OPEN : 1;
    if (this.ws && this.ws.readyState === wsOpenState) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  private handleSignalMessage(raw: string): void {
    let msg: ServerSignalMessage;
    try {
      msg = JSON.parse(raw) as ServerSignalMessage;
    } catch {
      return;
    }

    switch (msg.type) {
      case 'room_created':
      case 'room_joined': {
        this.roomCode = msg.roomCode;
        this.localPeerId = msg.peerId;
        this.localRole = msg.role;
        this.hostPeerId = msg.hostPeerId;
        this.clockSync.reset();

        this.callbacks.onRoomJoined?.({
          roomCode: msg.roomCode,
          localPeerId: msg.peerId,
          role: msg.role,
          hostPeerId: msg.hostPeerId,
          peers: msg.peers,
        });

        for (const peer of msg.peers) {
          if (peer.peerId === this.localPeerId) continue;
          void this.setupPeerConnection(peer);
        }
        break;
      }

      case 'peer_joined': {
        if (msg.peer.peerId === this.localPeerId) break;
        this.callbacks.onPeerJoined?.(msg.peer);
        void this.setupPeerConnection(msg.peer);
        break;
      }

      case 'peer_left': {
        const entry = this.peers.get(msg.peerId);
        if (entry) {
          this.disposePeerEntry(entry);
          this.peers.delete(msg.peerId);
        }
        if (msg.newHostPeerId !== null) {
          this.hostPeerId = msg.newHostPeerId;
          if (this.localPeerId === msg.newHostPeerId) {
            this.localRole = 'host';
          }
        }
        this.callbacks.onPeerLeft?.(msg.peerId, msg.wasHost, msg.newHostPeerId);
        break;
      }

      case 'signal_offer':
        void this.handleRemoteOffer(msg.fromPeerId, msg.sdp as RTCSessionDescriptionInit);
        break;

      case 'signal_answer':
        void this.handleRemoteAnswer(msg.fromPeerId, msg.sdp as RTCSessionDescriptionInit);
        break;

      case 'signal_ice':
        void this.handleRemoteIce(msg.fromPeerId, msg.candidate as RTCIceCandidateInit);
        break;

      case 'error':
        this.callbacks.onError?.(msg.message);
        break;
    }
  }

  private buildRtcConfiguration(): RTCConfiguration {
    const iceServers: RTCIceServer[] = [];
    if (this.iceConfig.stunUrls.length > 0) {
      iceServers.push({ urls: this.iceConfig.stunUrls });
    }
    if (this.iceConfig.turnServer?.urls) {
      iceServers.push(this.iceConfig.turnServer);
    }
    return {
      iceServers,
      iceCandidatePoolSize: 2,
    };
  }

  private async attemptIceRestart(entry: PeerConnectionEntry): Promise<boolean> {
    const now = performance.now();
    if (entry.iceRestartAttempts >= 4 || (entry.lastIceRestartMs > 0 && now - entry.lastIceRestartMs < 2000)) {
      return false;
    }
    entry.iceRestartAttempts++;
    entry.lastIceRestartMs = now;
    entry.fallbackFlushed = true; // Allow STUN/TURN immediately on ICE restart
    this.callbacks.onPeerReconnecting?.(entry.peerId);

    try {
      const wsOpenState = typeof WebSocket !== 'undefined' ? WebSocket.OPEN : 1;
      if (!this.ws || this.ws.readyState !== wsOpenState) {
        await this.ensureSignalingConnected();
      }
      if (typeof entry.pc.restartIce === 'function') {
        entry.pc.restartIce();
      }
      const offer = await entry.pc.createOffer({ iceRestart: true });
      await entry.pc.setLocalDescription(offer);
      this.sendSignal({ type: 'signal_offer', toPeerId: entry.peerId, sdp: offer });
      return true;
    } catch {
      return false;
    }
  }

  private async setupPeerConnection(peer: RoomPeerInfo): Promise<PeerConnectionEntry> {
    const existing = this.peers.get(peer.peerId);
    if (existing) return existing;

    const pc = new RTCPeerConnection(this.buildRtcConfiguration());
    const entry: PeerConnectionEntry = {
      peerId: peer.peerId,
      callsign: peer.callsign,
      role: peer.role,
      pc,
      dcUnreliable: null,
      dcReliable: null,
      connected: false,
      icePath: 'CONNECTING',
      bufferedFallbackIce: [],
      fallbackFlushed: false,
      fallbackTimer: null,
      iceRestartTimer: null,
      disconnectGraceTimer: null,
      iceRestartAttempts: 0,
      lastIceRestartMs: 0,
      remoteDescSet: false,
      pendingRemoteIce: [],
    };
    this.peers.set(peer.peerId, entry);

    entry.fallbackTimer = window.setTimeout(() => {
      if (!entry.connected && !entry.fallbackFlushed) {
        this.flushFallbackIceCandidates(entry);
      }
    }, this.iceConfig.hostPriorityTimeoutMs);

    pc.onicecandidate = (ev) => {
      if (!ev.candidate) {
        if (!entry.connected && !entry.fallbackFlushed) {
          this.flushFallbackIceCandidates(entry);
        }
        return;
      }
      const candInit = ev.candidate.toJSON();
      const isHostCand =
        ev.candidate.type === 'host' || (candInit.candidate ?? '').includes(' typ host');

      if (isHostCand || entry.fallbackFlushed) {
        this.sendSignal({ type: 'signal_ice', toPeerId: peer.peerId, candidate: candInit });
      } else {
        entry.bufferedFallbackIce.push(candInit);
      }
    };

    const isOfferer = this.localPeerId < peer.peerId;

    const handleStateTransition = (state: string) => {
      if (state === 'connected' || state === 'completed') {
        entry.iceRestartAttempts = 0;
        if (entry.iceRestartTimer !== null) {
          window.clearTimeout(entry.iceRestartTimer);
          entry.iceRestartTimer = null;
        }
        if (entry.disconnectGraceTimer !== null) {
          window.clearTimeout(entry.disconnectGraceTimer);
          entry.disconnectGraceTimer = null;
        }
        this.checkPeerFullyReady(entry);
      } else if (state === 'disconnected') {
        if (!entry.fallbackFlushed) {
          this.flushFallbackIceCandidates(entry);
        }
        // Auto ICE Restart if `disconnected` persists > 2.5s (keeps match score & HP alive!)
        if (entry.iceRestartTimer === null) {
          entry.iceRestartTimer = window.setTimeout(() => {
            entry.iceRestartTimer = null;
            if (pc.iceConnectionState === 'disconnected' || pc.connectionState === 'disconnected') {
              if (isOfferer) {
                void this.attemptIceRestart(entry);
              } else {
                this.callbacks.onPeerReconnecting?.(peer.peerId);
                // If offerer hasn't recovered after extra 1.5s, guest can also initiate ICE restart
                window.setTimeout(() => {
                  if (pc.iceConnectionState === 'disconnected' || pc.iceConnectionState === 'failed') {
                    void this.attemptIceRestart(entry);
                  }
                }, 1500);
              }
            }
          }, 2500);
        }
        if (entry.connected && entry.disconnectGraceTimer === null) {
          entry.disconnectGraceTimer = window.setTimeout(() => {
            entry.disconnectGraceTimer = null;
            if (
              entry.connected &&
              (pc.connectionState === 'disconnected' || pc.iceConnectionState === 'disconnected')
            ) {
              entry.connected = false;
              this.callbacks.onPeerDisconnected?.(peer.peerId);
            }
          }, 8000);
        }
      } else if (state === 'failed') {
        if (!entry.fallbackFlushed) {
          this.flushFallbackIceCandidates(entry);
        }
        if (entry.iceRestartTimer !== null) {
          window.clearTimeout(entry.iceRestartTimer);
          entry.iceRestartTimer = null;
        }
        // Immediate automatic ICE Restart on `failed`!
        if (entry.iceRestartAttempts < 3) {
          void this.attemptIceRestart(entry);
        } else {
          if (entry.disconnectGraceTimer !== null) {
            window.clearTimeout(entry.disconnectGraceTimer);
            entry.disconnectGraceTimer = null;
          }
          if (entry.connected) {
            entry.connected = false;
            this.callbacks.onPeerDisconnected?.(peer.peerId);
          }
        }
      } else if (state === 'closed') {
        if (entry.iceRestartTimer !== null) {
          window.clearTimeout(entry.iceRestartTimer);
          entry.iceRestartTimer = null;
        }
        if (entry.disconnectGraceTimer !== null) {
          window.clearTimeout(entry.disconnectGraceTimer);
          entry.disconnectGraceTimer = null;
        }
        if (entry.connected) {
          entry.connected = false;
          this.callbacks.onPeerDisconnected?.(peer.peerId);
        }
      }
    };

    pc.onconnectionstatechange = () => handleStateTransition(pc.connectionState);
    pc.oniceconnectionstatechange = () => handleStateTransition(pc.iceConnectionState);

    if (isOfferer) {
      const dcUnreliable = pc.createDataChannel('telemetry-unreliable', {
        ordered: false,
        maxRetransmits: 0,
      });
      const dcReliable = pc.createDataChannel('events-reliable', {
        ordered: true,
      });
      this.bindDataChannel(entry, dcUnreliable, 'unreliable');
      this.bindDataChannel(entry, dcReliable, 'reliable');

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      this.sendSignal({ type: 'signal_offer', toPeerId: peer.peerId, sdp: offer });
    } else {
      pc.ondatachannel = (ev) => {
        const ch = ev.channel;
        if (ch.label === 'telemetry-unreliable') {
          this.bindDataChannel(entry, ch, 'unreliable');
        } else {
          this.bindDataChannel(entry, ch, 'reliable');
        }
      };
    }

    return entry;
  }

  private flushFallbackIceCandidates(entry: PeerConnectionEntry): void {
    entry.fallbackFlushed = true;
    while (entry.bufferedFallbackIce.length > 0) {
      const cand = entry.bufferedFallbackIce.shift()!;
      this.sendSignal({ type: 'signal_ice', toPeerId: entry.peerId, candidate: cand });
    }
  }

  private bindDataChannel(
    entry: PeerConnectionEntry,
    ch: RTCDataChannel,
    kind: 'unreliable' | 'reliable',
  ): void {
    ch.binaryType = 'arraybuffer';
    if (kind === 'unreliable') {
      entry.dcUnreliable = ch;
    } else {
      entry.dcReliable = ch;
    }

    ch.onopen = () => {
      if (!this.isHost() && entry.peerId === this.hostPeerId) {
        this.sendClockSyncPingIfGuest(kind === 'reliable');
      }
      this.checkPeerFullyReady(entry);
    };

    ch.onmessage = (ev) => {
      if (!(ev.data instanceof ArrayBuffer)) return;
      this.bytesDownWindow += ev.data.byteLength + WEBRTC_DATAGRAM_OVERHEAD_BYTES;
      this.packetsRecv++;
      this.handleIncomingBinary(entry, ev.data, kind);
    };
  }

  private checkPeerFullyReady(entry: PeerConnectionEntry): void {
    const uOpen = entry.dcUnreliable?.readyState === 'open';
    const rOpen = entry.dcReliable?.readyState === 'open';
    if (uOpen && rOpen && !entry.connected) {
      entry.connected = true;
      if (entry.fallbackTimer !== null) {
        window.clearTimeout(entry.fallbackTimer);
        entry.fallbackTimer = null;
      }
      if (!this.isHost() && entry.peerId === this.hostPeerId) {
        this.triggerClockResyncBurst();
      }
      void this.pollIceStats();
      this.callbacks.onPeerConnected?.(entry.peerId);
    }
  }

  private async handleRemoteOffer(fromPeerId: number, sdp: RTCSessionDescriptionInit): Promise<void> {
    try {
      let entry = this.peers.get(fromPeerId);
      if (!entry) {
        entry = await this.setupPeerConnection({
          peerId: fromPeerId,
          callsign: `PLAYER-${fromPeerId}`,
          role: fromPeerId === this.hostPeerId ? 'host' : 'guest',
        });
      }
      await entry.pc.setRemoteDescription(new RTCSessionDescription(sdp));
      entry.remoteDescSet = true;
      await this.drainPendingRemoteIce(entry);

      const answer = await entry.pc.createAnswer();
      await entry.pc.setLocalDescription(answer);
      this.sendSignal({ type: 'signal_answer', toPeerId: fromPeerId, sdp: answer });
    } catch {
      // Ignore transient signaling glare race
    }
  }

  private async handleRemoteAnswer(fromPeerId: number, sdp: RTCSessionDescriptionInit): Promise<void> {
    try {
      const entry = this.peers.get(fromPeerId);
      if (!entry) return;
      await entry.pc.setRemoteDescription(new RTCSessionDescription(sdp));
      entry.remoteDescSet = true;
      await this.drainPendingRemoteIce(entry);
    } catch {
      // Ignore stale/duplicate answer race
    }
  }

  private async handleRemoteIce(fromPeerId: number, cand: RTCIceCandidateInit): Promise<void> {
    const entry = this.peers.get(fromPeerId);
    if (!entry) return;
    if (!entry.remoteDescSet) {
      entry.pendingRemoteIce.push(cand);
      return;
    }
    try {
      await entry.pc.addIceCandidate(new RTCIceCandidate(cand));
    } catch {
      // Ignore late/stale ICE candidate race
    }
  }

  private async drainPendingRemoteIce(entry: PeerConnectionEntry): Promise<void> {
    while (entry.pendingRemoteIce.length > 0) {
      const cand = entry.pendingRemoteIce.shift()!;
      try {
        await entry.pc.addIceCandidate(new RTCIceCandidate(cand));
      } catch {
        // Ignore stale candidate
      }
    }
  }

  private handleIncomingBinary(
    entry: PeerConnectionEntry,
    buf: ArrayBuffer,
    channel: 'unreliable' | 'reliable',
  ): void {
    const pkt = decodeBinaryPacket(buf);
    if (!pkt) return;

    switch (pkt.type) {
      case PKT_TYPE_KINEMATIC_TELEMETRY:
        this.callbacks.onTelemetry?.(pkt);
        break;
      case PKT_TYPE_SHOT_EVENT:
        this.callbacks.onShotEvent?.(pkt, channel);
        break;
      case PKT_TYPE_HIT_CONFIRM:
        this.callbacks.onHitConfirm?.(pkt);
        break;
      case PKT_TYPE_STATE_SYNC:
        this.callbacks.onStateSync?.(pkt);
        break;
      case PKT_TYPE_REID_SIGNATURE:
        this.callbacks.onReIdSignature?.(pkt);
        break;
      case PKT_TYPE_CLOCK_SYNC:
        this.handleClockSyncPacket(entry, pkt, channel);
        break;
    }
  }

  private handleClockSyncPacket(
    entry: PeerConnectionEntry,
    pkt: ClockSyncPacket,
    channel: 'unreliable' | 'reliable',
  ): void {
    if (pkt.t2HostRecvMs === 0 && this.isHost()) {
      const pong = encodeClockSync(
        {
          senderId: this.localPeerId,
          syncSeq: pkt.syncSeq,
          t1ClientSendMs: pkt.t1ClientSendMs,
          t2HostRecvMs: performance.now(),
        },
        this.clockBuf,
      );
      const replyCh = channel === 'reliable' ? entry.dcReliable : entry.dcUnreliable;
      this.sendBinaryOnChannel(replyCh ?? entry.dcReliable ?? entry.dcUnreliable, pong);
    } else if (pkt.t2HostRecvMs > 0 && !this.isHost()) {
      this.clockSync.recordPong(pkt.t1ClientSendMs, pkt.t2HostRecvMs, performance.now());
    }
  }

  private sendBinaryOnChannel(ch: RTCDataChannel | null, data: ArrayBuffer): void {
    if (!ch || ch.readyState !== 'open') return;
    try {
      ch.send(data);
      this.bytesUpWindow += data.byteLength + WEBRTC_DATAGRAM_OVERHEAD_BYTES;
      this.packetsSent++;
    } catch {
      // Channel transiently congested
    }
  }

  private async pollIceStats(): Promise<void> {
    for (const entry of this.peers.values()) {
      if (!entry.connected) continue;
      try {
        const stats = await entry.pc.getStats();
        let selectedPair: { localCandidateId?: string; currentRoundTripTime?: number } | null = null;
        const localCandidates = new Map<string, { candidateType?: string }>();

        stats.forEach((report: Record<string, unknown>) => {
          if (report.type === 'local-candidate' && typeof report.id === 'string') {
            localCandidates.set(report.id, {
              candidateType: typeof report.candidateType === 'string' ? report.candidateType : undefined,
            });
          } else if (
            report.type === 'candidate-pair' &&
            (report.selected === true || report.nominated === true || report.state === 'succeeded')
          ) {
            selectedPair = {
              localCandidateId:
                typeof report.localCandidateId === 'string' ? report.localCandidateId : undefined,
              currentRoundTripTime:
                typeof report.currentRoundTripTime === 'number' ? report.currentRoundTripTime : undefined,
            };
          }
        });

        if (selectedPair) {
          const sp = selectedPair as { localCandidateId?: string; currentRoundTripTime?: number };
          const candType = sp.localCandidateId
            ? localCandidates.get(sp.localCandidateId)?.candidateType
            : undefined;
          if (candType === 'relay') entry.icePath = 'TURN_RELAY';
          else if (candType === 'srflx' || candType === 'prflx') entry.icePath = 'STUN_SRFLX';
          else entry.icePath = 'LAN_HOST';

          if (this.isHost() && typeof sp.currentRoundTripTime === 'number') {
            const measuredRtt = sp.currentRoundTripTime * 1000;
            this.hostIceRttMs =
              this.hostIceRttMs === 0 ? measuredRtt : this.hostIceRttMs * 0.65 + measuredRtt * 0.35;
          }
        }
      } catch {
        // Ignore getStats browser quirks
      }
    }
  }

  private disposePeerEntry(entry: PeerConnectionEntry): void {
    if (entry.fallbackTimer !== null) {
      window.clearTimeout(entry.fallbackTimer);
      entry.fallbackTimer = null;
    }
    if (entry.iceRestartTimer !== null) {
      window.clearTimeout(entry.iceRestartTimer);
      entry.iceRestartTimer = null;
    }
    if (entry.disconnectGraceTimer !== null) {
      window.clearTimeout(entry.disconnectGraceTimer);
      entry.disconnectGraceTimer = null;
    }
    try {
      entry.dcUnreliable?.close();
      entry.dcReliable?.close();
      entry.pc.close();
    } catch {
      // ignore
    }
  }
}
