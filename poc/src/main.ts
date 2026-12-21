import './styles.css';
import { TactileAudioEngine, type LoadoutType } from './audio/tactileAudio';
import { AdaptiveThermalGovernor } from './cv/thermalGovernor';
import { EgoCompensatedTracker, evaluateShotOnReticle } from './cv/trackerAndHitEngine';
import type { HitZone, TrackedTarget } from './cv/types';
import { acquireNativeWebGpuDevice } from './cv/webgpuDevice';
import { YoloWebGpuEngine } from './cv/yoloEngine';
import { TraceRecorder } from './debug/traceRecorder';
import { MatchAuthority, getWeaponSpecByLoadout } from './game/matchAuthority';
import {
  applyHitConfirmToHudState,
  createInitialPvpHudState,
  type PvpHudSyncState,
} from './game/pvpHudState';
import {
  HIT_FLAG_ELIMINATED,
  HIT_FLAG_MATCH_OVER,
  HIT_ZONE_TO_ID,
  ID_TO_HIT_ZONE,
  PKT_TYPE_HIT_CONFIRM,
  PKT_TYPE_SHOT_EVENT,
  POSTURE_FLAG_ALIVE,
  POSTURE_FLAG_FIRING,
  POSTURE_FLAG_HAS_COMPASS,
  POSTURE_FLAG_PHONE_UP,
  POSTURE_FLAG_RELOADING,
  POSTURE_FLAG_SEEING_TARGET,
  RES_MODE_IMMEDIATE,
  RES_MODE_MATCH_RESET,
  RES_MODE_REJECTED_ANTICHEAT,
  RES_MODE_REJECTED_COVER,
  RES_MODE_RESPAWN_SYNC,
  RES_MODE_RETROACTIVE,
  WEAPON_TO_ID,
  packOcclFlags,
  type HitConfirmPacket,
  type ShotEventPacket,
} from './net/binaryProtocol';
import { WebRtcMeshTransport, type NetworkStatsSnapshot } from './net/webrtcTransport';
import { Fake3DWeaponRig } from './render/fake3dWeaponRig';
import { ImuController } from './sensors/imuController';
import { AmbientEdgeGlowController } from './ui/ambientEdgeGlow';
import { HitFeedbackController } from './ui/hitFeedbackController';
import { LobbyController } from './ui/lobbyController';
import { ZmifIdentityEngine, type ZmifAssignment } from './zmif/zmifEngine';

type ReticleVisualState = 'neutral' | 'lock' | 'head' | 'cover';

const LOADOUT_SPECS: Record<LoadoutType, { maxAmmo: number; cooldownMs: number; damage: number }> = {
  rifle: { maxAmmo: 30, cooldownMs: 115, damage: 34 },
  pistol: { maxAmmo: 12, cooldownMs: 145, damage: 28 },
  hands: { maxAmmo: 999, cooldownMs: 280, damage: 45 },
};

const ZONE_LABELS_IT: Record<HitZone, string> = {
  HEAD: 'TESTA',
  TORSO: 'BUSTO',
  LIMB: 'ARTO',
  COVER_BLOCKED: 'COPERTURA',
  MISS: 'MANCATO',
};

/**
 * Exact CSS `object-fit: cover` rectangle mapping so reticle UV hit-tests
 * align to the pixel on every smartphone aspect ratio.
 */
export function computeCoverRect(
  viewW: number,
  viewH: number,
  srcW: number,
  srcH: number,
): { x: number; y: number; w: number; h: number } {
  const safeSrcW = Math.max(1, srcW);
  const safeSrcH = Math.max(1, srcH);
  const scale = Math.max(viewW / safeSrcW, viewH / safeSrcH);
  const w = safeSrcW * scale;
  const h = safeSrcH * scale;
  return {
    x: (viewW - w) * 0.5,
    y: (viewH - h) * 0.5,
    w,
    h,
  };
}

class ArFpsDuelApp {
  // Core viewport elements
  private appEl = document.getElementById('app') as HTMLElement;
  private videoEl = document.getElementById('camera-video') as HTMLVideoElement;
  private weaponStageEl = document.getElementById('weapon-stage') as HTMLElement;
  private hudTopEl = document.getElementById('hud-top') as HTMLElement;
  private hudBottomEl = document.getElementById('hud-bottom') as HTMLElement;
  private reticleEl = document.getElementById('reticle') as HTMLElement;

  // Distinct Dark Noir Incoming Damage layers (Zero-Reflow GPU opacity + transform)
  private dmgEdgeTopEl = document.getElementById('dmg-edge-top') as HTMLElement;
  private dmgEdgeRightEl = document.getElementById('dmg-edge-right') as HTMLElement;
  private dmgEdgeBottomEl = document.getElementById('dmg-edge-bottom') as HTMLElement;
  private dmgEdgeLeftEl = document.getElementById('dmg-edge-left') as HTMLElement;
  private dmgThreatArcEl = document.getElementById('dmg-threat-arc') as HTMLElement;
  private dmgLowHpEl = document.getElementById('dmg-low-hp') as HTMLElement;

  // Symmetrical 1v1 Dual-HP & Scoreboard HUD elements
  private hudMeSideEl = document.getElementById('hud-me-side') as HTMLElement;
  private hudOppSideEl = document.getElementById('hud-opp-side') as HTMLElement;
  private pvpMyNameEl = document.getElementById('pvp-my-name') as HTMLElement;
  private pvpOppNameEl = document.getElementById('pvp-opp-name') as HTMLElement;
  private pvpMyScoreEl = document.getElementById('pvp-my-score') as HTMLElement;
  private pvpOppScoreEl = document.getElementById('pvp-opp-score') as HTMLElement;
  private pvpLinkDotEl = document.getElementById('pvp-link-dot') as HTMLElement;
  private myHpFillEl = document.getElementById('my-hp-fill') as HTMLElement;
  private myHpTrailEl = document.getElementById('my-hp-trail') as HTMLElement;
  private myHpTextEl = document.getElementById('pvp-my-hp-text') as HTMLElement;
  private oppHpFillEl = document.getElementById('opp-hp-fill') as HTMLElement;
  private oppHpTrailEl = document.getElementById('opp-hp-trail') as HTMLElement;
  private oppHpTextEl = document.getElementById('pvp-opp-hp-text') as HTMLElement;

  // Cinematic Wasted / Mission Passed / Defeat overlay
  private pvpStateOverlayEl = document.getElementById('pvp-state-overlay') as HTMLElement;
  private pvpStateKickerEl = document.getElementById('pvp-state-kicker') as HTMLElement;
  private pvpStateTitleEl = document.getElementById('pvp-state-title') as HTMLElement;
  private pvpStateCountdownEl = document.getElementById('pvp-state-countdown') as HTMLElement;
  private pvpRespawnBarWrapEl = document.getElementById('pvp-respawn-bar-wrap') as HTMLElement;
  private pvpRespawnBarEl = document.getElementById('pvp-respawn-bar') as HTMLElement;
  private pvpStateDetailEl = document.getElementById('pvp-state-detail') as HTMLElement;
  private pvpStateActionsEl = document.getElementById('pvp-state-actions') as HTMLElement;
  private btnPvpRematchEl = document.getElementById('btn-pvp-rematch') as HTMLButtonElement;

  // Bottom controls
  private ammoBoxEl = document.getElementById('ammo-box') as HTMLElement;
  private ammoCountEl = document.getElementById('ammo-count') as HTMLElement;
  private ammoMaxEl = document.getElementById('ammo-max') as HTMLElement;

  // Core CV, Fake 3D Pistol Rig, AAA Hit Feedback, Audio, IMU & WebRTC subsystems
  private weaponScene: Fake3DWeaponRig;
  private edgeGlow: AmbientEdgeGlowController;
  private hitFeedback: HitFeedbackController;
  private yoloEngine = new YoloWebGpuEngine();
  private tracker = new EgoCompensatedTracker();
  private governor = new AdaptiveThermalGovernor();
  private imu = new ImuController();
  private audio = new TactileAudioEngine();
  private traceRecorder = new TraceRecorder();
  private transport: WebRtcMeshTransport;
  private zmif = new ZmifIdentityEngine();
  private matchAuthority = new MatchAuthority();
  private lobby: LobbyController;

  // Runtime state (rear camera only)
  private started = false;
  private launchPromise: Promise<void> | null = null;
  private mediaStream: MediaStream | null = null;
  private targets: TrackedTarget[] = [];

  // Zero-duplicate camera frame tracking via requestVideoFrameCallback
  private videoFrameSeq = 0;
  private lastInferVideoSeq = -1;
  private rvfcBound = false;

  // Combat & weapon state (9mm pistol Fake 3D rig)
  private readonly loadout: LoadoutType = 'pistol';
  private ammo = LOADOUT_SPECS.pistol.maxAmmo;
  private reloadingUntilMs = 0;
  private lastShotMs = 0;
  private hitCount = 0;
  private blockedCount = 0;
  private lastShotReason = '--';
  private recoilClearTimer = 0;
  private dmgVignetteTimer = 0;
  private lastReticleVisual: ReticleVisualState = 'neutral';

  // 1v1 PvP Synchronized State
  private roomActive = false;
  private localCallsign = 'ALPHA';
  private hudState: PvpHudSyncState = createInitialPvpHudState();
  private prevRenderedLocalHp = 100;
  private prevRenderedOppHp = 100;
  private respawnAtLocalMs = 0;
  private respawnDurationMs = 4000;
  private lastRespawnUiSec = -1;
  private peerCallsigns = new Map<number, string>();
  private zmifAssignments = new Map<number, ZmifAssignment>();
  private telemetrySeq = 1;
  private shotSeq = 1;
  private lastTelemetryTxMs = 0;
  private lastNetStats: NetworkStatsSnapshot | null = null;
  private stepWinScratch = new Uint16Array(8);
  private reidHashZero = new Uint8Array(8);

  // Reticle screen coordinates
  private reticleScreenX = window.innerWidth * 0.5;
  private reticleScreenY = window.innerHeight * 0.5;

  // Loop metrics (internal diagnostics only, zero HUD clutter)
  private lastFrameMs = 0;
  private lastCvDispatchMs = 0;
  private lastCvFinishMs = 0;
  private lastCvLatencyMs = 0;
  private fpsAccum = 0;
  private fpsFrames = 0;
  private fpsDisplay = 60;
  private sharedDevice: GPUDevice | null = null;
  private onnxInitialized = false;
  private onnxInitPromise: Promise<void> | null = null;
  private onnxRetryCount = 0;
  private readonly isIos = /iPhone|iPad|iPod/i.test(navigator.userAgent);
  private readonly isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
  private readonly forceWebGpuFlag = new URLSearchParams(window.location.search).get('gpu') === '1';
  private readonly qaSandboxMode = new URLSearchParams(window.location.search).get('qa') === '1';
  private qaShotCursor = 0;
  private safeMode = false;
  private loopRunning = false;
  private videoResumeArmed = false;

  constructor() {
    this.initCrashWatchdog();
    this.configureVideoElement();
    this.weaponScene = new Fake3DWeaponRig(this.weaponStageEl);
    this.edgeGlow = new AmbientEdgeGlowController();
    this.hitFeedback = new HitFeedbackController();
    this.weaponStageEl.classList.add('hidden');
    this.updateAmmoHud();
    this.transport = this.createTransport();
    this.lobby = new LobbyController({
      onCreateRoom: async (callsign) => {
        this.localCallsign = callsign;
        // Kick off Camera + IMU + Audio SYNCHRONOUSLY inside user tap before any await!
        await this.startCoreFromGesture();
        try {
          await this.transport.createRoom(callsign, 2);
        } catch (err) {
          this.lobby.setStatus(`Errore: ${err instanceof Error ? err.message : String(err)}`);
        }
      },
      onJoinRoom: async (roomCode, callsign) => {
        this.localCallsign = callsign;
        // Acquire camera + unlock LAN ICE candidates BEFORE joining room so WebRTC connects cleanly!
        await this.startCoreFromGesture();
        try {
          await this.transport.joinRoom(roomCode, callsign);
        } catch (err) {
          this.lobby.setStatus(`Errore: ${err instanceof Error ? err.message : String(err)}`);
        }
      },
      onEnterArena: () => {
        void this.startCoreFromGesture().then(() => this.enterArenaWhenReady());
      },
      onCancelRoom: () => {
        this.leavePvpRoom();
      },
      onCloseLobby: () => {
        if (this.roomActive) {
          this.setArenaVisible(true);
          void this.safePlayVideo();
        }
      },
    });

    this.detectIosNonSafariWarning();
    this.installViewportZoomLock();
    this.bindEvents();
    this.handleResize();

    // Opt-in `?qa=1` sandbox mode for instant weapon/VFX/hit-feedback & overlay testing without webcam/2nd phone
    if (this.qaSandboxMode) {
      this.getDiagnosticsHandle().enterVisualQaArena();
      const preview = new URLSearchParams(window.location.search).get('preview');
      if (preview) {
        this.applyVisualQaPreview(preview);
      }
    } else {
      // Start directly inside the 1v1 PvP Lobby (auto-promoting `?room=XXXX` invites!)
      const inviteRoom = this.lobby.getInviteRoomFromUrl();
      this.lobby.open(inviteRoom);
    }
  }

  /**
   * Full-session native-crash watchdog:
   *  - Armed from core boot until clean `pagehide` or leaving the room (NEVER disarmed early after 3 frames!).
   *  - Clean reloads/tabs fire `pagehide`; iOS JetSam / GPU process SIGKILL crashes do NOT.
   *  - If a device ever crashes mid-arena, persists `shotto_safe_mode` in localStorage so the next load
   *    stays 100% crash-free on lightweight WebGL2 + single-thread WASM.
   */
  private initCrashWatchdog(): void {
    try {
      const urlSafe = new URLSearchParams(window.location.search).get('safe') === '1';
      const wasActiveInArena = window.sessionStorage.getItem('shotto_arena_active') === '1';
      if (wasActiveInArena) {
        window.sessionStorage.removeItem('shotto_arena_active');
        window.localStorage.setItem('shotto_safe_mode', '1');
        this.safeMode = true;
      } else if (urlSafe || window.localStorage.getItem('shotto_safe_mode') === '1') {
        this.safeMode = true;
      }
      if (this.forceWebGpuFlag) {
        this.safeMode = false;
        window.localStorage.removeItem('shotto_safe_mode');
      }
      // Clean reloads / navigations fire pagehide; OS JetSam SIGKILL crashes do NOT!
      window.addEventListener('pagehide', () => this.markArenaActive(false));
    } catch {
      this.safeMode = false;
    }
  }

  private markArenaActive(active: boolean): void {
    try {
      if (active) {
        window.sessionStorage.setItem('shotto_arena_active', '1');
      } else {
        window.sessionStorage.removeItem('shotto_arena_active');
      }
    } catch {
      // ignore storage restrictions
    }
  }

  private configureVideoElement(): void {
    this.videoEl.muted = true;
    this.videoEl.defaultMuted = true;
    this.videoEl.playsInline = true;
    this.videoEl.autoplay = true;
    this.videoEl.controls = false;
    this.videoEl.setAttribute('playsinline', '');
    this.videoEl.setAttribute('webkit-playsinline', '');
    this.videoEl.setAttribute('muted', '');
    this.videoEl.setAttribute('autoplay', '');
    if ('disablePictureInPicture' in this.videoEl) {
      this.videoEl.disablePictureInPicture = true;
    }

    // Auto-resume if mobile OS transiently pauses live camera track (prevents play triangle!)
    this.videoEl.addEventListener('pause', () => {
      if (
        this.mediaStream &&
        document.visibilityState === 'visible' &&
        this.mediaStream.getVideoTracks().some((t) => t.readyState === 'live')
      ) {
        void this.safePlayVideo();
      }
    });
  }

  private setArenaVisible(visible: boolean): void {
    const show = visible && this.roomActive;
    this.weaponStageEl.classList.toggle('hidden', !show);
    this.hudTopEl.classList.toggle('hidden', !show);
    this.hudBottomEl.classList.toggle('hidden', !show);
    this.reticleEl.classList.toggle('hidden', !show);
    this.edgeGlow.setEnabled(show);
    if (!show) {
      this.dmgLowHpEl.classList.remove('active');
      this.hitFeedback.clear();
    } else {
      this.weaponScene.resize();
      this.dmgLowHpEl.classList.toggle('active', this.hudState.localHp > 0 && this.hudState.localHp <= 30);
    }
  }

  private createTransport(): WebRtcMeshTransport {
    return new WebRtcMeshTransport({
      onRoomJoined: ({ roomCode, localPeerId, role, peers }) => {
        this.roomActive = true;
        this.hudState = createInitialPvpHudState();
        this.prevRenderedLocalHp = 100;
        this.prevRenderedOppHp = 100;
        this.respawnAtLocalMs = 0;
        this.zmif.reset();
        this.zmifAssignments.clear();
        this.peerCallsigns.clear();
        this.pvpStateOverlayEl.classList.add('hidden');
        this.pvpStateOverlayEl.classList.remove('state-victory', 'state-defeat');

        const now = performance.now();
        this.matchAuthority = new MatchAuthority();
        this.respawnDurationMs = this.matchAuthority.getConfig().respawnDelayMs;
        for (const p of peers) {
          this.peerCallsigns.set(p.peerId, p.callsign);
          this.matchAuthority.registerPlayer(p.peerId, p.callsign, now);
          if (p.peerId !== localPeerId) {
            this.zmif.registerPeer(p.peerId, p.callsign);
          }
        }

        this.pvpMyNameEl.textContent = this.localCallsign;
        const other = peers.find((p) => p.peerId !== localPeerId);
        this.pvpOppNameEl.textContent = other?.callsign ?? 'ATTESA';
        this.pvpLinkDotEl.classList.remove('is-live', 'is-offline');
        this.updatePvpScoreAndHpHud(true);

        const hostInfo = peers.find((p) => p.role === 'host');
        const guestInfo = peers.find((p) => p.role === 'guest');
        this.lobby.updateRoster(hostInfo?.callsign ?? this.localCallsign, guestInfo?.callsign ?? null, false);

        void this.lobby.showRoomQr(roomCode, role === 'host');
      },

      onPeerJoined: (peer) => {
        this.peerCallsigns.set(peer.peerId, peer.callsign);
        this.zmif.registerPeer(peer.peerId, peer.callsign);
        this.matchAuthority.registerPlayer(peer.peerId, peer.callsign, performance.now());
        this.pvpOppNameEl.textContent = peer.callsign;
        this.hudState = { ...this.hudState, oppHp: 100, oppAlive: true };
        this.updatePvpScoreAndHpHud(true);
        this.lobby.updateRoster(this.localCallsign, peer.callsign, false);
        this.lobby.setStatus(`${peer.callsign} entrato! Apertura duello WebRTC P2P...`);
      },

      onPeerConnected: (peerId) => {
        const name = this.peerCallsigns.get(peerId) ?? `P${peerId}`;
        // Defensively guarantee peer registration in Z-MIF & MatchAuthority regardless of signaling order
        this.zmif.registerPeer(peerId, name);
        if (this.transport.isHost()) {
          this.matchAuthority.registerPlayer(peerId, name, performance.now());
        }
        this.pvpOppNameEl.textContent = name;
        this.pvpLinkDotEl.classList.remove('is-offline');
        this.pvpLinkDotEl.classList.add('is-live');

        const hostName = this.transport.isHost() ? this.localCallsign : name;
        const guestName = this.transport.isHost() ? name : this.localCallsign;
        this.lobby.updateRoster(hostName, guestName, true);
        this.lobby.setStatus(`Connesso a ${name} — ingresso in arena!`);
        this.audio.playRespawnReady();

        if (this.lobby.isOpen()) {
          window.setTimeout(() => {
            void this.enterArenaWhenReady();
          }, 260);
        } else {
          void this.enterArenaWhenReady();
        }
      },

      onPeerDisconnected: (peerId) => {
        const name = this.peerCallsigns.get(peerId) ?? `P${peerId}`;
        this.pvpLinkDotEl.classList.remove('is-live');
        this.pvpLinkDotEl.classList.add('is-offline');
        this.lastShotReason = `${name} disconnesso`;
      },

      onPeerLeft: (peerId) => {
        this.zmif.removePeer(peerId);
        this.matchAuthority.removePlayer(peerId);
        this.peerCallsigns.delete(peerId);
        this.pvpOppNameEl.textContent = 'ATTESA';
        this.pvpLinkDotEl.classList.remove('is-live', 'is-offline');
        this.hudState = { ...this.hudState, oppHp: 100, oppAlive: true };
        this.updatePvpScoreAndHpHud(true);
        this.lobby.updateRoster(this.localCallsign, null, false);
      },

      onTelemetry: (pkt) => {
        const localNow = performance.now();
        this.zmif.ingestPeerTelemetry(pkt, localNow);
        if (this.transport.isHost()) {
          // Guard against unsynced Guest timestamps during the first few milliseconds before ClockSync locks
          const safeTs = Math.abs(localNow - pkt.tsMs) <= 600 ? pkt.tsMs : localNow;
          this.matchAuthority.recordPlayerTelemetry(
            pkt.peerId,
            safeTs,
            pkt.headingDeg,
            pkt.pitchDeg,
            pkt.postureFlags,
          );
        }
      },

      onShotEvent: (pkt) => {
        const localNow = performance.now();
        // Channel 3 Z-MIF action sync boost on every receiver
        this.zmif.recordPeerShotAction(pkt.shooterId, pkt.shotSeq, localNow);

        // Authoritative Host validates incoming Guest shots via Lag-Rewind & Anti-Cheat
        if (this.transport.isHost() && pkt.cand1Id > 0) {
          const outcome = this.matchAuthority.processShotEvent(pkt, localNow);
          if (outcome.duplicate || !outcome.confirmPacket) return;

          this.transport.sendHitConfirm(outcome.confirmPacket);
          this.handleHitConfirmPacket({
            type: PKT_TYPE_HIT_CONFIRM,
            ...outcome.confirmPacket,
          });
        }
      },

      onHitConfirm: (pkt) => {
        this.handleHitConfirmPacket(pkt);
      },

      onReIdSignature: (pkt) => {
        this.zmif.ingestReIdSignature(pkt);
      },

      onStats: (stats) => {
        this.lastNetStats = stats;
        if (stats.connectedPeers > 0) {
          this.pvpLinkDotEl.classList.remove('is-offline');
          this.pvpLinkDotEl.classList.add('is-live');
        }
      },

      onError: (msg) => {
        this.lobby.setBusy(false);
        this.lobby.setStatus(`Errore: ${msg}`);
        this.lastShotReason = `NET ERR: ${msg}`;
      },
    });
  }

  private detectIosNonSafariWarning(): void {
    const ua = navigator.userAgent;
    const isIos = /iPhone|iPad|iPod/i.test(ua);
    const isCriOSOrFxiOS = /CriOS|FxiOS|EdgiOS|Instagram|FBAN|FBAV/i.test(ua);
    if (isIos && isCriOSOrFxiOS) {
      document.getElementById('ios-wkwebview-warn')?.classList.remove('hidden');
    }
  }

  /**
   * Prevents iOS Safari & Android Chrome double-tap-to-zoom, pinch-to-zoom, and Ctrl+wheel zoom
   * even during rapid-fire tapping on `#btn-fire` or the game viewport.
   */
  private installViewportZoomLock(): void {
    const blockGesture = (e: Event) => {
      e.preventDefault();
    };
    document.addEventListener('gesturestart', blockGesture, { passive: false });
    document.addEventListener('gesturechange', blockGesture, { passive: false });
    document.addEventListener('gestureend', blockGesture, { passive: false });

    document.addEventListener(
      'touchmove',
      (e: TouchEvent) => {
        if (e.touches.length > 1) {
          e.preventDefault();
        }
      },
      { passive: false },
    );

    let lastTouchEndMs = 0;
    let lastTouchTarget: EventTarget | null = null;
    document.addEventListener(
      'touchend',
      (e: TouchEvent) => {
        const now = performance.now();
        const target = e.target as HTMLElement | null;
        if (target?.closest('input, textarea, select, .lobby-overlay, .pvp-state-overlay')) {
          lastTouchEndMs = now;
          lastTouchTarget = target;
          return;
        }

        const isFireOrCanvas =
          Boolean(target?.closest('#btn-fire')) || !target?.closest('button, input, label');
        const isRapidSameTarget = now - lastTouchEndMs <= 420 && target === lastTouchTarget;

        if (isFireOrCanvas || isRapidSameTarget) {
          e.preventDefault();
        }
        lastTouchEndMs = now;
        lastTouchTarget = target;
      },
      { passive: false },
    );

    document.addEventListener(
      'dblclick',
      (e) => {
        const target = e.target as HTMLElement | null;
        if (!target?.closest('input, textarea')) {
          e.preventDefault();
        }
      },
      { passive: false },
    );
    this.appEl.addEventListener('contextmenu', (e) => {
      const target = e.target as HTMLElement | null;
      if (!target?.closest('input, textarea')) {
        e.preventDefault();
      }
    });

    window.addEventListener(
      'wheel',
      (e: WheelEvent) => {
        if (e.ctrlKey || e.metaKey) {
          e.preventDefault();
        }
      },
      { passive: false },
    );
    window.addEventListener(
      'keydown',
      (e: KeyboardEvent) => {
        if ((e.ctrlKey || e.metaKey) && (e.key === '+' || e.key === '=' || e.key === '-' || e.key === '0')) {
          e.preventDefault();
        }
      },
      { passive: false },
    );
  }

  private bindEvents(): void {
    window.addEventListener('resize', () => this.handleResize());
    window.addEventListener('orientationchange', () => setTimeout(() => this.handleResize(), 120));

    // Discrete top micro button: Lobby / Exit
    document.getElementById('btn-exit-lobby')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.setArenaVisible(false);
      this.lobby.open();
    });

    // Match-over Rematch & Return to Lobby buttons
    this.btnPvpRematchEl?.addEventListener('click', () => {
      if (!this.transport.isHost()) return;
      const resetPkt = this.matchAuthority.resetMatch(performance.now());
      this.transport.sendHitConfirm(resetPkt);
      this.handleHitConfirmPacket({ type: PKT_TYPE_HIT_CONFIRM, ...resetPkt });
    });

    document.getElementById('btn-pvp-exit')?.addEventListener('click', () => {
      this.leavePvpRoom();
      this.lobby.open();
    });

    // Combat buttons
    const fireBtn = document.getElementById('btn-fire');
    fireBtn?.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.fireShot();
    });
    fireBtn?.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
    });

    document.getElementById('btn-reload')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.triggerReload();
    });

    // Tap-to-fire on open viewport
    this.appEl.addEventListener('pointerdown', (e) => {
      if (!this.started || !this.roomActive || this.lobby.isOpen()) return;
      const target = e.target as HTMLElement;
      if (target.closest('button, input, label, .hud-top, .hud-bottom, .lobby-overlay, .pvp-state-overlay')) {
        return;
      }
      this.fireShot();
    });

    // Auto-resume rear camera if iOS Safari returns from background
    document.addEventListener('visibilitychange', () => {
      if (
        document.visibilityState === 'visible' &&
        this.started &&
        (!this.mediaStream || this.mediaStream.getVideoTracks().every((t) => t.readyState !== 'live'))
      ) {
        void this.startCameraStream();
      }
    });

    // Desktop keyboard controls (rifle-only)
    window.addEventListener('keydown', (e) => {
      if (!this.started || !this.roomActive || this.lobby.isOpen()) return;
      if (document.activeElement?.tagName === 'INPUT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        this.fireShot();
      } else if (e.key === 'r' || e.key === 'R') {
        this.triggerReload();
      }
    });
  }

  private getSelfTestSource(): HTMLVideoElement | HTMLCanvasElement {
    if (this.videoEl.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && this.videoEl.videoWidth > 0) {
      return this.videoEl;
    }
    const c = document.createElement('canvas');
    c.width = 640;
    c.height = 360;
    const ctx = c.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#0a0e17';
      ctx.fillRect(0, 0, c.width, c.height);
    }
    return c;
  }

  private leavePvpRoom(): void {
    this.transport.disconnect();
    this.zmif.reset();
    this.zmifAssignments.clear();
    this.peerCallsigns.clear();
    this.roomActive = false;
    this.hudState = createInitialPvpHudState();
    this.prevRenderedLocalHp = 100;
    this.prevRenderedOppHp = 100;
    this.respawnAtLocalMs = 0;

    this.markArenaActive(false);
    this.setArenaVisible(false);
    this.pvpStateOverlayEl.classList.add('hidden');
    this.pvpStateOverlayEl.classList.remove('state-victory', 'state-defeat');
    this.pvpLinkDotEl.classList.remove('is-live', 'is-offline');
    this.dmgLowHpEl.classList.remove('active');
    this.updatePvpScoreAndHpHud(true);
    this.lobby.showEntryPanel();
  }

  private handleResize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.weaponScene.resize();
    this.reticleScreenX = w * 0.5;
    this.reticleScreenY = h * 0.5;
    this.reticleEl.style.left = `${this.reticleScreenX}px`;
    this.reticleEl.style.top = `${this.reticleScreenY}px`;
    this.hitFeedback.setAnchor(this.reticleScreenX, this.reticleScreenY);
  }

  private async enterArenaWhenReady(): Promise<void> {
    if (!this.roomActive) return;
    if (this.launchPromise) {
      await this.launchPromise;
    }
    if (!this.roomActive) return;

    // Wait briefly inside Lobby for YOLO26n-seg to finish compiling BEFORE starting 3D rendering:
    //  1) Prevents concurrent Three.js + ONNX GPUDevice shader compilation spikes on iOS Safari!
    //  2) Ensures Friends/Guests enter the arena with edge glow & hit detection ready on Frame 1!
    if (!this.onnxInitialized) {
      this.lobby.setStatus('Preparazione arena...');
      await Promise.race([
        this.ensureOnnxInitialized(),
        new Promise<void>((resolve) => window.setTimeout(resolve, 12000)),
      ]);
    }
    if (!this.roomActive) return;

    this.lobby.close();
    this.markArenaActive(true);
    this.setArenaVisible(true);
    this.reticleEl.classList.toggle('reticle--warming', !this.onnxInitialized);
    void this.safePlayVideo();
  }

  /**
   * Gesture-first non-blocking boot:
   *  1. Calls Audio unlock, Camera getUserMedia, and IMU requestPermission SYNCHRONOUSLY inside user tap
   *     (eliminates iOS/Android play triangle overlay, late camera prompts, and mDNS-only ICE stalls!).
   *  2. Starts the 60 Hz render loop in ~200-400 ms WITHOUT waiting for the 11 MB ONNX download.
   *  3. Loads YOLO26n-seg silently in the background once camera & WebGPU are already live.
   */
  private startCoreFromGesture(): Promise<void> {
    this.audio.unlock();
    this.configureVideoElement();

    if (this.started) {
      const hasLiveCamera = Boolean(
        this.mediaStream && this.mediaStream.getVideoTracks().some((t) => t.readyState === 'live'),
      );
      if (!hasLiveCamera) {
        return this.startCameraStream().then(() => undefined);
      }
      void this.safePlayVideo();
      return Promise.resolve();
    }

    if (this.launchPromise) return this.launchPromise;

    // Trigger ALL user-gesture-gated APIs synchronously BEFORE the first `await`!
    this.markArenaActive(true);
    const camPromise = this.startCameraStream();
    const imuPromise = this.imu.requestPermissionsAndStart().catch(() => ({
      imuGranted: false,
      wakeLockActive: false,
    }));
    const gpuPromise = acquireNativeWebGpuDevice({
      safeMode: this.safeMode,
      forceWebGpu: this.forceWebGpuFlag,
    }).catch(() => ({
      backend: 'wasm' as const,
      sharedDevice: null,
    }));

    this.launchPromise = (async () => {
      try {
        const [camOk, , gpuInit] = await Promise.all([camPromise, imuPromise, gpuPromise]);
        this.sharedDevice = gpuInit.sharedDevice;
        this.tracker.reset();
        this.targets = [];
        this.governor.reset();
        this.imu.resetGyroDeltaSinceCv();

        if (!camOk) {
          const msg = "Fotocamera non disponibile: consenti l'accesso camera in HTTPS.";
          this.lobby.setStatus(msg);
          this.lastShotReason = msg;
        }

        this.started = true;
        if (!this.loopRunning) {
          this.loopRunning = true;
          this.lastFrameMs = performance.now();
          requestAnimationFrame((t) => this.loop(t));
        }

        // Load YOLO26n-seg non-blocking in background so camera & WebRTC duel start instantly!
        void this.ensureOnnxInitialized();
      } catch (err) {
        this.launchPromise = null;
        this.markArenaActive(false);
        this.lastShotReason = `BOOT ERR: ${err instanceof Error ? err.message : String(err)}`;
      }
    })();

    return this.launchPromise;
  }

  private async ensureOnnxInitialized(): Promise<void> {
    if (this.onnxInitialized) return;
    if (this.onnxInitPromise) return this.onnxInitPromise;
    this.onnxInitPromise = (async () => {
      try {
        const status = await this.yoloEngine.initialize(this.sharedDevice, {
          safeMode: this.safeMode,
          forceWebGpu: this.forceWebGpuFlag,
        });
        this.onnxInitialized = status.ready;
        this.reticleEl.classList.toggle('reticle--warming', !status.ready);
        if (status.ready) {
          this.onnxRetryCount = 0;
        } else if (this.onnxRetryCount < 3) {
          this.onnxRetryCount++;
          window.setTimeout(() => {
            if (!this.onnxInitialized) {
              void this.ensureOnnxInitialized();
            }
          }, 1500 * this.onnxRetryCount);
        }
      } catch (err) {
        this.lastShotReason = `ONNX ERR: ${err instanceof Error ? err.message : String(err)}`;
        // Auto-retry up to 3 times if personal hotspot transiently dropped model fetch!
        if (this.onnxRetryCount < 3) {
          this.onnxRetryCount++;
          window.setTimeout(() => {
            if (!this.onnxInitialized) {
              void this.ensureOnnxInitialized();
            }
          }, 1500 * this.onnxRetryCount);
        }
      } finally {
        this.onnxInitPromise = null;
      }
    })();
    return this.onnxInitPromise;
  }

  private startVideoFrameTracking(): void {
    if (this.rvfcBound || typeof this.videoEl.requestVideoFrameCallback !== 'function') return;
    this.rvfcBound = true;
    const tick = () => {
      this.videoFrameSeq++;
      if (this.videoEl.requestVideoFrameCallback) {
        this.videoEl.requestVideoFrameCallback(tick);
      }
    };
    this.videoEl.requestVideoFrameCallback(tick);
  }

  private async safePlayVideo(): Promise<boolean> {
    if (!this.videoEl.srcObject) return false;
    this.videoEl.muted = true;
    this.videoEl.playsInline = true;
    try {
      await this.videoEl.play();
      return true;
    } catch {
      // If mobile OS Low Power Mode temporarily deferred autoplay, resume silently on next touch
      if (!this.videoResumeArmed) {
        this.videoResumeArmed = true;
        const resumeOnce = () => {
          this.videoResumeArmed = false;
          document.removeEventListener('pointerdown', resumeOnce, true);
          document.removeEventListener('touchstart', resumeOnce, true);
          if (this.videoEl.srcObject) {
            void this.videoEl.play().catch(() => {});
          }
        };
        document.addEventListener('pointerdown', resumeOnce, { capture: true, passive: true });
        document.addEventListener('touchstart', resumeOnce, { capture: true, passive: true });
      }
      return false;
    }
  }

  private async startCameraStream(): Promise<boolean> {
    if (this.mediaStream && this.mediaStream.getVideoTracks().some((t) => t.readyState === 'live')) {
      if (this.videoEl.srcObject !== this.mediaStream) {
        this.videoEl.srcObject = this.mediaStream;
      }
      this.videoEl.classList.remove('hidden');
      await this.safePlayVideo();
      return true;
    }

    this.stopCameraStream();
    if (!navigator.mediaDevices?.getUserMedia) return false;

    let stream: MediaStream | null = null;
    try {
      // On mobile phones, 854x480@30fps exceeds YOLO's 640px input while minimizing CoreMedia & GPU decode load!
      const videoConstraints: MediaTrackConstraints = this.isMobile
        ? {
            facingMode: { ideal: 'environment' },
            width: { ideal: 854, max: 960 },
            height: { ideal: 480, max: 540 },
            frameRate: { ideal: 30, max: 30 },
          }
        : {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 60, min: 24 },
          };
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: videoConstraints,
      });
    } catch {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: 'environment' },
        });
      } catch {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
        } catch {
          return false;
        }
      }
    }

    this.mediaStream = stream;
    this.videoEl.muted = true;
    this.videoEl.playsInline = true;
    this.videoEl.srcObject = stream;
    this.videoEl.classList.remove('hidden');
    this.startVideoFrameTracking();
    // Separate play() handling so an autoplay hiccup NEVER leaks the stream or re-prompts camera!
    await this.safePlayVideo();
    return true;
  }

  private stopCameraStream(): void {
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((t) => t.stop());
      this.mediaStream = null;
    }
    this.videoEl.srcObject = null;
  }

  private updateAmmoHud(): void {
    const max = LOADOUT_SPECS[this.loadout].maxAmmo;
    this.ammoCountEl.textContent = String(this.ammo);
    this.ammoMaxEl.textContent = `/${max}`;
    this.ammoBoxEl.classList.toggle('is-low', this.ammo <= Math.ceil(max * 0.25));
  }

  private triggerReload(): void {
    if (this.loadout === 'hands') return;
    const max = LOADOUT_SPECS[this.loadout].maxAmmo;
    const now = performance.now();
    if ((!this.qaSandboxMode && this.ammo >= max) || now < this.reloadingUntilMs) return;
    this.reloadingUntilMs = now + 920;
    this.weaponScene.triggerReload();
    this.audio.playReload();
    if (this.roomActive && this.transport.isHost()) {
      this.matchAuthority.recordPlayerReload(
        this.transport.getLocalPeerId(),
        WEAPON_TO_ID[this.loadout],
        now,
      );
    }
    this.ammoCountEl.textContent = '...';
    window.setTimeout(() => {
      this.ammo = LOADOUT_SPECS[this.loadout].maxAmmo;
      this.updateAmmoHud();
    }, 920);
  }

  private getCurrentVideoRect(): { x: number; y: number; w: number; h: number; srcW: number; srcH: number } {
    const srcW = this.videoEl.videoWidth || 1280;
    const srcH = this.videoEl.videoHeight || 720;
    const rect = computeCoverRect(window.innerWidth, window.innerHeight, srcW, srcH);
    return { ...rect, srcW, srcH };
  }

  private getReticleVideoUV(): [number, number] {
    const vr = this.getCurrentVideoRect();
    const u = (this.reticleScreenX - vr.x) / Math.max(1, vr.w);
    const v = (this.reticleScreenY - vr.y) / Math.max(1, vr.h);
    return [Math.max(0, Math.min(1, u)), Math.max(0, Math.min(1, v))];
  }

  private getReticleNdc(): [number, number] {
    const ndcX = (this.reticleScreenX / Math.max(1, window.innerWidth)) * 2 - 1;
    const ndcY = -((this.reticleScreenY / Math.max(1, window.innerHeight)) * 2 - 1);
    return [ndcX, ndcY];
  }

  private fireShot(): void {
    if (!this.roomActive || !this.hudState.localAlive || this.hudState.matchOver) return;

    const now = performance.now();
    const spec = LOADOUT_SPECS[this.loadout];
    if (now < this.reloadingUntilMs || now - this.lastShotMs < spec.cooldownMs) return;

    if (this.loadout !== 'hands') {
      if (this.ammo <= 0) {
        this.triggerReload();
        return;
      }
      this.ammo--;
      this.updateAmmoHud();
    }

    this.lastShotMs = now;
    const reticleUV = this.getReticleVideoUV();
    const vr = this.getCurrentVideoRect();
    const imuSample = this.imu.getSample();

    // Opt-in `?qa=1` sandbox preview: cycles White Normal Hit (28), Red Headshot (56), White Limb (17), KO Headshot, Cover
    if (this.qaSandboxMode) {
      const qaCycle: ReadonlyArray<readonly [HitZone, number, boolean]> = [
        ['TORSO', 28, false],
        ['HEAD', 56, false],
        ['LIMB', 17, false],
        ['HEAD', 56, true],
        ['COVER_BLOCKED', 0, false],
      ];
      const [zone, dmg, isElim] = qaCycle[this.qaShotCursor % qaCycle.length];
      this.qaShotCursor++;
      this.weaponScene.triggerFire(zone);
      this.audio.playFire(this.loadout);
      this.audio.playHitFeedback(zone, isElim);
      this.triggerReticleRecoil();
      this.edgeGlow.triggerShotPulse(zone, false);
      if (zone === 'COVER_BLOCKED') {
        this.hitFeedback.triggerCoverBlocked();
      } else {
        this.hitFeedback.triggerHit({ damage: dmg, zone, isElim });
      }
      if (this.ammo === 0) this.triggerReload();
      return;
    }

    const evalRes = evaluateShotOnReticle({
      reticleUV,
      targets: this.targets,
      nowMs: now,
      aspect: vr.srcW / Math.max(1, vr.srcH),
      imu: imuSample,
      frameWidthPx: vr.srcW,
      baseDamage: spec.damage,
    });

    this.weaponScene.triggerFire(evalRes.hitZone, this.getReticleNdc());
    this.audio.playFire(this.loadout);
    this.traceRecorder.recordShot(this.loadout, evalRes);
    this.triggerReticleRecoil();

    // Waiting in room before opponent connects -> local tactile + edge-glow + damage popup test feedback
    if (this.transport.getConnectedPeerIds().length === 0) {
      this.audio.playHitFeedback(evalRes.hitZone, false);
      this.edgeGlow.triggerShotPulse(evalRes.hitZone, false);
      if (evalRes.hit) {
        this.hitFeedback.triggerHit({
          damage: evalRes.damage,
          zone: evalRes.hitZone,
          isElim: false,
        });
      } else if (evalRes.hitZone === 'COVER_BLOCKED') {
        this.hitFeedback.triggerCoverBlocked();
      }
      this.lastShotReason = evalRes.reason;
      if (this.loadout !== 'hands' && this.ammo === 0) this.triggerReload();
      return;
    }

    // Active 1v1 PvP WebRTC Duel
    const seq = this.shotSeq;
    this.shotSeq = (this.shotSeq + 1) & 0xffff;
    const syncedShotTs = Math.max(0, Math.round(this.transport.getSyncedNowMs())) >>> 0;
    const weaponId = WEAPON_TO_ID[this.loadout];
    const yawRateDeg = (imuSample.wy * 180) / Math.PI;

    // 1. Cover blocked (furniture/wall occlusion) -> never damages opponent
    if (evalRes.hitZone === 'COVER_BLOCKED') {
      this.blockedCount++;
      this.audio.playHitFeedback('COVER_BLOCKED');
      this.edgeGlow.triggerShotPulse('COVER_BLOCKED', false);
      this.hitFeedback.triggerCoverBlocked();
      this.lastShotReason = evalRes.reason;

      this.transport.sendShotEventDual(
        this.buildShotPacket({
          shotSeq: seq,
          clientShotTs: syncedShotTs,
          weaponId,
          hitZone: 'COVER_BLOCKED',
          cand1Id: 0,
          cand1Prob: 0,
          cand2Id: 0,
          cand2Prob: 0,
          trackLocalId: evalRes.targetTrackId ?? 0,
          aimHeadingDeg: imuSample.headingDeg,
          aimPitchDeg: imuSample.pitchDeg,
          estDistCm: 0,
          maskCovX1000: 0,
          shooterYawRateDegPerSec: yawRateDeg,
          occlFlags: packOcclFlags({
            isPartiallyOccluded: true,
            phoneUp: true,
            maskStencilHits: evalRes.maskStencilHits,
          }),
        }),
      );
      if (this.loadout !== 'hands' && this.ammo === 0) this.triggerReload();
      return;
    }

    // 2. Hit person silhouette -> run Z-MIF Zero-Calibration Identity Attribution
    if (evalRes.hit && evalRes.targetTrackId !== null) {
      const target = this.targets.find((t) => t.trackId === evalRes.targetTrackId);
      if (target) {
        const idEval = this.zmif.evaluateShotIdentity(target, {
          shotSeq: seq,
          shotLocalTsMs: now,
          shotSyncedTsMs: syncedShotTs,
          hitZone: evalRes.hitZone,
          weaponId,
          maskStencilHits: evalRes.maskStencilHits,
          aimHeadingDeg: imuSample.headingDeg,
          aimPitchDeg: imuSample.pitchDeg,
          shooterYawRateDegPerSec: yawRateDeg,
        });

        if (idEval.decision === 'BYSTANDER_REJECTED') {
          this.audio.playBystanderBlocked();
          this.edgeGlow.triggerShotPulse('MISS', true);
          this.lastShotReason = idEval.reason;
          if (this.loadout !== 'hands' && this.ammo === 0) this.triggerReload();
          return;
        }

        if (idEval.decision === 'RETROACTIVE_PENDING') {
          this.edgeGlow.triggerShotPulse('MISS', false, 120);
          this.lastShotReason = idEval.reason;
          if (this.loadout !== 'hands' && this.ammo === 0) this.triggerReload();
          return;
        }

        if (idEval.decision === 'IMMEDIATE_LOCK' && idEval.victimPeerId !== null) {
          const shotPkt = this.buildShotPacket({
            shotSeq: seq,
            clientShotTs: syncedShotTs,
            weaponId,
            hitZone: evalRes.hitZone,
            cand1Id: idEval.victimPeerId,
            cand1Prob: Math.round(idEval.posterior * 255),
            cand2Id: idEval.topCandidates[1]?.peerId ?? 0,
            cand2Prob: Math.round((idEval.topCandidates[1]?.prob ?? 0) * 255),
            trackLocalId: target.trackId,
            aimHeadingDeg: imuSample.headingDeg,
            aimPitchDeg: imuSample.pitchDeg,
            estDistCm: Math.round(target.estDistanceM * 100),
            maskCovX1000: Math.round(target.maskCoverageRatio * 1000),
            shooterYawRateDegPerSec: yawRateDeg,
            occlFlags: packOcclFlags({
              isPartiallyOccluded: target.isPartiallyOccluded,
              phoneUp: target.phoneUpScore >= 0.6,
              maskStencilHits: evalRes.maskStencilHits,
            }),
          });

          this.dispatchAuthoritativeShot(shotPkt);
          this.lastShotReason = `${evalRes.hitZone} → ${idEval.reason}`;
          if (this.loadout !== 'hands' && this.ammo === 0) this.triggerReload();
          return;
        }
      }
    }

    // 3. Open-space MISS -> subtle midnight-blue perimeter pulse + action sync packet
    this.edgeGlow.triggerShotPulse('MISS', false);
    this.lastShotReason = evalRes.reason;
    this.transport.sendShotEventDual(
      this.buildShotPacket({
        shotSeq: seq,
        clientShotTs: syncedShotTs,
        weaponId,
        hitZone: 'MISS',
        cand1Id: 0,
        cand1Prob: 0,
        cand2Id: 0,
        cand2Prob: 0,
        trackLocalId: 0,
        aimHeadingDeg: imuSample.headingDeg,
        aimPitchDeg: imuSample.pitchDeg,
        estDistCm: 0,
        maskCovX1000: 0,
        shooterYawRateDegPerSec: yawRateDeg,
        occlFlags: packOcclFlags({ isPartiallyOccluded: false, phoneUp: true, maskStencilHits: 0 }),
      }),
    );

    if (this.loadout !== 'hands' && this.ammo === 0) {
      this.triggerReload();
    }
  }

  private buildShotPacket(params: {
    shotSeq: number;
    clientShotTs: number;
    weaponId: number;
    hitZone: HitZone;
    cand1Id: number;
    cand1Prob: number;
    cand2Id: number;
    cand2Prob: number;
    trackLocalId: number;
    aimHeadingDeg: number;
    aimPitchDeg: number;
    estDistCm: number;
    maskCovX1000: number;
    shooterYawRateDegPerSec: number;
    occlFlags: number;
  }): Omit<ShotEventPacket, 'type'> {
    const frameHash = ((params.clientShotTs ^ (params.shotSeq * 2654435761)) >>> 0) || 1;
    return {
      shooterId: this.transport.getLocalPeerId(),
      shotSeq: params.shotSeq,
      clientShotTs: params.clientShotTs,
      weaponId: params.weaponId,
      hitZoneId: HIT_ZONE_TO_ID[params.hitZone],
      cand1Id: params.cand1Id,
      cand1Prob: params.cand1Prob,
      cand2Id: params.cand2Id,
      cand2Prob: params.cand2Prob,
      trackLocalId: params.trackLocalId,
      aimHeadingDeg: params.aimHeadingDeg,
      aimPitchDeg: params.aimPitchDeg,
      estDistCm: params.estDistCm,
      maskCovX1000: params.maskCovX1000,
      reidHash8: this.reidHashZero,
      frameHash,
      shooterYawRateDegPerSec: params.shooterYawRateDegPerSec,
      depthConfX1000: 850,
      occlFlags: params.occlFlags,
    };
  }

  private dispatchAuthoritativeShot(shotPkt: Omit<ShotEventPacket, 'type'>): void {
    this.transport.sendShotEventDual(shotPkt);

    if (this.transport.isHost()) {
      const outcome = this.matchAuthority.processShotEvent(
        { type: PKT_TYPE_SHOT_EVENT, ...shotPkt },
        performance.now(),
      );
      if (!outcome.duplicate && outcome.confirmPacket) {
        this.transport.sendHitConfirm(outcome.confirmPacket);
        this.handleHitConfirmPacket({
          type: PKT_TYPE_HIT_CONFIRM,
          ...outcome.confirmPacket,
        });
      }
    }
  }

  private handleHitConfirmPacket(pkt: HitConfirmPacket): void {
    const localId = this.transport.getLocalPeerId();

    if (pkt.resMode === RES_MODE_MATCH_RESET) {
      this.hudState = applyHitConfirmToHudState(this.hudState, pkt, localId);
      this.respawnAtLocalMs = 0;
      this.ammo = getWeaponSpecByLoadout(this.loadout).maxAmmo;
      this.updateAmmoHud();
      this.pvpStateOverlayEl.classList.add('hidden');
      this.pvpStateOverlayEl.classList.remove('state-victory', 'state-defeat');
      this.dmgLowHpEl.classList.remove('active');
      this.updatePvpScoreAndHpHud(true);
      this.audio.playRespawnReady();
      return;
    }

    if (pkt.resMode === RES_MODE_RESPAWN_SYNC) {
      this.hudState = applyHitConfirmToHudState(this.hudState, pkt, localId);
      if (pkt.victimId === localId) {
        this.respawnAtLocalMs = 0;
        this.ammo = getWeaponSpecByLoadout(this.loadout).maxAmmo;
        this.updateAmmoHud();
        this.pvpStateOverlayEl.classList.add('hidden');
        this.dmgLowHpEl.classList.remove('active');
        this.audio.playRespawnReady();
      }
      this.updatePvpScoreAndHpHud();
      return;
    }

    if (pkt.resMode === RES_MODE_REJECTED_COVER || pkt.resMode === RES_MODE_REJECTED_ANTICHEAT) {
      if (pkt.shooterId === localId) {
        this.lastShotReason =
          pkt.resMode === RES_MODE_REJECTED_COVER ? 'Host: Bloccato da copertura' : 'Host: Colpo rifiutato';
        this.edgeGlow.triggerShotPulse(
          pkt.resMode === RES_MODE_REJECTED_COVER ? 'COVER_BLOCKED' : 'MISS',
          false,
        );
        if (pkt.resMode === RES_MODE_REJECTED_COVER) {
          this.hitFeedback.triggerCoverBlocked();
        }
      }
      return;
    }

    if (pkt.resMode !== RES_MODE_IMMEDIATE && pkt.resMode !== RES_MODE_RETROACTIVE) {
      return;
    }

    // Authoritatively sync both localHp & oppHp + scores
    this.hudState = applyHitConfirmToHudState(this.hudState, pkt, localId);

    const zone = ID_TO_HIT_ZONE[pkt.hitZoneId] ?? 'TORSO';
    const isElim = (pkt.matchFlags & HIT_FLAG_ELIMINATED) !== 0 || pkt.victimHp === 0;
    const isMatchOver = (pkt.matchFlags & HIT_FLAG_MATCH_OVER) !== 0;

    // 1. Local player is the SHOOTER -> confirmed edge-glow surge + AAA damage number + hitmarker + opponent HP drop
    if (pkt.shooterId === localId) {
      this.hitCount++;
      this.audio.playHitFeedback(zone, isElim);
      this.edgeGlow.triggerShotPulse(zone, false, isElim || zone === 'HEAD' ? 270 : 195);
      this.hitFeedback.triggerHit({
        damage: pkt.dmg,
        zone,
        isElim,
      });
      this.lastShotReason = `HOST OK: ${zone} -${pkt.dmg} HP (avv ${pkt.victimHp} HP)`;

      if (isMatchOver) {
        this.showMatchOverOverlay(true);
      }
    }

    // 2. Local player is the VICTIM -> Dark Noir directional vignette + threat arc + 3D weapon shake + sub-bass!
    if (pkt.victimId === localId) {
      const dirX = Math.sin((pkt.incomingAngleDeg * Math.PI) / 180);
      this.triggerDirectionalDamageVignette(pkt.incomingAngleDeg);
      this.audio.playDamageReceived(pkt.incomingAngleDeg, isElim);
      this.weaponScene.triggerDamageShake(zone === 'HEAD' || isElim ? 1.4 : 0.9, dirX);

      if (isMatchOver) {
        this.showMatchOverOverlay(false);
      } else if (isElim) {
        this.respawnDurationMs = this.matchAuthority.getConfig().respawnDelayMs;
        this.respawnAtLocalMs = performance.now() + this.respawnDurationMs;
        this.lastRespawnUiSec = -1;
        const killerName = this.peerCallsigns.get(pkt.shooterId) ?? `P${pkt.shooterId}`;
        this.pvpStateOverlayEl.classList.remove('hidden', 'state-victory', 'state-defeat');
        this.pvpStateKickerEl.textContent = 'SEI STATO COLPITO';
        this.pvpStateTitleEl.textContent = 'ELIMINATO';
        this.pvpStateCountdownEl.classList.remove('hidden');
        this.pvpStateCountdownEl.textContent = `RESPAWN IN ${Math.ceil(this.respawnDurationMs / 1000)}s`;
        this.pvpRespawnBarWrapEl.classList.remove('hidden');
        this.pvpRespawnBarEl.style.transform = 'scaleX(1)';
        this.pvpStateDetailEl.textContent = `${killerName} • ${ZONE_LABELS_IT[zone]} (-${pkt.dmg} HP)`;
        this.pvpStateActionsEl.classList.add('hidden');
      }
    }

    this.updatePvpScoreAndHpHud();
  }

  private showMatchOverOverlay(victory: boolean): void {
    this.pvpStateOverlayEl.classList.remove('hidden', 'state-victory', 'state-defeat');
    this.pvpStateOverlayEl.classList.add(victory ? 'state-victory' : 'state-defeat');
    this.pvpStateKickerEl.textContent = victory ? 'MISSIONE COMPIUTA' : 'DUELLO CONCLUSO';
    this.pvpStateTitleEl.textContent = victory ? 'VITTORIA' : 'SCONFITTA';
    this.pvpStateCountdownEl.classList.add('hidden');
    this.pvpRespawnBarWrapEl.classList.add('hidden');
    this.pvpStateDetailEl.textContent = `PUNTEGGIO FINALE  ${this.hudState.myScore} — ${this.hudState.oppScore}`;
    this.pvpStateActionsEl.classList.remove('hidden');

    if (this.transport.isHost()) {
      this.btnPvpRematchEl.disabled = false;
      this.btnPvpRematchEl.textContent = 'RIVINCITA';
    } else {
      this.btnPvpRematchEl.disabled = true;
      this.btnPvpRematchEl.textContent = 'ATTESA RIVINCITA HOST...';
    }
  }

  private updateSingleHpBar(
    fillEl: HTMLElement,
    trailEl: HTMLElement,
    textEl: HTMLElement,
    sideEl: HTMLElement,
    hp: number,
    prevHp: number,
    alive: boolean,
    instant: boolean,
  ): void {
    const ratio = Math.max(0, Math.min(1, hp / 100));
    const snapTrail = instant || hp >= prevHp;
    trailEl.classList.toggle('no-delay', snapTrail);
    fillEl.style.transform = `scaleX(${ratio.toFixed(3)})`;
    trailEl.style.transform = `scaleX(${ratio.toFixed(3)})`;

    fillEl.classList.remove('hp--high', 'hp--mid', 'hp--low');
    fillEl.classList.add(hp > 55 ? 'hp--high' : hp > 25 ? 'hp--mid' : 'hp--low');

    sideEl.classList.toggle('duel-side--ko', !alive);
    textEl.textContent = alive ? String(hp) : 'KO';
  }

  private updatePvpScoreAndHpHud(instantTrail = false): void {
    this.pvpMyScoreEl.textContent = String(this.hudState.myScore);
    this.pvpOppScoreEl.textContent = String(this.hudState.oppScore);

    this.updateSingleHpBar(
      this.myHpFillEl,
      this.myHpTrailEl,
      this.myHpTextEl,
      this.hudMeSideEl,
      this.hudState.localHp,
      this.prevRenderedLocalHp,
      this.hudState.localAlive,
      instantTrail,
    );
    this.updateSingleHpBar(
      this.oppHpFillEl,
      this.oppHpTrailEl,
      this.oppHpTextEl,
      this.hudOppSideEl,
      this.hudState.oppHp,
      this.prevRenderedOppHp,
      this.hudState.oppAlive,
      instantTrail,
    );

    this.prevRenderedLocalHp = this.hudState.localHp;
    this.prevRenderedOppHp = this.hudState.oppHp;

    const showLowHp =
      this.roomActive && !this.lobby.isOpen() && this.hudState.localHp > 0 && this.hudState.localHp <= 30;
    this.dmgLowHpEl.classList.toggle('active', showLowHp);
  }

  /** Distinct Dark Noir directional incoming damage shadow + inner threat arc (pure GPU opacity & transform). */
  private triggerDirectionalDamageVignette(incomingAngleDeg: number): void {
    window.clearTimeout(this.dmgVignetteTimer);
    const a = ((incomingAngleDeg % 360) + 360) % 360;
    const hitTop = a <= 60 || a >= 300;
    const hitRight = a >= 30 && a <= 150;
    const hitBottom = a >= 120 && a <= 240;
    const hitLeft = a >= 210 && a <= 330;

    this.dmgEdgeTopEl.classList.toggle('active', hitTop);
    this.dmgEdgeRightEl.classList.toggle('active', hitRight);
    this.dmgEdgeBottomEl.classList.toggle('active', hitBottom);
    this.dmgEdgeLeftEl.classList.toggle('active', hitLeft);

    this.dmgThreatArcEl.style.transform = `translate(-50%, -50%) rotate(${a.toFixed(1)}deg) scale(1)`;
    this.dmgThreatArcEl.classList.add('active');

    this.dmgVignetteTimer = window.setTimeout(() => {
      this.dmgEdgeTopEl.classList.remove('active');
      this.dmgEdgeRightEl.classList.remove('active');
      this.dmgEdgeBottomEl.classList.remove('active');
      this.dmgEdgeLeftEl.classList.remove('active');
      this.dmgThreatArcEl.classList.remove('active');
    }, 360);
  }

  private triggerReticleRecoil(): void {
    window.clearTimeout(this.recoilClearTimer);
    this.reticleEl.classList.add('reticle--recoil');
    this.recoilClearTimer = window.setTimeout(() => {
      this.reticleEl.classList.remove('reticle--recoil');
    }, 85);
  }

  private updateReticleAndEdgeGlow(nowMs: number): void {
    // O(1) Zero-GC fast path when no person is currently tracked in frame
    if (this.targets.length === 0) {
      this.edgeGlow.setAimState('MISS', false);
      this.weaponScene.setAimLockHint('MISS', false);
      if (this.lastReticleVisual !== 'neutral') {
        this.reticleEl.classList.remove('reticle--neutral', 'reticle--lock', 'reticle--head', 'reticle--cover');
        this.reticleEl.classList.add('reticle--neutral');
        this.lastReticleVisual = 'neutral';
      }
      return;
    }

    const reticleUV = this.getReticleVideoUV();
    const vr = this.getCurrentVideoRect();
    const preview = evaluateShotOnReticle({
      reticleUV,
      targets: this.targets,
      nowMs,
      aspect: vr.srcW / Math.max(1, vr.srcH),
      imu: this.imu.peekSample(),
      frameWidthPx: vr.srcW,
    });

    const zmifAssign =
      preview.targetTrackId !== null ? this.zmifAssignments.get(preview.targetTrackId) : undefined;
    const isBystander =
      this.transport.getConnectedPeerIds().length > 0 && zmifAssign?.status === 'BYSTANDER';

    // 1. Update 100% GPU-composited Ambient Edge Glow (zero DOM writes when state is unchanged)
    this.edgeGlow.setAimState(preview.hitZone, isBystander);
    this.weaponScene.setAimLockHint(preview.hitZone, isBystander);

    // 2. Update ultra-minimal reticle color state (diffed to avoid 60 Hz DOM churn)
    let nextVisual: ReticleVisualState = 'neutral';
    if (!isBystander) {
      if (preview.hitZone === 'HEAD') nextVisual = 'head';
      else if (preview.hitZone === 'TORSO' || preview.hitZone === 'LIMB') nextVisual = 'lock';
      else if (preview.hitZone === 'COVER_BLOCKED') nextVisual = 'cover';
    }

    if (nextVisual !== this.lastReticleVisual) {
      this.reticleEl.classList.remove('reticle--neutral', 'reticle--lock', 'reticle--head', 'reticle--cover');
      this.reticleEl.classList.add(`reticle--${nextVisual}`);
      this.lastReticleVisual = nextVisual;
    }
  }

  private runZmifAfterCvUpdate(
    imuSample: ReturnType<ImuController['getSample']>,
    aspect: number,
    nowMs: number,
  ): void {
    if (!this.roomActive) return;
    const { assignments, resolvedRetroactive } = this.zmif.update(this.targets, imuSample, nowMs, aspect);
    this.zmifAssignments = assignments;

    for (const res of resolvedRetroactive) {
      if (res.status === 'RESOLVED' && res.victimPeerId !== null) {
        const shotPkt = this.buildShotPacket({
          shotSeq: res.shot.shotSeq,
          clientShotTs: res.shot.shotSyncedTsMs,
          weaponId: res.shot.weaponId,
          hitZone: res.shot.hitZone,
          cand1Id: res.victimPeerId,
          cand1Prob: Math.round(res.posterior * 255),
          cand2Id: res.shot.topCandidates[1]?.peerId ?? 0,
          cand2Prob: Math.round((res.shot.topCandidates[1]?.prob ?? 0) * 255),
          trackLocalId: res.shot.trackId,
          aimHeadingDeg: res.shot.aimHeadingDeg,
          aimPitchDeg: res.shot.aimPitchDeg,
          estDistCm: Math.round(res.shot.estDistM * 100),
          maskCovX1000: Math.round(res.shot.maskCoverageRatio * 1000),
          shooterYawRateDegPerSec: res.shot.shooterYawRateDegPerSec,
          occlFlags: packOcclFlags({
            isPartiallyOccluded: res.shot.isPartiallyOccluded,
            phoneUp: true,
            retroactiveResolved: true,
            maskStencilHits: res.shot.maskStencilHits,
          }),
        });
        this.dispatchAuthoritativeShot(shotPkt);
      } else {
        this.audio.playBystanderBlocked();
        this.edgeGlow.triggerShotPulse('MISS', true);
      }
    }
  }

  private transmitPvpTelemetry20Hz(imuSample: ReturnType<ImuController['getSample']>, nowMs: number): void {
    if (!this.roomActive) return;
    if (nowMs - this.lastTelemetryTxMs < 50) return;
    this.lastTelemetryTxMs = nowMs;

    const syncedTs = Math.max(0, Math.round(this.transport.getSyncedNowMs())) >>> 0;
    const primary = this.targets[0];
    const primaryBearingDeg = primary ? (primary.center[0] - 0.5) * 62 : 0;
    const primaryDistCm = primary ? Math.round(primary.estDistanceM * 100) : 0;

    let postureFlags = POSTURE_FLAG_PHONE_UP;
    if (this.hudState.localAlive) postureFlags |= POSTURE_FLAG_ALIVE;
    if (this.targets.length > 0) postureFlags |= POSTURE_FLAG_SEEING_TARGET;
    if (nowMs < this.reloadingUntilMs) postureFlags |= POSTURE_FLAG_RELOADING;
    if (nowMs - this.lastShotMs < 130) postureFlags |= POSTURE_FLAG_FIRING;
    if (imuSample.hasCompass) postureFlags |= POSTURE_FLAG_HAS_COMPASS;

    const accelH = Math.hypot(imuSample.ax, imuSample.az);
    const accelV = imuSample.ay;
    const yawRateDeg = (imuSample.wy * 180) / Math.PI;

    const seq = this.telemetrySeq;
    this.telemetrySeq = (this.telemetrySeq + 1) & 0xffff;

    this.transport.broadcastTelemetry({
      peerId: this.transport.getLocalPeerId(),
      seq,
      tsMs: syncedTs,
      headingDeg: imuSample.headingDeg,
      pitchDeg: imuSample.pitchDeg,
      yawRateDegPerSec: yawRateDeg,
      accelH,
      accelV,
      stepFreqHz: accelH > 0.6 ? Math.min(4.5, 1.4 + accelH * 0.4) : 0,
      postureFlags,
      visCount: this.targets.length,
      primaryBearingDeg,
      primaryDistCm,
      compactStepWin: this.stepWinScratch,
    });

    if (this.transport.isHost()) {
      this.matchAuthority.recordPlayerTelemetry(
        this.transport.getLocalPeerId(),
        nowMs,
        imuSample.headingDeg,
        imuSample.pitchDeg,
        postureFlags,
      );
      const respawnEvents = this.matchAuthority.tick(nowMs);
      for (const ev of respawnEvents) {
        this.transport.sendHitConfirm(ev);
        this.handleHitConfirmPacket({ type: PKT_TYPE_HIT_CONFIRM, ...ev });
      }
    }
  }

  private loop(nowMs: number): void {
    // Always schedule next RAF safely so a single-frame browser/GPU hiccup can never freeze the game!
    requestAnimationFrame((t) => this.loop(t));

    try {
      const dtMs = Math.min(80, Math.max(1, nowMs - this.lastFrameMs));
      const dtSec = dtMs / 1000;
      this.lastFrameMs = nowMs;

      this.governor.recordRenderFrame(dtMs);
      this.fpsAccum += dtMs;
      this.fpsFrames++;
      if (this.fpsAccum >= 400) {
        this.fpsDisplay = Math.round((this.fpsFrames * 1000) / this.fpsAccum);
        this.fpsAccum = 0;
        this.fpsFrames = 0;
      }

      const inArena = this.roomActive && !this.lobby.isOpen();

      // Update live respawn countdown & GPU progress bar without DOM thrashing
      if (this.roomActive && !this.hudState.localAlive && !this.hudState.matchOver && this.respawnAtLocalMs > 0) {
        const msLeft = Math.max(0, this.respawnAtLocalMs - nowMs);
        const secLeft = Math.ceil(msLeft / 1000);
        const barRatio = Math.max(0, Math.min(1, msLeft / Math.max(1, this.respawnDurationMs)));
        this.pvpRespawnBarEl.style.transform = `scaleX(${barRatio.toFixed(3)})`;
        if (secLeft !== this.lastRespawnUiSec) {
          this.lastRespawnUiSec = secLeft;
          this.pvpStateCountdownEl.textContent = secLeft > 0 ? `RESPAWN IN ${secLeft}s` : 'RIATTIVAZIONE...';
        }
      }

      const imuSample = this.imu.peekSample();
      const gov = this.governor.getState();
      const cvIntervalMs = 1000 / Math.max(10, gov.targetCvHz);

      // 0. 20 Hz Binary WebRTC Telemetry & Host Respawn Tick
      this.transmitPvpTelemetry20Hz(imuSample, nowMs);

      // Skip heavy CV inference & weapon rendering while opaque Lobby overlay is open (saves mobile GPU & battery!)
      if (!inArena) return;

      // 1. Camera CV Tick (off-main-thread WASM Worker on mobile + conservative GPU cadence so 60 FPS NEVER stalls!)
      const cvProvider = this.yoloEngine.getStatus().provider;
      const isWasmWorker = cvProvider === 'wasm-worker';
      const isMainThreadWasm = cvProvider === 'wasm';
      const minCvCooldownMs = isMainThreadWasm ? 48 : this.isMobile ? 24 : 8;
      const effectiveCvIntervalMs = isMainThreadWasm
        ? Math.max(115, cvIntervalMs)
        : isWasmWorker || this.isMobile
          ? Math.max(72, cvIntervalMs)
          : cvIntervalMs;
      const hasNewVideoFrame = !this.rvfcBound || this.videoFrameSeq !== this.lastInferVideoSeq;
      if (
        this.onnxInitialized &&
        hasNewVideoFrame &&
        this.videoEl.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
        nowMs - this.lastCvDispatchMs >= effectiveCvIntervalMs &&
        nowMs - this.lastCvFinishMs >= minCvCooldownMs &&
        !this.yoloEngine.isBusy()
      ) {
        this.lastCvDispatchMs = nowMs;
        this.lastInferVideoSeq = this.videoFrameSeq;
        const aspect = (this.videoEl.videoWidth || 854) / Math.max(1, this.videoEl.videoHeight || 480);
        const maxMaskSide = this.isIos
          ? 120
          : this.isMobile
            ? gov.level === 'L3_THERMAL_GUARD'
              ? 144
              : 168
            : gov.level === 'L3_THERMAL_GUARD'
              ? 240
              : 320;

        void this.yoloEngine
          .runFrame(this.videoEl, {
            runPose: !this.isMobile && gov.enablePose,
            bilateralTightening: !this.isMobile,
            maxMaskSide,
          })
          .then((res) => {
            const finishMs = performance.now();
            this.lastCvFinishMs = finishMs;
            if (!res) return;
            this.lastCvLatencyMs = res.inferenceMs;
            const curImu = this.imu.peekSample();
            this.targets = this.tracker.update(res.instances, curImu, aspect, finishMs);
            this.runZmifAfterCvUpdate(curImu, aspect, finishMs);
            this.imu.resetGyroDeltaSinceCv();
            const nextGov = this.governor.recordCvTick(res.inferenceMs, finishMs);
            this.traceRecorder.recordFrame('camera', curImu, res.inferenceMs, nextGov, this.targets);
          })
          .catch(() => {
            this.lastCvFinishMs = performance.now();
            // Isolate transient CV frame error so loop recovers cleanly on next frame
          });
      }

      // 2. Real-time Reticle Lock & Ultra-Lightweight GPU Perimeter Edge Glow
      this.updateReticleAndEdgeGlow(nowMs);

      // 3. 60 Hz Ultra-Lightweight Pistol Sequential Pose Rig & Pooled Damage Popups
      this.weaponScene.render(dtSec, imuSample);
      this.hitFeedback.update(dtSec);
    } catch {
      // Never allow an unexpected frame error to stall gameplay
    }
  }

  /** Opt-in `?qa=1&preview=...` state presets for deterministic visual QA of Arena combat & cinematic overlays. */
  private applyVisualQaPreview(preview: string): void {
    this.pvpOppNameEl.textContent = 'BRAVO';
    this.pvpLinkDotEl.classList.add('is-live');

    if (preview === 'combat') {
      this.hudState = {
        ...this.hudState,
        localHp: 72,
        oppHp: 44,
        myScore: 3,
        oppScore: 2,
        localAlive: true,
        oppAlive: true,
      };
      this.ammo = 2;
      this.updateAmmoHud();
      this.updatePvpScoreAndHpHud(true);
      this.reticleEl.classList.remove('reticle--neutral', 'reticle--lock', 'reticle--cover');
      this.reticleEl.classList.add('reticle--head');
      const fireShowcase = () => {
        this.hitFeedback.triggerHit({ damage: 28, zone: 'TORSO', isElim: false });
        this.hitFeedback.triggerHit({ damage: 56, zone: 'HEAD', isElim: true });
        this.edgeGlow.triggerShotPulse('HEAD', false, 650);
      };
      fireShowcase();
      window.setInterval(fireShowcase, 750);
      return;
    }

    if (preview === 'eliminato') {
      this.hudState = {
        ...this.hudState,
        localHp: 0,
        oppHp: 64,
        myScore: 2,
        oppScore: 3,
        localAlive: false,
        oppAlive: true,
      };
      this.updatePvpScoreAndHpHud(true);
      this.pvpStateOverlayEl.classList.remove('hidden', 'state-victory', 'state-defeat');
      this.pvpStateKickerEl.textContent = 'SEI STATO COLPITO';
      this.pvpStateTitleEl.textContent = 'ELIMINATO';
      this.pvpStateCountdownEl.classList.remove('hidden');
      this.pvpStateCountdownEl.textContent = 'RESPAWN IN 3s';
      this.pvpRespawnBarWrapEl.classList.remove('hidden');
      this.pvpRespawnBarEl.style.transform = 'scaleX(0.68)';
      this.pvpStateDetailEl.textContent = 'BRAVO • TESTA (-56 HP)';
      this.pvpStateActionsEl.classList.add('hidden');
      return;
    }

    if (preview === 'vittoria') {
      this.hudState = {
        ...this.hudState,
        localHp: 78,
        oppHp: 0,
        myScore: 5,
        oppScore: 2,
        localAlive: true,
        oppAlive: false,
        matchOver: true,
      };
      this.updatePvpScoreAndHpHud(true);
      this.pvpStateOverlayEl.classList.remove('hidden', 'state-victory', 'state-defeat');
      this.pvpStateOverlayEl.classList.add('state-victory');
      this.pvpStateKickerEl.textContent = 'MISSIONE COMPIUTA';
      this.pvpStateTitleEl.textContent = 'VITTORIA';
      this.pvpStateCountdownEl.classList.add('hidden');
      this.pvpRespawnBarWrapEl.classList.add('hidden');
      this.pvpStateDetailEl.textContent = 'PUNTEGGIO FINALE  5 — 2';
      this.pvpStateActionsEl.classList.remove('hidden');
      this.btnPvpRematchEl.disabled = false;
      this.btnPvpRematchEl.textContent = 'RIVINCITA';
      return;
    }

    if (preview === 'sconfitta') {
      this.hudState = {
        ...this.hudState,
        localHp: 0,
        oppHp: 46,
        myScore: 3,
        oppScore: 5,
        localAlive: false,
        oppAlive: true,
        matchOver: true,
      };
      this.updatePvpScoreAndHpHud(true);
      this.pvpStateOverlayEl.classList.remove('hidden', 'state-victory', 'state-defeat');
      this.pvpStateOverlayEl.classList.add('state-defeat');
      this.pvpStateKickerEl.textContent = 'DUELLO CONCLUSO';
      this.pvpStateTitleEl.textContent = 'SCONFITTA';
      this.pvpStateCountdownEl.classList.add('hidden');
      this.pvpRespawnBarWrapEl.classList.add('hidden');
      this.pvpStateDetailEl.textContent = 'PUNTEGGIO FINALE  3 — 5';
      this.pvpStateActionsEl.classList.remove('hidden');
      this.btnPvpRematchEl.disabled = true;
      this.btnPvpRematchEl.textContent = 'ATTESA RIVINCITA HOST...';
    }
  }

  /** Headless diagnostics & visual QA inspection handle (zero visible HUD clutter) */
  public getDiagnosticsHandle() {
    return {
      enterVisualQaArena: () => {
        this.roomActive = true;
        this.started = true;
        this.lobby.close();
        this.setArenaVisible(true);
        this.updateAmmoHud();
        this.updatePvpScoreAndHpHud(true);
        if (!this.loopRunning) {
          this.loopRunning = true;
          this.lastFrameMs = performance.now();
          requestAnimationFrame((t) => this.loop(t));
        }
      },
      triggerVisualQaShot: (zone: HitZone = 'TORSO', damage?: number, isElim = false) => {
        const dmg =
          damage ??
          (zone === 'HEAD' ? 56 : zone === 'TORSO' ? 28 : zone === 'LIMB' ? 17 : 0);
        this.weaponScene.triggerFire(zone);
        this.triggerReticleRecoil();
        this.edgeGlow.triggerShotPulse(zone, false);
        if (zone === 'COVER_BLOCKED') {
          this.hitFeedback.triggerCoverBlocked();
        } else if (dmg > 0) {
          this.hitFeedback.triggerHit({ damage: dmg, zone, isElim });
        }
      },
      triggerVisualQaReload: () => {
        this.weaponScene.triggerReload();
      },
      getWeaponDiagnostics: () => ({
        loadout: this.loadout,
        ammo: this.ammo,
        maxAmmo: LOADOUT_SPECS[this.loadout].maxAmmo,
        physics: this.weaponScene.getPhysicsSnapshot(),
        activeDamagePopups: this.hitFeedback.getActivePopups(),
      }),
      runGpuSelfTest: async () => {
        await this.ensureOnnxInitialized();
        return this.yoloEngine.runFrame(this.getSelfTestSource(), {
          runPose: true,
          bilateralTightening: true,
          maxMaskSide: 320,
        });
      },
      getPvpState: () => ({
        pvpMode: this.roomActive,
        roomCode: this.transport.getRoomCode(),
        localPeerId: this.transport.getLocalPeerId(),
        isHost: this.transport.isHost(),
        connectedPeers: this.transport.getConnectedPeerIds(),
        localHp: this.hudState.localHp,
        localAlive: this.hudState.localAlive,
        oppHp: this.hudState.oppHp,
        oppAlive: this.hudState.oppAlive,
        matchOver: this.hudState.matchOver,
        myScore: this.hudState.myScore,
        oppScore: this.hudState.oppScore,
        hitCount: this.hitCount,
        blockedCount: this.blockedCount,
        fps: this.fpsDisplay,
        cvLatencyMs: this.lastCvLatencyMs,
        governorLevel: this.governor.getState().level,
        lastShotReason: this.lastShotReason,
        netStats: this.lastNetStats ?? this.transport.getStatsSnapshot(),
        zmifAssignments: Array.from(this.zmifAssignments.values()),
        targets: this.targets.map((t) => ({
          trackId: t.trackId,
          bbox: t.bbox,
          phoneUpScore: t.phoneUpScore,
          isPartiallyOccluded: t.isPartiallyOccluded,
        })),
      }),
    };
  }
}

const appInstance = new ArFpsDuelApp();
(window as unknown as Record<string, unknown>).__arFpsDiagnostics =
  appInstance.getDiagnosticsHandle();
