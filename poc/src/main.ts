import './styles.css';
import { TactileAudioEngine, type LoadoutType } from './audio/tactileAudio';
import { lab6ToReidHash8 } from './cv/appearanceReid';
import { SceneCoherencyGuard } from './cv/sceneCoherencyGuard';
import { AdaptiveThermalGovernor } from './cv/thermalGovernor';
import {
  EgoCompensatedTracker,
  analyzeMaskOcclusion,
  evaluateShotOnReticle,
  extractMaskAnatomyProfile,
} from './cv/trackerAndHitEngine';
import type { HitZone, NormalizedRect, TrackedTarget } from './cv/types';
import { acquireNativeWebGpuDevice } from './cv/webgpuDevice';
import { YoloWebGpuEngine, computeVisibleVideoCrop } from './cv/yoloEngine';
import { TraceRecorder } from './debug/traceRecorder';
import { MatchAuthority, getWeaponSpecByLoadout } from './game/matchAuthority';
import {
  applyHitConfirmToHudState,
  applyStateSyncToHudState,
  createInitialPvpHudState,
  type PvpHudSyncState,
} from './game/pvpHudState';
import {
  HIT_FLAG_ELIMINATED,
  HIT_FLAG_MATCH_OVER,
  HIT_FLAG_RESYNC_CLOCK,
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
  RES_MODE_REJECTED_SPAWN_SHIELD,
  RES_MODE_REJECTED_VICTIM_DEAD,
  RES_MODE_RESPAWN_SYNC,
  RES_MODE_RESYNC_REQUIRED,
  RES_MODE_RETROACTIVE,
  WEAPON_TO_ID,
  packOcclFlags,
  type HitConfirmPacket,
  type ShotEventPacket,
  type StateSyncPacket,
} from './net/binaryProtocol';
import { WebRtcMeshTransport, type NetworkStatsSnapshot } from './net/webrtcTransport';
import { Fake3DWeaponRig } from './render/fake3dWeaponRig';
import { ImuController } from './sensors/imuController';
import { AmbientEdgeGlowController } from './ui/ambientEdgeGlow';
import { HitFeedbackController } from './ui/hitFeedbackController';
import { LobbyController } from './ui/lobbyController';
import { XrayDebugOverlay } from './ui/xrayDebugOverlay';
import { ZmifIdentityEngine, type ZmifAssignment } from './zmif/zmifEngine';

type ReticleVisualState = 'neutral' | 'lock' | 'head' | 'cover' | 'shield' | 'dead';
type TacticalToastTone = 'neutral' | 'shield' | 'cover' | 'warn' | 'hype' | 'muted';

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

const FULL_CROP: NormalizedRect = { x: 0, y: 0, w: 1, h: 1 };
const ZERO_EMB_64 = new Int8Array(64);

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

/**
 * Computes the screen-space rectangle corresponding to the active Visible-Viewport Crop (`cropUv`)
 * processed by YOLO so reticle UV <-> CV mask UV stays pixel-exact even on cropped portrait streams.
 */
export function computeCvScreenRect(
  viewW: number,
  viewH: number,
  srcW: number,
  srcH: number,
  cropUv: NormalizedRect,
): { x: number; y: number; w: number; h: number } {
  const vr = computeCoverRect(viewW, viewH, srcW, srcH);
  return {
    x: vr.x + cropUv.x * vr.w,
    y: vr.y + cropUv.y * vr.h,
    w: Math.max(1, cropUv.w * vr.w),
    h: Math.max(1, cropUv.h * vr.h),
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
  private tacticalToastEl = document.getElementById('tactical-toast') as HTMLElement | null;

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
  private pvpScoreCoreEl = document.getElementById('pvp-score-core') as HTMLElement | null;
  private pvpMyScoreEl = document.getElementById('pvp-my-score') as HTMLElement;
  private pvpOppScoreEl = document.getElementById('pvp-opp-score') as HTMLElement;
  private pvpLinkDotEl = document.getElementById('pvp-link-dot') as HTMLElement;
  private myHpFillEl = document.getElementById('my-hp-fill') as HTMLElement;
  private myHpTrailEl = document.getElementById('my-hp-trail') as HTMLElement;
  private myHpTextEl = document.getElementById('pvp-my-hp-text') as HTMLElement;
  private oppHpFillEl = document.getElementById('opp-hp-fill') as HTMLElement;
  private oppHpTrailEl = document.getElementById('opp-hp-trail') as HTMLElement;
  private oppHpTextEl = document.getElementById('pvp-opp-hp-text') as HTMLElement;

  // Cinematic Wasted / Mission Passed / Defeat overlay + 3-cell stats strip
  private pvpStateOverlayEl = document.getElementById('pvp-state-overlay') as HTMLElement;
  private pvpStateKickerEl = document.getElementById('pvp-state-kicker') as HTMLElement;
  private pvpStateTitleEl = document.getElementById('pvp-state-title') as HTMLElement;
  private pvpStateCountdownEl = document.getElementById('pvp-state-countdown') as HTMLElement;
  private pvpRespawnBarWrapEl = document.getElementById('pvp-respawn-bar-wrap') as HTMLElement;
  private pvpRespawnBarEl = document.getElementById('pvp-respawn-bar') as HTMLElement;
  private pvpStateDetailEl = document.getElementById('pvp-state-detail') as HTMLElement;
  private pvpMatchStatsEl = document.getElementById('pvp-match-stats') as HTMLElement | null;
  private statAccuracyEl = document.getElementById('stat-accuracy') as HTMLElement | null;
  private statHeadshotsEl = document.getElementById('stat-headshots') as HTMLElement | null;
  private statPingEl = document.getElementById('stat-ping') as HTMLElement | null;
  private pvpStateActionsEl = document.getElementById('pvp-state-actions') as HTMLElement;
  private btnPvpRematchEl = document.getElementById('btn-pvp-rematch') as HTMLButtonElement;

  // Bottom controls
  private ammoBoxEl = document.getElementById('ammo-box') as HTMLElement;
  private ammoCountEl = document.getElementById('ammo-count') as HTMLElement;
  private ammoMaxEl = document.getElementById('ammo-max') as HTMLElement;

  // Core CV, Pistol Rig, AAA Hit Feedback, X-Ray Debug, Audio, IMU & WebRTC subsystems
  private weaponScene: Fake3DWeaponRig;
  private edgeGlow: AmbientEdgeGlowController;
  private hitFeedback: HitFeedbackController;
  private xrayOverlay: XrayDebugOverlay;
  private yoloEngine = new YoloWebGpuEngine();
  private tracker = new EgoCompensatedTracker();
  private sceneGuard = new SceneCoherencyGuard();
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
  private activeCropUv: NormalizedRect = { ...FULL_CROP };
  private lastCvCaptureTsMs = 0;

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
  private shotsFired = 0;
  private headshotsCount = 0;
  private currentKillStreak = 0;
  private rttSumMs = 0;
  private rttSamples = 0;
  private lastShotReason = '--';
  private recoilClearTimer = 0;
  private dmgVignetteTimer = 0;
  private toastClearTimer = 0;
  private lastHeadLockTickMs = 0;
  private lastReticleVisual: ReticleVisualState = 'neutral';
  private visualQaPreviewMode: string | null = null;
  private lastDamagePopLocalMs = 0;
  private seenHitConfirmKeys = new Set<string>();
  private seenHitConfirmOrder: string[] = [];

  // 1v1 PvP & Solo Practice Synchronized State
  private roomActive = false;
  private soloPracticeMode = false;
  private localCallsign = 'ALPHA';
  private hudState: PvpHudSyncState = createInitialPvpHudState();
  private prevRenderedLocalHp = 100;
  private prevRenderedOppHp = 100;
  private respawnAtLocalMs = 0;
  private oppRespawnEndLocalMs = 0;
  private oppInvulnEndLocalMs = 0;
  private respawnDurationMs = 4000;
  private lastRespawnUiSec = -1;
  private lastOppRespawnUiSec = -1;
  private peerCallsigns = new Map<number, string>();
  private zmifAssignments = new Map<number, ZmifAssignment>();
  private telemetrySeq = 1;
  private shotSeq = 1;
  private lastTelemetryTxMs = 0;
  private lastStateSyncTxMs = 0;
  private lastReidTxMs = 0;
  private lastNetStats: NetworkStatsSnapshot | null = null;
  private stepWinScratch = new Uint16Array(8);
  private reidHashZero = new Uint8Array(8);

  // Reticle screen coordinates & X-Ray 5-tap sequence
  private reticleScreenX = window.innerWidth * 0.5;
  private reticleScreenY = window.innerHeight * 0.5;
  private scoreTapTimestamps: number[] = [];

  // Loop metrics
  private lastFrameMs = 0;
  private lastCvDispatchMs = 0;
  private lastCvFinishMs = 0;
  private lastCvLatencyMs = 0;
  private cvHzEma = 0;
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
  private readonly debugUrlFlag = new URLSearchParams(window.location.search).get('debug') === '1';
  private qaShotCursor = 0;
  private safeMode = false;
  private loopRunning = false;
  private videoResumeArmed = false;

  constructor() {
    this.initCrashWatchdog();
    this.registerServiceWorker();
    this.configureVideoElement();
    this.weaponScene = new Fake3DWeaponRig(this.weaponStageEl);
    this.edgeGlow = new AmbientEdgeGlowController();
    this.hitFeedback = new HitFeedbackController();
    this.xrayOverlay = new XrayDebugOverlay();
    this.weaponStageEl.classList.add('hidden');
    this.updateAmmoHud();
    this.transport = this.createTransport();
    this.lobby = new LobbyController({
      onCreateRoom: async (callsign) => {
        this.soloPracticeMode = false;
        this.localCallsign = callsign;
        await this.startCoreFromGesture();
        try {
          await this.transport.createRoom(callsign, 2);
        } catch (err) {
          this.lobby.setStatus(`Errore: ${err instanceof Error ? err.message : String(err)}`);
        }
      },
      onJoinRoom: async (roomCode, callsign) => {
        this.soloPracticeMode = false;
        this.localCallsign = callsign;
        await this.startCoreFromGesture();
        try {
          await this.transport.joinRoom(roomCode, callsign);
        } catch (err) {
          this.lobby.setStatus(`Errore: ${err instanceof Error ? err.message : String(err)}`);
        }
      },
      onStartSoloPractice: async (callsign) => {
        this.localCallsign = callsign;
        await this.enterSoloPracticeArena();
      },
      onEnterArena: () => {
        void this.startCoreFromGesture().then(() => this.enterArenaWhenReady());
      },
      onCancelRoom: () => {
        this.leavePvpRoom();
      },
      onCloseLobby: () => {
        if (this.roomActive || this.soloPracticeMode) {
          this.setArenaVisible(true);
          void this.safePlayVideo();
        }
      },
    });

    this.detectIosNonSafariWarning();
    this.installViewportZoomLock();
    this.bindEvents();
    this.handleResize();

    if (this.debugUrlFlag) {
      this.xrayOverlay.setEnabled(true);
    }

    if (this.qaSandboxMode) {
      this.getDiagnosticsHandle().enterVisualQaArena();
      const preview = new URLSearchParams(window.location.search).get('preview');
      if (this.debugUrlFlag) {
        this.injectVisualQaDebugTarget();
      }
      if (preview) {
        this.applyVisualQaPreview(preview);
      }
    } else {
      const inviteRoom = this.lobby.getInviteRoomFromUrl();
      this.lobby.open(inviteRoom);
    }
  }

  private registerServiceWorker(): void {
    if (typeof navigator === 'undefined' || !('serviceWorker' in navigator)) return;
    if (window.location.protocol !== 'https:' && window.location.hostname !== 'localhost') return;
    window.addEventListener('load', () => {
      void navigator.serviceWorker.register('/sw.js').catch(() => {
        // Silent ignore when running under self-signed dev cert or restricted context
      });
    });
  }

  private resetCombatStats(): void {
    this.hitCount = 0;
    this.blockedCount = 0;
    this.shotsFired = 0;
    this.headshotsCount = 0;
    this.currentKillStreak = 0;
    this.rttSumMs = 0;
    this.rttSamples = 0;
    this.oppRespawnEndLocalMs = 0;
    this.oppInvulnEndLocalMs = 0;
    this.lastOppRespawnUiSec = -1;
    this.lastDamagePopLocalMs = 0;
    this.seenHitConfirmKeys.clear();
    this.seenHitConfirmOrder = [];
  }

  private showTacticalToast(
    text: string,
    tone: TacticalToastTone = 'neutral',
    durationMs = 850,
  ): void {
    if (!this.tacticalToastEl) return;
    window.clearTimeout(this.toastClearTimer);
    this.tacticalToastEl.className = `tactical-toast toast--${tone} is-visible`;
    this.tacticalToastEl.textContent = text;
    this.toastClearTimer = window.setTimeout(() => {
      this.tacticalToastEl?.classList.remove('is-visible');
    }, durationMs);
  }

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

  private isInPlayableSession(): boolean {
    return this.roomActive || this.soloPracticeMode;
  }

  private setArenaVisible(visible: boolean): void {
    const show = visible && this.isInPlayableSession();
    this.weaponStageEl.classList.toggle('hidden', !show);
    this.hudTopEl.classList.toggle('hidden', !show);
    this.hudBottomEl.classList.toggle('hidden', !show);
    this.reticleEl.classList.toggle('hidden', !show);
    this.edgeGlow.setEnabled(show);
    if (!show) {
      this.dmgLowHpEl.classList.remove('active');
      this.hitFeedback.clear();
      this.tacticalToastEl?.classList.remove('is-visible');
    } else {
      this.handleResize();
      this.dmgLowHpEl.classList.toggle(
        'active',
        !this.soloPracticeMode && this.hudState.localHp > 0 && this.hudState.localHp <= 30,
      );
    }
  }

  private async enterSoloPracticeArena(): Promise<void> {
    this.visualQaPreviewMode = null;
    this.transport.disconnect();
    this.roomActive = false;
    this.soloPracticeMode = true;
    this.resetCombatStats();
    this.hudState = createInitialPvpHudState();
    this.prevRenderedLocalHp = 100;
    this.prevRenderedOppHp = 100;
    this.ammo = LOADOUT_SPECS[this.loadout].maxAmmo;
    this.updateAmmoHud();
    this.pvpMyNameEl.textContent = this.localCallsign;
    this.pvpOppNameEl.textContent = 'SOLO AI';
    this.pvpLinkDotEl.classList.remove('is-offline');
    this.pvpLinkDotEl.classList.add('is-live');
    this.pvpStateOverlayEl.classList.add('hidden');
    this.updatePvpScoreAndHpHud(true);

    await this.startCoreFromGesture();
    if (!this.soloPracticeMode) return;

    if (!this.onnxInitialized) {
      this.lobby.setStatus('Caricamento AI YOLO26n-seg per allenamento...');
      await Promise.race([
        this.ensureOnnxInitialized(),
        new Promise<void>((resolve) => window.setTimeout(resolve, 12000)),
      ]);
    }
    if (!this.soloPracticeMode) return;

    this.lobby.close();
    this.markArenaActive(true);
    this.setArenaVisible(true);
    this.reticleEl.classList.toggle('reticle--warming', !this.onnxInitialized);
    this.showTacticalToast('ARENA ALLENAMENTO SOLO', 'shield', 1400);
    void this.safePlayVideo();
  }

  private leaveSoloPractice(): void {
    this.visualQaPreviewMode = null;
    this.soloPracticeMode = false;
    this.markArenaActive(false);
    this.setArenaVisible(false);
    this.pvpLinkDotEl.classList.remove('is-live', 'is-offline');
    this.lobby.showEntryPanel();
    this.lobby.setStatus('');
  }

  private createTransport(): WebRtcMeshTransport {
    return new WebRtcMeshTransport({
      onRoomJoined: ({ roomCode, localPeerId, role, peers }) => {
        this.visualQaPreviewMode = null;
        this.soloPracticeMode = false;
        this.roomActive = true;
        this.resetCombatStats();
        this.hudState = createInitialPvpHudState();
        this.prevRenderedLocalHp = 100;
        this.prevRenderedOppHp = 100;
        this.respawnAtLocalMs = 0;
        this.zmif.reset();
        this.zmifAssignments.clear();
        this.peerCallsigns.clear();
        this.pvpStateOverlayEl.classList.add('hidden');
        this.pvpStateOverlayEl.classList.remove('state-victory', 'state-defeat');
        this.pvpMatchStatsEl?.classList.add('hidden');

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
        this.hudState = { ...this.hudState, oppHp: 100, oppAlive: true, oppRespawnLeftMs: 0, oppInvulnLeftMs: 0 };
        this.updatePvpScoreAndHpHud(true);
        this.lobby.updateRoster(this.localCallsign, peer.callsign, false);
        this.lobby.setStatus(`${peer.callsign} entrato! Apertura duello WebRTC P2P...`);
      },

      onPeerConnected: (peerId) => {
        const name = this.peerCallsigns.get(peerId) ?? `P${peerId}`;
        this.zmif.registerPeer(peerId, name);
        if (this.transport.isHost()) {
          this.matchAuthority.registerPlayer(peerId, name, performance.now());
          this.broadcastHostStateSyncNow(performance.now());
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
          this.showTacticalToast('CONNESSIONE RIPRISTINATA', 'shield', 1100);
          void this.enterArenaWhenReady();
        }
      },

      onPeerReconnecting: () => {
        this.pvpLinkDotEl.classList.remove('is-live');
        this.showTacticalToast('RICONNESSIONE P2P...', 'warn', 2400);
      },

      onPeerDisconnected: (peerId) => {
        const name = this.peerCallsigns.get(peerId) ?? `P${peerId}`;
        this.pvpLinkDotEl.classList.remove('is-live');
        this.pvpLinkDotEl.classList.add('is-offline');
        this.lastShotReason = `${name} disconnesso`;
        this.showTacticalToast('RICONNESSIONE P2P...', 'warn', 2200);
      },

      onPeerLeft: (peerId) => {
        this.zmif.removePeer(peerId);
        this.matchAuthority.removePlayer(peerId);
        this.peerCallsigns.delete(peerId);
        this.pvpOppNameEl.textContent = 'ATTESA';
        this.pvpLinkDotEl.classList.remove('is-live', 'is-offline');
        this.hudState = { ...this.hudState, oppHp: 100, oppAlive: true, oppRespawnLeftMs: 0, oppInvulnLeftMs: 0 };
        this.updatePvpScoreAndHpHud(true);
        this.lobby.updateRoster(this.localCallsign, null, false);
      },

      onTelemetry: (pkt) => {
        const localNow = performance.now();
        this.zmif.ingestPeerTelemetry(pkt, localNow);
        if ((pkt.postureFlags & POSTURE_FLAG_FIRING) !== 0 && pkt.peerId !== this.transport.getLocalPeerId()) {
          // Opponent fired -> immediately clear client-side spawn shield prediction!
          this.oppInvulnEndLocalMs = 0;
        }
        if (this.transport.isHost()) {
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
        this.zmif.recordPeerShotAction(pkt.shooterId, pkt.shotSeq, localNow);

        // Shoot-to-Break on receiver: opponent firing immediately drops their spawn shield visually!
        if (pkt.shooterId !== this.transport.getLocalPeerId()) {
          this.oppInvulnEndLocalMs = 0;
        }

        if (this.transport.isHost()) {
          // Shoot-to-Break on Host even if Guest missed or hit cover!
          this.matchAuthority.breakSpawnProtection(pkt.shooterId);

          if (pkt.cand1Id > 0) {
            const outcome = this.matchAuthority.processShotEvent(pkt, localNow);
            if (outcome.duplicate || !outcome.confirmPacket) return;

            this.transport.sendHitConfirm(outcome.confirmPacket);
            this.handleHitConfirmPacket({
              type: PKT_TYPE_HIT_CONFIRM,
              ...outcome.confirmPacket,
            });
            if ((outcome.confirmPacket.matchFlags & (HIT_FLAG_ELIMINATED | HIT_FLAG_MATCH_OVER)) !== 0) {
              this.broadcastHostStateSyncNow(localNow);
            }
          } else {
            // Keep Guest magazine in exact sync on Host for MISS/COVER shots too
            this.matchAuthority.recordNonHitShot(pkt.shooterId, pkt.weaponId, pkt.shotSeq, localNow);
          }
        }
      },

      onHitConfirm: (pkt) => {
        this.handleHitConfirmPacket(pkt);
      },

      onStateSync: (pkt) => {
        this.handleStateSyncPacket(pkt);
      },

      onReIdSignature: (pkt) => {
        this.zmif.ingestReIdSignature(pkt);
      },

      onStats: (stats) => {
        this.lastNetStats = stats;
        if (stats.rttMs > 0 && stats.rttMs < 2000) {
          this.rttSumMs += stats.rttMs;
          this.rttSamples++;
        }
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

  private broadcastHostStateSyncNow(nowMs: number): void {
    if (!this.roomActive || !this.transport.isHost()) return;
    const syncPkt = this.matchAuthority.buildStateSyncPacket(this.transport.getLocalPeerId(), nowMs);
    if (syncPkt) {
      this.transport.broadcastStateSync(syncPkt, true);
      this.lastStateSyncTxMs = nowMs;
    }
  }

  private handleStateSyncPacket(pkt: StateSyncPacket): void {
    if (!this.roomActive) return;
    const now = performance.now();
    const localId = this.transport.getLocalPeerId();

    // Proactive drift detection: if Guest clock drifted > 280 ms from Host heartbeat, trigger 4-ping resync!
    if (!this.transport.isHost() && this.transport.getClockSync().isSynced()) {
      const estHostNow = this.transport.getSyncedNowMs();
      if (Math.abs(estHostNow - pkt.serverTs) > 280) {
        this.transport.triggerClockResyncBurst();
      }
    }

    const prevLocalAlive = this.hudState.localAlive;
    const prevOppAlive = this.hudState.oppAlive;
    const prevOppHp = this.hudState.oppHp;
    const prevMatchOver = this.hudState.matchOver;

    this.hudState = applyStateSyncToHudState(this.hudState, pkt, localId);

    // Safety net: if opponent HP dropped via StateSync (e.g. PKT_HIT_CONFIRM delayed during brief ICE hiccup)
    // and we fired recently without already rendering a damage popup, synthesize the exact delta damage popup!
    const syncedOppDmg = prevOppAlive && prevOppHp > this.hudState.oppHp ? prevOppHp - this.hudState.oppHp : 0;
    if (
      syncedOppDmg > 0 &&
      now - this.lastShotMs <= 1100 &&
      now - this.lastDamagePopLocalMs > 420
    ) {
      const inferredZone: HitZone =
        syncedOppDmg >= 48 ? 'HEAD' : syncedOppDmg <= 20 ? 'LIMB' : 'TORSO';
      const inferredElim = !this.hudState.oppAlive;
      this.lastDamagePopLocalMs = now;
      this.audio.playHitFeedback(inferredZone, inferredElim);
      this.edgeGlow.triggerShotPulse(inferredZone, false, inferredElim || inferredZone === 'HEAD' ? 270 : 195);
      this.hitFeedback.triggerHit({
        damage: syncedOppDmg,
        zone: inferredZone,
        isElim: inferredElim,
      });
    }

    this.oppRespawnEndLocalMs =
      !this.hudState.oppAlive && this.hudState.oppRespawnLeftMs > 0
        ? now + this.hudState.oppRespawnLeftMs
        : 0;
    this.oppInvulnEndLocalMs =
      this.hudState.oppAlive && this.hudState.oppInvulnLeftMs > 0
        ? now + this.hudState.oppInvulnLeftMs
        : 0;

    if (!this.hudState.localAlive && this.hudState.localRespawnLeftMs > 0) {
      this.respawnAtLocalMs = now + this.hudState.localRespawnLeftMs;
    } else if (this.hudState.localAlive) {
      this.respawnAtLocalMs = 0;
    }

    // Recover cleanly if a respawn packet was ever missed!
    if (!prevLocalAlive && this.hudState.localAlive && !this.hudState.matchOver) {
      this.ammo = getWeaponSpecByLoadout(this.loadout).maxAmmo;
      this.updateAmmoHud();
      this.pvpStateOverlayEl.classList.add('hidden');
      this.dmgLowHpEl.classList.remove('active');
      this.audio.playRespawnReady();
    }

    if (!prevOppAlive && this.hudState.oppAlive) {
      const oppId = localId === pkt.hostPeerId ? pkt.guestPeerId : pkt.hostPeerId;
      if (oppId > 0) this.zmif.notifyPeerRespawned(oppId);
    }

    if (!prevMatchOver && this.hudState.matchOver) {
      this.showMatchOverOverlay(pkt.winnerPeerId === localId);
    }

    this.updatePvpScoreAndHpHud();
  }

  private detectIosNonSafariWarning(): void {
    const ua = navigator.userAgent;
    const isIos = /iPhone|iPad|iPod/i.test(ua);
    const isCriOSOrFxiOS = /CriOS|FxiOS|EdgiOS|Instagram|FBAN|FBAV/i.test(ua);
    if (isIos && isCriOSOrFxiOS) {
      document.getElementById('ios-wkwebview-warn')?.classList.remove('hidden');
    }
  }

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
          Boolean(target?.closest('#btn-fire')) || !target?.closest('button, input, label, #pvp-score-core');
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
    window.visualViewport?.addEventListener('resize', () => this.handleResize());
    window.addEventListener('orientationchange', () => setTimeout(() => this.handleResize(), 120));

    // Discrete top micro button: Lobby / Exit
    document.getElementById('btn-exit-lobby')?.addEventListener('click', (e) => {
      e.stopPropagation();
      if (this.soloPracticeMode) {
        this.leaveSoloPractice();
        this.lobby.open();
      } else {
        this.setArenaVisible(false);
        this.lobby.open();
      }
    });

    // 5 rapid taps on the center scoreboard toggles the opt-in X-Ray Field Diagnostic HUD
    this.pvpScoreCoreEl?.addEventListener('pointerdown', (e) => {
      e.stopPropagation();
      const now = performance.now();
      this.scoreTapTimestamps.push(now);
      this.scoreTapTimestamps = this.scoreTapTimestamps.filter((t) => now - t <= 2200);
      if (this.scoreTapTimestamps.length >= 5) {
        this.scoreTapTimestamps = [];
        const on = this.xrayOverlay.toggle();
        this.showTacticalToast(on ? 'X-RAY DEBUG ATTIVO' : 'X-RAY DEBUG SPENTO', 'shield', 1000);
      }
    });

    // Match-over Rematch & Return to Lobby buttons
    this.btnPvpRematchEl?.addEventListener('click', () => {
      if (!this.transport.isHost()) return;
      const now = performance.now();
      const resetPkt = this.matchAuthority.resetMatch(now);
      this.transport.sendHitConfirm(resetPkt);
      this.handleHitConfirmPacket({ type: PKT_TYPE_HIT_CONFIRM, ...resetPkt });
      this.broadcastHostStateSyncNow(now);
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
      if (!this.started || !this.isInPlayableSession() || this.lobby.isOpen()) return;
      const target = e.target as HTMLElement;
      if (target.closest('button, input, label, .hud-top, .hud-bottom, .lobby-overlay, .pvp-state-overlay')) {
        return;
      }
      this.fireShot();
    });

    // Auto-resume rear camera + trigger instant ClockSync resync burst on mobile OS return from background!
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible') {
        if (this.roomActive && !this.transport.isHost()) {
          this.transport.triggerClockResyncBurst();
        }
        if (
          this.started &&
          (!this.mediaStream || this.mediaStream.getVideoTracks().every((t) => t.readyState !== 'live'))
        ) {
          void this.startCameraStream();
        }
      }
    });

    // Desktop keyboard controls
    window.addEventListener('keydown', (e) => {
      if (!this.started || !this.isInPlayableSession() || this.lobby.isOpen()) return;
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
    this.soloPracticeMode = false;
    this.resetCombatStats();
    this.hudState = createInitialPvpHudState();
    this.prevRenderedLocalHp = 100;
    this.prevRenderedOppHp = 100;
    this.respawnAtLocalMs = 0;

    this.markArenaActive(false);
    this.setArenaVisible(false);
    this.pvpStateOverlayEl.classList.add('hidden');
    this.pvpStateOverlayEl.classList.remove('state-victory', 'state-defeat');
    this.pvpMatchStatsEl?.classList.add('hidden');
    this.pvpLinkDotEl.classList.remove('is-live', 'is-offline');
    this.dmgLowHpEl.classList.remove('active');
    this.updatePvpScoreAndHpHud(true);
    this.lobby.showEntryPanel();
  }

  private handleResize(): void {
    const w = Math.round(window.visualViewport?.width ?? window.innerWidth);
    const h = Math.round(window.visualViewport?.height ?? window.innerHeight);
    this.weaponScene.resize();
    this.xrayOverlay.resize();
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

    this.markArenaActive(true);
    // CRITICAL iOS SAFARI ORDER: invoke DeviceMotionEvent.requestPermission() FIRST synchronously
    // inside the user gesture stack BEFORE getUserMedia consumes transient activation!
    const imuPromise = this.imu.requestPermissionsAndStart().catch(() => ({
      imuGranted: false,
      wakeLockActive: false,
    }));
    const camPromise = this.startCameraStream();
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
        this.sceneGuard.reset();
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

    const isPortraitViewport = window.innerHeight > window.innerWidth;
    let stream: MediaStream | null = null;
    try {
      // Portrait-friendly constraints on smartphones prevent wasting 69% of YOLO pixels on off-screen sides!
      const videoConstraints: MediaTrackConstraints = this.isMobile
        ? isPortraitViewport
          ? {
              facingMode: { ideal: 'environment' },
              aspectRatio: { ideal: window.innerHeight / Math.max(1, window.innerWidth) },
              width: { ideal: 720, max: 1080 },
              height: { ideal: 960, max: 1280 },
              frameRate: { ideal: 30, max: 30 },
            }
          : {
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

  private getCurrentCvRect(): {
    x: number;
    y: number;
    w: number;
    h: number;
    srcW: number;
    srcH: number;
    cvAspect: number;
  } {
    const rawW = this.videoEl.videoWidth || (window.innerHeight > window.innerWidth ? 720 : 1280);
    const rawH = this.videoEl.videoHeight || (window.innerHeight > window.innerWidth ? 1280 : 720);
    const rect = computeCvScreenRect(window.innerWidth, window.innerHeight, rawW, rawH, this.activeCropUv);
    const cropSrcW = Math.max(32, Math.round(rawW * this.activeCropUv.w));
    const cropSrcH = Math.max(32, Math.round(rawH * this.activeCropUv.h));
    return {
      ...rect,
      srcW: cropSrcW,
      srcH: cropSrcH,
      cvAspect: rect.w / Math.max(1, rect.h),
    };
  }

  private getReticleCvUV(): [number, number] {
    const cr = this.getCurrentCvRect();
    const u = (this.reticleScreenX - cr.x) / Math.max(1, cr.w);
    const v = (this.reticleScreenY - cr.y) / Math.max(1, cr.h);
    return [Math.max(0, Math.min(1, u)), Math.max(0, Math.min(1, v))];
  }

  private getReticleNdc(): [number, number] {
    const ndcX = (this.reticleScreenX / Math.max(1, window.innerWidth)) * 2 - 1;
    const ndcY = -((this.reticleScreenY / Math.max(1, window.innerHeight)) * 2 - 1);
    return [ndcX, ndcY];
  }

  private fireShot(): void {
    if (!this.isInPlayableSession() || (!this.soloPracticeMode && (!this.hudState.localAlive || this.hudState.matchOver))) {
      return;
    }

    const now = performance.now();
    this.imu.retryPermissionFromGesture();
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
    this.shotsFired++;
    const reticleUV = this.getReticleCvUV();
    const cr = this.getCurrentCvRect();
    const imuSample = this.imu.getSample();

    // Opt-in `?qa=1` sandbox preview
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
        this.showTacticalToast('COPERTURA', 'cover');
      } else {
        this.hitFeedback.triggerHit({ damage: dmg, zone, isElim });
        if (zone === 'HEAD') this.showTacticalToast('TESTA!', 'hype', 650);
      }
      if (this.ammo === 0) this.triggerReload();
      return;
    }

    // Live 24x24 video scene-coherency guard (instantaneous < 16 ms empty-wall rejection even if gyro is off!)
    const sceneCheck = this.sceneGuard.checkLive(
      this.videoEl,
      this.activeCropUv,
      now,
      this.imu.isSensorActive(),
      true,
    );
    const evalTargets = sceneCheck.coherent ? this.targets : [];

    const evalRes = evaluateShotOnReticle({
      reticleUV,
      targets: evalTargets,
      nowMs: now,
      aspect: cr.cvAspect,
      imu: imuSample,
      frameWidthPx: cr.w,
      frameHeightPx: cr.h,
      baseDamage: spec.damage,
      getGyroDelta: (fromTs, toTs) => this.imu.integrateGyroBetween(fromTs, toTs),
    });

    this.weaponScene.triggerFire(evalRes.hitZone, this.getReticleNdc());
    this.audio.playFire(this.loadout);
    this.traceRecorder.recordShot(this.loadout, evalRes);
    this.triggerReticleRecoil();

    // Solo Practice OR waiting in room before opponent connects -> local live CV practice feedback!
    if (this.soloPracticeMode || this.transport.getConnectedPeerIds().length === 0) {
      this.audio.playHitFeedback(evalRes.hitZone, false);
      this.edgeGlow.triggerShotPulse(evalRes.hitZone, false);
      if (evalRes.hit) {
        this.hitCount++;
        if (evalRes.hitZone === 'HEAD') {
          this.headshotsCount++;
          this.showTacticalToast(`TESTA -${evalRes.damage}`, 'hype', 750);
        }
        this.lastDamagePopLocalMs = now;
        this.hitFeedback.triggerHit({
          damage: evalRes.damage,
          zone: evalRes.hitZone,
          isElim: false,
        });
        if (this.soloPracticeMode) {
          this.hudState = {
            ...this.hudState,
            myScore: this.hitCount,
            oppHp: Math.max(0, this.hudState.oppHp - evalRes.damage) || 100,
          };
          this.updatePvpScoreAndHpHud();
        }
      } else if (evalRes.hitZone === 'COVER_BLOCKED') {
        this.blockedCount++;
        this.hitFeedback.triggerCoverBlocked();
        this.showTacticalToast('COPERTURA', 'cover');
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

    // Shoot-to-Break on Host for own local shots even if MISS/COVER
    if (this.transport.isHost()) {
      this.matchAuthority.breakSpawnProtection(this.transport.getLocalPeerId());
    }

    // 1. Cover blocked (true physical cover occlusion) -> clear amber feedback, never damages opponent
    if (evalRes.hitZone === 'COVER_BLOCKED') {
      if (this.transport.isHost()) {
        this.matchAuthority.recordNonHitShot(this.transport.getLocalPeerId(), weaponId, seq, now);
      }
      this.blockedCount++;
      this.audio.playHitFeedback('COVER_BLOCKED');
      this.edgeGlow.triggerShotPulse('COVER_BLOCKED', false);
      this.hitFeedback.triggerCoverBlocked();
      this.showTacticalToast('COPERTURA', 'cover');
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

    // 2. Hit person silhouette -> check opponent state first for crystal-clear tactical feedback!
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
          this.showTacticalToast('PASSANTE', 'muted');
          this.lastShotReason = idEval.reason;
          if (this.loadout !== 'hands' && this.ammo === 0) this.triggerReload();
          return;
        }

        if (idEval.decision === 'RETROACTIVE_PENDING') {
          this.edgeGlow.triggerShotPulse('MISS', false, 120);
          this.showTacticalToast('VERIFICA COLPO...', 'muted', 650);
          this.lastShotReason = idEval.reason;
          if (this.loadout !== 'hands' && this.ammo === 0) this.triggerReload();
          return;
        }

        if (idEval.decision === 'IMMEDIATE_LOCK' && idEval.victimPeerId !== null) {
          // If we already know opponent is dead in respawn, tell user cleanly without mysterious silence
          if (!this.hudState.oppAlive) {
            this.showTacticalToast('AVVERSARIO IN RESPAWN', 'muted');
            this.lastShotReason = 'Avversario in respawn';
          } else if (this.oppInvulnEndLocalMs > now) {
            this.audio.playShieldDeflect();
            this.showTacticalToast('SCUDO SPAWN', 'shield');
            this.lastShotReason = 'Scudo spawn attivo';
          } else if (!this.transport.isHost()) {
            // Sub-16ms Optimistic Micro-Prediction on Guest (upgraded on Host PKT_HIT_CONFIRM in ~15-40ms!)
            this.hitFeedback.triggerOptimisticHit(evalRes.hitZone);
          }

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
            reidHash8: lab6ToReidHash8(target.clothingLab6),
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

    // 3. Open-space MISS -> clean subtle pulse + action sync packet
    if (this.transport.isHost()) {
      this.matchAuthority.recordNonHitShot(this.transport.getLocalPeerId(), weaponId, seq, now);
    }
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
    reidHash8?: Uint8Array;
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
      reidHash8: params.reidHash8 ?? this.reidHashZero,
      frameHash,
      shooterYawRateDegPerSec: params.shooterYawRateDegPerSec,
      depthConfX1000: 850,
      occlFlags: params.occlFlags,
    };
  }

  private dispatchAuthoritativeShot(shotPkt: Omit<ShotEventPacket, 'type'>): void {
    this.transport.sendShotEventDual(shotPkt);

    if (this.transport.isHost()) {
      const now = performance.now();
      const outcome = this.matchAuthority.processShotEvent(
        { type: PKT_TYPE_SHOT_EVENT, ...shotPkt },
        now,
      );
      if (!outcome.duplicate && outcome.confirmPacket) {
        this.transport.sendHitConfirm(outcome.confirmPacket);
        this.handleHitConfirmPacket({
          type: PKT_TYPE_HIT_CONFIRM,
          ...outcome.confirmPacket,
        });
        if ((outcome.confirmPacket.matchFlags & (HIT_FLAG_ELIMINATED | HIT_FLAG_MATCH_OVER)) !== 0) {
          this.broadcastHostStateSyncNow(now);
        }
      }
    }
  }

  private rememberHitConfirmKey(key: string): boolean {
    if (this.seenHitConfirmKeys.has(key)) return true;
    this.seenHitConfirmKeys.add(key);
    this.seenHitConfirmOrder.push(key);
    if (this.seenHitConfirmOrder.length > 160) {
      const oldest = this.seenHitConfirmOrder.shift()!;
      this.seenHitConfirmKeys.delete(oldest);
    }
    return false;
  }

  private handleHitConfirmPacket(pkt: HitConfirmPacket): void {
    const localId = this.transport.getLocalPeerId();
    const now = performance.now();

    // Deduplicate Dual-Send PKT_HIT_CONFIRM (Unreliable + Reliable) for shot confirmations & lifecycle events
    const confirmDedupKey = `${pkt.shooterId}:${pkt.victimId}:${pkt.shotSeq}:${pkt.resMode}:${pkt.serverTs}`;
    if (this.rememberHitConfirmKey(confirmDedupKey)) {
      return;
    }

    // Immediate ClockSync resync trigger if Host detected mobile OS clock drift!
    if ((pkt.matchFlags & HIT_FLAG_RESYNC_CLOCK) !== 0 || pkt.resMode === RES_MODE_RESYNC_REQUIRED) {
      if (!this.transport.isHost()) {
        this.transport.triggerClockResyncBurst();
      }
    }

    if (pkt.resMode === RES_MODE_MATCH_RESET) {
      this.resetCombatStats();
      this.hudState = applyHitConfirmToHudState(this.hudState, pkt, localId);
      this.respawnAtLocalMs = 0;
      this.ammo = getWeaponSpecByLoadout(this.loadout).maxAmmo;
      this.updateAmmoHud();
      this.pvpStateOverlayEl.classList.add('hidden');
      this.pvpStateOverlayEl.classList.remove('state-victory', 'state-defeat');
      this.pvpMatchStatsEl?.classList.add('hidden');
      this.dmgLowHpEl.classList.remove('active');
      this.updatePvpScoreAndHpHud(true);
      this.audio.playRespawnReady();
      return;
    }

    if (pkt.resMode === RES_MODE_RESPAWN_SYNC) {
      const spawnInvulnMs = this.matchAuthority.getConfig().spawnInvulnMs;
      this.hudState = applyHitConfirmToHudState(this.hudState, pkt, localId, 100, this.respawnDurationMs, spawnInvulnMs);
      this.zmif.notifyPeerRespawned(pkt.victimId);
      if (pkt.victimId === localId) {
        this.respawnAtLocalMs = 0;
        this.ammo = getWeaponSpecByLoadout(this.loadout).maxAmmo;
        this.updateAmmoHud();
        this.pvpStateOverlayEl.classList.add('hidden');
        this.dmgLowHpEl.classList.remove('active');
        this.audio.playRespawnReady();
      } else {
        this.oppRespawnEndLocalMs = 0;
        this.oppInvulnEndLocalMs = now + spawnInvulnMs;
        this.lastOppRespawnUiSec = -1;
      }
      this.updatePvpScoreAndHpHud();
      return;
    }

    if (pkt.resMode === RES_MODE_REJECTED_SPAWN_SHIELD) {
      if (pkt.shooterId === localId) {
        this.hitFeedback.cancelOptimisticHit();
        this.audio.playShieldDeflect();
        this.showTacticalToast('SCUDO SPAWN', 'shield');
        this.lastShotReason = 'Host: Scudo spawn attivo';
      }
      return;
    }

    if (pkt.resMode === RES_MODE_REJECTED_VICTIM_DEAD) {
      if (pkt.shooterId === localId) {
        this.hitFeedback.cancelOptimisticHit();
        this.showTacticalToast('AVVERSARIO IN RESPAWN', 'muted');
        this.lastShotReason = 'Host: Avversario in respawn';
      }
      return;
    }

    if (
      pkt.resMode === RES_MODE_REJECTED_COVER ||
      pkt.resMode === RES_MODE_REJECTED_ANTICHEAT ||
      pkt.resMode === RES_MODE_RESYNC_REQUIRED
    ) {
      if (pkt.shooterId === localId) {
        this.hitFeedback.cancelOptimisticHit();
        this.lastShotReason =
          pkt.resMode === RES_MODE_REJECTED_COVER
            ? 'Host: Bloccato da copertura'
            : (pkt.matchFlags & HIT_FLAG_RESYNC_CLOCK) !== 0
              ? 'Sincronizzazione orologio...'
              : 'Host: Colpo rifiutato';
        this.edgeGlow.triggerShotPulse(
          pkt.resMode === RES_MODE_REJECTED_COVER ? 'COVER_BLOCKED' : 'MISS',
          false,
        );
        if (pkt.resMode === RES_MODE_REJECTED_COVER) {
          this.hitFeedback.triggerCoverBlocked();
          this.showTacticalToast('COPERTURA', 'cover');
        } else if ((pkt.matchFlags & HIT_FLAG_RESYNC_CLOCK) !== 0) {
          this.showTacticalToast('SYNC OROLOGIO...', 'warn', 700);
        }
      }
      return;
    }

    if (pkt.resMode !== RES_MODE_IMMEDIATE && pkt.resMode !== RES_MODE_RETROACTIVE) {
      return;
    }

    // Authoritatively sync both localHp & oppHp + scores
    this.hudState = applyHitConfirmToHudState(this.hudState, pkt, localId, 100, this.respawnDurationMs);

    const zone = ID_TO_HIT_ZONE[pkt.hitZoneId] ?? 'TORSO';
    const isElim = (pkt.matchFlags & HIT_FLAG_ELIMINATED) !== 0 || pkt.victimHp === 0;
    const isMatchOver = (pkt.matchFlags & HIT_FLAG_MATCH_OVER) !== 0;

    // 1. Local player is the SHOOTER
    if (pkt.shooterId === localId) {
      this.hitCount++;
      this.oppInvulnEndLocalMs = 0;
      this.lastDamagePopLocalMs = now;
      if (zone === 'HEAD') this.headshotsCount++;

      this.audio.playHitFeedback(zone, isElim);
      this.edgeGlow.triggerShotPulse(zone, false, isElim || zone === 'HEAD' ? 270 : 195);
      this.hitFeedback.triggerHit({
        damage: pkt.dmg,
        zone,
        isElim,
      });
      this.lastShotReason = `HOST OK: ${zone} -${pkt.dmg} HP (avv ${pkt.victimHp} HP)`;

      if (isElim) {
        this.currentKillStreak++;
        if (!isMatchOver) {
          this.oppRespawnEndLocalMs = now + this.respawnDurationMs;
          this.lastOppRespawnUiSec = -1;
        }
        if (this.currentKillStreak >= 4) {
          this.showTacticalToast(`UNSTOPPABLE! -${pkt.dmg}`, 'hype', 1200);
        } else if (this.currentKillStreak === 3) {
          this.showTacticalToast(`SERIE 3× • -${pkt.dmg}`, 'hype', 1100);
        } else if (this.currentKillStreak === 2) {
          this.showTacticalToast(`SERIE 2× • -${pkt.dmg}`, 'hype', 1000);
        } else if (zone === 'HEAD') {
          this.showTacticalToast(`TESTA • KO -${pkt.dmg}`, 'hype', 950);
        } else {
          this.showTacticalToast(`KO • -${pkt.dmg}`, 'hype', 850);
        }
      } else if (zone === 'HEAD') {
        this.showTacticalToast(`TESTA -${pkt.dmg}`, 'hype', 750);
      }

      if (isMatchOver) {
        this.showMatchOverOverlay(true);
      }
    }

    // 2. Local player is the VICTIM
    if (pkt.victimId === localId) {
      this.oppInvulnEndLocalMs = 0;
      const dirX = Math.sin((pkt.incomingAngleDeg * Math.PI) / 180);
      this.triggerDirectionalDamageVignette(pkt.incomingAngleDeg);
      this.audio.playDamageReceived(pkt.incomingAngleDeg, isElim);
      this.weaponScene.triggerDamageShake(zone === 'HEAD' || isElim ? 1.4 : 0.9, dirX);

      if (isMatchOver) {
        this.currentKillStreak = 0;
        this.showMatchOverOverlay(false);
      } else if (isElim) {
        this.currentKillStreak = 0;
        this.respawnDurationMs = this.matchAuthority.getConfig().respawnDelayMs;
        this.respawnAtLocalMs = now + this.respawnDurationMs;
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
        this.pvpMatchStatsEl?.classList.add('hidden');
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

    // Populate GTA VI 3-cell editorial stats bar
    const accuracyPct =
      this.shotsFired > 0 ? Math.min(100, Math.round((this.hitCount / this.shotsFired) * 100)) : 0;
    const avgPingMs =
      this.rttSamples > 0
        ? Math.round(this.rttSumMs / this.rttSamples)
        : Math.round(this.lastNetStats?.rttMs ?? 0);
    if (this.statAccuracyEl) this.statAccuracyEl.textContent = `${accuracyPct}%`;
    if (this.statHeadshotsEl) this.statHeadshotsEl.textContent = String(this.headshotsCount);
    if (this.statPingEl) this.statPingEl.textContent = avgPingMs > 0 ? `${avgPingMs} ms` : '-- ms';
    this.pvpMatchStatsEl?.classList.remove('hidden');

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
    deadLabel = 'KO',
  ): void {
    const ratio = Math.max(0, Math.min(1, hp / 100));
    const snapTrail = instant || hp >= prevHp;
    trailEl.classList.toggle('no-delay', snapTrail);
    fillEl.style.transform = `scaleX(${ratio.toFixed(3)})`;
    trailEl.style.transform = `scaleX(${ratio.toFixed(3)})`;

    fillEl.classList.remove('hp--high', 'hp--mid', 'hp--low');
    fillEl.classList.add(hp > 55 ? 'hp--high' : hp > 25 ? 'hp--mid' : 'hp--low');

    sideEl.classList.toggle('duel-side--ko', !alive);
    textEl.textContent = alive ? String(hp) : deadLabel;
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

    const oppDeadSec =
      !this.hudState.oppAlive && this.oppRespawnEndLocalMs > performance.now()
        ? Math.ceil((this.oppRespawnEndLocalMs - performance.now()) / 1000)
        : 0;
    const oppDeadLabel = oppDeadSec > 0 ? `RESPAWN ${oppDeadSec}s` : 'KO';

    this.updateSingleHpBar(
      this.oppHpFillEl,
      this.oppHpTrailEl,
      this.oppHpTextEl,
      this.hudOppSideEl,
      this.hudState.oppHp,
      this.prevRenderedOppHp,
      this.hudState.oppAlive,
      instantTrail,
      oppDeadLabel,
    );

    this.prevRenderedLocalHp = this.hudState.localHp;
    this.prevRenderedOppHp = this.hudState.oppHp;

    const showLowHp =
      this.roomActive &&
      !this.soloPracticeMode &&
      !this.lobby.isOpen() &&
      this.hudState.localHp > 0 &&
      this.hudState.localHp <= 30;
    this.dmgLowHpEl.classList.toggle('active', showLowHp);
  }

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

  private applyReticleVisualState(nextVisual: ReticleVisualState, nowMs: number): void {
    if (nextVisual === this.lastReticleVisual) return;
    // Subtle magnetic optical micro-tick on transition INTO head lock (250ms cooldown)
    if (
      nextVisual === 'head' &&
      (this.lastReticleVisual === 'neutral' || this.lastReticleVisual === 'lock') &&
      nowMs - this.lastHeadLockTickMs >= 250
    ) {
      this.lastHeadLockTickMs = nowMs;
      this.audio.playHeadLockTick();
    }
    this.reticleEl.classList.remove(
      'reticle--neutral',
      'reticle--lock',
      'reticle--head',
      'reticle--cover',
      'reticle--shield',
      'reticle--dead',
    );
    this.reticleEl.classList.add(`reticle--${nextVisual}`);
    this.lastReticleVisual = nextVisual;
  }

  private updateReticleAndEdgeGlow(nowMs: number): void {
    if (this.visualQaPreviewMode !== null) return;
    const isPvpConnected = !this.soloPracticeMode && this.transport.getConnectedPeerIds().length > 0;

    // Honest state-aware reticle when opponent is dead in respawn (NEVER lights up cyan/orange!)
    if (isPvpConnected && !this.hudState.oppAlive) {
      this.edgeGlow.setAimState('MISS', false);
      this.weaponScene.setAimLockHint('MISS', false);
      this.applyReticleVisualState('dead', nowMs);
      return;
    }

    if (this.targets.length === 0) {
      this.edgeGlow.setAimState('MISS', false);
      this.weaponScene.setAimLockHint('MISS', false);
      this.applyReticleVisualState('neutral', nowMs);
      return;
    }

    // Live scene-coherency check cancels stale reticle lock in 1 frame when panning off onto an empty wall!
    const sceneCheck = this.sceneGuard.checkLive(
      this.videoEl,
      this.activeCropUv,
      nowMs,
      this.imu.isSensorActive(),
      false,
    );
    if (!sceneCheck.coherent) {
      this.edgeGlow.setAimState('MISS', false);
      this.weaponScene.setAimLockHint('MISS', false);
      this.applyReticleVisualState('neutral', nowMs);
      return;
    }

    const reticleUV = this.getReticleCvUV();
    const cr = this.getCurrentCvRect();
    const preview = evaluateShotOnReticle({
      reticleUV,
      targets: this.targets,
      nowMs,
      aspect: cr.cvAspect,
      imu: this.imu.peekSample(),
      frameWidthPx: cr.w,
      frameHeightPx: cr.h,
      getGyroDelta: (fromTs, toTs) => this.imu.integrateGyroBetween(fromTs, toTs),
    });

    const zmifAssign =
      preview.targetTrackId !== null ? this.zmifAssignments.get(preview.targetTrackId) : undefined;
    const isBystander = isPvpConnected && zmifAssign?.status === 'BYSTANDER';

    // Ice-Blue Shield state when aiming at a respawned opponent still inside 1.2s spawn shield!
    const oppShieldActive = isPvpConnected && this.oppInvulnEndLocalMs > nowMs;
    if (oppShieldActive && preview.hit && !isBystander) {
      this.edgeGlow.setAimState('MISS', false);
      this.weaponScene.setAimLockHint('MISS', false);
      this.applyReticleVisualState('shield', nowMs);
      return;
    }

    this.edgeGlow.setAimState(preview.hitZone, isBystander);
    this.weaponScene.setAimLockHint(preview.hitZone, isBystander);

    let nextVisual: ReticleVisualState = 'neutral';
    if (!isBystander) {
      if (preview.hitZone === 'HEAD') nextVisual = 'head';
      else if (preview.hitZone === 'TORSO' || preview.hitZone === 'LIMB') nextVisual = 'lock';
      else if (preview.hitZone === 'COVER_BLOCKED') nextVisual = 'cover';
    }

    this.applyReticleVisualState(nextVisual, nowMs);
  }

  private runZmifAfterCvUpdate(
    imuSample: ReturnType<ImuController['getSample']>,
    aspect: number,
    nowMs: number,
  ): void {
    if (!this.roomActive) return;

    // Feed real-time mask-cropped CIE-Lab clothing descriptors to Z-MIF
    for (const track of this.targets) {
      if (track.clothingLab6 && track.clothingLab6.length >= 6) {
        this.zmif.setTrackAppearance(track.trackId, track.clothingLab6);
      }
    }

    const { assignments, resolvedRetroactive } = this.zmif.update(this.targets, imuSample, nowMs, aspect);
    this.zmifAssignments = assignments;

    // Auto-enroll friend's shirt/pants CIE-Lab colors once confidently locked (and share via PKT_REID_SIGNATURE!)
    if (nowMs - this.lastReidTxMs >= 3500 && this.hudState.oppAlive) {
      const peerIds = this.zmif.getActivePeerIds();
      for (const track of this.targets) {
        if (!track.clothingLab6 || track.clothingLab6.length < 6) continue;
        const assign = assignments.get(track.trackId);
        const isHighConfLock =
          assign &&
          assign.assignedPeerId !== null &&
          assign.status === 'LOCKED' &&
          assign.posterior >= 0.82;
        const isSole1v1Established =
          peerIds.length === 1 &&
          this.targets.length === 1 &&
          track.ageFrames >= 10 &&
          assign?.status !== 'BYSTANDER';

        const subjectId = isHighConfLock
          ? assign!.assignedPeerId!
          : isSole1v1Established
            ? peerIds[0]
            : null;
        if (subjectId !== null) {
          this.zmif.enrollPeerAppearance(subjectId, track.clothingLab6);
          this.transport.broadcastReIdSignature({
            subjectId,
            observerId: this.transport.getLocalPeerId(),
            confByte: Math.round((assign?.posterior ?? 0.85) * 255),
            tsMs: Math.max(0, Math.round(this.transport.getSyncedNowMs())) >>> 0,
            pcaEmb64: ZERO_EMB_64,
            labUpperLower: track.clothingLab6,
            luxHint: 500,
          });
          this.lastReidTxMs = nowMs;
          break;
        }
      }
    }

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
        this.showTacticalToast('PASSANTE', 'muted');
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
        this.broadcastHostStateSyncNow(nowMs);
      }

      // 2 Hz Authoritative State Sync Heartbeat (every 500 ms) so Host & Guest NEVER desync!
      if (nowMs - this.lastStateSyncTxMs >= 500) {
        this.broadcastHostStateSyncNow(nowMs);
      }
    }
  }

  private loop(nowMs: number): void {
    requestAnimationFrame((t) => this.loop(t));

    try {
      const rawDtMs = nowMs - this.lastFrameMs;
      // Detect mobile OS freeze/pause (> 400 ms) and proactively resync Guest clock!
      if (this.lastFrameMs > 0 && rawDtMs > 400 && this.roomActive && !this.transport.isHost()) {
        this.transport.triggerClockResyncBurst();
      }
      const dtMs = Math.min(80, Math.max(1, rawDtMs));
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

      const inArena = this.isInPlayableSession() && !this.lobby.isOpen();

      // Update live local respawn countdown & GPU progress bar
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

      // Update live opponent respawn countdown in top HUD bar (`RESPAWN 3s`)
      if (this.roomActive && !this.hudState.oppAlive && !this.hudState.matchOver && this.oppRespawnEndLocalMs > 0) {
        const oppSecLeft = Math.max(0, Math.ceil((this.oppRespawnEndLocalMs - nowMs) / 1000));
        if (oppSecLeft !== this.lastOppRespawnUiSec) {
          this.lastOppRespawnUiSec = oppSecLeft;
          this.oppHpTextEl.textContent = oppSecLeft > 0 ? `RESPAWN ${oppSecLeft}s` : 'KO';
        }
      }

      const imuSample = this.imu.peekSample();
      const gov = this.governor.getState();
      const cvIntervalMs = 1000 / Math.max(10, gov.targetCvHz);

      // 0. 20 Hz Binary WebRTC Telemetry + Host Respawn & 2 Hz StateSync Heartbeat
      this.transmitPvpTelemetry20Hz(imuSample, nowMs);

      if (!inArena) return;

      // 1. Camera CV Tick (Visible-Viewport Cropped + Capture-Timestamped + Adaptive 160/200px Mobile Masks!)
      const cvStatus = this.yoloEngine.getStatus();
      const cvProvider = cvStatus.provider;
      const isWasmWorker = cvProvider === 'wasm-worker';
      const isMainThreadWasm = cvProvider === 'wasm';
      const minCvCooldownMs = isMainThreadWasm ? 48 : this.isMobile ? 20 : 8;
      const effectiveCvIntervalMs = isMainThreadWasm
        ? Math.max(110, cvIntervalMs)
        : isWasmWorker || this.isMobile
          ? Math.max(66, cvIntervalMs)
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
        const rawW = this.videoEl.videoWidth || 854;
        const rawH = this.videoEl.videoHeight || 480;
        const cropUv = computeVisibleVideoCrop(window.innerWidth, window.innerHeight, rawW, rawH, 0.06);
        const maxMaskSide = this.isIos
          ? 160
          : this.isMobile
            ? gov.level === 'L3_THERMAL_GUARD'
              ? 168
              : 200
            : gov.level === 'L3_THERMAL_GUARD'
              ? 240
              : 320;

        const pendingSceneSnap = this.sceneGuard.capturePendingSnapshot(this.videoEl, cropUv);
        void this.yoloEngine
          .runFrame(this.videoEl, {
            runPose: !this.isMobile && gov.enablePose,
            bilateralTightening: !this.isMobile,
            maxMaskSide,
            cropUv,
          })
          .then((res) => {
            const finishMs = performance.now();
            const prevFinish = this.lastCvFinishMs;
            this.lastCvFinishMs = finishMs;
            if (!res) return;
            this.lastCvLatencyMs = res.inferenceMs;
            if (prevFinish > 0) {
              const instHz = 1000 / Math.max(16, finishMs - prevFinish);
              this.cvHzEma = this.cvHzEma === 0 ? instHz : this.cvHzEma * 0.75 + instHz * 0.25;
            }
            const prevCaptureTs = this.lastCvCaptureTsMs || res.captureTsMs;
            this.lastCvCaptureTsMs = res.captureTsMs;
            this.activeCropUv = res.cropUv;
            this.sceneGuard.commitReference(pendingSceneSnap, res.captureTsMs);

            const gyroDelta = this.imu.integrateGyroBetween(prevCaptureTs, res.captureTsMs);
            const curImu = this.imu.peekSample();
            const cvAspect =
              (rawW * res.cropUv.w) / Math.max(1, rawH * res.cropUv.h);

            this.targets = this.tracker.update(res.instances, curImu, cvAspect, finishMs, {
              captureTsMs: res.captureTsMs,
              gyroDeltaRad: gyroDelta,
            });
            this.runZmifAfterCvUpdate(curImu, cvAspect, finishMs);
            this.imu.resetGyroDeltaSinceCv();
            const nextGov = this.governor.recordCvTick(res.inferenceMs, finishMs);
            this.traceRecorder.recordFrame('camera', curImu, res.inferenceMs, nextGov, this.targets);
          })
          .catch(() => {
            this.lastCvFinishMs = performance.now();
          });
      }

      // 2. Real-time State-Aware Reticle Lock & Ultra-Lightweight GPU Perimeter Edge Glow
      this.updateReticleAndEdgeGlow(nowMs);

      // 3. Opt-in X-Ray Field Diagnostic HUD (0.00 ms when disabled!)
      if (this.xrayOverlay.isEnabled()) {
        const cr = this.getCurrentCvRect();
        const primaryAssign = this.targets[0]
          ? this.zmifAssignments.get(this.targets[0].trackId)
          : undefined;
        const zmifSummary = primaryAssign
          ? `${primaryAssign.assignedPeerId !== null ? `P${primaryAssign.assignedPeerId}` : primaryAssign.status} ${Math.round(primaryAssign.posterior * 100)}%`
          : this.soloPracticeMode
            ? `TRK ${this.targets.length}`
            : '--';
        const net = this.lastNetStats ?? this.transport.getStatsSnapshot();
        this.xrayOverlay.render({
          targets: this.targets,
          assignments: this.zmifAssignments,
          cvRect: cr,
          aspect: cr.cvAspect,
          nowMs,
          getGyroDelta: (fromTs, toTs) => this.imu.integrateGyroBetween(fromTs, toTs),
          telemetry: {
            cvHz: this.cvHzEma || (this.lastCvLatencyMs > 0 ? 1000 / this.lastCvLatencyMs : 0),
            cvMs: this.lastCvLatencyMs,
            provider: cvStatus.provider,
            inputSize: cvStatus.inputSize,
            rttMs: net.rttMs,
            icePath: net.icePath,
            zmifSummary,
            lastShotSummary: this.lastShotReason,
            soloMode: this.soloPracticeMode,
            imuActive: this.imu.isSensorActive(),
          },
        });
      }

      // 4. 60 Hz Ultra-Lightweight Pistol Sequential Pose Rig & Pooled Damage Popups
      this.weaponScene.render(dtSec, imuSample);
      this.hitFeedback.update(dtSec);
    } catch {
      // Never allow an unexpected frame error to stall gameplay
    }
  }

  /** Injects a synthetic silhouette behind low cover for `?qa=1&debug=1` visual verification of X-Ray HUD. */
  private injectVisualQaDebugTarget(): void {
    const mw = 90;
    const mh = 160;
    const data = new Float32Array(mw * mh);
    for (let y = 0; y < mh; y++) {
      const v = (y + 0.5) / mh;
      for (let x = 0; x < mw; x++) {
        const u = (x + 0.5) / mw;
        // Head dome [0.46..0.54] x [0.30..0.38], shoulders/torso [0.38..0.62] x [0.38..0.54] cut cleanly by low wall at 0.54
        const inHead = Math.hypot((u - 0.50) / 0.045, (v - 0.34) / 0.042) <= 1.0;
        const inTorso = u >= 0.38 && u <= 0.62 && v >= 0.38 && v <= 0.54;
        if (inHead || inTorso) data[y * mw + x] = 0.95;
      }
    }
    const mask = { width: mw, height: mh, data };
    const bbox = { x: 0.38, y: 0.30, w: 0.24, h: 0.24 };
    const now = performance.now();
    this.cvHzEma = 14;
    this.lastCvLatencyMs = 71;
    this.lastShotReason = 'HIT_HEAD (5/5, 5.2m)';
    this.targets = [
      {
        id: 1,
        trackId: 1,
        score: 0.94,
        bbox,
        mask,
        maskCoverageRatio: 0.82,
        keypoints: null,
        estDistanceM: 5.2,
        isPartiallyOccluded: true,
        anatomyProfile: extractMaskAnatomyProfile(mask, bbox, true),
        occlusionProfile: analyzeMaskOcclusion(mask, bbox, null, true),
        ageFrames: 24,
        missedFrames: 0,
        center: [0.5, 0.42],
        velTrue: [0, 0],
        vertAccel: 0,
        phoneUpScore: 0.88,
        facingScore: 0.9,
        captureTsMs: now,
        lastCvTimestampMs: now,
      },
    ];
    this.zmifAssignments.set(1, {
      trackId: 1,
      assignedPeerId: 2,
      posterior: 0.94,
      margin: 0.88,
      nullPosterior: 0.06,
      topCandidates: [{ peerId: 2, prob: 0.94 }],
      kinScore: 0.82,
      losScore: 0.76,
      reidScore: 0.41,
      status: 'LOCKED',
    });
  }

  /** Opt-in `?qa=1&preview=...` state presets for deterministic visual QA of Arena HUD & overlays. */
  private applyVisualQaPreview(preview: string): void {
    this.visualQaPreviewMode = preview;
    this.pvpOppNameEl.textContent = 'BRAVO';
    this.pvpLinkDotEl.classList.add('is-live');

    if (preview === 'shield') {
      this.hudState = {
        ...this.hudState,
        localHp: 88,
        oppHp: 100,
        myScore: 2,
        oppScore: 1,
        localAlive: true,
        oppAlive: true,
      };
      this.updatePvpScoreAndHpHud(true);
      this.applyReticleVisualState('shield', performance.now());
      this.showTacticalToast('SCUDO SPAWN', 'shield', 60000);
      return;
    }

    if (preview === 'respawn') {
      this.hudState = {
        ...this.hudState,
        localHp: 82,
        oppHp: 0,
        myScore: 3,
        oppScore: 1,
        localAlive: true,
        oppAlive: false,
      };
      this.oppRespawnEndLocalMs = performance.now() + 3000;
      this.updatePvpScoreAndHpHud(true);
      this.oppHpTextEl.textContent = 'RESPAWN 3s';
      this.applyReticleVisualState('dead', performance.now());
      this.showTacticalToast('AVVERSARIO IN RESPAWN', 'muted', 60000);
      return;
    }

    if (preview === 'cover') {
      this.hudState = {
        ...this.hudState,
        localHp: 74,
        oppHp: 56,
        myScore: 2,
        oppScore: 2,
        localAlive: true,
        oppAlive: true,
      };
      this.updatePvpScoreAndHpHud(true);
      this.applyReticleVisualState('cover', performance.now());
      this.edgeGlow.setAimState('COVER_BLOCKED', false);
      this.hitFeedback.triggerCoverBlocked();
      this.showTacticalToast('COPERTURA', 'cover', 60000);
      window.setInterval(() => this.hitFeedback.triggerCoverBlocked(), 700);
      return;
    }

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
      this.applyReticleVisualState('head', performance.now());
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
      this.pvpMatchStatsEl?.classList.add('hidden');
      this.pvpStateActionsEl.classList.add('hidden');
      return;
    }

    if (preview === 'vittoria') {
      this.shotsFired = 18;
      this.hitCount = 13;
      this.headshotsCount = 4;
      this.rttSumMs = 140;
      this.rttSamples = 10;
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
      this.showMatchOverOverlay(true);
      this.btnPvpRematchEl.disabled = false;
      this.btnPvpRematchEl.textContent = 'RIVINCITA';
      return;
    }

    if (preview === 'sconfitta') {
      this.shotsFired = 20;
      this.hitCount = 11;
      this.headshotsCount = 2;
      this.rttSumMs = 210;
      this.rttSamples = 10;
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
      this.showMatchOverOverlay(false);
    }
  }

  /** Headless diagnostics & visual QA inspection handle */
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
      toggleXrayDebug: (force?: boolean) => {
        if (typeof force === 'boolean') this.xrayOverlay.setEnabled(force);
        else this.xrayOverlay.toggle();
        return this.xrayOverlay.isEnabled();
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
          this.showTacticalToast('COPERTURA', 'cover');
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
        soloPracticeMode: this.soloPracticeMode,
        xrayDebugEnabled: this.xrayOverlay.isEnabled(),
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
        shotsFired: this.shotsFired,
        headshotsCount: this.headshotsCount,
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
