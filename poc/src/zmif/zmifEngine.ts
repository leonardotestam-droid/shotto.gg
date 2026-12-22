import type { HitZone, ImuSample, TrackedTarget } from '../cv/types';
import {
  POSTURE_FLAG_ALIVE,
  POSTURE_FLAG_HAS_COMPASS,
  POSTURE_FLAG_PHONE_UP,
  POSTURE_FLAG_SEEING_TARGET,
  type KinematicTelemetryPacket,
  type ReIdSignaturePacket,
} from '../net/binaryProtocol';
import { solveHungarianAssignment } from './hungarian';

export const ZMIF_BUFFER_CAPACITY = 50; // 2.5 seconds @ 20 Hz
export const ZMIF_MAX_LAG_SAMPLES = 3; // +-150 ms @ 20 Hz
export const ZMIF_GAMMA = 0.975;
export const ZMIF_L_MAX = 12.0;
export const ZMIF_RETROACTIVE_WINDOW_MS = 1500;

export const ZMIF_LOCK_POSTERIOR_MIN = 0.75;
export const ZMIF_LOCK_MARGIN_MIN = 0.20;
export const ZMIF_RETRO_POSTERIOR_MIN = 0.45;
export const ZMIF_BYSTANDER_REJECT_MIN = 0.60;

const ALPHA_VERT = 0.45;
const ALPHA_HORIZ = 0.35;
const ALPHA_YAW = 0.20;

export interface VisualKinSample {
  tsMs: number;
  vertAccel: number;
  horizAccel: number;
  horizEnergy: number;
  yawRate: number;
}

export interface PeerKinSample {
  tsMs: number;
  accelV: number;
  accelH: number;
  yawRateRad: number;
  headingRad: number;
  pitchRad: number;
  seeingTarget: boolean;
  isAlive: boolean;
  phoneUp: boolean;
  hasCompass: boolean;
  primaryBearingRad: number;
  primaryDistM: number;
}

interface ReIdView {
  emb64: Float32Array | null;
  lab6: Uint8Array;
}

interface PeerState {
  peerId: number;
  callsign: string;
  samples: PeerKinSample[];
  latest: PeerKinSample | null;
  lastSeenMs: number;
  wasAlive: boolean;
  /** Learned indoor magnetic compass offset b_{A,p} in radians via circular EMA */
  compassBiasRad: number;
  compassBiasSamples: number;
  /** Recent shot timestamps (local clock ms) with consumed flag per track */
  recentShots: Array<{ shotSeq: number; localTsMs: number; consumedByTracks: Set<number> }>;
  reidGallery: ReIdView[];
}

interface TrackMemory {
  trackId: number;
  samples: VisualKinSample[];
  lastShoulderAngleRad: number | null;
  lastVelTrue: [number, number];
  smoothVertAccel: number;
  smoothHorizAccel: number;
  smoothHorizEnergy: number;
  lastSampleTsMs: number;
  logOdds: Map<number | 'NULL', number>;
  lastSeenMs: number;
  lab6: Uint8Array | null;
  emb64: Float32Array | null;
}

export interface CandidatePosterior {
  peerId: number;
  prob: number;
}

export interface ZmifAssignment {
  trackId: number;
  /** Assigned remote peerId, or `null` when classified as bystander (Null class Ø) or unassigned */
  assignedPeerId: number | null;
  posterior: number;
  margin: number;
  nullPosterior: number;
  topCandidates: CandidatePosterior[];
  kinScore: number;
  losScore: number;
  reidScore: number;
  status: 'LOCKED' | 'AMBIGUOUS' | 'BYSTANDER';
}

export type ShotIdentityDecision =
  | 'IMMEDIATE_LOCK'
  | 'RETROACTIVE_PENDING'
  | 'BYSTANDER_REJECTED'
  | 'NO_PEERS';

export interface ShotIdentityEvaluation {
  decision: ShotIdentityDecision;
  victimPeerId: number | null;
  posterior: number;
  margin: number;
  nullPosterior: number;
  topCandidates: CandidatePosterior[];
  pendingShotId: number | null;
  reason: string;
}

export interface PendingRetroactiveShot {
  pendingId: number;
  trackId: number;
  shotSeq: number;
  shotLocalTsMs: number;
  shotSyncedTsMs: number;
  hitZone: HitZone;
  weaponId: number;
  estDistM: number;
  maskCoverageRatio: number;
  maskStencilHits: number;
  isPartiallyOccluded: boolean;
  aimHeadingDeg: number;
  aimPitchDeg: number;
  shooterYawRateDegPerSec: number;
  topCandidates: CandidatePosterior[];
}

export interface ResolvedRetroactiveShot {
  shot: PendingRetroactiveShot;
  status: 'RESOLVED' | 'BYSTANDER_REJECTED' | 'EXPIRED';
  victimPeerId: number | null;
  posterior: number;
}

export function wrapRadPi(rad: number): number {
  let a = ((rad + Math.PI) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2) - Math.PI;
  if (a >= Math.PI) a -= Math.PI * 2;
  return a;
}

function sigmoid(x: number): number {
  if (x >= 16) return 1;
  if (x <= -16) return 0;
  return 1 / (1 + Math.exp(-x));
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function computeMeanStd(arr: number[]): { mean: number; std: number } {
  const n = arr.length;
  if (n === 0) return { mean: 0, std: 0 };
  let sum = 0;
  for (let i = 0; i < n; i++) sum += arr[i];
  const mean = sum / n;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - mean;
    sq += d * d;
  }
  return { mean, std: Math.sqrt(sq / n) };
}

/**
 * Lag-tolerant Normalized Cross-Correlation (NCC) across lags delta in [-maxLag, +maxLag].
 * Absorbs up to +-150 ms Wi-Fi / WebRTC jitter between visual track motion and peer IMU telemetry.
 */
export function computeLagTolerantChannelNCC(
  x: number[],
  u: number[],
  maxLag = ZMIF_MAX_LAG_SAMPLES,
): { ncc: number; bestLag: number; stdX: number; stdU: number } {
  const n = Math.min(x.length, u.length);
  if (n < 6) return { ncc: 0, bestLag: 0, stdX: 0, stdU: 0 };

  const xTail = x.slice(x.length - n);
  const uTail = u.slice(u.length - n);
  const statX = computeMeanStd(xTail);
  const statU = computeMeanStd(uTail);

  if (statX.std < 1e-4 || statU.std < 1e-4) {
    return { ncc: 0, bestLag: 0, stdX: statX.std, stdU: statU.std };
  }

  let bestNcc = -1;
  let bestLag = 0;

  for (let lag = -maxLag; lag <= maxLag; lag++) {
    let num = 0;
    let denX = 0;
    let denU = 0;
    let overlap = 0;

    for (let i = 0; i < n; i++) {
      const j = i + lag;
      if (j < 0 || j >= n) continue;
      const dx = xTail[i] - statX.mean;
      const du = uTail[j] - statU.mean;
      num += dx * du;
      denX += dx * dx;
      denU += du * du;
      overlap++;
    }

    if (overlap < 5) continue;
    const denom = Math.sqrt(denX * denU) + 1e-6;
    const rho = num / denom;
    if (rho > bestNcc) {
      bestNcc = rho;
      bestLag = lag;
    }
  }

  return {
    ncc: clamp(bestNcc, -1, 1),
    bestLag,
    stdX: statX.std,
    stdU: statU.std,
  };
}

/**
 * Z-MIF 2.0: Zero-Calibration Multi-Modal Bayesian Identity Fusion Engine + Zero-Download CIE-Lab Re-ID.
 *
 * Bulletproof Piazzetta Upgrades:
 *  1) Mathematical 1v1 Zero-Ghost Guarantee: sole 1v1 opponent on mobile seg-only (`keypoints=null`)
 *     can NEVER be degraded to `BYSTANDER` by noisy WASM/IMU negative kinematic evidence.
 *  2) Respawn Evidence Freeze & Instant Frame-1 Recovery: freezes negative drift while remote peer is dead
 *     (`!isAlive`) and clears any negative log-odds immediately upon respawn!
 *  3) Competitive-Only Negative Kinematics: negative `kinEvidence` applies ONLY when multiple tracks/peers
 *     compete OR Pose explicitly confirms lowered bystander arms (`phoneUpScore < 0.25`).
 *  4) Physically Consistent Horizontal Acceleration + EMA-Filtered Visual Derivatives.
 *  5) Real-Time Lighting-Robust CIE-Lab Clothing Re-ID (chroma-weighted a* and b*, 0 MB download!) separates
 *     a known friend from passing pedestrians even without Pose keypoints!
 */
export class ZmifIdentityEngine {
  private peers = new Map<number, PeerState>();
  private trackMem = new Map<number, TrackMemory>();
  private latestAssignments = new Map<number, ZmifAssignment>();
  private pendingShots: PendingRetroactiveShot[] = [];
  private nextPendingId = 1;

  public reset(): void {
    this.peers.clear();
    this.trackMem.clear();
    this.latestAssignments.clear();
    this.pendingShots = [];
    this.nextPendingId = 1;
  }

  public registerPeer(peerId: number, callsign = `P${peerId}`): void {
    if (this.peers.has(peerId)) {
      this.peers.get(peerId)!.callsign = callsign;
      return;
    }
    this.peers.set(peerId, {
      peerId,
      callsign,
      samples: [],
      latest: null,
      lastSeenMs: 0,
      wasAlive: true,
      compassBiasRad: 0,
      compassBiasSamples: 0,
      recentShots: [],
      reidGallery: [],
    });
  }

  public removePeer(peerId: number): void {
    this.peers.delete(peerId);
    for (const mem of this.trackMem.values()) {
      mem.logOdds.delete(peerId);
    }
  }

  /**
   * Called immediately upon authoritative respawn sync so the respawned peer is 100% lockable on Frame 1
   * with zero lingering negative kinematic drift from the 4s elimination window.
   */
  public notifyPeerRespawned(peerId: number): void {
    const peer = this.peers.get(peerId);
    if (peer) {
      peer.wasAlive = true;
      if (peer.latest) {
        peer.latest.isAlive = true;
      }
    }
    for (const mem of this.trackMem.values()) {
      const cur = mem.logOdds.get(peerId);
      if (typeof cur === 'number' && cur < 0) {
        mem.logOdds.set(peerId, 0);
      }
    }
  }

  public getActivePeerIds(): number[] {
    return Array.from(this.peers.keys());
  }

  public getPeerCompassBiasDeg(peerId: number): number {
    const p = this.peers.get(peerId);
    return p ? (p.compassBiasRad * 180) / Math.PI : 0;
  }

  public getPeerGallerySize(peerId: number): number {
    return this.peers.get(peerId)?.reidGallery.length ?? 0;
  }

  public getLatestAssignments(): Map<number, ZmifAssignment> {
    return this.latestAssignments;
  }

  public getAssignment(trackId: number): ZmifAssignment | undefined {
    return this.latestAssignments.get(trackId);
  }

  public getPendingShotCount(): number {
    return this.pendingShots.length;
  }

  /** Ingests 20 Hz binary telemetry packet from a remote peer (already decoded). */
  public ingestPeerTelemetry(pkt: KinematicTelemetryPacket, localNowMs: number): void {
    let peer = this.peers.get(pkt.peerId);
    if (!peer) {
      this.registerPeer(pkt.peerId);
      peer = this.peers.get(pkt.peerId)!;
    }

    const isAlive = (pkt.postureFlags & POSTURE_FLAG_ALIVE) !== 0;

    // Detect false -> true respawn transition and clear any lingering negative log-odds!
    if (!peer.wasAlive && isAlive) {
      for (const mem of this.trackMem.values()) {
        const cur = mem.logOdds.get(pkt.peerId);
        if (typeof cur === 'number' && cur < 0) {
          mem.logOdds.set(pkt.peerId, 0);
        }
      }
    }
    peer.wasAlive = isAlive;

    const sample: PeerKinSample = {
      tsMs: localNowMs,
      accelV: pkt.accelV,
      accelH: pkt.accelH,
      yawRateRad: (pkt.yawRateDegPerSec * Math.PI) / 180,
      headingRad: (pkt.headingDeg * Math.PI) / 180,
      pitchRad: (pkt.pitchDeg * Math.PI) / 180,
      seeingTarget: (pkt.postureFlags & POSTURE_FLAG_SEEING_TARGET) !== 0,
      isAlive,
      phoneUp: (pkt.postureFlags & POSTURE_FLAG_PHONE_UP) !== 0,
      hasCompass:
        (pkt.postureFlags & POSTURE_FLAG_HAS_COMPASS) !== 0 || Math.abs(pkt.headingDeg) > 0.01,
      primaryBearingRad: (pkt.primaryBearingDeg * Math.PI) / 180,
      primaryDistM: pkt.primaryDistCm / 100,
    };

    peer.samples.push(sample);
    if (peer.samples.length > ZMIF_BUFFER_CAPACITY) {
      peer.samples.shift();
    }
    peer.latest = sample;
    peer.lastSeenMs = localNowMs;
  }

  /** Records a remote peer shot event for Channel 3 action-sync (+1.8 log-odds impulse). */
  public recordPeerShotAction(peerId: number, shotSeq: number, localTsMs: number): void {
    let peer = this.peers.get(peerId);
    if (!peer) {
      this.registerPeer(peerId);
      peer = this.peers.get(peerId)!;
    }
    peer.recentShots.push({
      shotSeq,
      localTsMs,
      consumedByTracks: new Set<number>(),
    });
    if (peer.recentShots.length > 8) {
      peer.recentShots.shift();
    }
  }

  /**
   * Enrolls a locally observed CIE-Lab clothing descriptor into a peer's appearance gallery
   * (enables instant 1v1 friend-vs-bystander separation with 0 MB download!).
   */
  public enrollPeerAppearance(
    peerId: number,
    lab6: Uint8Array,
    emb64: Float32Array | null = null,
  ): void {
    if (lab6.length < 6) return;
    let peer = this.peers.get(peerId);
    if (!peer) {
      this.registerPeer(peerId);
      peer = this.peers.get(peerId)!;
    }
    const copyLab = new Uint8Array(6);
    copyLab.set(lab6.subarray(0, 6));

    let normEmb: Float32Array | null = null;
    if (emb64 && emb64.length === 64) {
      let normSq = 0;
      for (let i = 0; i < 64; i++) normSq += emb64[i] * emb64[i];
      if (normSq > 1e-6) {
        normEmb = new Float32Array(64);
        const inv = 1 / Math.sqrt(normSq);
        for (let i = 0; i < 64; i++) normEmb[i] = emb64[i] * inv;
      }
    }

    peer.reidGallery.push({ emb64: normEmb, lab6: copyLab });
    if (peer.reidGallery.length > 5) {
      peer.reidGallery.shift();
    }
  }

  /** Ingests compressed 64B OSNet / 6B Lab signature shared by peers (Channel 4). */
  public ingestReIdSignature(pkt: ReIdSignaturePacket): void {
    let peer = this.peers.get(pkt.subjectId);
    if (!peer) {
      this.registerPeer(pkt.subjectId);
      peer = this.peers.get(pkt.subjectId)!;
    }

    const emb = new Float32Array(64);
    let normSq = 0;
    for (let i = 0; i < 64; i++) {
      const v = pkt.pcaEmb64[i] / 127;
      emb[i] = v;
      normSq += v * v;
    }
    let validEmb: Float32Array | null = null;
    if (normSq > 1e-6) {
      const inv = 1 / Math.sqrt(normSq);
      for (let i = 0; i < 64; i++) emb[i] *= inv;
      validEmb = emb;
    }

    const lab6 = new Uint8Array(6);
    lab6.set(pkt.labUpperLower.subarray(0, 6));
    peer.reidGallery.push({ emb64: validEmb, lab6 });
    if (peer.reidGallery.length > 5) {
      peer.reidGallery.shift();
    }
  }

  /** Attaches an online CIE-Lab / embedding appearance descriptor to a local visual track. */
  public setTrackAppearance(
    trackId: number,
    lab6: Uint8Array | null,
    emb64: Float32Array | null = null,
  ): void {
    let mem = this.trackMem.get(trackId);
    if (!mem) {
      mem = {
        trackId,
        samples: [],
        lastShoulderAngleRad: null,
        lastVelTrue: [0, 0],
        smoothVertAccel: 0,
        smoothHorizAccel: 0,
        smoothHorizEnergy: 0,
        lastSampleTsMs: 0,
        logOdds: new Map<number | 'NULL', number>(),
        lastSeenMs: performance.now(),
        lab6: null,
        emb64: null,
      };
      this.trackMem.set(trackId, mem);
    }
    mem.lab6 = lab6;
    mem.emb64 = emb64;
  }

  /**
   * Executes one Z-MIF 2.0 Bayesian update cycle.
   */
  public update(
    tracks: TrackedTarget[],
    selfImu: ImuSample,
    nowMs: number,
    aspect = 16 / 9,
  ): {
    assignments: Map<number, ZmifAssignment>;
    resolvedRetroactive: ResolvedRetroactiveShot[];
  } {
    const peerList = Array.from(this.peers.values());

    // Prune stale tracks > 3s old
    for (const [id, mem] of this.trackMem) {
      if (nowMs - mem.lastSeenMs > 3000) {
        this.trackMem.delete(id);
      }
    }

    // Prune old shot actions > 300 ms
    for (const peer of peerList) {
      peer.recentShots = peer.recentShots.filter((s) => nowMs - s.localTsMs <= 300);
    }

    const fyNorm = 0.5 / Math.tan(((62 * Math.PI) / 180) * 0.5);
    const fxNorm = fyNorm / Math.max(0.5, aspect);
    const selfHeadingRad = (selfImu.headingDeg * Math.PI) / 180;
    const selfHasCompass = selfImu.hasCompass ?? selfImu.source === 'sensor';

    const isCompetitive = tracks.length > 1 || peerList.length > 1;
    const pairScores = new Map<string, { kin: number; los: number; reid: number }>();

    // 1. Update visual ring buffers & Bayesian log-odds per track
    for (const track of tracks) {
      let mem = this.trackMem.get(track.trackId);
      if (!mem) {
        mem = {
          trackId: track.trackId,
          samples: [],
          lastShoulderAngleRad: track.shoulderAngleRad ?? null,
          lastVelTrue: [track.velTrue[0], track.velTrue[1]],
          smoothVertAccel: 0,
          smoothHorizAccel: 0,
          smoothHorizEnergy: 0,
          lastSampleTsMs: nowMs,
          logOdds: new Map<number | 'NULL', number>(),
          lastSeenMs: nowMs,
          lab6: track.clothingLab6 ?? null,
          emb64: null,
        };
        this.trackMem.set(track.trackId, mem);
      } else if (track.clothingLab6 && track.clothingLab6.length >= 6) {
        // Keep real-time mask-cropped CIE-Lab clothing signature fresh
        mem.lab6 = track.clothingLab6;
      }

      const dtSec =
        mem.lastSampleTsMs > 0
          ? Math.max(0.02, Math.min(0.25, (nowMs - mem.lastSampleTsMs) / 1000))
          : 0.05;
      const normH = track.isPartiallyOccluded
        ? Math.max(0.42, track.bbox.h * 2.1)
        : Math.max(0.20, track.bbox.h);

      // Visual derivatives with light EMA smoothing to reject mobile WASM bbox quantization noise
      const rawVertAccelVis = -track.vertAccel / normH;
      const rawHorizEnergyVis = Math.hypot(track.velTrue[0], track.velTrue[1]) / normH;
      const rawHorizAccelVis =
        Math.hypot(track.velTrue[0] - mem.lastVelTrue[0], track.velTrue[1] - mem.lastVelTrue[1]) /
        (dtSec * normH);

      const ema = 0.65;
      mem.smoothVertAccel = mem.samples.length === 0 ? rawVertAccelVis : mem.smoothVertAccel * (1 - ema) + rawVertAccelVis * ema;
      mem.smoothHorizEnergy = mem.samples.length === 0 ? rawHorizEnergyVis : mem.smoothHorizEnergy * (1 - ema) + rawHorizEnergyVis * ema;
      mem.smoothHorizAccel = mem.samples.length === 0 ? rawHorizAccelVis : mem.smoothHorizAccel * (1 - ema) + rawHorizAccelVis * ema;
      mem.lastVelTrue = [track.velTrue[0], track.velTrue[1]];

      let yawRateVis = 0;
      if (
        typeof track.shoulderAngleRad === 'number' &&
        mem.lastShoulderAngleRad !== null
      ) {
        yawRateVis = wrapRadPi(track.shoulderAngleRad - mem.lastShoulderAngleRad) / dtSec;
      }
      mem.lastShoulderAngleRad = track.shoulderAngleRad ?? mem.lastShoulderAngleRad;
      mem.lastSampleTsMs = nowMs;
      mem.lastSeenMs = nowMs;

      mem.samples.push({
        tsMs: nowMs,
        vertAccel: mem.smoothVertAccel,
        horizAccel: mem.smoothHorizAccel,
        horizEnergy: mem.smoothHorizEnergy,
        yawRate: yawRateVis,
      });
      if (mem.samples.length > ZMIF_BUFFER_CAPACITY) {
        mem.samples.shift();
      }

      const visVertArr = mem.samples.map((s) => s.vertAccel);
      const visHorizAccelArr = mem.samples.map((s) => s.horizAccel);
      const visHorizEnergyArr = mem.samples.map((s) => s.horizEnergy);
      const visYawArr = mem.samples.map((s) => s.yawRate);
      const visVertStd = computeMeanStd(visVertArr).std;
      const visHorizStd = computeMeanStd(visHorizEnergyArr).std;
      const isTrackMoving = mem.samples.length >= 10 && (visVertStd > 0.45 || visHorizStd > 0.12);

      const bearingRad = Math.atan2(track.center[0] - 0.5, fxNorm);
      const absBearingToTrackRad = selfHeadingRad + bearingRad;
      const facingScore = track.facingScore ?? 0.5;
      const hasPoseLoweredArms = track.phoneUpScore < 0.25;

      let maxKinAcrossPeers = -1.0;
      let maxReidAcrossPeers = -1.0;
      let anyPeerHasGallery = false;
      let anyPeerHasLiveMotion = false;

      for (const peer of peerList) {
        const peerIsDead = peer.latest !== null && !peer.latest.isAlive;

        // Channel 1: 3-channel lag-tolerant Visual<->IMU NCC (derivative-matched horizontal accel + step energy)
        const { score: sKin, active: kinActive, peerMoving } = this.computeKinematicScore(
          visVertArr,
          visHorizAccelArr,
          visHorizEnergyArr,
          visYawArr,
          peer.samples,
        );
        if (peerMoving) anyPeerHasLiveMotion = true;
        if (sKin > maxKinAcrossPeers) maxKinAcrossPeers = sKin;

        // Competitive-only negative kinematic evidence: NEVER penalize the sole 1v1 opponent for
        // low WASM/IMU correlation when Pose is disabled or phone is raised!
        const rawKinEvidence =
          kinActive && peerMoving ? clamp((sKin - 0.35) / 0.65, -1, 1) : 0;
        const kinEvidence =
          rawKinEvidence < 0 && !isCompetitive && !hasPoseLoweredArms
            ? 0
            : rawKinEvidence;

        // Channel 2: Mutual Line-of-Sight geometry
        const sLos =
          selfHasCompass && peer.latest?.hasCompass
            ? this.computeMutualLosScore(track, facingScore, absBearingToTrackRad, peer)
            : 0;

        // Channel 3: Action micro-event sync (+1.8 log-odds impulsive boost)
        const actionBoost = this.consumeActionSyncBoost(track, peer, nowMs);

        // Channel 4: Online Visual / CIE-Lab Clothing Re-ID score
        const sReid = this.computeOnlineReIdScore(mem, peer);
        const hasGallery = peer.reidGallery.length > 0 && (mem.emb64 !== null || mem.lab6 !== null);
        if (hasGallery) {
          anyPeerHasGallery = true;
          if (sReid > maxReidAcrossPeers) maxReidAcrossPeers = sReid;
        }

        const wKin = hasGallery ? 0.35 : 0.55;
        const wLos = hasGallery ? 0.15 : 0.25;
        const wReid = hasGallery ? 0.45 : 0.0;

        let deltaContinuous = 2.2 * (wKin * kinEvidence + wLos * sLos + wReid * sReid);
        const prevL = mem.logOdds.get(peer.peerId) ?? 0.0;

        let nextL: number;
        if (peerIsDead) {
          // Freeze negative evidence during 4s respawn window & gently clear any prior negative drift
          deltaContinuous = Math.max(0, deltaContinuous);
          const decayedPrev = prevL < 0 ? prevL * 0.85 : prevL * 0.985;
          nextL = clamp(decayedPrev + deltaContinuous + actionBoost, -ZMIF_L_MAX, ZMIF_L_MAX);
        } else {
          nextL = clamp(ZMIF_GAMMA * prevL + deltaContinuous + actionBoost, -ZMIF_L_MAX, ZMIF_L_MAX);
        }

        // 1v1 Mobile Seg-Only Zero-Ghost Invariant:
        // When there is 1 peer, 1 track in scene, pose unavailable (keypoints=null, neutral phoneUp >= 0.45),
        // and no strong Re-ID clothing mismatch, never let kinematic noise drive peerLog negative below Neutral!
        const isSole1v1SegOnly =
          peerList.length === 1 &&
          tracks.length === 1 &&
          track.keypoints === null &&
          !hasPoseLoweredArms &&
          track.phoneUpScore >= 0.45 &&
          (!hasGallery || sReid > -0.28);
        if (isSole1v1SegOnly && nextL < 0) {
          nextL = 0;
        }

        mem.logOdds.set(peer.peerId, nextL);

        pairScores.set(`${track.trackId}:${peer.peerId}`, {
          kin: sKin,
          los: sLos,
          reid: sReid,
        });
      }

      // Null Class Ø (Bystander Classifier)
      let deltaNull = 0.0;
      if (hasPoseLoweredArms) {
        deltaNull += 0.35;
      } else if (track.phoneUpScore > 0.70) {
        deltaNull -= 0.45;
      } else if (track.isPartiallyOccluded && track.phoneUpScore >= 0.40 && facingScore >= 0.70) {
        deltaNull -= 0.18;
      }

      // Clothing Re-ID Bystander Discrimination (works even on mobile with Pose disabled!):
      // If we already know the opponent's shirt+pants colors and a passerby wears sharply different colors:
      if (anyPeerHasGallery && maxReidAcrossPeers < -0.22 && (isCompetitive || maxReidAcrossPeers < -0.30)) {
        deltaNull += 0.42;
      } else if (anyPeerHasGallery && maxReidAcrossPeers > 0.18) {
        deltaNull -= 0.25;
      }

      // Uncorrelated motion bystander boost (only when Pose confirms lowered arms OR multiple peers compete)
      if (
        isTrackMoving &&
        peerList.length > 0 &&
        maxKinAcrossPeers < 0.15 &&
        (track.phoneUpScore < 0.45 || (peerList.length > 1 && (track.phoneUpScore < 0.65 || anyPeerHasLiveMotion)))
      ) {
        deltaNull += 0.40;
      }

      const prevNull = mem.logOdds.get('NULL') ?? 0.0;
      let nextNull = clamp(ZMIF_GAMMA * prevNull + deltaNull, -ZMIF_L_MAX, ZMIF_L_MAX);

      // 1v1 Seg-Only Zero-Ghost Guard on Null class
      if (
        peerList.length === 1 &&
        tracks.length === 1 &&
        track.keypoints === null &&
        !hasPoseLoweredArms &&
        track.phoneUpScore >= 0.45 &&
        (!anyPeerHasGallery || maxReidAcrossPeers > -0.28)
      ) {
        nextNull = Math.min(nextNull, 0);
      }

      mem.logOdds.set('NULL', nextNull);
    }

    // 2. Softmax posteriors + Global 1-to-1 Hungarian Assignment with K dummy Null columns
    const assignments = new Map<number, ZmifAssignment>();
    const K = tracks.length;
    const N = peerList.length;

    if (K > 0) {
      const posteriorsPerTrack: Array<{
        nullProb: number;
        peerProbs: number[];
        topCandidates: CandidatePosterior[];
      }> = [];
      const costMatrix: number[][] = [];

      for (let i = 0; i < K; i++) {
        const track = tracks[i];
        const mem = this.trackMem.get(track.trackId)!;
        const nullLog = mem.logOdds.get('NULL') ?? 0;

        let maxLog = nullLog;
        const peerLogs: number[] = new Array(N);
        for (let j = 0; j < N; j++) {
          const l = mem.logOdds.get(peerList[j].peerId) ?? 0;
          peerLogs[j] = l;
          if (l > maxLog) maxLog = l;
        }

        const expNull = Math.exp(nullLog - maxLog);
        let sumExp = expNull;
        const expPeers: number[] = new Array(N);
        for (let j = 0; j < N; j++) {
          const e = Math.exp(peerLogs[j] - maxLog);
          expPeers[j] = e;
          sumExp += e;
        }

        const nullProb = expNull / sumExp;
        const peerProbs = expPeers.map((e) => e / sumExp);

        const ranked: CandidatePosterior[] = peerList
          .map((p, idx) => ({ peerId: p.peerId, prob: peerProbs[idx] }))
          .sort((a, b) => b.prob - a.prob)
          .slice(0, 2);

        posteriorsPerTrack.push({
          nullProb,
          peerProbs,
          topCandidates: ranked,
        });

        const row = new Array<number>(N + K);
        const bystanderPenalty = nullProb >= ZMIF_BYSTANDER_REJECT_MIN ? 12.0 : 0.0;
        for (let j = 0; j < N; j++) {
          row[j] = -Math.log(Math.max(1e-6, peerProbs[j])) + bystanderPenalty;
        }
        const nullCost = -Math.log(Math.max(1e-6, nullProb));
        for (let j = 0; j < K; j++) {
          row[N + j] = nullCost;
        }
        costMatrix.push(row);
      }

      const matchedCols = solveHungarianAssignment(costMatrix);

      for (let i = 0; i < K; i++) {
        const track = tracks[i];
        const post = posteriorsPerTrack[i];
        const col = matchedCols[i];
        const isNullAssigned = col < 0 || col >= N || post.nullProb >= ZMIF_BYSTANDER_REJECT_MIN;
        const assignedPeerId = isNullAssigned ? null : peerList[col].peerId;
        const assignedProb = isNullAssigned ? post.nullProb : post.peerProbs[col];

        let secondBest = post.nullProb;
        if (isNullAssigned) {
          secondBest = post.topCandidates[0]?.prob ?? 0;
        } else {
          for (let j = 0; j < N; j++) {
            if (j === col) continue;
            if (post.peerProbs[j] > secondBest) secondBest = post.peerProbs[j];
          }
        }
        const margin = assignedProb - secondBest;

        const diag =
          assignedPeerId !== null
            ? pairScores.get(`${track.trackId}:${assignedPeerId}`)
            : post.topCandidates[0]
              ? pairScores.get(`${track.trackId}:${post.topCandidates[0].peerId}`)
              : undefined;

        const status: ZmifAssignment['status'] =
          post.nullProb >= ZMIF_BYSTANDER_REJECT_MIN
            ? 'BYSTANDER'
            : assignedPeerId !== null &&
                assignedProb >= ZMIF_LOCK_POSTERIOR_MIN &&
                margin >= ZMIF_LOCK_MARGIN_MIN
              ? 'LOCKED'
              : 'AMBIGUOUS';

        assignments.set(track.trackId, {
          trackId: track.trackId,
          assignedPeerId,
          posterior: assignedProb,
          margin,
          nullPosterior: post.nullProb,
          topCandidates: post.topCandidates,
          kinScore: diag?.kin ?? 0,
          losScore: diag?.los ?? 0,
          reidScore: diag?.reid ?? 0,
          status,
        });

        // 3. Online Indoor Compass Bias Learning
        if (selfHasCompass && assignedPeerId !== null && assignedProb > 0.80 && margin > 0.20) {
          const peer = this.peers.get(assignedPeerId);
          const facing = track.facingScore ?? 0.5;
          if (peer?.latest?.hasCompass && facing > 0.70 && peer.latest.seeingTarget) {
            const bearingRad = Math.atan2(track.center[0] - 0.5, fxNorm);
            const absBearingRad = selfHeadingRad + bearingRad;
            const measuredBias = wrapRadPi(peer.latest.headingRad - (absBearingRad + Math.PI));
            this.updateCircularCompassBias(peer, measuredBias, 0.05);
          }
        }
      }
    }

    this.latestAssignments = assignments;

    // 4. Resolve pending Cold-Start Retroactive Track-Lock shots (<= 1.5 s)
    const resolvedRetroactive = this.resolvePendingShots(tracks, assignments, nowMs);

    return { assignments, resolvedRetroactive };
  }

  /**
   * Evaluates player identity at shot trigger time using the 3-Tier Cold-Start Policy.
   */
  public evaluateShotIdentity(
    track: TrackedTarget,
    meta: {
      shotSeq: number;
      shotLocalTsMs: number;
      shotSyncedTsMs: number;
      hitZone: HitZone;
      weaponId: number;
      maskStencilHits: number;
      aimHeadingDeg: number;
      aimPitchDeg: number;
      shooterYawRateDegPerSec: number;
    },
  ): ShotIdentityEvaluation {
    if (this.peers.size === 0) {
      return {
        decision: 'NO_PEERS',
        victimPeerId: null,
        posterior: 0,
        margin: 0,
        nullPosterior: 0,
        topCandidates: [],
        pendingShotId: null,
        reason: 'Nessun avversario connesso',
      };
    }

    const assignment = this.latestAssignments.get(track.trackId);
    const nullProb = assignment?.nullPosterior ?? 0.2;
    const topCandidates =
      assignment?.topCandidates ??
      Array.from(this.peers.keys())
        .slice(0, 2)
        .map((peerId) => ({ peerId, prob: 1 / (this.peers.size + 1) }));

    // Tier 3: Bystander Rejection (Pose lowered arms OR strong clothing Re-ID mismatch)
    if (nullProb >= ZMIF_BYSTANDER_REJECT_MIN) {
      return {
        decision: 'BYSTANDER_REJECTED',
        victimPeerId: null,
        posterior: assignment?.posterior ?? 0,
        margin: assignment?.margin ?? 0,
        nullPosterior: nullProb,
        topCandidates,
        pendingShotId: null,
        reason: `NON GIOCATORE (Passante Ø ${(nullProb * 100).toFixed(0)}%)`,
      };
    }

    // Tier 1: Certified Immediate Lock
    if (
      assignment &&
      assignment.assignedPeerId !== null &&
      assignment.posterior >= ZMIF_LOCK_POSTERIOR_MIN &&
      assignment.margin >= ZMIF_LOCK_MARGIN_MIN
    ) {
      return {
        decision: 'IMMEDIATE_LOCK',
        victimPeerId: assignment.assignedPeerId,
        posterior: assignment.posterior,
        margin: assignment.margin,
        nullPosterior: nullProb,
        topCandidates,
        pendingShotId: null,
        reason: `LOCK Z-MIF P${assignment.assignedPeerId} (${(assignment.posterior * 100).toFixed(0)}%)`,
      };
    }

    // 1v1 Fast-Path: with 1 remote peer & non-bystander, lock immediately when:
    //  - holding phone up (phoneUp >= 0.65),
    //  - peeking head/shoulders facing camera over cover (wrists occluded), OR
    //  - pose model is off on mobile (`keypoints === null`, neutral phoneUp >= 0.48)
    const isPeekingOverCoverFacing =
      track.isPartiallyOccluded &&
      track.phoneUpScore >= 0.40 &&
      (track.facingScore ?? 0.5) >= 0.70;
    const isPoseUnavailableIn1v1 = track.keypoints === null && track.phoneUpScore >= 0.48;
    if (
      this.peers.size === 1 &&
      nullProb < 0.55 &&
      (track.phoneUpScore >= 0.65 || isPeekingOverCoverFacing || isPoseUnavailableIn1v1)
    ) {
      const solePeerId = this.peers.keys().next().value as number;
      const effectivePosterior = Math.max(0.82, assignment?.posterior ?? 0.82);
      return {
        decision: 'IMMEDIATE_LOCK',
        victimPeerId: solePeerId,
        posterior: effectivePosterior,
        margin: effectivePosterior - nullProb,
        nullPosterior: nullProb,
        topCandidates: [{ peerId: solePeerId, prob: effectivePosterior }],
        pendingShotId: null,
        reason:
          isPeekingOverCoverFacing && track.phoneUpScore < 0.65
            ? `1v1 PEEK LOCK P${solePeerId}`
            : `1v1 LOCK P${solePeerId} (phoneUp ${(track.phoneUpScore * 100).toFixed(0)}%)`,
      };
    }

    // Tier 2: Cold-Start Ambiguity -> Retroactive Track-Lock Buffer (<= 1.5 s)
    const bestProb =
      assignment?.assignedPeerId !== null && assignment
        ? assignment.posterior
        : (topCandidates[0]?.prob ?? 0);
    const totalPlayerMass = 1 - nullProb;

    if (nullProb < 0.55 && (bestProb >= ZMIF_RETRO_POSTERIOR_MIN || totalPlayerMass >= 0.65)) {
      const pendingId = this.nextPendingId++;
      this.pendingShots.push({
        pendingId,
        trackId: track.trackId,
        shotSeq: meta.shotSeq,
        shotLocalTsMs: meta.shotLocalTsMs,
        shotSyncedTsMs: meta.shotSyncedTsMs,
        hitZone: meta.hitZone,
        weaponId: meta.weaponId,
        estDistM: track.estDistanceM,
        maskCoverageRatio: track.maskCoverageRatio,
        maskStencilHits: meta.maskStencilHits,
        isPartiallyOccluded: track.isPartiallyOccluded,
        aimHeadingDeg: meta.aimHeadingDeg,
        aimPitchDeg: meta.aimPitchDeg,
        shooterYawRateDegPerSec: meta.shooterYawRateDegPerSec,
        topCandidates,
      });

      return {
        decision: 'RETROACTIVE_PENDING',
        victimPeerId: null,
        posterior: bestProb,
        margin: assignment?.margin ?? 0,
        nullPosterior: nullProb,
        topCandidates,
        pendingShotId: pendingId,
        reason: `AMBIGUO COLD-START — Retro-Lock (<= 1.5s)`,
      };
    }

    return {
      decision: 'BYSTANDER_REJECTED',
      victimPeerId: null,
      posterior: bestProb,
      margin: assignment?.margin ?? 0,
      nullPosterior: nullProb,
      topCandidates,
      pendingShotId: null,
      reason: 'Bersaglio non confermato come giocatore',
    };
  }

  private computeKinematicScore(
    visVert: number[],
    visHorizAccel: number[],
    visHorizEnergy: number[],
    visYaw: number[],
    peerSamples: PeerKinSample[],
  ): { score: number; active: boolean; peerMoving: boolean } {
    if (visVert.length < 6 || peerSamples.length < 6) {
      return { score: 0, active: false, peerMoving: false };
    }

    const imuVert = peerSamples.map((s) => s.accelV);
    const imuHoriz = peerSamples.map((s) => s.accelH);
    const imuYaw = peerSamples.map((s) => s.yawRateRad);

    const resV = computeLagTolerantChannelNCC(visVert, imuVert, ZMIF_MAX_LAG_SAMPLES);
    // Physically matched horizontal acceleration NCC + step-energy NCC fallback
    const resHAccel = computeLagTolerantChannelNCC(visHorizAccel, imuHoriz, ZMIF_MAX_LAG_SAMPLES);
    const resHEnergy = computeLagTolerantChannelNCC(visHorizEnergy, imuHoriz, ZMIF_MAX_LAG_SAMPLES);
    const useAccelH = resHAccel.stdX > 0.25 && resHAccel.ncc >= resHEnergy.ncc;
    const resH = useAccelH ? resHAccel : resHEnergy;

    const resY = computeLagTolerantChannelNCC(visYaw, imuYaw, ZMIF_MAX_LAG_SAMPLES);

    const peerMoving = resV.stdU > 0.15 || resH.stdU > 0.08 || resY.stdU > 0.08;

    const gV = sigmoid((resV.stdX - 0.35) / 0.15);
    const gH = sigmoid((resH.stdX - (useAccelH ? 0.30 : 0.08)) / (useAccelH ? 0.14 : 0.04));
    const gY = sigmoid((resY.stdX - 0.15) / 0.08);

    const wSum = ALPHA_VERT * gV + ALPHA_HORIZ * gH + ALPHA_YAW * gY;
    if (wSum < 0.12) return { score: 0, active: false, peerMoving };

    const num = ALPHA_VERT * gV * resV.ncc + ALPHA_HORIZ * gH * resH.ncc + ALPHA_YAW * gY * resY.ncc;
    return {
      score: clamp(num / (wSum + 1e-6), -1, 1),
      active: true,
      peerMoving,
    };
  }

  private computeMutualLosScore(
    track: TrackedTarget,
    facingScore: number,
    absBearingToTrackRad: number,
    peer: PeerState,
  ): number {
    if (!peer.latest || !peer.latest.seeingTarget || facingScore < 0.65) {
      return 0;
    }

    const expectedPeerHeading = absBearingToTrackRad + Math.PI;
    const psiErr = wrapRadPi(peer.latest.headingRad - expectedPeerHeading - peer.compassBiasRad);

    let distFactor = 1.0;
    if (peer.latest.primaryDistM > 0.3) {
      const diff = track.estDistanceM - peer.latest.primaryDistM;
      distFactor = Math.exp(-(diff * diff) / (2 * 2.5 * 2.5));
    }

    return Math.cos(psiErr) * distFactor;
  }

  private consumeActionSyncBoost(track: TrackedTarget, peer: PeerState, nowMs: number): number {
    if (track.phoneUpScore < 0.48 || peer.recentShots.length === 0) return 0;
    let boost = 0;
    for (const ev of peer.recentShots) {
      if (Math.abs(nowMs - ev.localTsMs) <= 100 && !ev.consumedByTracks.has(track.trackId)) {
        ev.consumedByTracks.add(track.trackId);
        boost += 1.8;
      }
    }
    return boost;
  }

  /**
   * Lighting-robust CIE-Lab + optional 64D embedding Re-ID scorer.
   * Weights chromaticity (a*, b*) heavily over luminance (L*) so outdoor shadow/sun changes don't
   * fool clothing matching, while different shirt/jacket colors cleanly separate friends from bystanders!
   */
  private computeOnlineReIdScore(mem: TrackMemory, peer: PeerState): number {
    if (peer.reidGallery.length === 0) return 0;
    let bestSim = -1;

    for (const view of peer.reidGallery) {
      let embSim = 0;
      let hasEmb = false;
      if (mem.emb64 && mem.emb64.length === 64 && view.emb64 && view.emb64.length === 64) {
        let dot = 0;
        for (let i = 0; i < 64; i++) dot += mem.emb64[i] * view.emb64[i];
        embSim = clamp(dot, -1, 1);
        hasEmb = true;
      }

      let labSim = 0;
      let hasLab = false;
      if (mem.lab6 && mem.lab6.length >= 6 && view.lab6.length >= 6) {
        // Upper garment (65% weight) + Lower garment (35% weight), chroma-weighted CIE-Lab
        const duL = (mem.lab6[0] - view.lab6[0]) / 255;
        const duA = (mem.lab6[1] - view.lab6[1]) / 255;
        const duB = (mem.lab6[2] - view.lab6[2]) / 255;
        const dlL = (mem.lab6[3] - view.lab6[3]) / 255;
        const dlA = (mem.lab6[4] - view.lab6[4]) / 255;
        const dlB = (mem.lab6[5] - view.lab6[5]) / 255;

        const dUpSq = 0.35 * duL * duL + 1.55 * duA * duA + 1.55 * duB * duB;
        const dLoSq = 0.35 * dlL * dlL + 1.55 * dlA * dlA + 1.55 * dlB * dlB;
        const weightedDistSq = 0.65 * dUpSq + 0.35 * dLoSq;
        labSim = Math.exp(-weightedDistSq * 14.0);
        hasLab = true;
      }

      const sim =
        hasEmb && hasLab
          ? 0.72 * embSim + 0.28 * labSim
          : hasEmb
            ? embSim
            : hasLab
              ? labSim
              : 0;
      if (sim > bestSim) bestSim = sim;
    }

    if (bestSim < 0) return 0;
    return bestSim - 0.52;
  }

  private updateCircularCompassBias(peer: PeerState, measuredBiasRad: number, alpha: number): void {
    if (peer.compassBiasSamples === 0) {
      peer.compassBiasRad = measuredBiasRad;
      peer.compassBiasSamples = 1;
      return;
    }
    const lr = peer.compassBiasSamples < 10 ? 0.22 : alpha;
    const sinMix = (1 - lr) * Math.sin(peer.compassBiasRad) + lr * Math.sin(measuredBiasRad);
    const cosMix = (1 - lr) * Math.cos(peer.compassBiasRad) + lr * Math.cos(measuredBiasRad);
    peer.compassBiasRad = Math.atan2(sinMix, cosMix);
    peer.compassBiasSamples++;
  }

  private resolvePendingShots(
    tracks: TrackedTarget[],
    assignments: Map<number, ZmifAssignment>,
    nowMs: number,
  ): ResolvedRetroactiveShot[] {
    if (this.pendingShots.length === 0) return [];
    const resolved: ResolvedRetroactiveShot[] = [];
    const trackMap = new Map(tracks.map((t) => [t.trackId, t]));

    for (let i = this.pendingShots.length - 1; i >= 0; i--) {
      const pending = this.pendingShots[i];
      const ageMs = nowMs - pending.shotLocalTsMs;
      const assign = assignments.get(pending.trackId);
      const track = trackMap.get(pending.trackId);

      if (assign && assign.nullPosterior >= ZMIF_BYSTANDER_REJECT_MIN) {
        this.pendingShots.splice(i, 1);
        resolved.push({
          shot: pending,
          status: 'BYSTANDER_REJECTED',
          victimPeerId: null,
          posterior: assign.nullPosterior,
        });
        continue;
      }

      if (
        assign &&
        assign.assignedPeerId !== null &&
        assign.posterior >= ZMIF_LOCK_POSTERIOR_MIN &&
        assign.margin >= ZMIF_LOCK_MARGIN_MIN &&
        assign.nullPosterior < 0.55
      ) {
        this.pendingShots.splice(i, 1);
        resolved.push({
          shot: pending,
          status: 'RESOLVED',
          victimPeerId: assign.assignedPeerId,
          posterior: assign.posterior,
        });
        continue;
      }

      if (
        this.peers.size === 1 &&
        track &&
        (track.phoneUpScore >= 0.65 || (track.keypoints === null && track.phoneUpScore >= 0.48)) &&
        (assign?.nullPosterior ?? 0) < 0.55
      ) {
        const solePeerId = this.peers.keys().next().value as number;
        this.pendingShots.splice(i, 1);
        resolved.push({
          shot: pending,
          status: 'RESOLVED',
          victimPeerId: solePeerId,
          posterior: Math.max(0.82, assign?.posterior ?? 0.82),
        });
        continue;
      }

      if (ageMs > ZMIF_RETROACTIVE_WINDOW_MS) {
        this.pendingShots.splice(i, 1);
        resolved.push({
          shot: pending,
          status: 'EXPIRED',
          victimPeerId: null,
          posterior: assign?.posterior ?? 0,
        });
      }
    }

    return resolved;
  }
}
