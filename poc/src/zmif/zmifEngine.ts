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
  emb64: Float32Array;
  lab6: Uint8Array;
}

interface PeerState {
  peerId: number;
  callsign: string;
  samples: PeerKinSample[];
  latest: PeerKinSample | null;
  lastSeenMs: number;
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
 * Z-MIF: Zero-Calibration Multi-Modal Bayesian Identity Fusion Engine.
 *
 * Identifies which visual silhouette belongs to which networked player with ZERO calibration:
 *  1) 2.5s (50-sample @ 20 Hz) lag-tolerant 3-channel Visual<->IMU NCC (vert, horiz, yaw)
 *  2) Mutual Line-of-Sight geometry + online circular EMA indoor compass bias learning
 *  3) Action micro-event synchronization (PKT_SHOT_EVENT within +-80 ms + phoneUp posture)
 *  4) Online Visual Re-ID hook (64B compressed embedding + 6B CIE-Lab descriptor)
 *  5) Explicit Null Class Ø bystander filter + global 1-to-1 Hungarian assignment
 *  6) 3-Tier Cold-Start Policy & Retroactive Track-Lock Buffer (<= 1.5 s)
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

  public getActivePeerIds(): number[] {
    return Array.from(this.peers.keys());
  }

  public getPeerCompassBiasDeg(peerId: number): number {
    const p = this.peers.get(peerId);
    return p ? (p.compassBiasRad * 180) / Math.PI : 0;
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

    const sample: PeerKinSample = {
      tsMs: localNowMs,
      accelV: pkt.accelV,
      accelH: pkt.accelH,
      yawRateRad: (pkt.yawRateDegPerSec * Math.PI) / 180,
      headingRad: (pkt.headingDeg * Math.PI) / 180,
      pitchRad: (pkt.pitchDeg * Math.PI) / 180,
      seeingTarget: (pkt.postureFlags & POSTURE_FLAG_SEEING_TARGET) !== 0,
      isAlive: (pkt.postureFlags & POSTURE_FLAG_ALIVE) !== 0,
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
    if (normSq > 1e-6) {
      const inv = 1 / Math.sqrt(normSq);
      for (let i = 0; i < 64; i++) emb[i] *= inv;
    }

    const lab6 = new Uint8Array(6);
    lab6.set(pkt.labUpperLower.subarray(0, 6));
    peer.reidGallery.push({ emb64: emb, lab6 });
    if (peer.reidGallery.length > 5) {
      peer.reidGallery.shift();
    }
  }

  /** Optionally attaches an online appearance descriptor to a local visual track. */
  public setTrackAppearance(
    trackId: number,
    lab6: Uint8Array | null,
    emb64: Float32Array | null = null,
  ): void {
    const mem = this.trackMem.get(trackId);
    if (!mem) return;
    mem.lab6 = lab6;
    mem.emb64 = emb64;
  }

  /**
   * Executes one 20 Hz Z-MIF Bayesian update cycle:
   *  - Updates 2.5s visual kinematic ring buffers
   *  - Computes S_kin, S_los, S_act, S_reid + Null bystander log-odds
   *  - Solves global 1-to-1 Hungarian assignment with K dummy Null columns
   *  - Learns indoor compass bias online when lock posterior > 0.80
   *  - Resolves any pending Cold-Start Retroactive Track-Lock shots (<= 1.5s)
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
    const activeTrackIds = new Set<number>();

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

    // Horizontal normalized focal length from 62 deg vertical FoV
    const fyNorm = 0.5 / Math.tan(((62 * Math.PI) / 180) * 0.5);
    const fxNorm = fyNorm / Math.max(0.5, aspect);
    const selfHeadingRad = (selfImu.headingDeg * Math.PI) / 180;
    const selfHasCompass = selfImu.hasCompass ?? selfImu.source === 'sensor';

    // Track per-pair diagnostics for HUD/testing
    const pairScores = new Map<string, { kin: number; los: number; reid: number }>();

    // 1. Update visual ring buffers & Bayesian log-odds per track
    for (const track of tracks) {
      activeTrackIds.add(track.trackId);
      let mem = this.trackMem.get(track.trackId);
      if (!mem) {
        mem = {
          trackId: track.trackId,
          samples: [],
          lastShoulderAngleRad: track.shoulderAngleRad ?? null,
          lastSampleTsMs: nowMs,
          logOdds: new Map<number | 'NULL', number>(),
          lastSeenMs: nowMs,
          lab6: null,
          emb64: null,
        };
        this.trackMem.set(track.trackId, mem);
      }

      const dtSec = Math.max(0.02, Math.min(0.25, (nowMs - mem.lastSampleTsMs) / 1000));
      // Normalize by estimated FULL-body height so peeking behind a sofa doesn't amplify micro-jitter 5x!
      const normH = track.isPartiallyOccluded
        ? Math.max(0.42, track.bbox.h * 2.1)
        : Math.max(0.20, track.bbox.h);
      // Invert Y so upward motion (stand up / peek / jump) is positive, matching IMU +accelV!
      const vertAccelVis = -track.vertAccel / normH;
      const horizEnergyVis = Math.hypot(track.velTrue[0], track.velTrue[1]) / normH;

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
        vertAccel: vertAccelVis,
        horizEnergy: horizEnergyVis,
        yawRate: yawRateVis,
      });
      if (mem.samples.length > ZMIF_BUFFER_CAPACITY) {
        mem.samples.shift();
      }

      // Compute track motion variance for bystander inconsistency test
      const visVertArr = mem.samples.map((s) => s.vertAccel);
      const visHorizArr = mem.samples.map((s) => s.horizEnergy);
      const visYawArr = mem.samples.map((s) => s.yawRate);
      const visVertStd = computeMeanStd(visVertArr).std;
      const visHorizStd = computeMeanStd(visHorizArr).std;
      const isTrackMoving = mem.samples.length >= 10 && (visVertStd > 0.45 || visHorizStd > 0.12);

      // Visual bearing relative to shooter camera axis
      const bearingRad = Math.atan2(track.center[0] - 0.5, fxNorm);
      const absBearingToTrackRad = selfHeadingRad + bearingRad;
      const facingScore = track.facingScore ?? 0.5;

      let maxKinAcrossPeers = -1.0;
      let anyPeerHasLiveMotion = false;

      for (const peer of peerList) {
        // Channel 1: 3-channel lag-tolerant Visual<->IMU NCC
        const { score: sKin, active: kinActive, peerMoving } = this.computeKinematicScore(
          visVertArr,
          visHorizArr,
          visYawArr,
          peer.samples,
        );
        if (peerMoving) anyPeerHasLiveMotion = true;
        if (sKin > maxKinAcrossPeers) maxKinAcrossPeers = sKin;
        // Center active NCC around the finite-window max-lag noise floor (0.35) so true matches
        // gain strong positive log-odds while uncorrelated moving peers receive negative evidence.
        // Only apply negative kinematic evidence when the peer actually has live IMU variance!
        const kinEvidence =
          kinActive && peerMoving ? clamp((sKin - 0.35) / 0.65, -1, 1) : 0;

        // Channel 2: Mutual Line-of-Sight geometry (only when BOTH devices have live compass heading!)
        const sLos =
          selfHasCompass && peer.latest?.hasCompass
            ? this.computeMutualLosScore(track, facingScore, absBearingToTrackRad, peer)
            : 0;

        // Channel 3: Action micro-event sync (+1.8 log-odds impulsive boost)
        const actionBoost = this.consumeActionSyncBoost(track, peer, nowMs);

        // Channel 4: Online Visual Re-ID score
        const sReid = this.computeOnlineReIdScore(mem, peer);

        const hasGallery = peer.reidGallery.length > 0 && (mem.emb64 !== null || mem.lab6 !== null);
        const wKin = hasGallery ? 0.35 : 0.55;
        const wLos = hasGallery ? 0.15 : 0.25;
        const wReid = hasGallery ? 0.30 : 0.0;

        const deltaContinuous = 2.2 * (wKin * kinEvidence + wLos * sLos + wReid * sReid);
        const prevL = mem.logOdds.get(peer.peerId) ?? 0.0;
        const nextL = clamp(ZMIF_GAMMA * prevL + deltaContinuous + actionBoost, -ZMIF_L_MAX, ZMIF_L_MAX);
        mem.logOdds.set(peer.peerId, nextL);

        pairScores.set(`${track.trackId}:${peer.peerId}`, {
          kin: sKin,
          los: sLos,
          reid: sReid,
        });
      }

      // Null Class Ø (Bystander Classifier)
      let deltaNull = 0.0;
      if (track.phoneUpScore < 0.25) {
        deltaNull += 0.35;
      } else if (track.phoneUpScore > 0.70) {
        deltaNull -= 0.45;
      } else if (track.isPartiallyOccluded && track.phoneUpScore >= 0.40 && facingScore >= 0.70) {
        // Player peeking head/shoulders directly at shooter over cover (wrists hidden behind sofa):
        // gently suppresses Null bystander class without biasing between competing peers in multi-player.
        deltaNull -= 0.18;
      }
      // Uncorrelated motion implies bystander when pose clearly shows lowered arms (phoneUpScore < 0.45),
      // OR when multiple peers exist and peer IMU is active (never falsely mark the sole 1v1 opponent as
      // bystander when pose keypoints are unavailable so `phoneUpScore === 0.5`).
      if (
        isTrackMoving &&
        peerList.length > 0 &&
        maxKinAcrossPeers < 0.15 &&
        (track.phoneUpScore < 0.45 || (peerList.length > 1 && (track.phoneUpScore < 0.65 || anyPeerHasLiveMotion)))
      ) {
        deltaNull += 0.40;
      }
      const prevNull = mem.logOdds.get('NULL') ?? 0.0;
      mem.logOdds.set('NULL', clamp(ZMIF_GAMMA * prevNull + deltaNull, -ZMIF_L_MAX, ZMIF_L_MAX));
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

        // Numerically stable softmax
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

        // Build K x (N + K) cost matrix: columns [0..N-1] are real peers, [N..N+K-1] are dummy NULL columns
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

        // Margin against second-best competing class (either next peer or NULL)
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

        // 3. Online Indoor Compass Bias Learning when high-confidence lock + mutual sighting + valid compasses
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
   * Evaluates player identity at shot trigger time using the 3-Tier Cold-Start Policy
   * from 02-core-algorithm-z-mif-and-occlusion.md §3.4.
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

    // Tier 3: Bystander Rejection (always safe, even in 1v1!)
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

    // Spec §3.4 1v1 Fast-Path: with 1 remote peer & non-bystander, lock immediately when:
    //  - holding phone up (phoneUp >= 0.65),
    //  - peeking head/shoulders facing camera over cover (wrists occluded), OR
    //  - pose model is off on mobile (`keypoints === null`, neutral phoneUp === 0.50 -> non-bystander!).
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
        reason: isPeekingOverCoverFacing && track.phoneUpScore < 0.65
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
    visHoriz: number[],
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
    const resH = computeLagTolerantChannelNCC(visHoriz, imuHoriz, ZMIF_MAX_LAG_SAMPLES);
    const resY = computeLagTolerantChannelNCC(visYaw, imuYaw, ZMIF_MAX_LAG_SAMPLES);

    const peerMoving = resV.stdU > 0.15 || resH.stdU > 0.08 || resY.stdU > 0.08;

    // Variance gates prevent correlating static noise
    const gV = sigmoid((resV.stdX - 0.35) / 0.15);
    const gH = sigmoid((resH.stdX - 0.08) / 0.04);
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
    if (track.phoneUpScore < 0.50 || peer.recentShots.length === 0) return 0;
    let boost = 0;
    for (const ev of peer.recentShots) {
      if (Math.abs(nowMs - ev.localTsMs) <= 100 && !ev.consumedByTracks.has(track.trackId)) {
        ev.consumedByTracks.add(track.trackId);
        // Exact +1.8 impulsive log-odds boost per synchronized shot event
        boost += 1.8;
      }
    }
    return boost;
  }

  private computeOnlineReIdScore(mem: TrackMemory, peer: PeerState): number {
    if (peer.reidGallery.length === 0) return 0;
    let bestSim = -1;

    for (const view of peer.reidGallery) {
      let embSim = 0;
      let hasEmb = false;
      if (mem.emb64 && mem.emb64.length === 64) {
        let dot = 0;
        for (let i = 0; i < 64; i++) dot += mem.emb64[i] * view.emb64[i];
        embSim = clamp(dot, -1, 1);
        hasEmb = true;
      }

      let labSim = 0;
      let hasLab = false;
      if (mem.lab6 && mem.lab6.length === 6) {
        let distSq = 0;
        for (let i = 0; i < 6; i++) {
          const d = (mem.lab6[i] - view.lab6[i]) / 255;
          distSq += d * d;
        }
        labSim = Math.exp(-distSq * 4.5);
        hasLab = true;
      }

      const sim =
        hasEmb && hasLab
          ? 0.80 * embSim + 0.20 * labSim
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
    // Faster warm-up for first 10 samples, then smooth 0.05 EMA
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

      // Also resolve via 1v1 fast-path if phoneUp became visible during the 1.5s window
      if (
        this.peers.size === 1 &&
        track &&
        track.phoneUpScore >= 0.65 &&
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
