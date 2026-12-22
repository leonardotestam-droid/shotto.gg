import type { LoadoutType } from '../audio/tactileAudio';
import type { HitZone } from '../cv/types';

/** Exact binary packet IDs from 03-system-architecture-and-webrtc.md §4.2 + State Sync heartbeat */
export const PKT_TYPE_KINEMATIC_TELEMETRY = 0x01;
export const PKT_TYPE_SHOT_EVENT = 0x02;
export const PKT_TYPE_HIT_CONFIRM = 0x03;
export const PKT_TYPE_REID_SIGNATURE = 0x04;
export const PKT_TYPE_CLOCK_SYNC = 0x05;
export const PKT_TYPE_STATE_SYNC = 0x06;

/** Exact wire payload sizes (bytes, Little-Endian) */
export const SIZE_KINEMATIC_TELEMETRY = 44;
export const SIZE_SHOT_EVENT = 48;
export const SIZE_HIT_CONFIRM = 24;
export const SIZE_REID_SIGNATURE = 80;
export const SIZE_CLOCK_SYNC = 20;
export const SIZE_STATE_SYNC = 24;

/** Estimated SCTP + DTLS + UDP wire overhead per datagram for bandwidth telemetry */
export const WEBRTC_DATAGRAM_OVERHEAD_BYTES = 28;

/** Bitflags for PKT_KINEMATIC_TELEMETRY.postureFlags */
export const POSTURE_FLAG_SEEING_TARGET = 1 << 0;
export const POSTURE_FLAG_ALIVE = 1 << 1;
export const POSTURE_FLAG_CROUCHING = 1 << 2;
export const POSTURE_FLAG_RELOADING = 1 << 3;
export const POSTURE_FLAG_PHONE_UP = 1 << 4;
export const POSTURE_FLAG_FIRING = 1 << 5;
export const POSTURE_FLAG_HAS_COMPASS = 1 << 6;

/** Bitflags for PKT_SHOT_EVENT.occlFlags */
export const OCCL_FLAG_PARTIAL = 1 << 0;
export const OCCL_FLAG_PHONE_UP = 1 << 1;
export const OCCL_FLAG_RETRO_PENDING = 1 << 2;
export const OCCL_FLAG_RETRO_RESOLVED = 1 << 3;

/** Hit resolution modes for PKT_HIT_CONFIRM.resMode */
export const RES_MODE_IMMEDIATE = 0;
export const RES_MODE_RETROACTIVE = 1;
export const RES_MODE_REJECTED_ANTICHEAT = 2;
export const RES_MODE_REJECTED_BYSTANDER = 3;
export const RES_MODE_REJECTED_COVER = 4;
export const RES_MODE_RESPAWN_SYNC = 5;
export const RES_MODE_MATCH_RESET = 6;
export const RES_MODE_REJECTED_SPAWN_SHIELD = 7;
export const RES_MODE_REJECTED_VICTIM_DEAD = 8;
export const RES_MODE_RESYNC_REQUIRED = 9;

/** Match state flags packed inside PKT_HIT_CONFIRM.rsv byte 2 */
export const HIT_FLAG_ELIMINATED = 1 << 0;
export const HIT_FLAG_MATCH_OVER = 1 << 1;
export const HIT_FLAG_RESPAWNED = 1 << 2;
export const HIT_FLAG_SHOOTER_WINS = 1 << 3;
export const HIT_FLAG_RESYNC_CLOCK = 1 << 4;

/** Bitflags packed inside PKT_STATE_SYNC byte 3 */
export const STATE_FLAG_HOST_ALIVE = 1 << 0;
export const STATE_FLAG_GUEST_ALIVE = 1 << 1;
export const STATE_FLAG_MATCH_OVER = 1 << 2;

export const WEAPON_TO_ID: Record<LoadoutType, number> = {
  rifle: 0,
  pistol: 1,
  hands: 2,
};

export const ID_TO_WEAPON: Record<number, LoadoutType> = {
  0: 'rifle',
  1: 'pistol',
  2: 'hands',
};

export const HIT_ZONE_TO_ID: Record<HitZone, number> = {
  MISS: 0,
  COVER_BLOCKED: 1,
  HEAD: 2,
  TORSO: 3,
  LIMB: 4,
};

export const ID_TO_HIT_ZONE: Record<number, HitZone> = {
  0: 'MISS',
  1: 'COVER_BLOCKED',
  2: 'HEAD',
  3: 'TORSO',
  4: 'LIMB',
};

export interface KinematicTelemetryPacket {
  type: typeof PKT_TYPE_KINEMATIC_TELEMETRY;
  peerId: number;
  seq: number;
  tsMs: number;
  /** Compass heading in degrees wrapped to [-180, 180) */
  headingDeg: number;
  /** Pitch in degrees [-180, 180] */
  pitchDeg: number;
  /** Yaw angular rate in deg/s */
  yawRateDegPerSec: number;
  /** Horizontal linear acceleration RMS (m/s^2) */
  accelH: number;
  /** Vertical linear acceleration (m/s^2, gravity removed) */
  accelV: number;
  /** Step cadence in Hz */
  stepFreqHz: number;
  postureFlags: number;
  visCount: number;
  /** Bearing in degrees toward primary visible person target */
  primaryBearingDeg: number;
  /** Distance in cm toward primary visible person target */
  primaryDistCm: number;
  /** 8 compact quantized kinematic samples */
  compactStepWin: Uint16Array;
}

export interface ShotEventPacket {
  type: typeof PKT_TYPE_SHOT_EVENT;
  shooterId: number;
  shotSeq: number;
  clientShotTs: number;
  weaponId: number;
  hitZoneId: number;
  cand1Id: number;
  cand1Prob: number; // 0..255
  cand2Id: number;
  cand2Prob: number; // 0..255
  trackLocalId: number;
  aimHeadingDeg: number;
  aimPitchDeg: number;
  estDistCm: number;
  maskCovX1000: number;
  reidHash8: Uint8Array; // length 8
  frameHash: number;
  shooterYawRateDegPerSec: number;
  depthConfX1000: number;
  occlFlags: number;
}

export interface HitConfirmPacket {
  type: typeof PKT_TYPE_HIT_CONFIRM;
  shooterId: number;
  victimId: number;
  hitZoneId: number;
  shotSeq: number;
  dmg: number;
  victimHp: number;
  serverTs: number;
  resMode: number;
  confByte: number;
  stateHash: number;
  shooterScore: number;
  victimScore: number;
  matchFlags: number;
  /** Incoming shot angle relative to victim heading in degrees [0, 360) */
  incomingAngleDeg: number;
}

export interface ReIdSignaturePacket {
  type: typeof PKT_TYPE_REID_SIGNATURE;
  subjectId: number;
  observerId: number;
  confByte: number;
  tsMs: number;
  pcaEmb64: Int8Array; // length 64
  labUpperLower: Uint8Array; // length 6
  luxHint: number;
}

export interface ClockSyncPacket {
  type: typeof PKT_TYPE_CLOCK_SYNC;
  senderId: number;
  syncSeq: number;
  t1ClientSendMs: number;
  t2HostRecvMs: number;
}

/** Authoritative 2 Hz State Reconciliation Heartbeat (24 bytes Little-Endian with CRC-16). */
export interface StateSyncPacket {
  type: typeof PKT_TYPE_STATE_SYNC;
  hostPeerId: number;
  guestPeerId: number;
  hostHp: number;
  guestHp: number;
  hostAlive: boolean;
  guestAlive: boolean;
  hostScore: number;
  guestScore: number;
  hostRespawnLeftMs: number;
  guestRespawnLeftMs: number;
  hostInvulnLeftMs: number;
  guestInvulnLeftMs: number;
  matchOver: boolean;
  winnerPeerId: number;
  serverTs: number;
}

export type DecodedPacket =
  | KinematicTelemetryPacket
  | ShotEventPacket
  | HitConfirmPacket
  | ReIdSignaturePacket
  | ClockSyncPacket
  | StateSyncPacket;

function clampInt(val: number, min: number, max: number): number {
  const r = Math.round(val);
  return r < min ? min : r > max ? max : r;
}

export function wrapDeg180(deg: number): number {
  let a = ((deg + 180) % 360 + 360) % 360 - 180;
  if (a >= 180) a -= 360;
  return a;
}

/** CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) for binary datagram integrity. */
export function computeCrc16(bytes: Uint8Array, length = bytes.length): number {
  let crc = 0xffff;
  for (let i = 0; i < length; i++) {
    crc ^= bytes[i] << 8;
    for (let b = 0; b < 8; b++) {
      if ((crc & 0x8000) !== 0) {
        crc = ((crc << 1) ^ 0x1021) & 0xffff;
      } else {
        crc = (crc << 1) & 0xffff;
      }
    }
  }
  return crc;
}

export function packOcclFlags(opts: {
  isPartiallyOccluded: boolean;
  phoneUp: boolean;
  retroactivePending?: boolean;
  retroactiveResolved?: boolean;
  maskStencilHits: number;
}): number {
  let flags = 0;
  if (opts.isPartiallyOccluded) flags |= OCCL_FLAG_PARTIAL;
  if (opts.phoneUp) flags |= OCCL_FLAG_PHONE_UP;
  if (opts.retroactivePending) flags |= OCCL_FLAG_RETRO_PENDING;
  if (opts.retroactiveResolved) flags |= OCCL_FLAG_RETRO_RESOLVED;
  const stencil = clampInt(opts.maskStencilHits, 0, 5);
  flags |= (stencil & 0x07) << 4;
  return flags;
}

export function unpackOcclFlags(flags: number): {
  isPartiallyOccluded: boolean;
  phoneUp: boolean;
  retroactivePending: boolean;
  retroactiveResolved: boolean;
  maskStencilHits: number;
} {
  return {
    isPartiallyOccluded: (flags & OCCL_FLAG_PARTIAL) !== 0,
    phoneUp: (flags & OCCL_FLAG_PHONE_UP) !== 0,
    retroactivePending: (flags & OCCL_FLAG_RETRO_PENDING) !== 0,
    retroactiveResolved: (flags & OCCL_FLAG_RETRO_RESOLVED) !== 0,
    maskStencilHits: (flags >> 4) & 0x07,
  };
}

/**
 * Encodes PKT_KINEMATIC_TELEMETRY (44 bytes Little-Endian).
 */
export function encodeKinematicTelemetry(
  pkt: Omit<KinematicTelemetryPacket, 'type'>,
  outBuffer?: ArrayBuffer,
): ArrayBuffer {
  const buf = outBuffer && outBuffer.byteLength === SIZE_KINEMATIC_TELEMETRY
    ? outBuffer
    : new ArrayBuffer(SIZE_KINEMATIC_TELEMETRY);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);

  view.setUint8(0, PKT_TYPE_KINEMATIC_TELEMETRY);
  view.setUint8(1, pkt.peerId & 0xff);
  view.setUint16(2, pkt.seq & 0xffff, true);
  view.setUint32(4, pkt.tsMs >>> 0, true);
  view.setInt16(8, clampInt(wrapDeg180(pkt.headingDeg) * 100, -18000, 18000), true);
  view.setInt16(10, clampInt(pkt.pitchDeg * 100, -18000, 18000), true);
  view.setInt16(12, clampInt(pkt.yawRateDegPerSec * 10, -32768, 32767), true);
  view.setInt16(14, clampInt(pkt.accelH * 100, -32768, 32767), true);
  view.setInt16(16, clampInt(pkt.accelV * 100, -32768, 32767), true);
  view.setUint16(18, clampInt(pkt.stepFreqHz * 100, 0, 65535), true);
  view.setUint8(20, pkt.postureFlags & 0xff);
  view.setUint8(21, clampInt(pkt.visCount, 0, 255));
  view.setInt16(22, clampInt(wrapDeg180(pkt.primaryBearingDeg) * 100, -18000, 18000), true);
  view.setUint16(24, clampInt(pkt.primaryDistCm, 0, 65535), true);

  for (let i = 0; i < 8; i++) {
    const sample = pkt.compactStepWin && i < pkt.compactStepWin.length ? pkt.compactStepWin[i] : 0;
    view.setUint16(26 + i * 2, sample & 0xffff, true);
  }

  const crc = computeCrc16(bytes, 42);
  view.setUint16(42, crc, true);
  return buf;
}

export function decodeKinematicTelemetry(buf: ArrayBuffer): KinematicTelemetryPacket | null {
  if (buf.byteLength !== SIZE_KINEMATIC_TELEMETRY) return null;
  const view = new DataView(buf);
  if (view.getUint8(0) !== PKT_TYPE_KINEMATIC_TELEMETRY) return null;

  const bytes = new Uint8Array(buf);
  const expectedCrc = view.getUint16(42, true);
  const actualCrc = computeCrc16(bytes, 42);
  if (expectedCrc !== actualCrc) return null;

  const compactStepWin = new Uint16Array(8);
  for (let i = 0; i < 8; i++) {
    compactStepWin[i] = view.getUint16(26 + i * 2, true);
  }

  return {
    type: PKT_TYPE_KINEMATIC_TELEMETRY,
    peerId: view.getUint8(1),
    seq: view.getUint16(2, true),
    tsMs: view.getUint32(4, true),
    headingDeg: view.getInt16(8, true) / 100,
    pitchDeg: view.getInt16(10, true) / 100,
    yawRateDegPerSec: view.getInt16(12, true) / 10,
    accelH: view.getInt16(14, true) / 100,
    accelV: view.getInt16(16, true) / 100,
    stepFreqHz: view.getUint16(18, true) / 100,
    postureFlags: view.getUint8(20),
    visCount: view.getUint8(21),
    primaryBearingDeg: view.getInt16(22, true) / 100,
    primaryDistCm: view.getUint16(24, true),
    compactStepWin,
  };
}

/** Encodes PKT_SHOT_EVENT (48 bytes Little-Endian) with trailing CRC-16 in rsv[5..6]. */
export function encodeShotEvent(
  pkt: Omit<ShotEventPacket, 'type'>,
  outBuffer?: ArrayBuffer,
): ArrayBuffer {
  const buf = outBuffer && outBuffer.byteLength === SIZE_SHOT_EVENT
    ? outBuffer
    : new ArrayBuffer(SIZE_SHOT_EVENT);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);
  bytes.fill(0);

  view.setUint8(0, PKT_TYPE_SHOT_EVENT);
  view.setUint8(1, pkt.shooterId & 0xff);
  view.setUint16(2, pkt.shotSeq & 0xffff, true);
  view.setUint32(4, pkt.clientShotTs >>> 0, true);
  view.setUint8(8, pkt.weaponId & 0xff);
  view.setUint8(9, pkt.hitZoneId & 0xff);
  view.setUint8(10, pkt.cand1Id & 0xff);
  view.setUint8(11, clampInt(pkt.cand1Prob, 0, 255));
  view.setUint8(12, pkt.cand2Id & 0xff);
  view.setUint8(13, clampInt(pkt.cand2Prob, 0, 255));
  view.setUint16(14, pkt.trackLocalId & 0xffff, true);
  view.setInt16(16, clampInt(wrapDeg180(pkt.aimHeadingDeg) * 100, -18000, 18000), true);
  view.setInt16(18, clampInt(pkt.aimPitchDeg * 100, -18000, 18000), true);
  view.setUint16(20, clampInt(pkt.estDistCm, 0, 65535), true);
  view.setUint16(22, clampInt(pkt.maskCovX1000, 0, 1000), true);

  for (let i = 0; i < 8; i++) {
    bytes[24 + i] = pkt.reidHash8 && i < pkt.reidHash8.length ? pkt.reidHash8[i] : 0;
  }

  view.setUint32(32, pkt.frameHash >>> 0, true);
  view.setInt16(36, clampInt(pkt.shooterYawRateDegPerSec * 10, -32768, 32767), true);
  view.setUint16(38, clampInt(pkt.depthConfX1000, 0, 1000), true);
  view.setUint8(40, pkt.occlFlags & 0xff);

  const crc = computeCrc16(bytes, 46);
  view.setUint16(46, crc, true);
  return buf;
}

export function decodeShotEvent(buf: ArrayBuffer): ShotEventPacket | null {
  if (buf.byteLength !== SIZE_SHOT_EVENT) return null;
  const view = new DataView(buf);
  if (view.getUint8(0) !== PKT_TYPE_SHOT_EVENT) return null;

  const bytes = new Uint8Array(buf);
  const expectedCrc = view.getUint16(46, true);
  if (expectedCrc !== computeCrc16(bytes, 46)) return null;

  const reidHash8 = new Uint8Array(8);
  reidHash8.set(bytes.subarray(24, 32));

  return {
    type: PKT_TYPE_SHOT_EVENT,
    shooterId: view.getUint8(1),
    shotSeq: view.getUint16(2, true),
    clientShotTs: view.getUint32(4, true),
    weaponId: view.getUint8(8),
    hitZoneId: view.getUint8(9),
    cand1Id: view.getUint8(10),
    cand1Prob: view.getUint8(11),
    cand2Id: view.getUint8(12),
    cand2Prob: view.getUint8(13),
    trackLocalId: view.getUint16(14, true),
    aimHeadingDeg: view.getInt16(16, true) / 100,
    aimPitchDeg: view.getInt16(18, true) / 100,
    estDistCm: view.getUint16(20, true),
    maskCovX1000: view.getUint16(22, true),
    reidHash8,
    frameHash: view.getUint32(32, true),
    shooterYawRateDegPerSec: view.getInt16(36, true) / 10,
    depthConfX1000: view.getUint16(38, true),
    occlFlags: view.getUint8(40),
  };
}

/** Encodes PKT_HIT_CONFIRM (24 bytes Little-Endian). */
export function encodeHitConfirm(
  pkt: Omit<HitConfirmPacket, 'type'>,
  outBuffer?: ArrayBuffer,
): ArrayBuffer {
  const buf = outBuffer && outBuffer.byteLength === SIZE_HIT_CONFIRM
    ? outBuffer
    : new ArrayBuffer(SIZE_HIT_CONFIRM);
  const view = new DataView(buf);

  view.setUint8(0, PKT_TYPE_HIT_CONFIRM);
  view.setUint8(1, pkt.shooterId & 0xff);
  view.setUint8(2, pkt.victimId & 0xff);
  view.setUint8(3, pkt.hitZoneId & 0xff);
  view.setUint16(4, pkt.shotSeq & 0xffff, true);
  view.setUint16(6, clampInt(pkt.dmg, 0, 65535), true);
  view.setUint16(8, clampInt(pkt.victimHp, 0, 65535), true);
  view.setUint32(10, pkt.serverTs >>> 0, true);
  view.setUint8(14, pkt.resMode & 0xff);
  view.setUint8(15, clampInt(pkt.confByte, 0, 255));
  view.setUint32(16, pkt.stateHash >>> 0, true);

  const normAngle = ((pkt.incomingAngleDeg % 360) + 360) % 360;
  const angleByte = clampInt((normAngle / 360) * 255, 0, 255);
  view.setUint8(20, clampInt(pkt.shooterScore, 0, 255));
  view.setUint8(21, clampInt(pkt.victimScore, 0, 255));
  view.setUint8(22, pkt.matchFlags & 0xff);
  view.setUint8(23, angleByte);
  return buf;
}

export function decodeHitConfirm(buf: ArrayBuffer): HitConfirmPacket | null {
  if (buf.byteLength !== SIZE_HIT_CONFIRM) return null;
  const view = new DataView(buf);
  if (view.getUint8(0) !== PKT_TYPE_HIT_CONFIRM) return null;

  return {
    type: PKT_TYPE_HIT_CONFIRM,
    shooterId: view.getUint8(1),
    victimId: view.getUint8(2),
    hitZoneId: view.getUint8(3),
    shotSeq: view.getUint16(4, true),
    dmg: view.getUint16(6, true),
    victimHp: view.getUint16(8, true),
    serverTs: view.getUint32(10, true),
    resMode: view.getUint8(14),
    confByte: view.getUint8(15),
    stateHash: view.getUint32(16, true),
    shooterScore: view.getUint8(20),
    victimScore: view.getUint8(21),
    matchFlags: view.getUint8(22),
    incomingAngleDeg: (view.getUint8(23) / 255) * 360,
  };
}

/** Encodes PKT_REID_SIGNATURE (80 bytes Little-Endian). */
export function encodeReIdSignature(
  pkt: Omit<ReIdSignaturePacket, 'type'>,
  outBuffer?: ArrayBuffer,
): ArrayBuffer {
  const buf = outBuffer && outBuffer.byteLength === SIZE_REID_SIGNATURE
    ? outBuffer
    : new ArrayBuffer(SIZE_REID_SIGNATURE);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);
  bytes.fill(0);

  view.setUint8(0, PKT_TYPE_REID_SIGNATURE);
  view.setUint8(1, pkt.subjectId & 0xff);
  view.setUint8(2, pkt.observerId & 0xff);
  view.setUint8(3, clampInt(pkt.confByte, 0, 255));
  view.setUint32(4, pkt.tsMs >>> 0, true);

  for (let i = 0; i < 64; i++) {
    view.setInt8(8 + i, pkt.pcaEmb64 && i < pkt.pcaEmb64.length ? pkt.pcaEmb64[i] : 0);
  }
  for (let i = 0; i < 6; i++) {
    view.setUint8(72 + i, pkt.labUpperLower && i < pkt.labUpperLower.length ? pkt.labUpperLower[i] : 0);
  }
  view.setUint16(78, clampInt(pkt.luxHint, 0, 65535), true);
  return buf;
}

export function decodeReIdSignature(buf: ArrayBuffer): ReIdSignaturePacket | null {
  if (buf.byteLength !== SIZE_REID_SIGNATURE) return null;
  const view = new DataView(buf);
  if (view.getUint8(0) !== PKT_TYPE_REID_SIGNATURE) return null;

  const pcaEmb64 = new Int8Array(64);
  for (let i = 0; i < 64; i++) {
    pcaEmb64[i] = view.getInt8(8 + i);
  }
  const labUpperLower = new Uint8Array(6);
  for (let i = 0; i < 6; i++) {
    labUpperLower[i] = view.getUint8(72 + i);
  }

  return {
    type: PKT_TYPE_REID_SIGNATURE,
    subjectId: view.getUint8(1),
    observerId: view.getUint8(2),
    confByte: view.getUint8(3),
    tsMs: view.getUint32(4, true),
    pcaEmb64,
    labUpperLower,
    luxHint: view.getUint16(78, true),
  };
}

/** Encodes PKT_CLOCK_SYNC (20 bytes Little-Endian). */
export function encodeClockSync(
  pkt: Omit<ClockSyncPacket, 'type'>,
  outBuffer?: ArrayBuffer,
): ArrayBuffer {
  const buf = outBuffer && outBuffer.byteLength === SIZE_CLOCK_SYNC
    ? outBuffer
    : new ArrayBuffer(SIZE_CLOCK_SYNC);
  const view = new DataView(buf);

  view.setUint8(0, PKT_TYPE_CLOCK_SYNC);
  view.setUint8(1, pkt.senderId & 0xff);
  view.setUint16(2, pkt.syncSeq & 0xffff, true);
  view.setFloat64(4, pkt.t1ClientSendMs, true);
  view.setFloat64(12, pkt.t2HostRecvMs, true);
  return buf;
}

export function decodeClockSync(buf: ArrayBuffer): ClockSyncPacket | null {
  if (buf.byteLength !== SIZE_CLOCK_SYNC) return null;
  const view = new DataView(buf);
  if (view.getUint8(0) !== PKT_TYPE_CLOCK_SYNC) return null;

  return {
    type: PKT_TYPE_CLOCK_SYNC,
    senderId: view.getUint8(1),
    syncSeq: view.getUint16(2, true),
    t1ClientSendMs: view.getFloat64(4, true),
    t2HostRecvMs: view.getFloat64(12, true),
  };
}

/** Encodes PKT_STATE_SYNC (24 bytes Little-Endian with CRC-16). */
export function encodeStateSync(
  pkt: Omit<StateSyncPacket, 'type'>,
  outBuffer?: ArrayBuffer,
): ArrayBuffer {
  const buf = outBuffer && outBuffer.byteLength === SIZE_STATE_SYNC
    ? outBuffer
    : new ArrayBuffer(SIZE_STATE_SYNC);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);
  bytes.fill(0);

  let flags = 0;
  if (pkt.hostAlive) flags |= STATE_FLAG_HOST_ALIVE;
  if (pkt.guestAlive) flags |= STATE_FLAG_GUEST_ALIVE;
  if (pkt.matchOver) flags |= STATE_FLAG_MATCH_OVER;

  view.setUint8(0, PKT_TYPE_STATE_SYNC);
  view.setUint8(1, pkt.hostPeerId & 0xff);
  view.setUint8(2, pkt.guestPeerId & 0xff);
  view.setUint8(3, flags & 0xff);
  view.setUint8(4, pkt.winnerPeerId & 0xff);
  view.setUint8(5, clampInt(pkt.hostScore, 0, 255));
  view.setUint8(6, clampInt(pkt.guestScore, 0, 255));
  view.setUint8(7, clampInt(pkt.hostHp, 0, 255));
  view.setUint8(8, clampInt(pkt.guestHp, 0, 255));
  view.setUint8(9, 0);
  view.setUint16(10, clampInt(pkt.hostRespawnLeftMs, 0, 65535), true);
  view.setUint16(12, clampInt(pkt.guestRespawnLeftMs, 0, 65535), true);
  view.setUint16(14, clampInt(pkt.hostInvulnLeftMs, 0, 65535), true);
  view.setUint16(16, clampInt(pkt.guestInvulnLeftMs, 0, 65535), true);
  view.setUint32(18, pkt.serverTs >>> 0, true);

  const crc = computeCrc16(bytes, 22);
  view.setUint16(22, crc, true);
  return buf;
}

export function decodeStateSync(buf: ArrayBuffer): StateSyncPacket | null {
  if (buf.byteLength !== SIZE_STATE_SYNC) return null;
  const view = new DataView(buf);
  if (view.getUint8(0) !== PKT_TYPE_STATE_SYNC) return null;

  const bytes = new Uint8Array(buf);
  const expectedCrc = view.getUint16(22, true);
  if (expectedCrc !== computeCrc16(bytes, 22)) return null;

  const flags = view.getUint8(3);
  return {
    type: PKT_TYPE_STATE_SYNC,
    hostPeerId: view.getUint8(1),
    guestPeerId: view.getUint8(2),
    hostAlive: (flags & STATE_FLAG_HOST_ALIVE) !== 0,
    guestAlive: (flags & STATE_FLAG_GUEST_ALIVE) !== 0,
    matchOver: (flags & STATE_FLAG_MATCH_OVER) !== 0,
    winnerPeerId: view.getUint8(4),
    hostScore: view.getUint8(5),
    guestScore: view.getUint8(6),
    hostHp: view.getUint8(7),
    guestHp: view.getUint8(8),
    hostRespawnLeftMs: view.getUint16(10, true),
    guestRespawnLeftMs: view.getUint16(12, true),
    hostInvulnLeftMs: view.getUint16(14, true),
    guestInvulnLeftMs: view.getUint16(16, true),
    serverTs: view.getUint32(18, true),
  };
}

/** Universal binary dispatcher by byte 0 packet type. */
export function decodeBinaryPacket(buf: ArrayBuffer): DecodedPacket | null {
  if (buf.byteLength < 1) return null;
  const type = new DataView(buf).getUint8(0);
  switch (type) {
    case PKT_TYPE_KINEMATIC_TELEMETRY:
      return decodeKinematicTelemetry(buf);
    case PKT_TYPE_SHOT_EVENT:
      return decodeShotEvent(buf);
    case PKT_TYPE_HIT_CONFIRM:
      return decodeHitConfirm(buf);
    case PKT_TYPE_REID_SIGNATURE:
      return decodeReIdSignature(buf);
    case PKT_TYPE_CLOCK_SYNC:
      return decodeClockSync(buf);
    case PKT_TYPE_STATE_SYNC:
      return decodeStateSync(buf);
    default:
      return null;
  }
}
