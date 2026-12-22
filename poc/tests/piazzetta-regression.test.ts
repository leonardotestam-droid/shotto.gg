import { describe, expect, it, vi } from 'vitest';
import { extractMaskClothingLab6, rgbToCieLabByte } from '../src/cv/appearanceReid';
import {
  applyHomography,
  computeGyroHomographyFromAngles,
  estimateVerticalFovDeg,
} from '../src/cv/homography';
import {
  SCENE_RGB_LEN,
  computeSceneCoherency,
} from '../src/cv/sceneCoherencyGuard';
import {
  EgoCompensatedTracker,
  analyzeMaskOcclusion,
  classifyAnatomicalZoneFromMask,
  evaluateShotOnReticle,
  extractMaskAnatomyProfile,
} from '../src/cv/trackerAndHitEngine';
import type { ImuSample, PersonMask, TrackedTarget } from '../src/cv/types';
import { computeVisibleVideoCrop } from '../src/cv/yoloEngine';
import { MatchAuthority } from '../src/game/matchAuthority';
import { applyStateSyncToHudState, createInitialPvpHudState } from '../src/game/pvpHudState';
import {
  HIT_FLAG_RESYNC_CLOCK,
  HIT_ZONE_TO_ID,
  PKT_TYPE_KINEMATIC_TELEMETRY,
  PKT_TYPE_SHOT_EVENT,
  PKT_TYPE_STATE_SYNC,
  POSTURE_FLAG_ALIVE,
  POSTURE_FLAG_PHONE_UP,
  POSTURE_FLAG_RELOADING,
  RES_MODE_IMMEDIATE,
  RES_MODE_REJECTED_COVER,
  RES_MODE_REJECTED_SPAWN_SHIELD,
  RES_MODE_REJECTED_VICTIM_DEAD,
  SIZE_STATE_SYNC,
  decodeBinaryPacket,
  decodeStateSync,
  encodeStateSync,
  packOcclFlags,
  type KinematicTelemetryPacket,
  type ShotEventPacket,
} from '../src/net/binaryProtocol';
import { ClockSynchronizer } from '../src/net/clockSync';
import { WebRtcMeshTransport } from '../src/net/webrtcTransport';
import { ImuController, remapGyroToCameraAxes } from '../src/sensors/imuController';
import { ZmifIdentityEngine } from '../src/zmif/zmifEngine';

const ZERO_IMU: ImuSample = {
  timestampMs: 1000,
  wx: 0,
  wy: 0,
  wz: 0,
  ax: 0,
  ay: 0,
  az: 0,
  headingDeg: 0,
  hasCompass: false,
  pitchDeg: 0,
  rollDeg: 0,
  source: 'sensor',
};

/** Builds a realistic standing human silhouette (narrow head dome, shoulders/torso, two separated legs). */
function makeStandingHumanMask(w: number, h: number, cx = 0.50, topV = 0.18, botV = 0.86): PersonMask {
  const data = new Float32Array(w * h);
  const fullH = botV - topV;
  for (let y = 0; y < h; y++) {
    const v = (y + 0.5) / h;
    if (v < topV || v > botV) continue;
    const relY = (v - topV) / fullH;
    for (let x = 0; x < w; x++) {
      const u = (x + 0.5) / w;
      let fg = false;
      if (relY <= 0.16) {
        // Head dome (narrower than torso -> open air on left & right inside bbox!)
        fg = Math.abs(u - cx) <= 0.042;
      } else if (relY <= 0.21) {
        // Neck
        fg = Math.abs(u - cx) <= 0.028;
      } else if (relY <= 0.55) {
        // Shoulders & Torso
        fg = Math.abs(u - cx) <= 0.105;
      } else {
        // Two separated legs with open air gap between them!
        const leftLeg = u >= cx - 0.085 && u <= cx - 0.025;
        const rightLeg = u >= cx + 0.025 && u <= cx + 0.085;
        fg = leftLeg || rightLeg;
      }
      if (fg) data[y * w + x] = 0.96;
    }
  }
  return { width: w, height: h, data };
}

function makeShot(overrides: Partial<ShotEventPacket> = {}): ShotEventPacket {
  return {
    type: PKT_TYPE_SHOT_EVENT,
    shooterId: 1,
    shotSeq: 1,
    clientShotTs: 1000,
    weaponId: 1, // pistol (12 rounds, 28 dmg)
    hitZoneId: HIT_ZONE_TO_ID.TORSO,
    cand1Id: 2,
    cand1Prob: 242,
    cand2Id: 0,
    cand2Prob: 0,
    trackLocalId: 1,
    aimHeadingDeg: 0,
    aimPitchDeg: 0,
    estDistCm: 520,
    maskCovX1000: 820,
    reidHash8: new Uint8Array(8),
    frameHash: 98765,
    shooterYawRateDegPerSec: 0,
    depthConfX1000: 850,
    occlFlags: packOcclFlags({ isPartiallyOccluded: false, phoneUp: true, maskStencilHits: 5 }),
    ...overrides,
  };
}

function makeTelemetry(peerId: number, tsMs: number, overrides: Partial<KinematicTelemetryPacket> = {}): KinematicTelemetryPacket {
  return {
    type: PKT_TYPE_KINEMATIC_TELEMETRY,
    peerId,
    seq: tsMs & 0xffff,
    tsMs,
    headingDeg: 0,
    pitchDeg: 0,
    yawRateDegPerSec: 0,
    accelH: 0,
    accelV: 0,
    stepFreqHz: 0,
    postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP,
    visCount: 1,
    primaryBearingDeg: 0,
    primaryDistCm: 600,
    compactStepWin: new Uint16Array(8),
    ...overrides,
  };
}

describe('Piazzetta Regression Gate — All 7 Real-World Field Guarantees', () => {
  it('Test 1 (No Random Shield in Open Air): air beside head or between legs is MISS, real low wall/sofa & wall corner is COVER_BLOCKED', () => {
    const mask = makeStandingHumanMask(160, 200, 0.50, 0.18, 0.86);
    const bbox = { x: 0.39, y: 0.18, w: 0.22, h: 0.68 };
    const standingTarget: TrackedTarget = {
      id: 1,
      trackId: 1,
      score: 0.93,
      bbox,
      mask,
      maskCoverageRatio: 0.62,
      keypoints: null,
      estDistanceM: 4.5,
      isPartiallyOccluded: false,
      ageFrames: 12,
      missedFrames: 0,
      center: [0.50, 0.52],
      velTrue: [0, 0],
      vertAccel: 0,
      phoneUpScore: 0.5,
      captureTsMs: 1000,
      lastCvTimestampMs: 1000,
    };

    const occlStanding = analyzeMaskOcclusion(mask, bbox, null, false);
    expect(occlStanding.hasBottomCover).toBe(false);
    expect(occlStanding.hasLeftCover).toBe(false);
    expect(occlStanding.hasRightCover).toBe(false);

    // 1A. Open air right next to the head (INSIDE bbox!) -> MUST be MISS, NEVER COVER_BLOCKED!
    const airNextToHead = evaluateShotOnReticle({
      reticleUV: [0.42, 0.23],
      targets: [standingTarget],
      nowMs: 1016,
      aspect: 9 / 16,
      imu: ZERO_IMU,
      frameWidthPx: 390,
      frameHeightPx: 844,
    });
    expect(airNextToHead.hit).toBe(false);
    expect(airNextToHead.hitZone).toBe('MISS');

    // 1B. Open air directly between the legs (INSIDE bbox!) -> MUST be MISS, NEVER COVER_BLOCKED!
    const airBetweenLegs = evaluateShotOnReticle({
      reticleUV: [0.50, 0.72],
      targets: [standingTarget],
      nowMs: 1016,
      aspect: 9 / 16,
      imu: ZERO_IMU,
      frameWidthPx: 390,
      frameHeightPx: 844,
    });
    expect(airBetweenLegs.hit).toBe(false);
    expect(airBetweenLegs.hitZone).toBe('MISS');

    // 1C. Peeking over a low wall / sofa (clean horizontal cut across torso at v = 0.52) -> COVER_BLOCKED below cut!
    const mw = 160;
    const mh = 160;
    const coverData = new Float32Array(mw * mh);
    for (let y = 0; y < mh; y++) {
      const v = (y + 0.5) / mh;
      for (let x = 0; x < mw; x++) {
        const u = (x + 0.5) / mw;
        const inHead = v >= 0.26 && v <= 0.36 && Math.abs(u - 0.50) <= 0.045;
        const inChest = v > 0.36 && v <= 0.52 && Math.abs(u - 0.50) <= 0.11;
        if (inHead || inChest) coverData[y * mw + x] = 0.95;
      }
    }
    const wallTarget: TrackedTarget = {
      ...standingTarget,
      id: 2,
      trackId: 2,
      bbox: { x: 0.39, y: 0.26, w: 0.22, h: 0.26 },
      mask: { width: mw, height: mh, data: coverData },
      isPartiallyOccluded: true,
      occlusionProfile: undefined,
      anatomyProfile: undefined,
    };

    // Directly under the truncated torso behind the low wall -> COVER_BLOCKED!
    const lowWallShot = evaluateShotOnReticle({
      reticleUV: [0.50, 0.60],
      targets: [wallTarget],
      nowMs: 1016,
      aspect: 1,
      imu: ZERO_IMU,
      frameWidthPx: 400,
      frameHeightPx: 400,
    });
    expect(lowWallShot.hit).toBe(false);
    expect(lowWallShot.hitZone).toBe('COVER_BLOCKED');

    // Air beside the head of the peeking target -> STILL MISS (not shield!)
    const airBesidePeekHead = evaluateShotOnReticle({
      reticleUV: [0.41, 0.30],
      targets: [wallTarget],
      nowMs: 1016,
      aspect: 1,
      imu: ZERO_IMU,
      frameWidthPx: 400,
      frameHeightPx: 400,
    });
    expect(airBesidePeekHead.hit).toBe(false);
    expect(airBesidePeekHead.hitZone).toBe('MISS');
  });

  it('Test 2 (Distant Headshot Precision & Contour Anatomy): 4px-wide head at 9m scores HEAD hit and outstretched arm never skews head center', () => {
    // Portrait iOS mobile mask 90x160 (visible-viewport cropped!), friend standing at ~9m (head only 4px wide!)
    const mw = 90;
    const mh = 160;
    const data = new Float32Array(mw * mh);
    for (let y = 0; y < mh; y++) {
      for (let x = 0; x < mw; x++) {
        // Head at x=[43..46] (exact 4px wide!), y=[56..63] (8px tall)
        const inHead = x >= 43 && x <= 46 && y >= 56 && y <= 63;
        // Neck at x=[44..45], y=[64..65]
        const inNeck = x >= 44 && x <= 45 && y >= 64 && y <= 65;
        // Torso at x=[40..49] (10px wide), y=[66..84]
        const inTorso = x >= 40 && x <= 49 && y >= 66 && y <= 84;
        // Outstretched left arm reaching out to x=[32..39], y=[68..71] -> shifts bbox.x far left!
        const inLeftArm = x >= 32 && x <= 39 && y >= 68 && y <= 71;
        // Legs y=[85..102]
        const inLegs = y >= 85 && y <= 102 && ((x >= 41 && x <= 43) || (x >= 46 && x <= 48));
        if (inHead || inNeck || inTorso || inLeftArm || inLegs) {
          data[y * mw + x] = 0.92;
        }
      }
    }

    const mask: PersonMask = { width: mw, height: mh, data };
    const bbox = { x: 32 / mw, y: 56 / mh, w: 18 / mw, h: 47 / mh }; // bbox center is skewed left by outstretched arm!
    const distantTarget: TrackedTarget = {
      id: 1,
      trackId: 1,
      score: 0.85,
      bbox,
      mask,
      maskCoverageRatio: 0.55,
      keypoints: null, // Mobile seg-only!
      estDistanceM: 9.2,
      isPartiallyOccluded: false,
      ageFrames: 8,
      missedFrames: 0,
      center: [bbox.x + bbox.w * 0.5, bbox.y + bbox.h * 0.5],
      velTrue: [0, 0],
      vertAccel: 0,
      phoneUpScore: 0.5,
      captureTsMs: 2000,
      lastCvTimestampMs: 2000,
    };

    const anatomy = extractMaskAnatomyProfile(mask, bbox, false);
    // Real head center is at x = 45/90 = 0.50 (NOT skewed bbox center 41/90 = 0.455!)
    expect(anatomy.headCx).toBeCloseTo(45 / mw, 2);

    // Shoot dead center of the 4px distant head -> MUST score HEAD with stencil >= 3!
    const headShot = evaluateShotOnReticle({
      reticleUV: [45 / mw, 59.5 / mh],
      targets: [distantTarget],
      nowMs: 2040,
      aspect: 9 / 16,
      imu: ZERO_IMU,
      frameWidthPx: 390,
      frameHeightPx: 844,
      baseDamage: 28,
    });
    expect(headShot.hit).toBe(true);
    expect(headShot.hitZone).toBe('HEAD');
    expect(headShot.damage).toBe(56);
    expect(headShot.maskStencilHits).toBeGreaterThanOrEqual(3);

    // Shoot the outstretched arm -> MUST classify as LIMB (not TORSO/HEAD)!
    expect(classifyAnatomicalZoneFromMask(34 / mw, 69.5 / mh, distantTarget)).toBe('LIMB');
  });

  it('Test 3 (Post-Respawn Zero-Ghost 1v1 & Zero-Download CIE-Lab Re-ID): sole mobile opponent never becomes BYSTANDER after 4s respawn, while differently dressed stranger is rejected', () => {
    const zmif = new ZmifIdentityEngine();
    zmif.registerPeer(2, 'AMICO');

    const dummyMask: PersonMask = { width: 10, height: 10, data: new Float32Array(100) };
    const friendBlueLab = new Uint8Array([
      ...rgbToCieLabByte(24, 110, 235), // bright blue shirt
      ...rgbToCieLabByte(35, 38, 45),   // dark jeans
    ]);
    const strangerRedLab = new Uint8Array([
      ...rgbToCieLabByte(235, 38, 28),  // bright red jacket
      ...rgbToCieLabByte(215, 200, 150), // beige trousers
    ]);

    let now = 1000;
    // Phase A: 4 seconds of active play with noisy uncorrelated mobile WASM (5-8 Hz) + noisy peer IMU!
    for (let k = 0; k < 40; k++) {
      now += 100;
      zmif.ingestPeerTelemetry(
        makeTelemetry(2, now, {
          accelV: Math.sin(k * 1.3) * 2.2,
          accelH: Math.abs(Math.cos(k * 0.9)) * 2.5,
          postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP,
        }),
        now,
      );
      const track: TrackedTarget = {
        id: 1,
        trackId: 1,
        score: 0.88,
        bbox: { x: 0.42, y: 0.25, w: 0.16, h: 0.50 },
        mask: dummyMask,
        maskCoverageRatio: 0.8,
        keypoints: null, // Mobile seg-only!
        estDistanceM: 6.0,
        isPartiallyOccluded: false,
        clothingLab6: friendBlueLab,
        ageFrames: k + 1,
        missedFrames: 0,
        center: [0.50, 0.50],
        velTrue: [Math.sin(k * 0.4) * 0.22, Math.cos(k * 0.3) * 0.12], // Uncorrelated noisy CV velocity!
        vertAccel: Math.cos(k * 0.7) * 1.8,
        phoneUpScore: 0.5,
        captureTsMs: now,
        lastCvTimestampMs: now,
      };
      zmif.update([track], ZERO_IMU, now, 9 / 16);
    }

    // Enroll friend's blue shirt+dark jeans once established
    zmif.enrollPeerAppearance(2, friendBlueLab);

    // Phase B: 4 seconds of ELIMINATED respawn (peer !isAlive, zero shots, walking around with noisy IMU!)
    for (let k = 0; k < 40; k++) {
      now += 100;
      zmif.ingestPeerTelemetry(
        makeTelemetry(2, now, {
          accelV: Math.cos(k * 1.7) * 3.1,
          accelH: 2.8 + Math.sin(k * 0.8) * 1.5,
          postureFlags: POSTURE_FLAG_PHONE_UP, // NOT ALIVE!
        }),
        now,
      );
      zmif.update(
        [
          {
            id: 1,
            trackId: 1,
            score: 0.86,
            bbox: { x: 0.42, y: 0.25, w: 0.16, h: 0.50 },
            mask: dummyMask,
            maskCoverageRatio: 0.8,
            keypoints: null,
            estDistanceM: 6.0,
            isPartiallyOccluded: false,
            clothingLab6: friendBlueLab,
            ageFrames: 50 + k,
            missedFrames: 0,
            center: [0.50, 0.50],
            velTrue: [-0.25 * Math.sin(k * 0.5), 0.1],
            vertAccel: Math.sin(k * 0.9) * 2.0,
            phoneUpScore: 0.5,
            captureTsMs: now,
            lastCvTimestampMs: now,
          },
        ],
        ZERO_IMU,
        now,
        9 / 16,
      );
    }

    // Phase C: Peer respawns -> Frame 1 post-respawn MUST NOT be BYSTANDER and MUST lock immediately!
    now += 50;
    zmif.notifyPeerRespawned(2);
    zmif.ingestPeerTelemetry(
      makeTelemetry(2, now, { postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP }),
      now,
    );
    const respawnedTrack: TrackedTarget = {
      id: 1,
      trackId: 1,
      score: 0.90,
      bbox: { x: 0.42, y: 0.25, w: 0.16, h: 0.50 },
      mask: dummyMask,
      maskCoverageRatio: 0.82,
      keypoints: null,
      estDistanceM: 5.5,
      isPartiallyOccluded: false,
      clothingLab6: friendBlueLab,
      ageFrames: 95,
      missedFrames: 0,
      center: [0.50, 0.50],
      velTrue: [0.05, 0],
      vertAccel: 0.2,
      phoneUpScore: 0.5,
      captureTsMs: now,
      lastCvTimestampMs: now,
    };
    zmif.update([respawnedTrack], ZERO_IMU, now, 9 / 16);

    const postRespawnAssign = zmif.getAssignment(1)!;
    expect(postRespawnAssign.status).not.toBe('BYSTANDER');
    expect(postRespawnAssign.assignedPeerId).toBe(2);

    const firstShot = zmif.evaluateShotIdentity(respawnedTrack, {
      shotSeq: 10,
      shotLocalTsMs: now,
      shotSyncedTsMs: now,
      hitZone: 'HEAD',
      weaponId: 1,
      maskStencilHits: 5,
      aimHeadingDeg: 0,
      aimPitchDeg: 0,
      shooterYawRateDegPerSec: 0,
    });
    expect(firstShot.decision).toBe('IMMEDIATE_LOCK');
    expect(firstShot.victimPeerId).toBe(2);

    // Phase D: A bystander in a bright red jacket walks alongside our blue-shirt friend -> CIE-Lab Re-ID rejects bystander even with keypoints=null!
    for (let k = 0; k < 15; k++) {
      now += 60;
      const passerbyTrack: TrackedTarget = {
        ...respawnedTrack,
        id: 2,
        trackId: 2,
        center: [0.75, 0.50],
        bbox: { x: 0.68, y: 0.25, w: 0.14, h: 0.50 },
        clothingLab6: strangerRedLab,
      };
      zmif.update([respawnedTrack, passerbyTrack], ZERO_IMU, now, 9 / 16);
    }
    const friendAssign = zmif.getAssignment(1)!;
    const passerbyAssign = zmif.getAssignment(2)!;
    expect(friendAssign.assignedPeerId).toBe(2);
    expect(passerbyAssign.status).toBe('BYSTANDER');
    expect(passerbyAssign.assignedPeerId).toBeNull();

    // Also sanity-check extractMaskClothingLab6 on a real RGB buffer
    const rgba = new Uint8ClampedArray(20 * 20 * 4);
    const fullMask: PersonMask = { width: 20, height: 20, data: new Float32Array(400).fill(0.95) };
    for (let y = 0; y < 20; y++) {
      for (let x = 0; x < 20; x++) {
        const p = (y * 20 + x) * 4;
        // Blue upper half, dark lower half
        rgba[p] = y < 11 ? 24 : 35;
        rgba[p + 1] = y < 11 ? 110 : 38;
        rgba[p + 2] = y < 11 ? 235 : 45;
        rgba[p + 3] = 255;
      }
    }
    const extracted = extractMaskClothingLab6(rgba, 20, 20, fullMask, { x: 0.1, y: 0.05, w: 0.8, h: 0.9 }, false);
    expect(extracted).not.toBeNull();
    expect(extracted!.length).toBe(6);
  });

  it('Test 4 (No Permanent Spawn-Invuln God-Mode & Shoot-to-Break): vulnerability resumes automatically after 1.2s with ZERO telemetry packets AND breaks immediately if respawned player fires', () => {
    const auth = new MatchAuthority({ respawnDelayMs: 4000, spawnInvulnMs: 1200 });
    auth.registerPlayer(1, 'ALPHA', 1000);
    auth.registerPlayer(2, 'BRAVO', 1000);

    // Eliminate Player 2 (2 pistol headshots: 56 + 56 = 112)
    auth.processShotEvent(makeShot({ shotSeq: 1, clientShotTs: 1000, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 1010);
    const elim = auth.processShotEvent(makeShot({ shotSeq: 2, clientShotTs: 1200, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 1210);
    expect(elim.accepted).toBe(true);
    expect(auth.getPlayer(2)!.alive).toBe(false);

    // Shot while victim is dead in respawn -> explicit RES_MODE_REJECTED_VICTIM_DEAD!
    const deadShot = auth.processShotEvent(makeShot({ shotSeq: 3, clientShotTs: 2000 }), 2010);
    expect(deadShot.accepted).toBe(false);
    expect(deadShot.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_VICTIM_DEAD);

    // Respawn Player 2 at t = 5210 (spawnInvulnUntilMs = 6410). DO NOT send ANY telemetry packets for Player 2!
    const respawns = auth.tick(5210);
    expect(respawns).toHaveLength(1);

    // Shot at t = 5600 (< 6410) -> explicit RES_MODE_REJECTED_SPAWN_SHIELD!
    const shieldHit = auth.processShotEvent(makeShot({ shotSeq: 4, clientShotTs: 5600 }), 5610);
    expect(shieldHit.accepted).toBe(false);
    expect(shieldHit.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_SPAWN_SHIELD);

    // Shot at t = 6450 (> 6410) with ZERO telemetry packets ever sent since respawn -> MUST BE ACCEPTED (no God-Mode)!
    const vulnHit = auth.processShotEvent(makeShot({ shotSeq: 5, clientShotTs: 6450 }), 6460);
    expect(vulnHit.accepted).toBe(true);
    expect(vulnHit.confirmPacket!.resMode).toBe(RES_MODE_IMMEDIATE);
    expect(vulnHit.confirmPacket!.victimHp).toBe(72);

    // Now test Shoot-to-Break: eliminate & respawn Player 2 again at t = 12000 (shield until 13200)
    auth.processShotEvent(makeShot({ shotSeq: 6, clientShotTs: 6700, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 6710);
    auth.processShotEvent(makeShot({ shotSeq: 7, clientShotTs: 6900, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 6910);
    auth.tick(11000);
    expect(auth.getPlayer(2)!.spawnInvulnUntilMs).toBe(12200);

    // Player 2 fires a shot at t = 11200 (only 200ms after respawn!) -> breaks their own spawn shield immediately!
    const p2ReturnFire = auth.processShotEvent(
      makeShot({ shooterId: 2, cand1Id: 1, shotSeq: 1, clientShotTs: 11200 }),
      11210,
    );
    expect(p2ReturnFire.accepted).toBe(true);
    expect(auth.getPlayer(2)!.spawnInvulnUntilMs).toBe(0);

    // Player 1 shoots back at t = 11260 (only 260ms after Player 2 respawned!) -> MUST BE ACCEPTED!
    const p1Counter = auth.processShotEvent(makeShot({ shotSeq: 8, clientShotTs: 11260 }), 11270);
    expect(p1Counter.accepted).toBe(true);
    expect(p1Counter.confirmPacket!.victimHp).toBe(72);
  });

  it('Test 5 (Host Ammo / Reload / ClockSync Stability): repeated reload telemetry, rejected shots & 800ms OS clock drift never permanently block Guest', () => {
    const auth = new MatchAuthority({ maxHp: 1000 });
    auth.registerPlayer(1, 'HOST', 1000);
    auth.registerPlayer(2, 'GUEST', 1000);

    // 5A. Repeated POSTURE_FLAG_RELOADING telemetry ticks during 920ms reload must NOT re-extend reloadingUntilMs!
    auth.recordPlayerTelemetry(2, 1000, 0, 0, POSTURE_FLAG_ALIVE | POSTURE_FLAG_RELOADING);
    const firstEnd = auth.getPlayer(2)!.reloadingUntilMs;
    auth.recordPlayerTelemetry(2, 1400, 0, 0, POSTURE_FLAG_ALIVE | POSTURE_FLAG_RELOADING);
    auth.recordPlayerTelemetry(2, 1800, 0, 0, POSTURE_FLAG_ALIVE | POSTURE_FLAG_RELOADING);
    expect(auth.getPlayer(2)!.reloadingUntilMs).toBe(firstEnd); // Never re-extended!
    // Falling edge completes reload cleanly
    auth.recordPlayerTelemetry(2, 1950, 0, 0, POSTURE_FLAG_ALIVE);
    expect(auth.getPlayer(2)!.reloadingUntilMs).toBe(0);

    // 5B. Rejected cover / rate-limit shots must NOT drain pistol ammo or corrupt lastShotTsMs
    const startAmmo = auth.getPlayer(2)!.ammoByWeapon[1];
    const covReject = auth.processShotEvent(
      makeShot({
        shooterId: 2,
        cand1Id: 1,
        shotSeq: 1,
        clientShotTs: 2000,
        occlFlags: packOcclFlags({ isPartiallyOccluded: true, phoneUp: true, maskStencilHits: 1 }),
      }),
      2010,
    );
    expect(covReject.accepted).toBe(false);
    expect(covReject.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_COVER);
    expect(auth.getPlayer(2)!.ammoByWeapon[1]).toBe(startAmmo);

    // 5C. Sudden 800ms mobile OS clock pause drift -> Host flags HIT_FLAG_RESYNC_CLOCK -> ClockSync snaps in 1 pong -> next shot ACCEPTED!
    const sync = new ClockSynchronizer();
    const initialOffset = 20000;
    for (let i = 0; i < 5; i++) {
      const t1 = 1000 + i * 100;
      sync.recordPong(t1, t1 + initialOffset + 5, t1 + 10);
    }
    expect(Math.abs(sync.getOffsetMs() - initialOffset)).toBeLessThan(2);

    // Simulate iOS notification pausing Guest local performance.now() by 800 ms (true offset is now +20800 ms!)
    const pausedLocalNow = 3000;
    const trueHostNow = pausedLocalNow + initialOffset + 800; // 23800
    const driftedShot = auth.processShotEvent(
      makeShot({ shooterId: 2, cand1Id: 1, shotSeq: 2, clientShotTs: Math.round(sync.toHostTime(pausedLocalNow)) }),
      trueHostNow,
    );
    expect(driftedShot.accepted).toBe(false);
    expect((driftedShot.confirmPacket!.matchFlags & HIT_FLAG_RESYNC_CLOCK) !== 0).toBe(true);

    // Guest receives HIT_FLAG_RESYNC_CLOCK -> triggers fast resync pong (only 12 ms RTT) -> snaps IMMEDIATELY!
    sync.prepareFastResync();
    sync.recordPong(pausedLocalNow + 20, trueHostNow + 26, pausedLocalNow + 32);
    expect(Math.abs(sync.getOffsetMs() - (initialOffset + 800))).toBeLessThan(2);

    // Very next Guest shot 200 ms later -> 100% ACCEPTED!
    const nextLocal = pausedLocalNow + 200;
    const nextHost = trueHostNow + 200;
    const recoveredShot = auth.processShotEvent(
      makeShot({ shooterId: 2, cand1Id: 1, shotSeq: 3, clientShotTs: Math.round(sync.toHostTime(nextLocal)) }),
      nextHost + 10,
    );
    expect(recoveredShot.accepted).toBe(true);
    expect(recoveredShot.confirmPacket!.dmg).toBe(28);
  });

  it('Test 6 (True W3C Gyro Axes + Capture-Timestamp Compensation + Visible-Viewport Crop): 90 deg/s pan across 130ms CV latency keeps reticle locked < 1% error', () => {
    const aspect = 9 / 16;
    const fovDeg = estimateVerticalFovDeg(aspect);
    const captureTs = 5000;
    const shotTs = 5130; // 130 ms WASM inference lag!
    const panRateRadPerSec = (90 * Math.PI) / 180; // 90 deg/s pan to the RIGHT

    // Per W3C DeviceMotionEvent: panning phone RIGHT in portrait (0 deg) produces rawGamma = -90 deg/s!
    const [wx, wy, wz] = remapGyroToCameraAxes(0, 0, -panRateRadPerSec, 0, true);
    expect(wx).toBeCloseTo(0, 5);
    expect(wy).toBeCloseTo(panRateRadPerSec, 5); // Positive camera yaw RIGHT!
    expect(wz).toBeCloseTo(0, 5);

    // Feed 60 Hz IMU samples across [captureTs..shotTs]
    const imu = new ImuController();
    for (let t = captureTs - 16; t <= shotTs; t += 16) {
      imu.pushGyroSample(t, wx, wy, wz);
    }

    // Where was the stationary target in the camera frame at `captureTs` so that after panning RIGHT 11.7 deg
    // over 130 ms, the target now sits dead-center under the reticle `[0.50, 0.50]` at `shotTs`?
    const trueDeltaYaw = panRateRadPerSec * 0.13; // +0.2042 rad
    const H_true = computeGyroHomographyFromAngles(aspect, 0, trueDeltaYaw, 0, fovDeg);
    const H_back = computeGyroHomographyFromAngles(aspect, 0, -trueDeltaYaw, 0, fovDeg);
    const [uCap, vCap] = applyHomography(H_back, 0.50, 0.50);
    const [uVerify, vVerify] = applyHomography(H_true, uCap, vCap);
    expect(uVerify).toBeCloseTo(0.50, 4);
    expect(vVerify).toBeCloseTo(0.50, 4);
    expect(uCap).toBeGreaterThan(0.65); // Target moved > 15% across screen during 130ms CV inference!

    // Place target mask at its exact `captureTs` location `(uCap, vCap)`
    const mw = 90;
    const mh = 160;
    const data = new Float32Array(mw * mh);
    for (let y = 0; y < mh; y++) {
      const v = (y + 0.5) / mh;
      for (let x = 0; x < mw; x++) {
        const u = (x + 0.5) / mw;
        if (Math.abs(u - uCap) <= 0.06 && Math.abs(v - vCap) <= 0.14) {
          data[y * mw + x] = 0.95;
        }
      }
    }
    const targetAtCapture: TrackedTarget = {
      id: 1,
      trackId: 1,
      score: 0.92,
      bbox: { x: uCap - 0.06, y: vCap - 0.14, w: 0.12, h: 0.28 },
      mask: { width: mw, height: mh, data },
      maskCoverageRatio: 0.9,
      keypoints: null,
      estDistanceM: 5.0,
      isPartiallyOccluded: false,
      ageFrames: 5,
      missedFrames: 0,
      center: [uCap, vCap],
      velTrue: [0, 0],
      vertAccel: 0,
      phoneUpScore: 0.5,
      captureTsMs: captureTs,
      lastCvTimestampMs: captureTs,
    };

    // Shoot at center reticle [0.50, 0.50] at `shotTs = captureTs + 130ms` using timed gyro integration!
    const evalRes = evaluateShotOnReticle({
      reticleUV: [0.50, 0.50],
      targets: [targetAtCapture],
      nowMs: shotTs,
      aspect,
      imu: { ...ZERO_IMU, wy },
      frameWidthPx: 390,
      frameHeightPx: 844,
      verticalFovDeg: fovDeg,
      getGyroDelta: (fromTs, toTs) => imu.integrateGyroBetween(fromTs, toTs),
    });

    expect(evalRes.hit).toBe(true);
    expect(Math.abs(evalRes.reticleCvUV[0] - uCap)).toBeLessThan(0.01); // < 1% UV error!
    expect(Math.abs(evalRes.reticleCvUV[1] - vCap)).toBeLessThan(0.01);

    // Also verify Visible-Viewport Crop eliminates ~69% off-screen pixel waste on Android portrait receiving 854x480!
    const crop = computeVisibleVideoCrop(390, 844, 854, 480, 0.06);
    expect(crop.w).toBeLessThan(0.40); // Cropped horizontally around the visible center strip!
    expect(crop.x + crop.w * 0.5).toBeCloseTo(0.5, 3); // Symmetric center alignment
    expect(crop.h).toBeCloseTo(1.0, 3);
  });

  it('Test 7 (State Sync Heartbeat & ICE Restart): encodes/decodes 24B PKT_STATE_SYNC, reconciles both peers, and executes iceRestart on disconnect', async () => {
    const auth = new MatchAuthority({ targetScore: 5, respawnDelayMs: 4000, spawnInvulnMs: 1200 });
    auth.registerPlayer(1, 'ALPHA', 1000);
    auth.registerPlayer(2, 'BRAVO', 1000);

    // Host eliminates Guest at t = 1200 -> Guest respawning (3000ms left at t = 2200)
    auth.processShotEvent(makeShot({ shotSeq: 1, clientShotTs: 1000, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 1010);
    auth.processShotEvent(makeShot({ shotSeq: 2, clientShotTs: 1190, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 1200);

    const rawSync = auth.buildStateSyncPacket(1, 2200)!;
    expect(rawSync.hostScore).toBe(1);
    expect(rawSync.guestAlive).toBe(false);
    expect(rawSync.guestRespawnLeftMs).toBe(3000);

    // Binary wire round-trip (24 bytes + CRC-16)
    const wire = encodeStateSync(rawSync);
    expect(wire.byteLength).toBe(SIZE_STATE_SYNC);
    expect(wire.byteLength).toBe(24);
    const decoded = decodeBinaryPacket(wire);
    expect(decoded?.type).toBe(PKT_TYPE_STATE_SYNC);
    if (!decoded || decoded.type !== PKT_TYPE_STATE_SYNC) throw new Error('unexpected');
    expect(decoded.guestRespawnLeftMs).toBe(3000);
    expect(decoded.hostScore).toBe(1);

    // Flip 1 bit -> CRC-16 rejects corrupted StateSync!
    const corrupt = new Uint8Array(wire.slice(0));
    corrupt[7] ^= 0x10;
    expect(decodeStateSync(corrupt.buffer)).toBeNull();

    // Reconcile drifted Guest HUD state from authoritative StateSync
    const driftedGuestHud = { ...createInitialPvpHudState(), localHp: 100, localAlive: true, oppScore: 0 };
    const reconciledGuest = applyStateSyncToHudState(driftedGuestHud, decoded, 2);
    expect(reconciledGuest.localHp).toBe(0);
    expect(reconciledGuest.localAlive).toBe(false);
    expect(reconciledGuest.localRespawnLeftMs).toBe(3000);
    expect(reconciledGuest.oppScore).toBe(1);

    const reconciledHost = applyStateSyncToHudState(createInitialPvpHudState(), decoded, 1);
    expect(reconciledHost.oppHp).toBe(0);
    expect(reconciledHost.oppAlive).toBe(false);
    expect(reconciledHost.oppRespawnLeftMs).toBe(3000);
    expect(reconciledHost.myScore).toBe(1);

    // Verify WebRTC ICE Restart mechanism triggers `createOffer({ iceRestart: true })` + onPeerReconnecting
    const onPeerReconnecting = vi.fn();
    const transport = new WebRtcMeshTransport({ onPeerReconnecting });
    const createOfferSpy = vi.fn(async () => ({ type: 'offer', sdp: 'v=0-restart' }));
    const setLocalDescriptionSpy = vi.fn(async () => {});
    const restartIceSpy = vi.fn();
    const sendSignalSpy = vi.fn();

    const fakePc = {
      createOffer: createOfferSpy,
      setLocalDescription: setLocalDescriptionSpy,
      restartIce: restartIceSpy,
      iceConnectionState: 'disconnected',
      connectionState: 'disconnected',
    };
    // Inject mock peer entry + open WS stub to unit-test attemptIceRestart cleanly in Node
    (transport as unknown as { ws: { readyState: number; send: typeof sendSignalSpy } }).ws = {
      readyState: 1,
      send: sendSignalSpy,
    };
    (transport as unknown as { peers: Map<number, unknown> }).peers.set(2, {
      peerId: 2,
      callsign: 'BRAVO',
      role: 'guest',
      pc: fakePc,
      dcUnreliable: null,
      dcReliable: null,
      connected: true,
      icePath: 'LAN_HOST',
      bufferedFallbackIce: [],
      fallbackFlushed: false,
      fallbackTimer: null,
      iceRestartTimer: null,
      disconnectGraceTimer: null,
      iceRestartAttempts: 0,
      lastIceRestartMs: 0,
      remoteDescSet: true,
      pendingRemoteIce: [],
    });

    const restarted = await transport.restartPeerIce(2);
    expect(restarted).toBe(true);
    expect(onPeerReconnecting).toHaveBeenCalledWith(2);
    expect(restartIceSpy).toHaveBeenCalledTimes(1);
    expect(createOfferSpy).toHaveBeenCalledWith({ iceRestart: true });
    expect(setLocalDescriptionSpy).toHaveBeenCalledTimes(1);
  });

  it('Test 8 (Guaranteed Damage Feedback): ClockSync jitter & mixed MISS/HIT magazines NEVER falsely drop Guest damage', () => {
    const auth = new MatchAuthority({ maxHp: 500 });
    auth.registerPlayer(1, 'ALPHA', 1000);
    auth.registerPlayer(2, 'BRAVO', 1000);

    // 1. Guest fires 2 rapid legal pistol shots (150ms real interval), but a -35ms ClockSync nudge makes
    //    clientShotTs delta only 115ms (< old 123.25ms threshold!) -> MUST still accept and report 28 dmg!
    const s1 = auth.processShotEvent(
      makeShot({ shooterId: 2, cand1Id: 1, shotSeq: 1, weaponId: 1, clientShotTs: 2000 }),
      2012,
    );
    expect(s1.accepted).toBe(true);
    expect(s1.confirmPacket!.dmg).toBe(28);

    const s2 = auth.processShotEvent(
      makeShot({ shooterId: 2, cand1Id: 1, shotSeq: 2, weaponId: 1, clientShotTs: 2115 }),
      2162, // 150ms later on Host wall clock!
    );
    expect(s2.accepted).toBe(true);
    expect(s2.confirmPacket!.dmg).toBe(28);

    // 2. Guest fires 5 MISS shots (tracked via recordNonHitShot), 5 more HITs (= 12 rounds total),
    //    reloads for 950ms, then hits again -> magazine stays 100% in sync with zero silent rejections!
    let t = 2350;
    for (let i = 3; i <= 7; i++) {
      auth.recordNonHitShot(2, 1, i, t);
      t += 160;
    }
    for (let i = 8; i <= 12; i++) {
      const hit = auth.processShotEvent(
        makeShot({ shooterId: 2, cand1Id: 1, shotSeq: i, weaponId: 1, clientShotTs: t }),
        t + 10,
      );
      expect(hit.accepted).toBe(true);
      expect(hit.confirmPacket!.dmg).toBe(28);
      t += 165;
    }
    // After 12 rounds, Guest reloads (~950ms) and fires shot 13 -> accepted cleanly!
    t += 960;
    const afterReload = auth.processShotEvent(
      makeShot({
        shooterId: 2,
        cand1Id: 1,
        shotSeq: 13,
        weaponId: 1,
        hitZoneId: HIT_ZONE_TO_ID.HEAD,
        clientShotTs: t,
      }),
      t + 10,
    );
    expect(afterReload.accepted).toBe(true);
    expect(afterReload.confirmPacket!.dmg).toBe(56);
  });

  it('Test 9 (Zero Ghost Hits When Looking Away): empty-wall pan cancels hits immediately across tracker, 60-deg gyro & zero-gyro scene guard', () => {
    // 1. Tracker Ghost Rule: friend on sofa in frame 1 -> pan to empty wall in frame 2 (0 detections)
    //    Even while trackId is retained 1 frame for Z-MIF continuity, `missedFrames > 0` MUST NEVER register a hit!
    const tracker = new EgoCompensatedTracker();
    const mask = makeStandingHumanMask(90, 160, 0.50, 0.18, 0.86);
    const bbox = { x: 0.35, y: 0.18, w: 0.30, h: 0.68 };
    const frame1 = tracker.update(
      [
        {
          id: 1,
          score: 0.92,
          bbox,
          mask,
          maskCoverageRatio: 0.85,
          keypoints: null,
          estDistanceM: 1.8,
          isPartiallyOccluded: false,
        },
      ],
      ZERO_IMU,
      9 / 16,
      1000,
      { captureTsMs: 1000 },
    );
    expect(frame1).toHaveLength(1);
    expect(
      evaluateShotOnReticle({
        reticleUV: [0.5, 0.5],
        targets: frame1,
        nowMs: 1050,
        aspect: 9 / 16,
        imu: ZERO_IMU,
        frameWidthPx: 390,
        frameHeightPx: 844,
      }).hit,
    ).toBe(true);

    // Frame 2: YOLO sees empty wall -> 0 detections
    const frame2 = tracker.update([], ZERO_IMU, 9 / 16, 1350, { captureTsMs: 1350 });
    const shotOnWallAfterCv = evaluateShotOnReticle({
      reticleUV: [0.5, 0.5],
      targets: frame2,
      nowMs: 1400,
      aspect: 9 / 16,
      imu: ZERO_IMU,
      frameWidthPx: 390,
      frameHeightPx: 844,
    });
    expect(shotOnWallAfterCv.hit).toBe(false);
    expect(shotOnWallAfterCv.hitZone).toBe('MISS');

    // 2. Large 60-deg pan while CV frame is STILL mid-inference (before frame 2 returns):
    //    Gyro ring buffer MUST NOT clamp at 22 deg or snap back after 450 ms -> MUST sweep close-up mask off reticle!
    const imu = new ImuController();
    // Pan right at 240 deg/s for 250 ms (= 60 deg total turn!), then hold still on wall for 500 ms
    const yawRateRad = (240 * Math.PI) / 180;
    for (let t = 1000; t <= 1250; t += 16) {
      imu.pushGyroSample(t, 0, yawRateRad, 0);
    }
    for (let t = 1266; t <= 1750; t += 16) {
      imu.pushGyroSample(t, 0, 0, 0);
    }
    // Check BOTH during/right after flick (1260ms) AND 650ms later while holding still on the wall (1650ms)!
    for (const testNow of [1260, 1650]) {
      const shotDuringWall = evaluateShotOnReticle({
        reticleUV: [0.5, 0.5],
        targets: frame1,
        nowMs: testNow,
        aspect: 9 / 16,
        imu: ZERO_IMU,
        frameWidthPx: 390,
        frameHeightPx: 844,
        getGyroDelta: (fromTs, toTs) => imu.integrateGyroBetween(fromTs, toTs),
      });
      expect(shotDuringWall.hit).toBe(false);
      expect(shotDuringWall.hitZone).toBe('MISS');
    }

    // 3. Zero-Gyro Fallback (`SceneCoherencyGuard`): flick from dark hoodie/sofa to bright beige wall without gyro!
    const friendScene = new Uint8Array(SCENE_RGB_LEN);
    const slightMoveScene = new Uint8Array(SCENE_RGB_LEN);
    const emptyWallScene = new Uint8Array(SCENE_RGB_LEN);
    for (let i = 0; i < SCENE_RGB_LEN; i += 3) {
      // Dark indoor sofa + dark jacket person
      friendScene[i] = 36;
      friendScene[i + 1] = 32;
      friendScene[i + 2] = 30;
      // Same scene with minor hand micro-tremor (+5 RGB noise)
      slightMoveScene[i] = 41;
      slightMoveScene[i + 1] = 37;
      slightMoveScene[i + 2] = 34;
      // Bright uniform beige wall
      emptyWallScene[i] = 195;
      emptyWallScene[i + 1] = 178;
      emptyWallScene[i + 2] = 152;
    }

    // Slight hand tremor keeps lock 100% coherent (zero false drops!)
    expect(computeSceneCoherency(friendScene, slightMoveScene, 120, false).coherent).toBe(true);
    // Panning to empty wall invalidates stale mask immediately (even with gyro OFF!)
    const wallCheck = computeSceneCoherency(friendScene, emptyWallScene, 80, false);
    expect(wallCheck.coherent).toBe(false);
    expect(wallCheck.globalMad).toBeGreaterThan(100);
  });
});
