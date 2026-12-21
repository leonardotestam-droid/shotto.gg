import { describe, expect, it } from 'vitest';
import type { ImuSample, Keypoints17, PersonMask, TrackedTarget } from '../src/cv/types';
import { estimatePhoneUpScore } from '../src/cv/trackerAndHitEngine';
import {
  PKT_TYPE_KINEMATIC_TELEMETRY,
  POSTURE_FLAG_ALIVE,
  POSTURE_FLAG_PHONE_UP,
  POSTURE_FLAG_SEEING_TARGET,
  type KinematicTelemetryPacket,
} from '../src/net/binaryProtocol';
import { solveHungarianAssignment } from '../src/zmif/hungarian';
import {
  ZmifIdentityEngine,
  computeLagTolerantChannelNCC,
} from '../src/zmif/zmifEngine';

const DUMMY_MASK: PersonMask = { width: 10, height: 10, data: new Float32Array(100) };

function makeImu(headingDeg = 0): ImuSample {
  return {
    timestampMs: 0,
    wx: 0,
    wy: 0,
    wz: 0,
    ax: 0,
    ay: 0,
    az: 0,
    headingDeg,
    pitchDeg: 0,
    rollDeg: 0,
    source: 'sensor',
  };
}

function makeTrack(
  trackId: number,
  opts: Partial<TrackedTarget> = {},
): TrackedTarget {
  return {
    id: trackId,
    trackId,
    score: 0.92,
    bbox: { x: 0.4, y: 0.2, w: 0.2, h: 0.5 },
    mask: DUMMY_MASK,
    maskCoverageRatio: 0.85,
    keypoints: null,
    estDistanceM: 3.5,
    isPartiallyOccluded: false,
    ageFrames: 10,
    missedFrames: 0,
    center: [0.5, 0.45],
    velTrue: [0, 0],
    vertAccel: 0,
    phoneUpScore: 0.9,
    facingScore: 0.9,
    shoulderAngleRad: 0,
    lastCvTimestampMs: 0,
    ...opts,
  };
}

function makeTelemetry(
  peerId: number,
  tsMs: number,
  opts: Partial<KinematicTelemetryPacket> = {},
): KinematicTelemetryPacket {
  return {
    type: PKT_TYPE_KINEMATIC_TELEMETRY,
    peerId,
    seq: tsMs & 0xffff,
    tsMs,
    headingDeg: 180,
    pitchDeg: 0,
    yawRateDegPerSec: 0,
    accelH: 0,
    accelV: 0,
    stepFreqHz: 0,
    postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP | POSTURE_FLAG_SEEING_TARGET,
    visCount: 1,
    primaryBearingDeg: 0,
    primaryDistCm: 350,
    compactStepWin: new Uint16Array(8),
    ...opts,
  };
}

describe('Z-MIF Zero-Calibration Identity Engine & Hungarian Solver', () => {
  it('solves global 1-to-1 rectangular Hungarian assignment optimally', () => {
    // 2 tracks x (2 peers + 2 null cols)
    const cost = [
      [0.1, 4.0, 3.0, 3.0], // Track 0 strongly prefers Peer 0
      [0.2, 0.3, 3.0, 3.0], // Track 1 slightly prefers Peer 0, but global opt gives Track 0->Peer 0, Track 1->Peer 1!
    ];
    const assigned = solveHungarianAssignment(cost);
    expect(assigned).toEqual([0, 1]);
  });

  it('recovers > 0.90 NCC across +100ms (+2 sample) network jitter lag and returns 0 on static noise', () => {
    const N = 40;
    const vis: number[] = [];
    const imu: number[] = [];
    for (let i = 0; i < N; i++) {
      // Crouch/peek waveform
      vis.push(Math.sin(i * 0.35) * 3.0 + Math.cos(i * 0.17) * 1.5);
      // Peer IMU shifted by 2 samples (100 ms lag)
      const j = i - 2;
      imu.push(Math.sin(j * 0.35) * 3.0 + Math.cos(j * 0.17) * 1.5);
    }
    const res = computeLagTolerantChannelNCC(vis, imu, 3);
    expect(res.ncc).toBeGreaterThan(0.90);
    expect(res.bestLag).toBe(2);

    const staticVis = new Array(N).fill(0);
    const staticRes = computeLagTolerantChannelNCC(staticVis, imu, 3);
    expect(staticRes.ncc).toBe(0);
  });

  it('identifies 2 moving players with zero calibration via 2.5s kinematic NCC correlation', () => {
    const zmif = new ZmifIdentityEngine();
    zmif.registerPeer(2, 'MARCO');
    zmif.registerPeer(3, 'LUCA');

    const selfImu = makeImu(0);
    let now = 1000;

    // Simulate 35 ticks @ 20 Hz (1.75 s): Track 10 matches Peer 2, Track 20 matches Peer 3
    for (let k = 0; k < 35; k++) {
      now += 50;
      const t = k * 0.05;
      // Distinct vertical crouch/peek waveforms for Peer 2 vs Peer 3
      const waveA = Math.sin(t * 5.2) * 2.5;
      const waveB = Math.cos(t * 2.1 + 1.1) * 2.4;

      // Peer 2 IMU matches Track 10 (remember image Y is inverted -> visual vertAccel = -waveA * bboxH)
      zmif.ingestPeerTelemetry(
        makeTelemetry(2, now, { accelV: waveA, accelH: Math.abs(waveA) * 0.8, postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP }),
        now,
      );
      zmif.ingestPeerTelemetry(
        makeTelemetry(3, now, { accelV: waveB, accelH: Math.abs(waveB) * 0.8, postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP }),
        now,
      );

      const tracks = [
        makeTrack(10, { center: [0.35, 0.45], vertAccel: -waveA * 0.5, velTrue: [Math.abs(waveA) * 0.25, 0], facingScore: 0.4 }),
        makeTrack(20, { center: [0.68, 0.45], vertAccel: -waveB * 0.5, velTrue: [Math.abs(waveB) * 0.25, 0], facingScore: 0.4 }),
      ];

      zmif.update(tracks, selfImu, now);
    }

    const a10 = zmif.getAssignment(10)!;
    const a20 = zmif.getAssignment(20)!;
    expect(a10.assignedPeerId).toBe(2);
    expect(a10.posterior).toBeGreaterThan(0.80);
    expect(a20.assignedPeerId).toBe(3);
    expect(a20.posterior).toBeGreaterThan(0.80);
  });

  it('learns a +45 deg indoor magnetic compass bias online via circular EMA during mutual sighting', () => {
    const zmif = new ZmifIdentityEngine();
    zmif.registerPeer(2, 'BRAVO');

    const selfImu = makeImu(0); // Shooter faces North (0 deg), target centered -> expected peer heading = 180 deg
    const indoorBiasDeg = 45;
    let now = 2000;

    for (let k = 0; k < 45; k++) {
      now += 50;
      const wave = Math.sin(k * 0.32) * 2.6;
      zmif.ingestPeerTelemetry(
        makeTelemetry(2, now, {
          headingDeg: 180 + indoorBiasDeg, // Peer's magnetometer has +45° indoor metal offset!
          accelV: wave,
          accelH: Math.abs(wave) * 0.7,
          primaryDistCm: 350,
          postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP | POSTURE_FLAG_SEEING_TARGET,
        }),
        now,
      );

      const track = makeTrack(1, {
        center: [0.5, 0.45],
        estDistanceM: 3.5,
        vertAccel: -wave * 0.5,
        velTrue: [Math.abs(wave) * 0.25, 0],
        facingScore: 0.92,
        phoneUpScore: 0.92,
      });

      zmif.update([track], selfImu, now);
    }

    const learnedBias = zmif.getPeerCompassBiasDeg(2);
    expect(learnedBias).toBeGreaterThan(35);
    expect(learnedBias).toBeLessThan(52);
  });

  it('filters bystanders into Null Class Ø (never falsely targeting non-players even in 1v1)', () => {
    const zmif = new ZmifIdentityEngine();
    zmif.registerPeer(2, 'OPPONENT');

    const selfImu = makeImu(0);
    let now = 3000;

    for (let k = 0; k < 25; k++) {
      now += 50;
      // Remote opponent stands still holding phone
      zmif.ingestPeerTelemetry(
        makeTelemetry(2, now, { accelV: 0, accelH: 0, postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP }),
        now,
      );

      // Visible stranger walks across with lowered hands (phoneUp = 0.15) and uncorrelated motion!
      const stranger = makeTrack(99, {
        center: [0.6, 0.45],
        vertAccel: Math.sin(k * 0.5) * 1.4,
        velTrue: [0.35, 0],
        phoneUpScore: 0.15,
        facingScore: 0.3,
      });
      zmif.update([stranger], selfImu, now);
    }

    const assign = zmif.getAssignment(99)!;
    expect(assign.status).toBe('BYSTANDER');
    expect(assign.assignedPeerId).toBeNull();
    expect(assign.nullPosterior).toBeGreaterThanOrEqual(0.60);

    const shotEval = zmif.evaluateShotIdentity(
      makeTrack(99, { phoneUpScore: 0.15 }),
      {
        shotSeq: 1,
        shotLocalTsMs: now,
        shotSyncedTsMs: now,
        hitZone: 'TORSO',
        weaponId: 0,
        maskStencilHits: 5,
        aimHeadingDeg: 0,
        aimPitchDeg: 0,
        shooterYawRateDegPerSec: 0,
      },
    );
    expect(shotEval.decision).toBe('BYSTANDER_REJECTED');
    expect(shotEval.victimPeerId).toBeNull();
  });

  it('freezes ambiguous Cold-Start shots in Retroactive Track-Lock Buffer and resolves within 1.5s on action/motion', () => {
    const zmif = new ZmifIdentityEngine();
    zmif.registerPeer(2, 'MARCO');
    zmif.registerPeer(3, 'LUCA');

    const selfImu = makeImu(0);
    let now = 5000;

    // Tick 1: Two static players, hands ambiguous (phoneUp = 0.5) -> probabilities split (~0.33 each)
    // Give Peer 2 a tiny initial LoS hint so bestProb >= 0.45 but < 0.75 (Tier 2 Cold-Start Ambiguity!)
    zmif.ingestPeerTelemetry(
      makeTelemetry(2, now, { headingDeg: 180, postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP | POSTURE_FLAG_SEEING_TARGET }),
      now,
    );
    zmif.ingestPeerTelemetry(
      makeTelemetry(3, now, { headingDeg: 90, postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP }),
      now,
    );
    const ambiguousTrack = makeTrack(7, { phoneUpScore: 0.55, facingScore: 0.8 });
    zmif.update([ambiguousTrack], selfImu, now);

    const shotEval = zmif.evaluateShotIdentity(ambiguousTrack, {
      shotSeq: 12,
      shotLocalTsMs: now,
      shotSyncedTsMs: now,
      hitZone: 'HEAD',
      weaponId: 0,
      maskStencilHits: 5,
      aimHeadingDeg: 0,
      aimPitchDeg: 0,
      shooterYawRateDegPerSec: 0,
    });
    expect(shotEval.decision).toBe('RETROACTIVE_PENDING');
    expect(zmif.getPendingShotCount()).toBe(1);

    // 250 ms later: Peer 2 fires a shot (Channel 3 Action-Sync +1.8 log-odds!) -> breaks symmetry & resolves retroactively!
    now += 250;
    zmif.recordPeerShotAction(2, 4, now);
    const { resolvedRetroactive } = zmif.update(
      [makeTrack(7, { phoneUpScore: 0.85, facingScore: 0.85 })],
      selfImu,
      now,
    );

    expect(resolvedRetroactive).toHaveLength(1);
    expect(resolvedRetroactive[0].status).toBe('RESOLVED');
    expect(resolvedRetroactive[0].victimPeerId).toBe(2);
    expect(zmif.getPendingShotCount()).toBe(0);
  });

  it('expires unresolved Cold-Start Retroactive shots cleanly after 1.5s', () => {
    const zmif = new ZmifIdentityEngine();
    zmif.registerPeer(2, 'MARCO');
    zmif.registerPeer(3, 'LUCA');

    const selfImu = makeImu(0);
    let now = 8000;
    zmif.ingestPeerTelemetry(
      makeTelemetry(2, now, { headingDeg: 180, postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP | POSTURE_FLAG_SEEING_TARGET }),
      now,
    );
    zmif.ingestPeerTelemetry(makeTelemetry(3, now, { headingDeg: 120 }), now);

    const track = makeTrack(8, { phoneUpScore: 0.55, facingScore: 0.8 });
    zmif.update([track], selfImu, now);

    const shotEval = zmif.evaluateShotIdentity(track, {
      shotSeq: 22,
      shotLocalTsMs: now,
      shotSyncedTsMs: now,
      hitZone: 'TORSO',
      weaponId: 0,
      maskStencilHits: 5,
      aimHeadingDeg: 0,
      aimPitchDeg: 0,
      shooterYawRateDegPerSec: 0,
    });
    expect(shotEval.decision).toBe('RETROACTIVE_PENDING');

    // Jump past 1500 ms without any symmetry-breaking motion
    now += 1600;
    const { resolvedRetroactive } = zmif.update(
      [makeTrack(8, { phoneUpScore: 0.5, facingScore: 0.4 })],
      selfImu,
      now,
    );
    expect(resolvedRetroactive).toHaveLength(1);
    expect(resolvedRetroactive[0].status).toBe('EXPIRED');
    expect(resolvedRetroactive[0].victimPeerId).toBeNull();
  });

  it('locks onto a peeking player behind sofa with mouse-fallback/no-compass while rejecting bystander Actor B', () => {
    // Reproduces the exact peeking-over-sofa geometry (small bboxH = 0.19, wrists at chest y = 0.503)
    const kp = (x: number, y: number, valid = true) => ({ x, y, conf: 0.92, maskGatedValid: valid });
    const peekingPlayerKps: Keypoints17 = [
      kp(0.44, 0.40, true),  // 0 nose
      kp(0.43, 0.39, true),  // 1 l_eye
      kp(0.45, 0.39, true),  // 2 r_eye
      kp(0.42, 0.40, true),  // 3 l_ear
      kp(0.46, 0.40, true),  // 4 r_ear
      kp(0.40, 0.464, true), // 5 l_shoulder
      kp(0.48, 0.464, true), // 6 r_shoulder
      kp(0.38, 0.52, true),  // 7 l_elbow
      kp(0.50, 0.52, true),  // 8 r_elbow
      kp(0.43, 0.503, true), // 9 l_wrist (raised holding phone!)
      kp(0.45, 0.503, true), // 10 r_wrist (raised holding phone!)
      kp(0.42, 0.65, false), // 11 l_hip (occluded by sofa!)
      kp(0.46, 0.65, false), // 12 r_hip (occluded by sofa!)
      kp(0.42, 0.78, false),
      kp(0.46, 0.78, false),
      kp(0.42, 0.90, false),
      kp(0.46, 0.90, false),
    ];
    const phoneScore = estimatePhoneUpScore(peekingPlayerKps, 0.19, true);
    expect(phoneScore).toBeGreaterThanOrEqual(0.90);

    // Lowered-arms bystander (Actor B)
    const bystanderKps: Keypoints17 = peekingPlayerKps.map((k, idx) =>
      idx === 9 || idx === 10 ? kp(k.x, 0.68, true) : kp(k.x, k.y, true),
    );
    expect(estimatePhoneUpScore(bystanderKps, 0.55, false)).toBeLessThanOrEqual(0.20);

    const zmif = new ZmifIdentityEngine();
    zmif.registerPeer(2, 'BRAVO');

    const desktopImu: ImuSample = {
      ...makeImu(0),
      hasCompass: false,
      source: 'mouse-fallback',
    };

    let now = 10000;
    for (let k = 0; k < 25; k++) {
      now += 50;
      zmif.ingestPeerTelemetry(
        makeTelemetry(2, now, {
          headingDeg: 0, // Desktop without compass!
          accelV: 0,
          accelH: 0,
          postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP | POSTURE_FLAG_SEEING_TARGET,
        }),
        now,
      );

      const peekingTrack = makeTrack(1, {
        bbox: { x: 0.37, y: 0.35, w: 0.14, h: 0.19 },
        isPartiallyOccluded: true,
        phoneUpScore: phoneScore,
        vertAccel: Math.sin(k * 0.2) * 0.08,
        facingScore: 0.92,
      });
      const bystanderTrack = makeTrack(2, {
        bbox: { x: 0.70, y: 0.28, w: 0.14, h: 0.50 },
        isPartiallyOccluded: false,
        phoneUpScore: 0.15,
        velTrue: [0.3, 0],
        facingScore: 0.4,
      });
      zmif.update([peekingTrack, bystanderTrack], desktopImu, now);
    }

    const a1 = zmif.getAssignment(1)!;
    const a2 = zmif.getAssignment(2)!;
    expect(a1.assignedPeerId).toBe(2);
    expect(a1.nullPosterior).toBeLessThan(0.20);
    expect(a2.status).toBe('BYSTANDER');

    const shotEval = zmif.evaluateShotIdentity(
      makeTrack(1, { phoneUpScore: phoneScore, isPartiallyOccluded: true }),
      {
        shotSeq: 1,
        shotLocalTsMs: now,
        shotSyncedTsMs: now,
        hitZone: 'HEAD',
        weaponId: 0,
        maskStencilHits: 5,
        aimHeadingDeg: 0,
        aimPitchDeg: 0,
        shooterYawRateDegPerSec: 0,
      },
    );
    expect(shotEval.decision).toBe('IMMEDIATE_LOCK');
    expect(shotEval.victimPeerId).toBe(2);

    // Also verify head-only peek over sofa where wrists are completely occluded behind sofa (phoneUp = 0.45)!
    const headOnlyZmif = new ZmifIdentityEngine();
    headOnlyZmif.registerPeer(2, 'BRAVO');
    let t2 = 20000;
    for (let k = 0; k < 20; k++) {
      t2 += 50;
      headOnlyZmif.ingestPeerTelemetry(
        makeTelemetry(2, t2, {
          headingDeg: 0,
          accelV: 0,
          accelH: 0,
          postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_PHONE_UP | POSTURE_FLAG_SEEING_TARGET,
        }),
        t2,
      );
      headOnlyZmif.update(
        [
          makeTrack(5, {
            bbox: { x: 0.37, y: 0.35, w: 0.14, h: 0.18 },
            isPartiallyOccluded: true,
            phoneUpScore: 0.45, // wrists hidden behind sofa backrest!
            facingScore: 0.92,
          }),
        ],
        desktopImu,
        t2,
      );
    }
    const peekAssign = headOnlyZmif.getAssignment(5)!;
    expect(peekAssign.assignedPeerId).toBe(2);
    expect(peekAssign.posterior).toBeGreaterThan(0.85);
    expect(peekAssign.status).toBe('LOCKED');

    const headOnlyShot = headOnlyZmif.evaluateShotIdentity(
      makeTrack(5, { isPartiallyOccluded: true, phoneUpScore: 0.45, facingScore: 0.92 }),
      {
        shotSeq: 2,
        shotLocalTsMs: t2,
        shotSyncedTsMs: t2,
        hitZone: 'HEAD',
        weaponId: 0,
        maskStencilHits: 5,
        aimHeadingDeg: 0,
        aimPitchDeg: 0,
        shooterYawRateDegPerSec: 0,
      },
    );
    expect(headOnlyShot.decision).toBe('IMMEDIATE_LOCK');
    expect(headOnlyShot.victimPeerId).toBe(2);
  });
});
