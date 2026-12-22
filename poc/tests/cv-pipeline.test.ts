import { describe, expect, it } from 'vitest';
import { erodeMaskBorder, tightenMaskBilateral } from '../src/cv/edgeTightener';
import { computeAspectNormalizedMaskDims } from '../src/cv/gpuComputePipeline';
import {
  applyHomography,
  computeGyroHomography,
  invertMat3,
  subtractEgoMotionVelocity,
} from '../src/cv/homography';
import { AdaptiveThermalGovernor } from '../src/cv/thermalGovernor';
import {
  EgoCompensatedTracker,
  MASK_HIT_THRESHOLD,
  applyMaskGatingToKeypoints,
  blendTemporalMask,
  evaluateShotOnReticle,
} from '../src/cv/trackerAndHitEngine';
import type { ImuSample, Keypoints17, PersonInstance, PersonMask, TrackedTarget } from '../src/cv/types';
import {
  extractYoloSegBoxCandidates,
  parseYolo26PoseOutput,
  parseYoloSegOutputs,
} from '../src/cv/yoloParsers';
import { ImuController, remapGyroToCameraAxes } from '../src/sensors/imuController';

const ZERO_IMU: ImuSample = {
  timestampMs: 1000,
  wx: 0,
  wy: 0,
  wz: 0,
  ax: 0,
  ay: 0,
  az: 0,
  headingDeg: 0,
  pitchDeg: 0,
  rollDeg: 0,
  source: 'sensor',
};

function makeRectMask(
  w: number,
  h: number,
  u0: number,
  v0: number,
  u1: number,
  v1: number,
): PersonMask {
  const data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const v = (y + 0.5) / h;
    for (let x = 0; x < w; x++) {
      const u = (x + 0.5) / w;
      if (u >= u0 && u <= u1 && v >= v0 && v <= v1) {
        data[y * w + x] = 0.95;
      }
    }
  }
  return { width: w, height: h, data };
}

function makeStandardKeypoints(cx: number, headY: number): Keypoints17 {
  const kp = (x: number, y: number, conf = 0.95) => ({ x, y, conf, maskGatedValid: false });
  return [
    kp(cx, headY),
    kp(cx - 0.01, headY - 0.01),
    kp(cx + 0.01, headY - 0.01),
    kp(cx - 0.025, headY),
    kp(cx + 0.025, headY),
    kp(cx - 0.055, headY + 0.08),
    kp(cx + 0.055, headY + 0.08),
    kp(cx - 0.085, headY + 0.16),
    kp(cx + 0.085, headY + 0.16),
    kp(cx - 0.03, headY + 0.12),
    kp(cx + 0.03, headY + 0.12),
    kp(cx - 0.04, headY + 0.28),
    kp(cx + 0.04, headY + 0.28),
    kp(cx - 0.04, headY + 0.44),
    kp(cx + 0.04, headY + 0.44),
    kp(cx - 0.04, headY + 0.58),
    kp(cx + 0.04, headY + 0.58),
  ];
}

describe('1. Gyro Homography & iOS Orientation Axis Remapping', () => {
  it('inverts homography accurately and cancels pure camera pan velocity', () => {
    const dt = 0.05;
    const H = computeGyroHomography(16 / 9, 0.4, 1.2, -0.1, dt);
    const Hinv = invertMat3(H);
    const [u1, v1] = applyHomography(H, 0.52, 0.48);
    const [uBack, vBack] = applyHomography(Hinv, u1, v1);

    expect(uBack).toBeCloseTo(0.52, 5);
    expect(vBack).toBeCloseTo(0.48, 5);

    const rawVel: [number, number] = [(u1 - 0.52) / dt, (v1 - 0.48) / dt];
    const vTrue = subtractEgoMotionVelocity(rawVel, 0.52, 0.48, H, dt);
    expect(Math.abs(vTrue[0])).toBeLessThan(1e-5);
    expect(Math.abs(vTrue[1])).toBeLessThan(1e-5);
  });

  it('remaps W3C rotationRate (beta=pitch, gamma=yaw, alpha=roll) across all 4 screen orientations & integrates time windows', () => {
    // W3C spec: alpha=Z (roll), beta=X (pitch), gamma=Y (yaw) -> right-handed camera [wx=pitch-up, wy=yaw-right, wz=roll-cw]
    // Portrait (0°): [+beta, -gamma, -alpha]
    expect(remapGyroToCameraAxes(1, 2, 3, 0, true)).toEqual([2, -3, -1]);
    expect(remapGyroToCameraAxes(1, 2, 3, 0, false)).toEqual([2, -3, -1]);
    // Landscape-left (90° CCW): [-gamma, -beta, -alpha]
    expect(remapGyroToCameraAxes(1, 2, 3, 90, true)).toEqual([-3, -2, -1]);
    // Upside-down portrait (180°): [-beta, +gamma, -alpha]
    expect(remapGyroToCameraAxes(1, 2, 3, 180, true)).toEqual([-2, 3, -1]);
    // Landscape-right (270° CW): [+gamma, +beta, -alpha]
    expect(remapGyroToCameraAxes(1, 2, 3, 270, true)).toEqual([3, 2, -1]);

    // Timed inertial ring buffer integrates exact rotation over arbitrary [fromTsMs, toTsMs]
    const imu = new ImuController();
    for (let t = 1000; t <= 1200; t += 16) {
      imu.pushGyroSample(t, 0.5, 1.0, -0.25);
    }
    const [dP, dY, dR] = imu.integrateGyroBetween(1020, 1150); // 130 ms exact window
    expect(dP).toBeCloseTo(0.5 * 0.13, 3);
    expect(dY).toBeCloseTo(1.0 * 0.13, 3);
    expect(dR).toBeCloseTo(-0.25 * 0.13, 3);
  });
});

describe('2. High-Res Aspect-Normalized Masks & Bilateral Edge Tightening', () => {
  it('keeps identical pixel budget on portrait iPhone (720x1280) and landscape (1280x720)', () => {
    const portrait = computeAspectNormalizedMaskDims(720, 1280, 320);
    const landscape = computeAspectNormalizedMaskDims(1280, 720, 320);
    expect(portrait).toEqual({ maskW: 180, maskH: 320 });
    expect(landscape).toEqual({ maskW: 320, maskH: 180 });
    expect(portrait.maskW * portrait.maskH).toBe(landscape.maskW * landscape.maskH);
  });

  it('eliminates soft mask bleeding across a high-contrast shirt/sofa boundary', () => {
    const W = 40;
    const H = 40;
    const sofaTopY = 20;
    const rgba = new Uint8ClampedArray(W * H * 4);
    const rawMask = new Float32Array(W * H);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const p = idx * 4;
        if (y < sofaTopY) {
          rgba[p] = 50;
          rgba[p + 1] = 200;
          rgba[p + 2] = 245;
          rgba[p + 3] = 255;
          rawMask[idx] = 0.96;
        } else {
          rgba[p] = 65;
          rgba[p + 1] = 38;
          rgba[p + 2] = 28;
          rgba[p + 3] = 255;
          rawMask[idx] = y === sofaTopY ? 0.65 : y === sofaTopY + 1 ? 0.35 : 0.0;
        }
      }
    }

    const tightened = tightenMaskBilateral(rawMask, rgba, W, H, {
      radius: 2,
      sigmaSpatial: 2.0,
      sigmaRange: 0.075,
    });
    const safe = erodeMaskBorder(tightened, W, H, 1);

    expect(safe[sofaTopY * W + 20]).toBeLessThan(MASK_HIT_THRESHOLD);
    expect(safe[(sofaTopY - 4) * W + 20]).toBeGreaterThan(0.90);
  });

  it('stabilizes noisy mask edges temporally without ghosting when ducking behind cover', () => {
    const prev = makeRectMask(40, 40, 0.3, 0.3, 0.7, 0.7);
    const curr = makeRectMask(40, 40, 0.3, 0.3, 0.7, 0.5); // bottom half suddenly occluded by sofa!
    // Add slight edge jitter in exposed region
    curr.data[16 * 40 + 20] = 0.75;

    const blended = blendTemporalMask(curr, prev, 0, 0, 0.02, { x: 0.3, y: 0.3, w: 0.4, h: 0.4 });
    // Exposed region smoothly averaged between 0.75 and 0.95 -> ~0.85
    expect(blended.data[16 * 40 + 20]).toBeGreaterThan(0.80);
    expect(blended.data[16 * 40 + 20]).toBeLessThan(0.92);
    // Newly occluded region (y=24, curr=0, prev=0.95) snaps immediately to 0 -> ZERO ghosting!
    expect(blended.data[24 * 40 + 20]).toBe(0);
  });
});

describe('3. Mask-Gated Hitboxes, Sofa Blocking & Dual-Threshold ByteTrack', () => {
  it('blocks shots on occluded sofa region, rejects hallucinated hips, and scores HEAD/TORSO/LIMB', () => {
    const mask = makeRectMask(320, 180, 0.40, 0.25, 0.60, 0.52);
    const rawKps = makeStandardKeypoints(0.50, 0.32);
    const gatedKps = applyMaskGatingToKeypoints(rawKps, mask);

    expect(gatedKps[0].maskGatedValid).toBe(true);
    expect(gatedKps[5].maskGatedValid).toBe(true);
    expect(gatedKps[11].maskGatedValid).toBe(false);
    expect(gatedKps[15].maskGatedValid).toBe(false);

    const target: TrackedTarget = {
      id: 1,
      trackId: 1,
      score: 0.95,
      bbox: { x: 0.40, y: 0.25, w: 0.20, h: 0.27 },
      mask,
      maskCoverageRatio: 0.85,
      keypoints: gatedKps,
      estDistanceM: 3.0,
      isPartiallyOccluded: true,
      ageFrames: 12,
      missedFrames: 0,
      center: [0.50, 0.385],
      velTrue: [0, 0],
      vertAccel: 0,
      phoneUpScore: 0.9,
      lastCvTimestampMs: 1000,
    };

    const sofaShot = evaluateShotOnReticle({
      reticleUV: [0.50, 0.60],
      targets: [target],
      nowMs: 1016,
      aspect: 16 / 9,
      imu: ZERO_IMU,
      frameWidthPx: 1280,
      baseDamage: 34,
    });
    expect(sofaShot.hit).toBe(false);
    expect(sofaShot.hitZone).toBe('COVER_BLOCKED');

    const headShot = evaluateShotOnReticle({
      reticleUV: [0.50, 0.32],
      targets: [target],
      nowMs: 1016,
      aspect: 16 / 9,
      imu: ZERO_IMU,
      frameWidthPx: 1280,
      baseDamage: 34,
    });
    expect(headShot.hit).toBe(true);
    expect(headShot.hitZone).toBe('HEAD');
    expect(headShot.damage).toBe(68);

    const torsoShot = evaluateShotOnReticle({
      reticleUV: [0.50, 0.45],
      targets: [target],
      nowMs: 1016,
      aspect: 16 / 9,
      imu: ZERO_IMU,
      frameWidthPx: 1280,
      baseDamage: 34,
    });
    expect(torsoShot.hit).toBe(true);
    expect(torsoShot.hitZone).toBe('TORSO');

    const limbShot = evaluateShotOnReticle({
      reticleUV: [0.585, 0.45],
      targets: [target],
      nowMs: 1016,
      aspect: 16 / 9,
      imu: ZERO_IMU,
      frameWidthPx: 1280,
      baseDamage: 34,
    });
    expect(limbShot.hit).toBe(true);
    expect(limbShot.hitZone).toBe('LIMB');
  });

  it('rescues low-confidence peeking targets via ByteTrack Stage 2 while ignoring isolated false positives', () => {
    const tracker = new EgoCompensatedTracker();
    const maskA = makeRectMask(160, 90, 0.40, 0.30, 0.56, 0.60);
    const highDet: PersonInstance = {
      id: 1,
      score: 0.88,
      bbox: { x: 0.40, y: 0.30, w: 0.16, h: 0.30 },
      mask: maskA,
      maskCoverageRatio: 0.8,
      keypoints: null,
      estDistanceM: 3.2,
      isPartiallyOccluded: false,
    };

    const t1 = tracker.update([highDet], ZERO_IMU, 16 / 9, 1000);
    expect(t1).toHaveLength(1);
    const origId = t1[0].trackId;

    // Next frame: player ducks behind sofa (score drops to 0.22!) + random low-conf pillow (0.24) elsewhere
    const lowPeekDet: PersonInstance = {
      ...highDet,
      id: 2,
      score: 0.22,
      bbox: { x: 0.41, y: 0.34, w: 0.14, h: 0.18 },
      isPartiallyOccluded: true,
    };
    const falsePillowDet: PersonInstance = {
      ...highDet,
      id: 3,
      score: 0.24,
      bbox: { x: 0.05, y: 0.65, w: 0.12, h: 0.14 },
    };

    const t2 = tracker.update([lowPeekDet, falsePillowDet], ZERO_IMU, 16 / 9, 1050);
    expect(t2).toHaveLength(1); // pillow rejected, peeking friend rescued!
    expect(t2[0].trackId).toBe(origId);
    expect(t2[0].ageFrames).toBe(2);
  });

  it('resolves overlapping players by closest metric distance Z', () => {
    const mask = makeRectMask(320, 180, 0.42, 0.25, 0.58, 0.75);
    const base: Omit<TrackedTarget, 'id' | 'trackId' | 'estDistanceM'> = {
      score: 0.9,
      bbox: { x: 0.42, y: 0.25, w: 0.16, h: 0.50 },
      mask,
      maskCoverageRatio: 0.9,
      keypoints: null,
      isPartiallyOccluded: false,
      ageFrames: 5,
      missedFrames: 0,
      center: [0.5, 0.5],
      velTrue: [0, 0],
      vertAccel: 0,
      phoneUpScore: 0.5,
      lastCvTimestampMs: 1000,
    };

    const farTarget: TrackedTarget = { ...base, id: 2, trackId: 2, estDistanceM: 6.2 };
    const nearTarget: TrackedTarget = { ...base, id: 1, trackId: 1, estDistanceM: 2.4 };

    const res = evaluateShotOnReticle({
      reticleUV: [0.5, 0.5],
      targets: [farTarget, nearTarget],
      nowMs: 1010,
      aspect: 16 / 9,
      imu: ZERO_IMU,
      frameWidthPx: 1280,
    });

    expect(res.hit).toBe(true);
    expect(res.targetTrackId).toBe(1);
  });
});

describe('4. YOLO26 NMS-Free Box/Mask/Pose Parsers', () => {
  it('extracts person candidates for GPU mask assembly and reconstructs CPU fallback masks', () => {
    const det = new Float32Array(300 * 38);
    det[0] = 200;
    det[1] = 160;
    det[2] = 440;
    det[3] = 480;
    det[4] = 0.91;
    det[5] = 0; // person
    det[6] = 4.0;

    // Couch class 57 ignored
    det[38 + 0] = 100;
    det[38 + 1] = 300;
    det[38 + 2] = 540;
    det[38 + 3] = 500;
    det[38 + 4] = 0.96;
    det[38 + 5] = 57;

    const lb = { scale: 0.5, padX: 0, padY: 140, inputSize: 640, srcWidth: 1280, srcHeight: 720 };
    const boxOnly = extractYoloSegBoxCandidates(det, [1, 300, 38], lb, 0.18);
    expect(boxOnly).toHaveLength(1);
    expect(boxOnly[0].coeffs[0]).toBeCloseTo(4.0, 3);

    const protos = new Float32Array(32 * 160 * 160);
    protos.fill(1.0, 0, 160 * 160);
    const parsed = parseYoloSegOutputs(det, [1, 300, 38], protos, [1, 32, 160, 160], lb, 0.35);
    expect(parsed).toHaveLength(1);
    expect(parsed[0].maskCoverageRatio).toBeGreaterThan(0.9);
  });

  it('parses [1, 300, 57] YOLO26-pose into 17 normalized keypoints', () => {
    const pose = new Float32Array(300 * 57);
    pose[0] = 220;
    pose[1] = 180;
    pose[2] = 420;
    pose[3] = 500;
    pose[4] = 0.88;
    pose[5] = 0;
    pose[6] = 320;
    pose[7] = 320;
    pose[8] = 0.97;

    const lb = { scale: 0.5, padX: 0, padY: 140, inputSize: 640, srcWidth: 1280, srcHeight: 720 };
    const parsed = parseYolo26PoseOutput(pose, [1, 300, 57], lb, 0.35);

    expect(parsed).toHaveLength(1);
    expect(parsed[0].keypoints).toHaveLength(17);
    expect(parsed[0].keypoints[0].x).toBeCloseTo(0.5, 2);
    expect(parsed[0].keypoints[0].y).toBeCloseTo(0.5, 2);
  });
});

describe('5. Adaptive Thermal Governor (Warmup Exempt & Hysteresis)', () => {
  it('ignores initial 6 shader-compile warmup spikes and downshifts/recovers smoothly', () => {
    const gov = new AdaptiveThermalGovernor();
    let t = 0;

    // Simulate 6 slow WebGPU shader-compilation warmup ticks (85 ms!) -> must stay L1_BALANCED
    for (let i = 0; i < 6; i++) {
      t += 100;
      gov.recordRenderFrame(16.0);
      gov.recordCvTick(85.0, t);
    }
    expect(gov.getState().level).toBe('L1_BALANCED');

    // Establish 15ms steady-state baseline over 10 ticks
    for (let i = 0; i < 10; i++) {
      t += 100;
      gov.recordRenderFrame(15.5);
      gov.recordCvTick(15.0, t);
    }
    expect(gov.getState().level).toBe('L1_BALANCED');

    // Sustain > 1.35x CV drift (22ms) for 11 seconds -> downshift to L2_WARM_SAVER
    for (let i = 0; i < 22; i++) {
      t += 500;
      gov.recordCvTick(22.0, t);
    }
    expect(gov.getState().level).toBe('L2_WARM_SAVER');
    expect(gov.getState().enablePose).toBe(false);

    // Cool down for 15s (< 30s hysteresis) -> remains L2
    for (let i = 0; i < 30; i++) {
      t += 500;
      gov.recordCvTick(14.0, t);
    }
    expect(gov.getState().level).toBe('L2_WARM_SAVER');

    // Cool down another 20s (total 35s > 30s) -> recovers cleanly to L1_BALANCED
    for (let i = 0; i < 40; i++) {
      t += 500;
      gov.recordCvTick(14.0, t);
    }
    expect(gov.getState().level).toBe('L1_BALANCED');
  });
});
