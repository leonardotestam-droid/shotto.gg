import {
  applyHomography,
  computeGyroHomography,
  invertMat3,
  subtractEgoMotionVelocity,
} from './homography';
import { computeIoU } from './yoloParsers';
import type {
  HitEvaluation,
  HitZone,
  ImuSample,
  Keypoints17,
  PersonInstance,
  PersonMask,
  TrackedTarget,
} from './types';

export const MASK_HIT_THRESHOLD = 0.58;
export const KEYPOINT_CONF_THRESHOLD = 0.40;
export const BASE_WEAPON_DAMAGE = 34;

/** True ByteTrack dual confidence thresholds */
export const BYTETRACK_HIGH_CONF = 0.36;
export const BYTETRACK_LOW_CONF = 0.18;

export const ZONE_MULTIPLIERS: Record<HitZone, number> = {
  MISS: 0,
  COVER_BLOCKED: 0,
  HEAD: 2.0,
  TORSO: 1.0,
  LIMB: 0.6,
};

export function sampleMaskUV(mask: PersonMask, u: number, v: number): number {
  if (u < 0 || u > 1 || v < 0 || v > 1) return 0;
  const x = Math.min(mask.width - 1, Math.max(0, Math.round(u * (mask.width - 1))));
  const y = Math.min(mask.height - 1, Math.max(0, Math.round(v * (mask.height - 1))));
  return mask.data[y * mask.width + x];
}

/**
 * Resolution-adaptive 5-Point Stencil Mask Gate (center + 4 orthogonal offsets).
 * Keeps physical safety radius constant (~3-4 screen px) across both 160px and 320px masks.
 */
export function sample5PointMaskStencil(
  mask: PersonMask,
  u: number,
  v: number,
  offsetMaskPx?: number,
  threshold = MASK_HIT_THRESHOLD,
): number {
  const autoOffset = offsetMaskPx ?? Math.max(1.2, Math.max(mask.width, mask.height) / 145);
  const du = autoOffset / Math.max(1, mask.width);
  const dv = autoOffset / Math.max(1, mask.height);
  let hits = 0;
  if (sampleMaskUV(mask, u, v) >= threshold) hits++;
  if (sampleMaskUV(mask, u - du, v) >= threshold) hits++;
  if (sampleMaskUV(mask, u + du, v) >= threshold) hits++;
  if (sampleMaskUV(mask, u, v - dv) >= threshold) hits++;
  if (sampleMaskUV(mask, u, v + dv) >= threshold) hits++;
  return hits;
}

/**
 * Mask-Gated Keypoint Filter:
 * Rejects any pose joint predicted behind physical cover (where refined mask < threshold).
 */
export function applyMaskGatingToKeypoints(
  keypoints: Keypoints17,
  mask: PersonMask,
  kpConfThreshold = KEYPOINT_CONF_THRESHOLD,
  maskThreshold = MASK_HIT_THRESHOLD,
): Keypoints17 {
  return keypoints.map((kp) => ({
    ...kp,
    maskGatedValid:
      kp.conf >= kpConfThreshold && sampleMaskUV(mask, kp.x, kp.y) >= maskThreshold,
  }));
}

/**
 * Ego-motion-aligned Temporal EMA Mask Stabilization:
 * Eliminates frame-to-frame silhouette edge flicker ("boiling borders") without introducing ghosting on fast sprint.
 */
export function blendTemporalMask(
  curr: PersonMask,
  prev: PersonMask,
  shiftDxPx: number,
  shiftDyPx: number,
  speedNorm: number,
  roiBox: { x: number; y: number; w: number; h: number },
): PersonMask {
  if (curr.width !== prev.width || curr.height !== prev.height) {
    return curr;
  }
  const w = curr.width;
  const h = curr.height;
  // Faster responsiveness when moving quickly, smoother anti-flicker when peeking steadily behind cover
  const alpha = Math.min(0.84, Math.max(0.50, 0.50 + speedNorm * 0.85));
  const invAlpha = 1 - alpha;

  const out = new Float32Array(curr.data);
  const rx0 = Math.max(0, Math.floor(roiBox.x * w) - 4);
  const ry0 = Math.max(0, Math.floor(roiBox.y * h) - 4);
  const rx1 = Math.min(w - 1, Math.ceil((roiBox.x + roiBox.w) * w) + 4);
  const ry1 = Math.min(h - 1, Math.ceil((roiBox.y + roiBox.h) * h) + 4);

  const sx = Math.round(shiftDxPx);
  const sy = Math.round(shiftDyPx);

  for (let y = ry0; y <= ry1; y++) {
    const py = y - sy;
    if (py < 0 || py >= h) continue;
    const row = y * w;
    const pRow = py * w;
    for (let x = rx0; x <= rx1; x++) {
      const px = x - sx;
      if (px < 0 || px >= w) continue;
      const cVal = curr.data[row + x];
      const pVal = prev.data[pRow + px];
      // Fast snap to 0 if current frame cleanly sees cover/background across strong drop (no ghosting behind sofa!)
      if (cVal < 0.08 && pVal > 0.5) {
        out[row + x] = cVal;
      } else {
        out[row + x] = alpha * cVal + invAlpha * pVal;
      }
    }
  }

  return { width: w, height: h, data: out };
}

export function estimatePhoneUpScore(
  keypoints: Keypoints17 | null,
  bboxH: number,
  isPartiallyOccluded = false,
): number {
  if (!keypoints || keypoints.length < 17) return 0.5;
  const nose = keypoints[0];
  const lSh = keypoints[5];
  const rSh = keypoints[6];
  const lWr = keypoints[9];
  const rWr = keypoints[10];
  const lHip = keypoints[11];
  const rHip = keypoints[12];

  const hasShoulders = lSh.maskGatedValid || rSh.maskGatedValid;
  if (!hasShoulders) return 0.45;

  const shoulderY =
    lSh.maskGatedValid && rSh.maskGatedValid
      ? (lSh.y + rSh.y) * 0.5
      : lSh.maskGatedValid
        ? lSh.y
        : rSh.y;
  const headY = nose.maskGatedValid
    ? nose.y
    : shoulderY - (isPartiallyOccluded ? bboxH * 0.28 : bboxH * 0.11);

  // Occlusion-invariant anatomical vertical scale (head-to-shoulder distance stays constant even behind a sofa!)
  const headToShoulderV = nose.maskGatedValid
    ? Math.max(0.032, shoulderY - nose.y)
    : isPartiallyOccluded
      ? Math.max(0.04, bboxH * 0.28)
      : Math.max(0.04, bboxH * 0.11);

  const hasHips = lHip.maskGatedValid || rHip.maskGatedValid;
  const hipY = hasHips
    ? lHip.maskGatedValid && rHip.maskGatedValid
      ? (lHip.y + rHip.y) * 0.5
      : lHip.maskGatedValid
        ? lHip.y
        : rHip.y
    : shoulderY + headToShoulderV * 2.9;

  // Smartphone-aiming wrists sit between forehead and mid-chest (clearly above waist/hips!)
  const minAimY = headY - headToShoulderV * 0.6;
  const maxAimY = Math.min(shoulderY + headToShoulderV * 1.75, hipY - headToShoulderV * 0.45);

  let raisedWrists = 0;
  let validWrists = 0;
  for (const wr of [lWr, rWr]) {
    if (!wr.maskGatedValid) continue;
    validWrists++;
    if (wr.y >= minAimY && wr.y <= maxAimY) {
      raisedWrists++;
    }
  }

  if (validWrists === 0) return 0.45;
  if (raisedWrists >= 2) return 0.92;
  if (raisedWrists === 1) return 0.72;
  return 0.15;
}

/**
 * Estimates whether the target is facing toward the camera (`facingScore` in [0..1])
 * and a visual torso yaw-angle proxy (`shoulderAngleRad`) from mask-gated COCO keypoints.
 */
export function estimateFacingAndShoulderAngle(
  keypoints: Keypoints17 | null,
  bboxW: number,
): { facingScore: number; shoulderAngleRad: number } {
  if (!keypoints || keypoints.length < 17) {
    return { facingScore: 0.5, shoulderAngleRad: 0 };
  }

  const nose = keypoints[0];
  const lEye = keypoints[1];
  const rEye = keypoints[2];
  const lSh = keypoints[5];
  const rSh = keypoints[6];

  let facingScore = 0.4;
  const eyeCount = (lEye.maskGatedValid ? 1 : 0) + (rEye.maskGatedValid ? 1 : 0);
  if (nose.maskGatedValid && eyeCount === 2) {
    facingScore = 0.92;
  } else if (nose.maskGatedValid && eyeCount === 1) {
    facingScore = 0.76;
  } else if (nose.maskGatedValid || eyeCount > 0) {
    facingScore = 0.62;
  } else if (lSh.maskGatedValid && rSh.maskGatedValid) {
    facingScore = 0.35;
  }

  let shoulderAngleRad = 0;
  if (lSh.maskGatedValid && rSh.maskGatedValid) {
    const dx = rSh.x - lSh.x;
    const refSpan = Math.max(0.05, bboxW * 0.7);
    const ratio = Math.max(-1, Math.min(1, dx / refSpan));
    // Smooth torso yaw proxy from projected shoulder foreshortening & order
    shoulderAngleRad = Math.asin(Math.max(-1, Math.min(1, 1 - Math.abs(ratio)))) * (dx >= 0 ? 1 : -1);
  }

  return { facingScore, shoulderAngleRad };
}

export function estimateMetricDistanceM(
  bbox: { w: number; h: number },
  keypoints: Keypoints17 | null,
  verticalFovDeg = 62,
): { distM: number; isPartiallyOccluded: boolean } {
  const fyNorm = 0.5 / Math.tan(((verticalFovDeg * Math.PI) / 180) * 0.5);

  let isPartiallyOccluded = false;
  let shoulderDistNorm = 0;

  if (keypoints && keypoints.length >= 17) {
    const lSh = keypoints[5];
    const rSh = keypoints[6];
    const lHip = keypoints[11];
    const rHip = keypoints[12];
    const lAnkle = keypoints[15];
    const rAnkle = keypoints[16];

    if (lSh.maskGatedValid && rSh.maskGatedValid) {
      shoulderDistNorm = Math.hypot(lSh.x - rSh.x, lSh.y - rSh.y);
    }
    const hasLowerBody =
      lHip.maskGatedValid || rHip.maskGatedValid || lAnkle.maskGatedValid || rAnkle.maskGatedValid;
    if ((lSh.maskGatedValid || rSh.maskGatedValid) && !hasLowerBody) {
      isPartiallyOccluded = true;
    }
  } else {
    isPartiallyOccluded = bbox.h > 0 && bbox.w / bbox.h > 0.78;
  }

  let distM: number;
  if (shoulderDistNorm > 0.04) {
    distM = (fyNorm * 0.42) / shoulderDistNorm;
  } else {
    const visibleFraction = isPartiallyOccluded ? 0.42 : 0.92;
    const estFullH = Math.max(0.05, bbox.h / visibleFraction);
    distM = (fyNorm * 1.72) / estFullH;
  }

  return {
    distM: Math.min(35.0, Math.max(0.8, distM)),
    isPartiallyOccluded,
  };
}

export function classifyAnatomicalZone(u: number, v: number, target: PersonInstance): HitZone {
  const { bbox, keypoints, isPartiallyOccluded } = target;
  const cx = bbox.x + bbox.w * 0.5;

  if (keypoints && keypoints.length >= 17) {
    const headKps = keypoints.slice(0, 5).filter((k) => k.maskGatedValid);
    const lSh = keypoints[5];
    const rSh = keypoints[6];
    const lEar = keypoints[3];
    const rEar = keypoints[4];

    const shoulderSpan =
      lSh.maskGatedValid && rSh.maskGatedValid
        ? Math.hypot(lSh.x - rSh.x, lSh.y - rSh.y)
        : bbox.w * 0.65;
    const earSpan =
      lEar.maskGatedValid && rEar.maskGatedValid
        ? Math.hypot(lEar.x - rEar.x, lEar.y - rEar.y)
        : 0;

    if (headKps.length > 0) {
      let hx = 0;
      let hy = 0;
      for (const kp of headKps) {
        hx += kp.x;
        hy += kp.y;
      }
      hx /= headKps.length;
      hy /= headKps.length;
      const headRadius = Math.max(earSpan * 0.65, shoulderSpan * 0.30, bbox.w * 0.19);
      if (Math.hypot(u - hx, v - hy) <= headRadius) {
        return 'HEAD';
      }
    }

    const lHip = keypoints[11];
    const rHip = keypoints[12];
    const torsoPts = [lSh, rSh, lHip, rHip].filter((k) => k.maskGatedValid);
    if (torsoPts.length >= 2) {
      const minX = Math.min(...torsoPts.map((p) => p.x)) - bbox.w * 0.08;
      const maxX = Math.max(...torsoPts.map((p) => p.x)) + bbox.w * 0.08;
      const minY = Math.min(...torsoPts.map((p) => p.y)) - bbox.h * 0.04;
      const hasHips = lHip.maskGatedValid || rHip.maskGatedValid;
      const maxY = hasHips ? Math.max(...torsoPts.map((p) => p.y)) + bbox.h * 0.04 : bbox.y + bbox.h;
      if (u >= minX && u <= maxX && v >= minY && v <= maxY) {
        return 'TORSO';
      }
      return 'LIMB';
    }
  }

  const relY = (v - bbox.y) / Math.max(1e-4, bbox.h);
  const relDx = Math.abs(u - cx) / Math.max(1e-4, bbox.w);
  const headCutoff = isPartiallyOccluded ? 0.36 : 0.22;
  if (relY <= headCutoff && relDx <= 0.34) {
    return 'HEAD';
  }
  const torsoCutoff = isPartiallyOccluded ? 0.92 : 0.60;
  if (relY <= torsoCutoff && relDx <= 0.36) {
    return 'TORSO';
  }
  return 'LIMB';
}

export interface EvaluateShotParams {
  reticleUV: [number, number];
  targets: TrackedTarget[];
  nowMs: number;
  aspect: number;
  imu: ImuSample;
  frameWidthPx: number;
  baseDamage?: number;
}

export function evaluateShotOnReticle(params: EvaluateShotParams): HitEvaluation {
  const {
    reticleUV,
    targets,
    nowMs,
    aspect,
    imu,
    frameWidthPx,
    baseDamage = BASE_WEAPON_DAMAGE,
  } = params;

  const hits: Array<{
    target: TrackedTarget;
    hitZone: HitZone;
    stencilHits: number;
    cvUV: [number, number];
  }> = [];

  let coverBlockedCandidate: { trackId: number; stencilHits: number; cvUV: [number, number] } | null =
    null;

  for (const target of targets) {
    const dtSec = Math.min(0.06, Math.max(0, (nowMs - target.lastCvTimestampMs) / 1000));

    const H = computeGyroHomography(aspect, imu.wx, imu.wy, imu.wz, dtSec);
    const Hinv = invertMat3(H);
    const [rotU, rotV] = applyHomography(Hinv, reticleUV[0], reticleUV[1]);

    const maxShiftNorm = Math.min(0.35 * target.bbox.w, 48 / Math.max(320, frameWidthPx));
    let dx = target.velTrue[0] * dtSec;
    let dy = target.velTrue[1] * dtSec;
    const shiftMag = Math.hypot(dx, dy);
    if (shiftMag > maxShiftNorm && shiftMag > 1e-6) {
      const s = maxShiftNorm / shiftMag;
      dx *= s;
      dy *= s;
    }

    const cvU = rotU - dx;
    const cvV = rotV - dy;

    const coverExtendY = target.isPartiallyOccluded ? Math.min(0.28, target.bbox.h * 1.15) : 0;
    const inBboxOrCoverBelow =
      cvU >= target.bbox.x &&
      cvU <= target.bbox.x + target.bbox.w &&
      cvV >= target.bbox.y &&
      cvV <= target.bbox.y + target.bbox.h + coverExtendY;

    const stencilHits = sample5PointMaskStencil(target.mask, cvU, cvV);

    if (stencilHits >= 3) {
      const hitZone = classifyAnatomicalZone(cvU, cvV, target);
      hits.push({ target, hitZone, stencilHits, cvUV: [cvU, cvV] });
    } else if (inBboxOrCoverBelow && !coverBlockedCandidate) {
      coverBlockedCandidate = {
        trackId: target.trackId,
        stencilHits,
        cvUV: [cvU, cvV],
      };
    }
  }

  if (hits.length > 0) {
    hits.sort((a, b) => a.target.estDistanceM - b.target.estDistanceM);
    const winner = hits[0];
    const mult = ZONE_MULTIPLIERS[winner.hitZone];
    return {
      hit: true,
      hitZone: winner.hitZone,
      damageMultiplier: mult,
      damage: Math.round(baseDamage * mult),
      targetTrackId: winner.target.trackId,
      estDistanceM: winner.target.estDistanceM,
      maskStencilHits: winner.stencilHits,
      reticleCvUV: winner.cvUV,
      reason: `HIT_${winner.hitZone} (${winner.stencilHits}/5 mask px, ~${winner.target.estDistanceM.toFixed(1)}m)`,
    };
  }

  if (coverBlockedCandidate) {
    return {
      hit: false,
      hitZone: 'COVER_BLOCKED',
      damageMultiplier: 0,
      damage: 0,
      targetTrackId: coverBlockedCandidate.trackId,
      estDistanceM: null,
      maskStencilHits: coverBlockedCandidate.stencilHits,
      reticleCvUV: coverBlockedCandidate.cvUV,
      reason: `COVER_BLOCKED (${coverBlockedCandidate.stencilHits}/5 mask px inside cover)`,
    };
  }

  return {
    hit: false,
    hitZone: 'MISS',
    damageMultiplier: 0,
    damage: 0,
    targetTrackId: null,
    estDistanceM: null,
    maskStencilHits: 0,
    reticleCvUV: reticleUV,
    reason: 'MISS_OPEN_SPACE',
  };
}

/**
 * True Dual-Threshold ByteTrack + Ego-Motion Compensation + Temporal Mask EMA Stabilization.
 * Keeps rock-solid silhouette lock even when a friend ducks behind a sofa (confidence drops to 0.18-0.35).
 */
export class EgoCompensatedTracker {
  private nextTrackId = 1;
  private tracks: TrackedTarget[] = [];
  private lastUpdateMs = 0;

  public reset(): void {
    this.tracks = [];
    this.lastUpdateMs = 0;
  }

  public getTracks(): TrackedTarget[] {
    return this.tracks;
  }

  public update(
    detections: PersonInstance[],
    imu: ImuSample,
    aspect: number,
    nowMs: number,
  ): TrackedTarget[] {
    const dtSec =
      this.lastUpdateMs > 0 ? Math.min(0.25, Math.max(0.01, (nowMs - this.lastUpdateMs) / 1000)) : 0.05;
    const H = computeGyroHomography(aspect, imu.wx, imu.wy, imu.wz, dtSec);

    const highIdx: number[] = [];
    const lowIdx: number[] = [];
    for (let i = 0; i < detections.length; i++) {
      if (detections[i].score >= BYTETRACK_HIGH_CONF) highIdx.push(i);
      else if (detections[i].score >= BYTETRACK_LOW_CONF) lowIdx.push(i);
    }

    const matchedDet = new Set<number>();
    const unmatchedPrev: TrackedTarget[] = [];
    const updatedTracks: TrackedTarget[] = [];

    const predictPrevBox = (prev: TrackedTarget) => {
      const [predCx, predCy] = applyHomography(H, prev.center[0], prev.center[1]);
      return {
        x: predCx - prev.bbox.w * 0.5 + prev.velTrue[0] * dtSec,
        y: predCy - prev.bbox.h * 0.5 + prev.velTrue[1] * dtSec,
        w: prev.bbox.w,
        h: prev.bbox.h,
      };
    };

    const mergeMatchedTrack = (prev: TrackedTarget, det: PersonInstance): TrackedTarget => {
      const newCx = det.bbox.x + det.bbox.w * 0.5;
      const newCy = det.bbox.y + det.bbox.h * 0.5;
      const rawVel: [number, number] = [
        (newCx - prev.center[0]) / dtSec,
        (newCy - prev.center[1]) / dtSec,
      ];
      const instTrueVel = subtractEgoMotionVelocity(rawVel, prev.center[0], prev.center[1], H, dtSec);
      const alpha = 0.45;
      const velTrue: [number, number] = [
        prev.velTrue[0] * (1 - alpha) + instTrueVel[0] * alpha,
        prev.velTrue[1] * (1 - alpha) + instTrueVel[1] * alpha,
      ];
      const vertAccel = (velTrue[1] - prev.velTrue[1]) / dtSec;
      const phoneUp = estimatePhoneUpScore(det.keypoints, det.bbox.h, det.isPartiallyOccluded);
      const { facingScore, shoulderAngleRad } = estimateFacingAndShoulderAngle(det.keypoints, det.bbox.w);

      // Stabilize silhouette mask temporally via ego-compensated pixel shift
      const shiftDxPx = (newCx - prev.center[0]) * det.mask.width;
      const shiftDyPx = (newCy - prev.center[1]) * det.mask.height;
      const speedNorm = Math.hypot(velTrue[0], velTrue[1]);
      const stabilizedMask = blendTemporalMask(
        det.mask,
        prev.mask,
        shiftDxPx,
        shiftDyPx,
        speedNorm,
        det.bbox,
      );

      // Preserve smooth distance estimate
      const smoothDist = prev.estDistanceM * 0.65 + det.estDistanceM * 0.35;

      return {
        ...det,
        mask: stabilizedMask,
        estDistanceM: smoothDist,
        trackId: prev.trackId,
        ageFrames: prev.ageFrames + 1,
        missedFrames: 0,
        center: [newCx, newCy],
        velTrue,
        vertAccel,
        phoneUpScore: prev.phoneUpScore * 0.7 + phoneUp * 0.3,
        facingScore: (prev.facingScore ?? facingScore) * 0.65 + facingScore * 0.35,
        shoulderAngleRad,
        lastCvTimestampMs: nowMs,
      };
    };

    // Pass 1 (ByteTrack Stage 1): Match active tracks with HIGH-confidence detections
    for (const prev of this.tracks) {
      const predBox = predictPrevBox(prev);
      let bestIdx = -1;
      let bestIoU = 0.22;
      for (const i of highIdx) {
        if (matchedDet.has(i)) continue;
        const iou = computeIoU(predBox, detections[i].bbox);
        if (iou > bestIoU) {
          bestIoU = iou;
          bestIdx = i;
        }
      }
      if (bestIdx !== -1) {
        matchedDet.add(bestIdx);
        updatedTracks.push(mergeMatchedTrack(prev, detections[bestIdx]));
      } else {
        unmatchedPrev.push(prev);
      }
    }

    // Pass 2 (ByteTrack Stage 2): Rescue remaining active tracks with LOW-confidence peeking detections!
    for (const prev of unmatchedPrev) {
      const predBox = predictPrevBox(prev);
      let bestIdx = -1;
      let bestIoU = 0.16;
      for (const i of lowIdx) {
        if (matchedDet.has(i)) continue;
        const iou = computeIoU(predBox, detections[i].bbox);
        if (iou > bestIoU) {
          bestIoU = iou;
          bestIdx = i;
        }
      }
      if (bestIdx !== -1) {
        matchedDet.add(bestIdx);
        updatedTracks.push(mergeMatchedTrack(prev, detections[bestIdx]));
      } else if (prev.missedFrames < 2) {
        // Short 100ms persistence across rapid motion-blur frame drop
        updatedTracks.push({
          ...prev,
          missedFrames: prev.missedFrames + 1,
        });
      }
    }

    // Pass 3: Only HIGH-confidence unmatched detections spawn NEW tracks (prevents sofa false positives!)
    for (const i of highIdx) {
      if (matchedDet.has(i)) continue;
      const det = detections[i];
      const { facingScore, shoulderAngleRad } = estimateFacingAndShoulderAngle(det.keypoints, det.bbox.w);
      updatedTracks.push({
        ...det,
        trackId: this.nextTrackId++,
        ageFrames: 1,
        missedFrames: 0,
        center: [det.bbox.x + det.bbox.w * 0.5, det.bbox.y + det.bbox.h * 0.5],
        velTrue: [0, 0],
        vertAccel: 0,
        phoneUpScore: estimatePhoneUpScore(det.keypoints, det.bbox.h, det.isPartiallyOccluded),
        facingScore,
        shoulderAngleRad,
        lastCvTimestampMs: nowMs,
      });
    }

    this.tracks = updatedTracks;
    this.lastUpdateMs = nowMs;
    return this.tracks;
  }
}
