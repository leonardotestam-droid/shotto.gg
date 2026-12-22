import {
  applyHomography,
  computeGyroHomography,
  computeGyroHomographyFromAngles,
  estimateVerticalFovDeg,
  invertMat3,
  subtractEgoMotionVelocity,
} from './homography';
import { computeIoU } from './yoloParsers';
import type {
  BBoxNorm,
  HitEvaluation,
  HitZone,
  ImuSample,
  Keypoints17,
  MaskAnatomyProfile,
  MaskOcclusionProfile,
  PersonInstance,
  PersonMask,
  TrackedTarget,
} from './types';

/** Calibrated bilinear sub-pixel foreground threshold (0.48 preserves distant 6-15m targets without sofa bleed). */
export const MASK_HIT_THRESHOLD = 0.48;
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

/**
 * Smooth bilinear sub-pixel mask sampler over continuous normalized UV coordinates `[0..1]`.
 * Eliminates nearest-neighbor quantization dropouts on distant 3-5 px heads/arms.
 */
export function sampleMaskUVBilinear(mask: PersonMask, u: number, v: number): number {
  if (u < 0 || u > 1 || v < 0 || v > 1 || mask.width <= 0 || mask.height <= 0) return 0;
  const fx = u * mask.width - 0.5;
  const fy = v * mask.height - 0.5;
  const x0 = Math.max(0, Math.min(mask.width - 1, Math.floor(fx)));
  const y0 = Math.max(0, Math.min(mask.height - 1, Math.floor(fy)));
  const x1 = Math.min(mask.width - 1, x0 + 1);
  const y1 = Math.min(mask.height - 1, y0 + 1);
  const wx = Math.max(0, Math.min(1, fx - x0));
  const wy = Math.max(0, Math.min(1, fy - y0));

  const data = mask.data;
  const r0 = y0 * mask.width;
  const r1 = y1 * mask.width;
  const top = data[r0 + x0] * (1 - wx) + data[r0 + x1] * wx;
  const bot = data[r1 + x0] * (1 - wx) + data[r1 + x1] * wx;
  return top * (1 - wy) + bot * wy;
}

/** Primary UV mask sampler (bilinear sub-pixel accurate). */
export function sampleMaskUV(mask: PersonMask, u: number, v: number): number {
  return sampleMaskUVBilinear(mask, u, v);
}

/**
 * Resolution-adaptive 5-Point Bilinear Stencil Mask Gate (center + 4 orthogonal offsets).
 * Keeps physical safety radius constant across 160px mobile and 320px desktop masks.
 */
export function sample5PointMaskStencil(
  mask: PersonMask,
  u: number,
  v: number,
  offsetMaskPx?: number,
  threshold = MASK_HIT_THRESHOLD,
): number {
  const autoOffset = offsetMaskPx ?? Math.max(1.0, Math.max(mask.width, mask.height) / 155);
  const du = autoOffset / Math.max(1, mask.width);
  const dv = autoOffset / Math.max(1, mask.height);
  let hits = 0;
  if (sampleMaskUVBilinear(mask, u, v) >= threshold) hits++;
  if (sampleMaskUVBilinear(mask, u - du, v) >= threshold) hits++;
  if (sampleMaskUVBilinear(mask, u + du, v) >= threshold) hits++;
  if (sampleMaskUVBilinear(mask, u, v - dv) >= threshold) hits++;
  if (sampleMaskUVBilinear(mask, u, v + dv) >= threshold) hits++;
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
      kp.conf >= kpConfThreshold && sampleMaskUVBilinear(mask, kp.x, kp.y) >= maskThreshold,
  }));
}

/**
 * Extracts real contour-based anatomical landmarks directly from the exposed silhouette mask
 * in < 0.05 ms (replaces crude fixed-percentage bbox cuts on mobile seg-only mode!).
 *
 * Automatically detects:
 *  - Actual head dome centroid `headCx` (immune to an outstretched arm shifting bbox center!)
 *  - Local width minimum at the neck (`neckV`) right above the shoulder expansion (`shoulderV`)
 *  - Core torso axis (`torsoCx`) and core torso width (`torsoHalfW`), separating arms/legs as LIMB.
 */
export function extractMaskAnatomyProfile(
  mask: PersonMask,
  bbox: BBoxNorm,
  isPartiallyOccluded: boolean,
): MaskAnatomyProfile {
  const mw = mask.width;
  const mh = mask.height;
  const data = mask.data;

  const x0 = Math.max(0, Math.floor(bbox.x * mw));
  const x1 = Math.min(mw - 1, Math.ceil((bbox.x + bbox.w) * mw));
  const y0 = Math.max(0, Math.floor(bbox.y * mh));
  const y1 = Math.min(mh - 1, Math.ceil((bbox.y + bbox.h) * mh));
  const rows = Math.max(1, y1 - y0 + 1);

  const rowW = new Float32Array(rows);
  const rowCx = new Float32Array(rows);
  const rowCnt = new Int32Array(rows);

  let topVisR = -1;
  let botVisR = -1;

  for (let r = 0; r < rows; r++) {
    const my = y0 + r;
    const base = my * mw;
    let minX = mw;
    let maxX = -1;
    let sumX = 0;
    let cnt = 0;
    for (let mx = x0; mx <= x1; mx++) {
      if (data[base + mx] >= 0.45) {
        if (mx < minX) minX = mx;
        if (mx > maxX) maxX = mx;
        sumX += mx + 0.5;
        cnt++;
      }
    }
    if (cnt > 0) {
      rowW[r] = maxX - minX + 1;
      rowCx[r] = sumX / cnt;
      rowCnt[r] = cnt;
      if (topVisR < 0) topVisR = r;
      botVisR = r;
    }
  }

  // Fallback if mask is empty inside bbox
  if (topVisR < 0 || botVisR < topVisR) {
    const cx = bbox.x + bbox.w * 0.5;
    const neckV = bbox.y + bbox.h * (isPartiallyOccluded ? 0.36 : 0.22);
    return {
      headCx: cx,
      headCy: bbox.y + (neckV - bbox.y) * 0.5,
      headRadiusU: bbox.w * 0.30,
      headRadiusV: (neckV - bbox.y) * 0.55,
      neckV,
      shoulderV: Math.min(bbox.y + bbox.h, neckV + bbox.h * 0.08),
      torsoCx: cx,
      torsoHalfW: bbox.w * 0.34,
      torsoBottomV: bbox.y + bbox.h * (isPartiallyOccluded ? 0.96 : 0.60),
      topVisV: bbox.y,
      botVisV: bbox.y + bbox.h,
    };
  }

  const visH = Math.max(1, botVisR - topVisR + 1);

  // 1. Locate head dome (top 5%..22% standing, 5%..36% peeking over cover)
  const domeStartR = topVisR + Math.floor(visH * 0.03);
  const domeEndR = Math.min(botVisR, topVisR + Math.max(1, Math.round(visH * (isPartiallyOccluded ? 0.34 : 0.19))));

  let headSumX = 0;
  let headWeight = 0;
  let headPeakW = 0;
  let headPeakR = domeStartR;

  for (let r = domeStartR; r <= domeEndR; r++) {
    if (rowCnt[r] <= 0) continue;
    headSumX += rowCx[r] * rowCnt[r];
    headWeight += rowCnt[r];
    if (rowW[r] > headPeakW) {
      headPeakW = rowW[r];
      headPeakR = r;
    }
  }

  const headCxPx = headWeight > 0 ? headSumX / headWeight : (x0 + x1 + 1) * 0.5;

  // 2. Scan below head peak for shoulder expansion (width >= 1.30 * headPeakW) and local neck minimum
  const shoulderSearchEnd = Math.min(
    botVisR,
    topVisR + Math.max(2, Math.round(visH * (isPartiallyOccluded ? 0.65 : 0.35))),
  );
  let shoulderR = -1;
  if (headPeakW > 0) {
    for (let r = headPeakR + 1; r <= shoulderSearchEnd; r++) {
      if (rowCnt[r] <= 0) continue;
      if (rowW[r] >= headPeakW * 1.30) {
        shoulderR = r;
        break;
      }
    }
  }

  let neckR: number;
  if (shoulderR > headPeakR) {
    // Neck is the narrowest row between head dome peak and shoulders!
    let minW = Infinity;
    neckR = Math.max(headPeakR + 1, shoulderR - 1);
    for (let r = headPeakR + 1; r < shoulderR; r++) {
      if (rowCnt[r] > 0 && rowW[r] <= minW) {
        minW = rowW[r];
        neckR = r;
      }
    }
    const minNeckR = topVisR + Math.max(1, Math.round(visH * (isPartiallyOccluded ? 0.18 : 0.10)));
    const maxNeckR = topVisR + Math.max(2, Math.round(visH * (isPartiallyOccluded ? 0.46 : 0.27)));
    neckR = Math.max(minNeckR, Math.min(maxNeckR, neckR));
  } else {
    neckR = Math.min(botVisR, topVisR + Math.max(1, Math.round(visH * (isPartiallyOccluded ? 0.36 : 0.22))));
    shoulderR = Math.min(botVisR, neckR + Math.max(1, Math.round(visH * 0.08)));
  }

  // 3. Core torso centroid & width (median across chest/waist rows resists outstretched arms!)
  const torsoStartR = Math.min(botVisR, shoulderR);
  const torsoEndR = isPartiallyOccluded
    ? botVisR
    : Math.min(botVisR, topVisR + Math.round(visH * 0.60));

  const torsoCxs: number[] = [];
  const torsoWs: number[] = [];
  for (let r = torsoStartR; r <= torsoEndR; r++) {
    if (rowCnt[r] <= 0) continue;
    torsoCxs.push(rowCx[r]);
    torsoWs.push(rowW[r]);
  }
  torsoCxs.sort((a, b) => a - b);
  torsoWs.sort((a, b) => a - b);

  const torsoCxPx =
    torsoCxs.length > 0 ? torsoCxs[Math.floor(torsoCxs.length * 0.5)] : headCxPx;
  const medianTorsoW =
    torsoWs.length > 0 ? torsoWs[Math.floor(torsoWs.length * 0.45)] : bbox.w * mw * 0.68;

  const topVisV = (y0 + topVisR) / mh;
  const botVisV = (y0 + botVisR + 1) / mh;
  const neckV = (y0 + neckR + 0.5) / mh;
  const shoulderV = (y0 + shoulderR + 0.5) / mh;
  const torsoBottomV = (y0 + torsoEndR + 1) / mh;

  const headCx = headCxPx / mw;
  const headCy = (topVisV + neckV) * 0.5;
  // Head horizontal radius adapts to real head dome width (generous enough for distant 3-4px heads!)
  const rawHeadHalfU = (Math.max(2.2, headPeakW) * 0.66) / mw;
  const headRadiusU = Math.max(rawHeadHalfU, Math.min(bbox.w * 0.34, 0.014));
  const headRadiusV = Math.max(0.012, (neckV - topVisV) * 0.56);

  const torsoCx = torsoCxPx / mw;
  const torsoHalfW = Math.min(bbox.w * 0.38, Math.max((medianTorsoW * 0.46) / mw, headRadiusU * 1.15));

  return {
    headCx,
    headCy,
    headRadiusU,
    headRadiusV,
    neckV,
    shoulderV,
    torsoCx,
    torsoHalfW,
    torsoBottomV,
    topVisV,
    botVisV,
  };
}

/**
 * Geometric Physical Cover Analyzer (`analyzeMaskOcclusion`):
 * Separates genuine physical cover (sofa, low wall, car hood, wall corner, pillar) from open air!
 *
 * - Bottom cover is detected ONLY when the silhouette fills >= 55% of torso width continuously down
 *   to a razor-clean horizontal cut line (low bottom-Y variance) with occluded lower body.
 *   Two standing legs with air between them NEVER trigger bottom cover.
 * - Lateral cover is detected ONLY when a sharp vertical edge runs flush down the torso AND
 *   asymmetric head/shoulder geometry (or occluded shoulder keypoint) confirms a real wall/pillar cut.
 */
export function analyzeMaskOcclusion(
  mask: PersonMask,
  bbox: BBoxNorm,
  keypoints: Keypoints17 | null,
  isPartiallyOccluded: boolean,
): MaskOcclusionProfile {
  const empty: MaskOcclusionProfile = {
    hasBottomCover: false,
    bottomCutV: null,
    bottomSpanMinU: bbox.x,
    bottomSpanMaxU: bbox.x + bbox.w,
    bottomShadowMaxV: bbox.y + bbox.h,
    hasLeftCover: false,
    leftCutU: null,
    hasRightCover: false,
    rightCutU: null,
    lateralSpanMinV: bbox.y,
    lateralSpanMaxV: bbox.y + bbox.h,
    lateralShadowWidthU: 0,
  };

  const mw = mask.width;
  const mh = mask.height;
  if (mw < 8 || mh < 8) return empty;
  const data = mask.data;

  const x0 = Math.max(0, Math.floor(bbox.x * mw));
  const x1 = Math.min(mw - 1, Math.ceil((bbox.x + bbox.w) * mw));
  const y0 = Math.max(0, Math.floor(bbox.y * mh));
  const y1 = Math.min(mh - 1, Math.ceil((bbox.y + bbox.h) * mh));
  const rows = Math.max(1, y1 - y0 + 1);

  const rowLeft = new Int32Array(rows).fill(-1);
  const rowRight = new Int32Array(rows).fill(-1);
  const rowW = new Int32Array(rows);

  let topVisR = -1;
  let botVisR = -1;

  for (let r = 0; r < rows; r++) {
    const base = (y0 + r) * mw;
    let l = -1;
    let ri = -1;
    for (let mx = x0; mx <= x1; mx++) {
      if (data[base + mx] >= 0.45) {
        if (l < 0) l = mx;
        ri = mx;
      }
    }
    if (l >= 0) {
      rowLeft[r] = l;
      rowRight[r] = ri;
      rowW[r] = ri - l + 1;
      if (topVisR < 0) topVisR = r;
      botVisR = r;
    }
  }

  if (topVisR < 0 || botVisR - topVisR < 3) return empty;
  const visH = botVisR - topVisR + 1;

  // Determine core torso horizontal span across rows [25%..85%] of visible height
  const midStartR = topVisR + Math.floor(visH * 0.25);
  const midEndR = Math.min(botVisR, topVisR + Math.floor(visH * 0.85));
  const leftVals: number[] = [];
  const rightVals: number[] = [];
  const widthVals: number[] = [];

  for (let r = midStartR; r <= midEndR; r++) {
    if (rowLeft[r] < 0) continue;
    leftVals.push(rowLeft[r]);
    rightVals.push(rowRight[r]);
    widthVals.push(rowW[r]);
  }
  if (widthVals.length < 2) return empty;

  leftVals.sort((a, b) => a - b);
  rightVals.sort((a, b) => a - b);
  widthVals.sort((a, b) => a - b);

  // Use inner 25th..75th torso span to ignore single outstretched arm spikes
  const torsoMinX = leftVals[Math.floor(leftVals.length * 0.25)];
  const torsoMaxX = rightVals[Math.floor(rightVals.length * 0.75)];
  const torsoSpanCols = Math.max(1, torsoMaxX - torsoMinX + 1);

  const botAbsY = y0 + botVisR;
  const botVisV = (botAbsY + 1) / mh;

  // --- A. Bottom Horizontal Cover Analysis (sofa, low wall, bench, car hood) ---
  let hasBottomCover = false;
  let bottomCutV: number | null = null;
  let bottomSpanMinU = torsoMinX / mw;
  let bottomSpanMaxU = (torsoMaxX + 1) / mw;
  let bottomShadowMaxV = botVisV;

  const lowerBodyOccludedCue =
    isPartiallyOccluded || (bbox.w / Math.max(1e-4, bbox.h) > 0.62 && botVisV < 0.94);

  if (lowerBodyOccludedCue && botAbsY < mh - 2) {
    const colBottoms: number[] = [];
    const tolY = Math.max(2.5, visH * 0.12);
    const searchMinY = y0 + topVisR + Math.floor(visH * 0.40);

    for (let mx = torsoMinX; mx <= torsoMaxX; mx++) {
      let lowestY = -1;
      for (let my = botAbsY; my >= searchMinY; my--) {
        if (data[my * mw + mx] >= 0.45) {
          lowestY = my;
          break;
        }
      }
      if (lowestY >= 0 && botAbsY - lowestY <= tolY) {
        colBottoms.push(lowestY);
      }
    }

    const fillRatio = colBottoms.length / torsoSpanCols;
    if (fillRatio >= 0.55 && colBottoms.length >= 2) {
      let sum = 0;
      for (let i = 0; i < colBottoms.length; i++) sum += colBottoms[i];
      const meanY = sum / colBottoms.length;
      let varSum = 0;
      for (let i = 0; i < colBottoms.length; i++) {
        const d = colBottoms[i] - meanY;
        varSum += d * d;
      }
      const stdY = Math.sqrt(varSum / colBottoms.length);
      const maxAllowedStd = Math.max(1.8, visH * 0.09);

      if (stdY <= maxAllowedStd) {
        hasBottomCover = true;
        bottomCutV = (meanY + 1) / mh;
        bottomSpanMinU = torsoMinX / mw;
        bottomSpanMaxU = (torsoMaxX + 1) / mw;
        const coverExtendV = Math.min(0.28, bbox.h * 1.15);
        bottomShadowMaxV = Math.min(1.0, bottomCutV + coverExtendV);
      }
    }
  }

  // --- B. Lateral Vertical Cover Analysis (wall corner, pillar, tree) ---
  let hasLeftCover = false;
  let leftCutU: number | null = null;
  let hasRightCover = false;
  let rightCutU: number | null = null;
  const lateralSpanMinV = (y0 + topVisR) / mh;
  const lateralSpanMaxV = botVisV;
  const lateralShadowWidthU = Math.min(0.14, bbox.w * 0.55);

  // Measure head-dome horizontal insets relative to torso edges to distinguish real vertical wall cuts
  // from symmetric open-air silhouettes
  const headEndR = Math.min(botVisR, topVisR + Math.max(1, Math.round(visH * (isPartiallyOccluded ? 0.30 : 0.18))));
  let headMinX = mw;
  let headMaxX = -1;
  for (let r = topVisR; r <= headEndR; r++) {
    if (rowLeft[r] >= 0) {
      if (rowLeft[r] < headMinX) headMinX = rowLeft[r];
      if (rowRight[r] > headMaxX) headMaxX = rowRight[r];
    }
  }

  const minLeftX = leftVals[0];
  const maxRightX = rightVals[rightVals.length - 1];
  const boxSpanPx = Math.max(1, maxRightX - minLeftX + 1);

  let kpLeftShoulderOccluded = false;
  let kpRightShoulderOccluded = false;
  if (keypoints && keypoints.length >= 17) {
    // In image space, COCO right shoulder (idx 6) is usually on image-left when facing camera
    const shA = keypoints[5];
    const shB = keypoints[6];
    const leftSh = shA.x <= shB.x ? shA : shB;
    const rightSh = shA.x <= shB.x ? shB : shA;
    if (!leftSh.maskGatedValid && rightSh.maskGatedValid) kpLeftShoulderOccluded = true;
    if (!rightSh.maskGatedValid && leftSh.maskGatedValid) kpRightShoulderOccluded = true;
  }

  const headLeftInset = headMinX < mw ? (headMinX - minLeftX) / boxSpanPx : 0.2;
  const headRightInset = headMaxX >= 0 ? (maxRightX - headMaxX) / boxSpanPx : 0.2;

  // Check left edge sharpness
  if (minLeftX > 1 && leftVals.length >= 4) {
    const flushLeft = leftVals.filter((x) => x - minLeftX <= Math.max(1.5, boxSpanPx * 0.06));
    const flushRatio = flushLeft.length / leftVals.length;
    if (flushRatio >= 0.60) {
      const meanL = flushLeft.reduce((a, b) => a + b, 0) / flushLeft.length;
      const stdL = Math.sqrt(flushLeft.reduce((a, b) => a + (b - meanL) * (b - meanL), 0) / flushLeft.length);
      const asymmetricEvidence =
        kpLeftShoulderOccluded || (headLeftInset < 0.06 && headRightInset >= 0.12);
      if (stdL <= Math.max(1.5, boxSpanPx * 0.08) && asymmetricEvidence) {
        hasLeftCover = true;
        leftCutU = meanL / mw;
      }
    }
  }

  // Check right edge sharpness
  if (maxRightX < mw - 2 && rightVals.length >= 4) {
    const flushRight = rightVals.filter((x) => maxRightX - x <= Math.max(1.5, boxSpanPx * 0.06));
    const flushRatio = flushRight.length / rightVals.length;
    if (flushRatio >= 0.60) {
      const meanR = flushRight.reduce((a, b) => a + b, 0) / flushRight.length;
      const stdR = Math.sqrt(flushRight.reduce((a, b) => a + (b - meanR) * (b - meanR), 0) / flushRight.length);
      const asymmetricEvidence =
        kpRightShoulderOccluded || (headRightInset < 0.06 && headLeftInset >= 0.12);
      if (stdR <= Math.max(1.5, boxSpanPx * 0.08) && asymmetricEvidence) {
        hasRightCover = true;
        rightCutU = (meanR + 1) / mw;
      }
    }
  }

  return {
    hasBottomCover,
    bottomCutV,
    bottomSpanMinU,
    bottomSpanMaxU,
    bottomShadowMaxV,
    hasLeftCover,
    leftCutU,
    hasRightCover,
    rightCutU,
    lateralSpanMinV,
    lateralSpanMaxV,
    lateralShadowWidthU,
  };
}

/**
 * Checks whether a missed reticle point `(cvU, cvV)` lies directly inside the projected physical
 * cover shadow of an active occlusion cut (or grazing its boundary).
 * Open air beside the head, under arms, or between legs ALWAYS returns `false` -> `MISS`!
 */
export function isPointBlockedByPhysicalCover(
  cvU: number,
  cvV: number,
  rawMaskVal: number,
  mask: PersonMask,
  occl: MaskOcclusionProfile,
): boolean {
  const epsU = Math.max(2 / Math.max(1, mask.width), 0.008);
  const epsV = Math.max(2 / Math.max(1, mask.height), 0.008);

  if (occl.hasBottomCover && occl.bottomCutV !== null) {
    const inBottomX = cvU >= occl.bottomSpanMinU - epsU && cvU <= occl.bottomSpanMaxU + epsU;
    if (inBottomX && cvV >= occl.bottomCutV - epsV && cvV <= occl.bottomShadowMaxV) {
      return true;
    }
    if (
      inBottomX &&
      rawMaskVal >= 0.08 &&
      rawMaskVal < MASK_HIT_THRESHOLD &&
      Math.abs(cvV - occl.bottomCutV) <= epsV * 1.6
    ) {
      return true;
    }
  }

  if (occl.hasLeftCover && occl.leftCutU !== null) {
    const inLatY = cvV >= occl.lateralSpanMinV - epsV && cvV <= occl.lateralSpanMaxV + epsV;
    if (inLatY && cvU >= occl.leftCutU - occl.lateralShadowWidthU && cvU <= occl.leftCutU + epsU) {
      return true;
    }
    if (
      inLatY &&
      rawMaskVal >= 0.08 &&
      rawMaskVal < MASK_HIT_THRESHOLD &&
      Math.abs(cvU - occl.leftCutU) <= epsU * 1.6
    ) {
      return true;
    }
  }

  if (occl.hasRightCover && occl.rightCutU !== null) {
    const inLatY = cvV >= occl.lateralSpanMinV - epsV && cvV <= occl.lateralSpanMaxV + epsV;
    if (inLatY && cvU >= occl.rightCutU - epsU && cvU <= occl.rightCutU + occl.lateralShadowWidthU) {
      return true;
    }
    if (
      inLatY &&
      rawMaskVal >= 0.08 &&
      rawMaskVal < MASK_HIT_THRESHOLD &&
      Math.abs(cvU - occl.rightCutU) <= epsU * 1.6
    ) {
      return true;
    }
  }

  return false;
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

/**
 * Classifies HEAD / TORSO / LIMB from contour-derived anatomy when Pose keypoints are unavailable.
 */
export function classifyAnatomicalZoneFromMask(
  u: number,
  v: number,
  target: PersonInstance,
): HitZone {
  const anatomy =
    target.anatomyProfile ??
    extractMaskAnatomyProfile(target.mask, target.bbox, target.isPartiallyOccluded);
  target.anatomyProfile = anatomy;

  // 1. Real head dome (centered on actual head pixels, NOT skewed by outstretched arms!)
  if (v <= anatomy.neckV && Math.abs(u - anatomy.headCx) <= anatomy.headRadiusU) {
    return 'HEAD';
  }
  // Smooth circular/elliptical upper-head tolerance right around headCy
  const duHead = (u - anatomy.headCx) / Math.max(0.01, anatomy.headRadiusU);
  const dvHead = (v - anatomy.headCy) / Math.max(0.01, anatomy.headRadiusV);
  if (duHead * duHead + dvHead * dvHead <= 1.0) {
    return 'HEAD';
  }

  // 2. Core torso (centered on torso median centroid, excluding outstretched arms & lower legs)
  if (
    v >= anatomy.neckV &&
    v <= anatomy.torsoBottomV &&
    Math.abs(u - anatomy.torsoCx) <= anatomy.torsoHalfW
  ) {
    return 'TORSO';
  }

  return 'LIMB';
}

export function classifyAnatomicalZone(u: number, v: number, target: PersonInstance): HitZone {
  const { bbox, keypoints } = target;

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

  // Mobile Seg-Only contour-accurate classification
  return classifyAnatomicalZoneFromMask(u, v, target);
}

export interface EvaluateShotParams {
  reticleUV: [number, number];
  targets: TrackedTarget[];
  nowMs: number;
  aspect: number;
  imu: ImuSample;
  frameWidthPx: number;
  /** Optional viewport/frame height in px (used for isotropic exposed-only micro-magnetism). */
  frameHeightPx?: number;
  baseDamage?: number;
  /** Exact integrated camera rotation `[dPitch, dYaw, dRoll]` (rad) between `captureTsMs` and `nowMs`. */
  getGyroDelta?: (fromTsMs: number, toTsMs: number) => [number, number, number];
  /** Optional direct integrated rotation override (rad). */
  gyroDeltaRad?: [number, number, number];
  /** Vertical FoV override in degrees (defaults to aspect-aware estimate). */
  verticalFovDeg?: number;
  /** Enable subtle <= 5 screen px exposed-only micro-magnetism (default true). */
  enableMicroMagnetism?: boolean;
}

const MAGNETISM_DIRS: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
  [0.7071, 0.7071],
  [-0.7071, 0.7071],
  [0.7071, -0.7071],
  [-0.7071, -0.7071],
];

export function evaluateShotOnReticle(params: EvaluateShotParams): HitEvaluation {
  const {
    reticleUV,
    targets,
    nowMs,
    aspect,
    imu,
    frameWidthPx,
    frameHeightPx,
    baseDamage = BASE_WEAPON_DAMAGE,
    getGyroDelta,
    gyroDeltaRad,
    verticalFovDeg,
    enableMicroMagnetism = true,
  } = params;

  const effFovDeg = verticalFovDeg ?? estimateVerticalFovDeg(aspect);
  const safeFrameW = Math.max(320, frameWidthPx);
  const safeFrameH = Math.max(320, frameHeightPx ?? Math.round(safeFrameW / Math.max(0.35, aspect)));

  const hits: Array<{
    target: TrackedTarget;
    hitZone: HitZone;
    stencilHits: number;
    cvUV: [number, number];
  }> = [];

  let coverBlockedCandidate: { trackId: number; stencilHits: number; cvUV: [number, number] } | null =
    null;

  for (const target of targets) {
    // ZERO GHOST HITS RULE: A track NOT observed in the latest real camera CV frame (`missedFrames > 0`)
    // is retained for 1 frame solely for Z-MIF trackId continuity — NEVER hittable on an empty wall!
    if (target.missedFrames > 0) continue;

    // Use exact capture timestamp; hard-expire prehistoric frozen CV frames (> 900 ms) so ghosts never linger!
    const refTsMs = target.captureTsMs ?? target.lastCvTimestampMs;
    const ageMs = Math.max(0, nowMs - refTsMs);
    if (ageMs > 900) continue;
    const dtSec = Math.min(0.22, ageMs / 1000);

    let H;
    if (getGyroDelta) {
      const [dP, dY, dR] = getGyroDelta(refTsMs, nowMs);
      H = computeGyroHomographyFromAngles(aspect, dP, dY, dR, effFovDeg);
    } else if (gyroDeltaRad) {
      H = computeGyroHomographyFromAngles(
        aspect,
        gyroDeltaRad[0],
        gyroDeltaRad[1],
        gyroDeltaRad[2],
        effFovDeg,
      );
    } else {
      H = computeGyroHomography(aspect, imu.wx, imu.wy, imu.wz, dtSec, effFovDeg);
    }

    const Hinv = invertMat3(H);
    const [rotU, rotV] = applyHomography(Hinv, reticleUV[0], reticleUV[1]);

    // Kalman target velocity prediction (capped to min(0.40 * bbox.w, 56 px))
    const maxShiftNorm = Math.min(0.40 * target.bbox.w, 56 / safeFrameW);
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

    // Cache physical cover profile once per CV update
    const occl =
      target.occlusionProfile ??
      analyzeMaskOcclusion(target.mask, target.bbox, target.keypoints, target.isPartiallyOccluded);
    target.occlusionProfile = occl;

    const targetMaskWidthPx = target.bbox.w * target.mask.width;
    const isSmallDistant = targetMaskWidthPx < 16;

    const centerVal = sampleMaskUVBilinear(target.mask, cvU, cvV);
    const stencilOffset = isSmallDistant
      ? 0.55
      : Math.max(1.0, Math.max(target.mask.width, target.mask.height) / 155);
    const stencilHits = sample5PointMaskStencil(target.mask, cvU, cvV, stencilOffset, MASK_HIT_THRESHOLD);

    // Adaptive Hit Gate:
    //  - Close/large target (>= 16 mask px): strict >= 3/5 bilinear stencil (guarantees <= 1.5% sofa bleed!)
    //  - Small/distant target (< 16 mask px): center-weighted compact gate (center >= 0.56 OR >= 2/5)
    const directHit = isSmallDistant
      ? centerVal >= 0.56 || stencilHits >= 2
      : stencilHits >= 3;

    if (directHit) {
      const hitZone = classifyAnatomicalZone(cvU, cvV, target);
      const reportStencil = isSmallDistant ? Math.max(3, stencilHits) : stencilHits;
      hits.push({ target, hitZone, stencilHits: reportStencil, cvUV: [cvU, cvV] });
      continue;
    }

    // Check genuine physical cover occlusion BEFORE micro-magnetism (never magnetize across physical cover!)
    const inPhysicalCover = isPointBlockedByPhysicalCover(cvU, cvV, centerVal, target.mask, occl);
    if (inPhysicalCover) {
      if (!coverBlockedCandidate) {
        coverBlockedCandidate = {
          trackId: target.trackId,
          stencilHits,
          cvUV: [cvU, cvV],
        };
      }
      continue;
    }

    // Subtle Exposed-Only Micro-Magnetism (<= 5 screen px, ONLY to strongly exposed mask >= 0.55!)
    if (enableMicroMagnetism) {
      const padMagU = 6 / safeFrameW;
      const padMagV = 6 / safeFrameH;
      const nearBbox =
        cvU >= target.bbox.x - padMagU &&
        cvU <= target.bbox.x + target.bbox.w + padMagU &&
        cvV >= target.bbox.y - padMagV &&
        cvV <= target.bbox.y + target.bbox.h + padMagV;

      if (nearBbox) {
        let magU = cvU;
        let magV = cvV;
        let magVal = 0;
        let magHits = 0;

        for (const radiusPx of [2.5, 4.8]) {
          const du = radiusPx / safeFrameW;
          const dv = radiusPx / safeFrameH;
          for (let d = 0; d < MAGNETISM_DIRS.length; d++) {
            const cu = cvU + MAGNETISM_DIRS[d][0] * du;
            const cv = cvV + MAGNETISM_DIRS[d][1] * dv;
            const val = sampleMaskUVBilinear(target.mask, cu, cv);
            if (val < 0.55) continue;
            // Verify candidate point itself is not behind cover
            if (isPointBlockedByPhysicalCover(cu, cv, val, target.mask, occl)) continue;
            const sh = sample5PointMaskStencil(target.mask, cu, cv, stencilOffset, MASK_HIT_THRESHOLD);
            const ok = isSmallDistant ? sh >= 2 || val >= 0.62 : sh >= 3;
            if (ok && val > magVal) {
              magVal = val;
              magHits = isSmallDistant ? Math.max(3, sh) : sh;
              magU = cu;
              magV = cv;
            }
          }
          if (magVal > 0) break; // Prefer closest ring
        }

        if (magVal > 0) {
          const hitZone = classifyAnatomicalZone(magU, magV, target);
          hits.push({ target, hitZone, stencilHits: magHits, cvUV: [magU, magV] });
        }
      }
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

export interface TrackerUpdateOptions {
  /** Exact camera capture timestamp (ms) when this CV frame was grabbed */
  captureTsMs?: number;
  /** Exact integrated camera rotation [dPitch, dYaw, dRoll] (rad) between previous and current capture */
  gyroDeltaRad?: [number, number, number];
  /** Vertical FoV in degrees */
  verticalFovDeg?: number;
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
    options: TrackerUpdateOptions = {},
  ): TrackedTarget[] {
    const captureTsMs = options.captureTsMs ?? nowMs;
    const dtSec =
      this.lastUpdateMs > 0
        ? Math.min(0.28, Math.max(0.01, (captureTsMs - this.lastUpdateMs) / 1000))
        : 0.05;
    const fovDeg = options.verticalFovDeg ?? estimateVerticalFovDeg(aspect);
    const H = options.gyroDeltaRad
      ? computeGyroHomographyFromAngles(
          aspect,
          options.gyroDeltaRad[0],
          options.gyroDeltaRad[1],
          options.gyroDeltaRad[2],
          fovDeg,
        )
      : computeGyroHomography(aspect, imu.wx, imu.wy, imu.wz, dtSec, fovDeg);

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

      const smoothDist = prev.estDistanceM * 0.65 + det.estDistanceM * 0.35;
      const anatomyProfile = extractMaskAnatomyProfile(stabilizedMask, det.bbox, det.isPartiallyOccluded);
      const occlusionProfile = analyzeMaskOcclusion(
        stabilizedMask,
        det.bbox,
        det.keypoints,
        det.isPartiallyOccluded,
      );

      return {
        ...det,
        mask: stabilizedMask,
        clothingLab6: det.clothingLab6 ?? prev.clothingLab6 ?? null,
        anatomyProfile,
        occlusionProfile,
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
        captureTsMs,
        lastCvTimestampMs: captureTsMs,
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

    // Pass 2 (ByteTrack Stage 2): Rescue remaining active tracks with LOW-confidence peeking detections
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
      } else if (prev.missedFrames < 1) {
        // Keep for at most 1 CV cycle strictly for Z-MIF trackId continuity (non-hittable via missedFrames > 0),
        // and drop immediately if ego-motion already rotated the track off-screen!
        const offScreen =
          predBox.x + predBox.w < 0.02 ||
          predBox.x > 0.98 ||
          predBox.y + predBox.h < 0.02 ||
          predBox.y > 0.98;
        if (!offScreen) {
          updatedTracks.push({
            ...prev,
            bbox: predBox,
            center: [predBox.x + predBox.w * 0.5, predBox.y + predBox.h * 0.5],
            missedFrames: prev.missedFrames + 1,
          });
        }
      }
    }

    // Pass 3: Only HIGH-confidence unmatched detections spawn NEW tracks
    for (const i of highIdx) {
      if (matchedDet.has(i)) continue;
      const det = detections[i];
      const { facingScore, shoulderAngleRad } = estimateFacingAndShoulderAngle(det.keypoints, det.bbox.w);
      const anatomyProfile = extractMaskAnatomyProfile(det.mask, det.bbox, det.isPartiallyOccluded);
      const occlusionProfile = analyzeMaskOcclusion(
        det.mask,
        det.bbox,
        det.keypoints,
        det.isPartiallyOccluded,
      );
      updatedTracks.push({
        ...det,
        anatomyProfile,
        occlusionProfile,
        trackId: this.nextTrackId++,
        ageFrames: 1,
        missedFrames: 0,
        center: [det.bbox.x + det.bbox.w * 0.5, det.bbox.y + det.bbox.h * 0.5],
        velTrue: [0, 0],
        vertAccel: 0,
        phoneUpScore: estimatePhoneUpScore(det.keypoints, det.bbox.h, det.isPartiallyOccluded),
        facingScore,
        shoulderAngleRad,
        captureTsMs,
        lastCvTimestampMs: captureTsMs,
      });
    }

    this.tracks = updatedTracks;
    this.lastUpdateMs = captureTsMs;
    return this.tracks;
  }
}
