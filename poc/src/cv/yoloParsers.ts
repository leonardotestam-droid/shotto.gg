import type { BBoxNorm, Keypoints17, LetterboxMeta } from './types';

export interface RawSegDetection {
  score: number;
  bbox: BBoxNorm;
  /** Raw pixel mask [0..1] in maskW x maskH video UV space */
  rawMask: Float32Array;
  maskW: number;
  maskH: number;
  maskCoverageRatio: number;
  /** Mask pixel ROI bounds for fast bilateral refinement */
  maskRoi: { x0: number; y0: number; x1: number; y1: number };
}

export interface SegBoxCandidate {
  score: number;
  bbox: BBoxNorm;
  coeffs: Float32Array;
}

export interface RawPoseDetection {
  score: number;
  bbox: BBoxNorm;
  keypoints: Keypoints17;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function computeIoU(a: BBoxNorm, b: BBoxNorm): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function unletterboxX(xModel: number, lb: LetterboxMeta): number {
  return clamp01((xModel - lb.padX) / (lb.srcWidth * lb.scale));
}

function unletterboxY(yModel: number, lb: LetterboxMeta): number {
  return clamp01((yModel - lb.padY) / (lb.srcHeight * lb.scale));
}

/**
 * Extracts normalized `person` (COCO class 0) bounding boxes + 32 prototype mask coefficients
 * from output0 WITHOUT touching output1 (enabling GPU-resident prototype assembly!).
 * Supports both YOLO26 NMS-free [1, 300, 38] and legacy YOLO11/v8 [1, 116, 8400] layouts.
 */
export function extractYoloSegBoxCandidates(
  detData: Float32Array,
  detDims: readonly number[],
  lb: LetterboxMeta,
  confThreshold = 0.18,
  maxDetections = 6,
  protoC = 32,
): SegBoxCandidate[] {
  const candidates: SegBoxCandidate[] = [];
  const isYolo26NmsFree = detDims.length === 3 && detDims[2] === 6 + protoC;

  if (isYolo26NmsFree) {
    const numRows = detDims[1];
    const stride = detDims[2];
    for (let i = 0; i < numRows; i++) {
      const off = i * stride;
      const score = detData[off + 4];
      const clsId = Math.round(detData[off + 5]);
      if (clsId !== 0 || score < confThreshold) continue;

      const x1 = unletterboxX(detData[off], lb);
      const y1 = unletterboxY(detData[off + 1], lb);
      const x2 = unletterboxX(detData[off + 2], lb);
      const y2 = unletterboxY(detData[off + 3], lb);
      const bw = x2 - x1;
      const bh = y2 - y1;
      if (bw < 0.02 || bh < 0.03) continue;

      const coeffs = new Float32Array(protoC);
      for (let c = 0; c < protoC; c++) {
        coeffs[c] = detData[off + 6 + c];
      }
      candidates.push({ score, bbox: { x: x1, y: y1, w: bw, h: bh }, coeffs });
    }
  } else if (detDims.length === 3 && detDims[1] === 4 + 80 + protoC) {
    const numAnchors = detDims[2];
    const raw: SegBoxCandidate[] = [];
    for (let a = 0; a < numAnchors; a++) {
      const score = detData[4 * numAnchors + a];
      if (score < confThreshold) continue;
      const cx = detData[0 * numAnchors + a];
      const cy = detData[1 * numAnchors + a];
      const mw = detData[2 * numAnchors + a];
      const mh = detData[3 * numAnchors + a];
      const x1 = unletterboxX(cx - mw * 0.5, lb);
      const y1 = unletterboxY(cy - mh * 0.5, lb);
      const x2 = unletterboxX(cx + mw * 0.5, lb);
      const y2 = unletterboxY(cy + mh * 0.5, lb);
      const bw = x2 - x1;
      const bh = y2 - y1;
      if (bw < 0.02 || bh < 0.03) continue;

      const coeffs = new Float32Array(protoC);
      for (let c = 0; c < protoC; c++) {
        coeffs[c] = detData[(84 + c) * numAnchors + a];
      }
      raw.push({ score, bbox: { x: x1, y: y1, w: bw, h: bh }, coeffs });
    }
    raw.sort((a, b) => b.score - a.score);
    for (const r of raw) {
      let suppressed = false;
      for (const kept of candidates) {
        if (computeIoU(r.bbox, kept.bbox) > 0.45) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) candidates.push(r);
      if (candidates.length >= maxDetections) break;
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  return candidates.slice(0, maxDetections);
}

/**
 * CPU/WASM fallback parser: extracts boxes + assembles prototype masks on CPU
 * using aspect-normalized mask dimensions (eliminates portrait iPhone overhead).
 */
export function parseYoloSegOutputs(
  detData: Float32Array,
  detDims: readonly number[],
  protoData: Float32Array,
  protoDims: readonly number[],
  lb: LetterboxMeta,
  confThreshold = 0.18,
  maxDetections = 6,
  maxMaskSide = 160,
): RawSegDetection[] {
  const protoC = protoDims[1] ?? 32;
  const protoH = protoDims[2] ?? 160;
  const protoW = protoDims[3] ?? 160;
  const top = extractYoloSegBoxCandidates(detData, detDims, lb, confThreshold, maxDetections, protoC);

  const scale = maxMaskSide / Math.max(1, lb.srcWidth, lb.srcHeight);
  const maskW = Math.max(32, Math.round(lb.srcWidth * scale));
  const maskH = Math.max(32, Math.round(lb.srcHeight * scale));

  const results: RawSegDetection[] = [];
  const protoPlaneSize = protoW * protoH;

  for (const cand of top) {
    const { x: x1, y: y1, w: bw, h: bh } = cand.bbox;
    const x2 = x1 + bw;
    const y2 = y1 + bh;

    const rawMask = new Float32Array(maskW * maskH);
    const rx0 = Math.max(0, Math.floor(x1 * maskW) - 2);
    const ry0 = Math.max(0, Math.floor(y1 * maskH) - 2);
    const rx1 = Math.min(maskW - 1, Math.ceil(x2 * maskW) + 2);
    const ry1 = Math.min(maskH - 1, Math.ceil(y2 * maskH) + 2);

    let fgPixels = 0;
    let boxPixels = 0;

    for (let my = ry0; my <= ry1; my++) {
      const vNorm = (my + 0.5) / maskH;
      const yModel = lb.padY + vNorm * lb.srcHeight * lb.scale;
      const pyFloat = (yModel / lb.inputSize) * protoH - 0.5;
      const py0 = Math.max(0, Math.min(protoH - 1, Math.floor(pyFloat)));
      const py1 = Math.min(protoH - 1, py0 + 1);
      const wy = Math.max(0, Math.min(1, pyFloat - py0));

      for (let mx = rx0; mx <= rx1; mx++) {
        const uNorm = (mx + 0.5) / maskW;
        const xModel = lb.padX + uNorm * lb.srcWidth * lb.scale;
        const pxFloat = (xModel / lb.inputSize) * protoW - 0.5;
        const px0 = Math.max(0, Math.min(protoW - 1, Math.floor(pxFloat)));
        const px1 = Math.min(protoW - 1, px0 + 1);
        const wx = Math.max(0, Math.min(1, pxFloat - px0));

        const idx00 = py0 * protoW + px0;
        const idx10 = py0 * protoW + px1;
        const idx01 = py1 * protoW + px0;
        const idx11 = py1 * protoW + px1;

        let sum = 0;
        for (let c = 0; c < protoC; c++) {
          const base = c * protoPlaneSize;
          const pTop = protoData[base + idx00] * (1 - wx) + protoData[base + idx10] * wx;
          const pBot = protoData[base + idx01] * (1 - wx) + protoData[base + idx11] * wx;
          sum += cand.coeffs[c] * (pTop * (1 - wy) + pBot * wy);
        }

        const prob = sigmoid(sum);
        if (uNorm >= x1 && uNorm <= x2 && vNorm >= y1 && vNorm <= y2) {
          rawMask[my * maskW + mx] = prob;
          boxPixels++;
          if (prob >= 0.5) fgPixels++;
        }
      }
    }

    results.push({
      score: cand.score,
      bbox: cand.bbox,
      rawMask,
      maskW,
      maskH,
      maskCoverageRatio: boxPixels > 0 ? fgPixels / boxPixels : 0,
      maskRoi: { x0: rx0, y0: ry0, x1: rx1, y1: ry1 },
    });
  }

  return results;
}

/**
 * Parses YOLO26 End-to-End NMS-Free Pose output: [1, 300, 57]
 */
export function parseYolo26PoseOutput(
  poseData: Float32Array,
  poseDims: readonly number[],
  lb: LetterboxMeta,
  confThreshold = 0.30,
  maxDetections = 6,
): RawPoseDetection[] {
  if (poseDims.length !== 3 || poseDims[2] < 57) return [];
  const numRows = poseDims[1];
  const stride = poseDims[2];
  const out: RawPoseDetection[] = [];

  for (let i = 0; i < numRows; i++) {
    const off = i * stride;
    const score = poseData[off + 4];
    if (score < confThreshold) continue;

    const x1 = unletterboxX(poseData[off], lb);
    const y1 = unletterboxY(poseData[off + 1], lb);
    const x2 = unletterboxX(poseData[off + 2], lb);
    const y2 = unletterboxY(poseData[off + 3], lb);
    if (x2 - x1 < 0.02 || y2 - y1 < 0.03) continue;

    const keypoints: Keypoints17 = [];
    for (let k = 0; k < 17; k++) {
      const kOff = off + 6 + k * 3;
      keypoints.push({
        x: unletterboxX(poseData[kOff], lb),
        y: unletterboxY(poseData[kOff + 1], lb),
        conf: poseData[kOff + 2],
        maskGatedValid: false,
      });
    }

    out.push({
      score,
      bbox: { x: x1, y: y1, w: x2 - x1, h: y2 - y1 },
      keypoints,
    });
    if (out.length >= maxDetections) break;
  }

  return out;
}
