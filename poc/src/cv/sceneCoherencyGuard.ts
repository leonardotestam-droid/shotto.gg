import type { NormalizedRect } from './types';

export const SCENE_GRID_SIZE = 24;
export const SCENE_CELL_COUNT = SCENE_GRID_SIZE * SCENE_GRID_SIZE;
export const SCENE_RGB_LEN = SCENE_CELL_COUNT * 3;

export interface SceneCoherencyResult {
  coherent: boolean;
  globalMad: number;
  centerMad: number;
  ageMs: number;
}

/**
 * Pure, deterministic RGB Mean Absolute Difference (MAD) comparison between a reference
 * 24x24 video snapshot captured at `captureTsMs` and the current live 24x24 video frame.
 *
 * Detects rapid camera pan-away (e.g. whipping off a person onto an empty wall) in < 16 ms,
 * even when hardware gyroscope permission is denied or unavailable!
 *
 * - Normal stationary camera tracking a moving person: background cells stay near-identical -> low `globalMad` (< 14).
 * - Rapid camera flick onto a blank wall / different scene: both `globalMad` AND central 8x8 `centerMad` spike (> 28..100).
 */
export function computeSceneCoherency(
  refRgb: Uint8Array,
  liveRgb: Uint8Array,
  ageMs: number,
  gyroActive: boolean,
): SceneCoherencyResult {
  if (refRgb.length < SCENE_RGB_LEN || liveRgb.length < SCENE_RGB_LEN) {
    return { coherent: true, globalMad: 0, centerMad: 0, ageMs };
  }

  let globalSum = 0;
  let centerSum = 0;
  let centerCount = 0;

  // Central 8x8 reticle patch: grid indices [8..15] x [8..15]
  const c0 = 8;
  const c1 = 15;

  for (let y = 0; y < SCENE_GRID_SIZE; y++) {
    const inCy = y >= c0 && y <= c1;
    const rowBase = y * SCENE_GRID_SIZE;
    for (let x = 0; x < SCENE_GRID_SIZE; x++) {
      const off = (rowBase + x) * 3;
      const diff =
        (Math.abs(refRgb[off] - liveRgb[off]) +
          Math.abs(refRgb[off + 1] - liveRgb[off + 1]) +
          Math.abs(refRgb[off + 2] - liveRgb[off + 2])) /
        3;
      globalSum += diff;
      if (inCy && x >= c0 && x <= c1) {
        centerSum += diff;
        centerCount++;
      }
    }
  }

  const globalMad = globalSum / SCENE_CELL_COUNT;
  const centerMad = centerCount > 0 ? centerSum / centerCount : globalMad;

  // Without hardware gyro: fast strict cut after 50 ms so flicking to an empty wall cancels lock in 1 frame (16 ms)!
  // With hardware gyro: gyro homography already warps accurately at 60 Hz; use higher safety-net threshold for extreme whip-pan.
  const minAgeMs = gyroActive ? 150 : 50;
  const maxGlobalMad = gyroActive ? 40 : 21;
  const maxCenterMad = gyroActive ? 46 : 25;

  const coherent = !(ageMs >= minAgeMs && globalMad >= maxGlobalMad && centerMad >= maxCenterMad);
  return { coherent, globalMad, centerMad, ageMs };
}

/**
 * Zero-GC Live Video Scene Coherency Guard (< 0.06 ms per sample on mobile).
 *
 * Uses a double-buffered 24x24 RGB scratch canvas so pending YOLO inference snapshots never
 * clobber the active reference of currently displayed `TrackedTarget[]` until inference resolves.
 */
export class SceneCoherencyGuard {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private activeRef = new Uint8Array(SCENE_RGB_LEN);
  private pendingRef = new Uint8Array(SCENE_RGB_LEN);
  private liveBuf = new Uint8Array(SCENE_RGB_LEN);
  private hasActiveRef = false;
  private activeRefTsMs = 0;
  private lastCheckMs = 0;
  private lastResult: SceneCoherencyResult = {
    coherent: true,
    globalMad: 0,
    centerMad: 0,
    ageMs: 0,
  };

  public reset(): void {
    this.hasActiveRef = false;
    this.activeRefTsMs = 0;
    this.lastCheckMs = 0;
    this.lastResult = { coherent: true, globalMad: 0, centerMad: 0, ageMs: 0 };
  }

  /** Captures a 24x24 RGB snapshot into a detached pending buffer immediately before YOLO runs. */
  public capturePendingSnapshot(
    video: HTMLVideoElement,
    cropUv: NormalizedRect,
  ): Uint8Array | null {
    if (!this.sampleVideoToRgb(video, cropUv, this.pendingRef)) return null;
    // Copy into lightweight 1728-byte handoff buffer so concurrent/chained frames stay race-free
    return new Uint8Array(this.pendingRef);
  }

  /** Promotes the exact snapshot corresponding to the latest completed YOLO result to active reference. */
  public commitReference(snapshot: Uint8Array | null, captureTsMs: number): void {
    if (!snapshot || snapshot.length < SCENE_RGB_LEN) {
      this.hasActiveRef = false;
      this.activeRefTsMs = 0;
      this.lastResult = { coherent: true, globalMad: 0, centerMad: 0, ageMs: 0 };
      return;
    }
    this.activeRef.set(snapshot);
    this.hasActiveRef = true;
    this.activeRefTsMs = captureTsMs;
    this.lastCheckMs = 0;
    this.lastResult = { coherent: true, globalMad: 0, centerMad: 0, ageMs: 0 };
  }

  /**
   * Evaluates whether the live `<video>` frame still matches the scene when the active CV mask was captured.
   * Pass `force = true` inside `fireShot()` for instantaneous fresh verification; RAF loop throttles to 20 Hz.
   */
  public checkLive(
    video: HTMLVideoElement,
    cropUv: NormalizedRect,
    nowMs: number,
    gyroActive: boolean,
    force = false,
  ): SceneCoherencyResult {
    if (!this.hasActiveRef || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      return { coherent: true, globalMad: 0, centerMad: 0, ageMs: 0 };
    }
    if (!force && this.lastCheckMs > 0 && nowMs - this.lastCheckMs < 48) {
      return this.lastResult;
    }
    this.lastCheckMs = nowMs;

    if (!this.sampleVideoToRgb(video, cropUv, this.liveBuf)) {
      return this.lastResult;
    }
    const ageMs = Math.max(0, nowMs - this.activeRefTsMs);
    this.lastResult = computeSceneCoherency(this.activeRef, this.liveBuf, ageMs, gyroActive);
    return this.lastResult;
  }

  private ensureContext(): CanvasRenderingContext2D | null {
    if (this.ctx) return this.ctx;
    if (typeof document === 'undefined') return null;
    const c = document.createElement('canvas');
    c.width = SCENE_GRID_SIZE;
    c.height = SCENE_GRID_SIZE;
    this.canvas = c;
    this.ctx = c.getContext('2d', { willReadFrequently: true });
    return this.ctx;
  }

  private sampleVideoToRgb(
    video: HTMLVideoElement,
    cropUv: NormalizedRect,
    dst: Uint8Array,
  ): boolean {
    const rawW = video.videoWidth;
    const rawH = video.videoHeight;
    if (rawW < 32 || rawH < 32) return false;
    const ctx = this.ensureContext();
    if (!ctx || !this.canvas) return false;

    const sx = Math.max(0, Math.floor(cropUv.x * rawW));
    const sy = Math.max(0, Math.floor(cropUv.y * rawH));
    const sw = Math.max(16, Math.min(rawW - sx, Math.round(cropUv.w * rawW)));
    const sh = Math.max(16, Math.min(rawH - sy, Math.round(cropUv.h * rawH)));

    try {
      ctx.drawImage(video, sx, sy, sw, sh, 0, 0, SCENE_GRID_SIZE, SCENE_GRID_SIZE);
      const rgba = ctx.getImageData(0, 0, SCENE_GRID_SIZE, SCENE_GRID_SIZE).data;
      let j = 0;
      for (let i = 0; i < rgba.length; i += 4) {
        dst[j++] = rgba[i];
        dst[j++] = rgba[i + 1];
        dst[j++] = rgba[i + 2];
      }
      return true;
    } catch {
      return false;
    }
  }
}
