import type * as OrtApi from 'onnxruntime-web';
import { extractMaskClothingLab6 } from './appearanceReid';
import { erodeMaskBorder, tightenMaskBilateral } from './edgeTightener';
import {
  WebGpuVisionComputePipeline,
  computeAspectNormalizedMaskDims,
  type GpuDetectionUpload,
} from './gpuComputePipeline';
import { applyMaskGatingToKeypoints, estimateMetricDistanceM } from './trackerAndHitEngine';
import type { LetterboxMeta, NormalizedRect, PersonInstance } from './types';
import {
  computeIoU,
  extractYoloSegBoxCandidates,
  parseYolo26PoseOutput,
  parseYoloSegOutputs,
  type RawPoseDetection,
} from './yoloParsers';

export interface CvInferenceResult {
  instances: PersonInstance[];
  inferenceMs: number;
  /** Exact performance.now() timestamp immediately before camera frame capture */
  captureTsMs: number;
  /** Normalized sub-rectangle of the raw camera feed that YOLO processed */
  cropUv: NormalizedRect;
  ambientRgb: [number, number, number];
  ambientLuminance: number;
  usedZeroCopyGpu: boolean;
  maskDims: [number, number];
}

export interface YoloEngineStatus {
  ready: boolean;
  provider: 'webgpu-zero-copy' | 'webgpu' | 'wasm-worker' | 'wasm' | 'uninitialized';
  segModelName: string;
  inputSize: number;
  poseLoaded: boolean;
  lastError: string | null;
}

const FULL_CROP: NormalizedRect = { x: 0, y: 0, w: 1, h: 1 };
const ADAPTIVE_EROSION_MIN_MASK_WIDTH_PX = 28;

/**
 * Computes the normalized visible sub-rectangle inside the raw camera stream under CSS `object-fit: cover`,
 * expanded by `marginFrac` (default +6% per side) to absorb rapid gyro pan.
 * Eliminates up to 69% wasted off-screen pixels on portrait phones receiving landscape 854x480 streams!
 */
export function computeVisibleVideoCrop(
  viewW: number,
  viewH: number,
  srcW: number,
  srcH: number,
  marginFrac = 0.06,
): NormalizedRect {
  const safeViewW = Math.max(1, viewW);
  const safeViewH = Math.max(1, viewH);
  const safeSrcW = Math.max(1, srcW);
  const safeSrcH = Math.max(1, srcH);

  const scale = Math.max(safeViewW / safeSrcW, safeViewH / safeSrcH);
  const dispW = safeSrcW * scale;
  const dispH = safeSrcH * scale;
  const ox = (safeViewW - dispW) * 0.5;
  const oy = (safeViewH - dispH) * 0.5;

  const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
  const visU0 = clamp01((0 - ox) / dispW);
  const visU1 = clamp01((safeViewW - ox) / dispW);
  const visV0 = clamp01((0 - oy) / dispH);
  const visV1 = clamp01((safeViewH - oy) / dispH);

  const visW = visU1 - visU0;
  const visH = visV1 - visV0;

  // If >92% of both axes are already visible, skip cropping to avoid redundant math
  if (visW >= 0.92 && visH >= 0.92) {
    return { x: 0, y: 0, w: 1, h: 1 };
  }

  const padU = visW * marginFrac;
  const padV = visH * marginFrac;
  const u0 = clamp01(visU0 - padU);
  const u1 = clamp01(visU1 + padU);
  const v0 = clamp01(visV0 - padV);
  const v1 = clamp01(visV1 + padV);

  return {
    x: u0,
    y: v0,
    w: Math.max(0.15, u1 - u0),
    h: Math.max(0.15, v1 - v0),
  };
}

function inspectSessionInputSize(session: OrtApi.InferenceSession): number {
  try {
    const meta = (
      session as unknown as {
        inputMetadata?:
          | Array<{ shape?: readonly (number | string)[] }>
          | Record<string, { shape?: readonly (number | string)[] }>;
      }
    ).inputMetadata;
    const first = Array.isArray(meta)
      ? meta[0]
      : meta && session.inputNames[0]
        ? meta[session.inputNames[0]]
        : undefined;
    const shape = first?.shape;
    if (shape && shape.length >= 4) {
      const h = Number(shape[2]);
      const w = Number(shape[3]);
      if (Number.isFinite(h) && h >= 160 && h <= 1280 && h === w) {
        return h;
      }
    }
  } catch {
    // default 640
  }
  return 640;
}

async function resolveSegModelChoice(preferMobile: boolean): Promise<{ url: string; modelName: string }> {
  if (preferMobile && typeof fetch === 'function') {
    try {
      const head = await fetch('/models/yolo26n-seg-mobile.onnx', { method: 'HEAD' });
      const ct = (head.headers.get('content-type') || '').toLowerCase();
      if (head.ok && !ct.includes('text/html')) {
        return { url: '/models/yolo26n-seg-mobile.onnx', modelName: 'yolo26n-seg-mobile.onnx' };
      }
    } catch {
      // Fallback transparently to standard model
    }
  }
  return { url: '/models/yolo26n-seg.onnx', modelName: 'yolo26n-seg.onnx' };
}

/**
 * Production-Grade ONNX Runtime Web YOLO26n-seg + YOLO26n-pose Engine.
 *
 * Next-Gen Enhancements:
 *  - Dynamic inputSize (320 / 384 / 416 / 640) & automatic `/models/yolo26n-seg-mobile.onnx` detection
 *  - Visible-Viewport Cropping (`cropUv`) across WebGPU Zero-Copy, WASM Worker, and CPU fallback
 *  - Exact camera `captureTsMs` recorded immediately before bitmap/GPU sampling
 *  - Scale-Adaptive Erosion (preserves distant heads at 6-15 m while preventing close sofa bleed)
 *  - Zero-download 6-byte CIE-Lab clothing appearance extraction per detected person
 */
export class YoloWebGpuEngine {
  private ort: typeof OrtApi | null = null;
  private segSession: OrtApi.InferenceSession | null = null;
  private poseSession: OrtApi.InferenceSession | null = null;
  private gpuCompute: WebGpuVisionComputePipeline | null = null;
  private wasmWorker: Worker | null = null;
  private workerSupportsBitmap = false;
  private workerJobSeq = 1;
  private workerPending = new Map<
    number,
    { resolve: (res: CvInferenceResult) => void; reject: (err: Error) => void }
  >();
  private output1OnGpu = false;
  private isIosDevice = false;
  private isMobileDevice = false;
  private inputSize = 640;

  private status: YoloEngineStatus = {
    ready: false,
    provider: 'uninitialized',
    segModelName: 'yolo26n-seg.onnx',
    inputSize: 640,
    poseLoaded: false,
    lastError: null,
  };

  // CPU / Re-ID thumbnail scratch buffers
  private prepCanvas: HTMLCanvasElement;
  private prepCtx: CanvasRenderingContext2D;
  private guideCanvas: HTMLCanvasElement;
  private guideCtx: CanvasRenderingContext2D;
  private reidCanvas: HTMLCanvasElement;
  private reidCtx: CanvasRenderingContext2D;
  private inputFloatBuffer = new Float32Array(3 * 640 * 640);

  private busy = false;
  private recoveringToWasm = false;
  private consecutiveRunErrors = 0;
  private nextInstanceId = 1;
  private frameCounter = 0;
  private lastCachedPoses: RawPoseDetection[] = [];

  constructor() {
    this.prepCanvas = document.createElement('canvas');
    this.prepCanvas.width = this.inputSize;
    this.prepCanvas.height = this.inputSize;
    const pCtx = this.prepCanvas.getContext('2d', { willReadFrequently: true });
    if (!pCtx) throw new Error('Failed to create 2D preprocess context');
    this.prepCtx = pCtx;

    this.guideCanvas = document.createElement('canvas');
    this.guideCanvas.width = 160;
    this.guideCanvas.height = 90;
    const gCtx = this.guideCanvas.getContext('2d', { willReadFrequently: true });
    if (!gCtx) throw new Error('Failed to create 2D guide context');
    this.guideCtx = gCtx;

    this.reidCanvas = document.createElement('canvas');
    this.reidCanvas.width = 96;
    this.reidCanvas.height = 96;
    const rCtx = this.reidCanvas.getContext('2d', { willReadFrequently: true });
    if (!rCtx) throw new Error('Failed to create 2D Re-ID context');
    this.reidCtx = rCtx;
  }

  private setInputSize(nextSize: number): void {
    if (nextSize === this.inputSize) return;
    this.inputSize = nextSize;
    this.status.inputSize = nextSize;
    this.prepCanvas.width = nextSize;
    this.prepCanvas.height = nextSize;
    this.inputFloatBuffer = new Float32Array(3 * nextSize * nextSize);
  }

  public getStatus(): YoloEngineStatus {
    return { ...this.status };
  }

  public isBusy(): boolean {
    return this.busy;
  }

  private async tryInitWasmWorker(): Promise<{ ok: boolean; inputSize: number; segModelName: string }> {
    if (typeof Worker === 'undefined' || typeof window === 'undefined') {
      return { ok: false, inputSize: 640, segModelName: 'yolo26n-seg.onnx' };
    }
    this.disposeWasmWorker();

    return new Promise((resolve) => {
      let settled = false;
      const finish = (ok: boolean, size = 640, modelName = 'yolo26n-seg.onnx') => {
        if (settled) return;
        settled = true;
        resolve({ ok, inputSize: size, segModelName: modelName });
      };

      let worker: Worker;
      try {
        worker = new Worker(new URL('./yoloWasmWorker.ts', import.meta.url), { type: 'module' });
      } catch {
        finish(false);
        return;
      }

      const timeoutId = window.setTimeout(() => {
        if (!settled) {
          worker.terminate();
          finish(false);
        }
      }, 15000);

      worker.onmessage = (ev: MessageEvent) => {
        const msg = ev.data as
          | { type: 'init-ok'; supportsBitmap: boolean; inputSize?: number; segModelName?: string }
          | { type: 'init-err'; error?: string }
          | { type: 'infer-ok'; jobId: number; result: CvInferenceResult }
          | { type: 'infer-err'; jobId: number; error?: string };

        if (msg.type === 'init-ok') {
          window.clearTimeout(timeoutId);
          this.wasmWorker = worker;
          this.workerSupportsBitmap = Boolean(msg.supportsBitmap);
          const resolvedSize = msg.inputSize ?? 640;
          this.setInputSize(resolvedSize);
          finish(true, resolvedSize, msg.segModelName ?? 'yolo26n-seg.onnx');
          return;
        }
        if (msg.type === 'init-err') {
          window.clearTimeout(timeoutId);
          worker.terminate();
          finish(false);
          return;
        }
        if (msg.type === 'infer-ok') {
          const pending = this.workerPending.get(msg.jobId);
          if (pending) {
            this.workerPending.delete(msg.jobId);
            pending.resolve(msg.result);
          }
          return;
        }
        if (msg.type === 'infer-err') {
          const pending = this.workerPending.get(msg.jobId);
          if (pending) {
            this.workerPending.delete(msg.jobId);
            pending.reject(new Error(msg.error ?? 'Worker inference failed'));
          }
        }
      };

      worker.onerror = () => {
        window.clearTimeout(timeoutId);
        if (!settled) {
          worker.terminate();
          finish(false);
        } else {
          for (const [, p] of this.workerPending) {
            p.reject(new Error('CV worker crashed'));
          }
          this.workerPending.clear();
        }
      };

      worker.postMessage({
        type: 'init',
        origin: window.location.origin,
        isIos: this.isIosDevice,
        preferMobileModel: this.isMobileDevice,
      });
    });
  }

  private disposeWasmWorker(): void {
    if (this.wasmWorker) {
      try {
        this.wasmWorker.terminate();
      } catch {
        // ignore
      }
      this.wasmWorker = null;
      this.workerSupportsBitmap = false;
    }
    for (const [, p] of this.workerPending) {
      p.reject(new Error('Worker disposed'));
    }
    this.workerPending.clear();
  }

  private async runWorkerWasmFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    rawW: number,
    rawH: number,
    cropUv: NormalizedRect,
    lb: LetterboxMeta,
    drawW: number,
    drawH: number,
    maxMaskSide: number,
    captureTsMs: number,
  ): Promise<CvInferenceResult> {
    const worker = this.wasmWorker;
    if (!worker) throw new Error('WASM worker unavailable');

    const jobId = this.workerJobSeq++;
    const sx = Math.floor(cropUv.x * rawW);
    const sy = Math.floor(cropUv.y * rawH);
    const sw = Math.max(16, Math.round(cropUv.w * rawW));
    const sh = Math.max(16, Math.round(cropUv.h * rawH));
    const isCropped = cropUv.w < 0.99 || cropUv.h < 0.99;

    if (this.workerSupportsBitmap && typeof createImageBitmap === 'function') {
      let bitmap: ImageBitmap;
      let bitmapPreCropped = false;
      try {
        if (isCropped) {
          bitmap = await createImageBitmap(source, sx, sy, sw, sh);
          bitmapPreCropped = true;
        } else {
          bitmap = await createImageBitmap(source);
          bitmapPreCropped = true;
        }
      } catch {
        bitmap = await createImageBitmap(source);
        bitmapPreCropped = false;
      }

      return new Promise<CvInferenceResult>((resolve, reject) => {
        this.workerPending.set(jobId, { resolve, reject });
        try {
          worker.postMessage(
            {
              type: 'infer-bitmap',
              jobId,
              bitmap,
              srcWidth: lb.srcWidth,
              srcHeight: lb.srcHeight,
              maxMaskSide,
              captureTsMs,
              cropUv,
              bitmapPreCropped,
            },
            [bitmap],
          );
        } catch (err) {
          this.workerPending.delete(jobId);
          try {
            bitmap.close();
          } catch {
            // ignore
          }
          reject(err instanceof Error ? err : new Error(String(err)));
        }
      });
    }

    // Fallback: draw cropped letterbox on main thread and transfer RGBA bytes to worker
    this.prepCtx.fillStyle = '#727272';
    this.prepCtx.fillRect(0, 0, this.inputSize, this.inputSize);
    this.prepCtx.drawImage(source, sx, sy, sw, sh, lb.padX, lb.padY, drawW, drawH);
    const rgba = this.prepCtx.getImageData(0, 0, this.inputSize, this.inputSize).data;

    return new Promise<CvInferenceResult>((resolve, reject) => {
      this.workerPending.set(jobId, { resolve, reject });
      worker.postMessage(
        {
          type: 'infer-rgba',
          jobId,
          rgba,
          srcWidth: lb.srcWidth,
          srcHeight: lb.srcHeight,
          maxMaskSide,
          captureTsMs,
          cropUv,
        },
        [rgba.buffer],
      );
    });
  }

  private async loadOrtRuntime(wasmOnly: boolean): Promise<typeof OrtApi> {
    const rawMod = wasmOnly
      ? await import('onnxruntime-web/wasm')
      : await import('onnxruntime-web/webgpu');
    const resolved =
      'InferenceSession' in rawMod
        ? rawMod
        : ((rawMod as unknown as { default?: typeof OrtApi }).default ?? rawMod);
    return resolved as unknown as typeof OrtApi;
  }

  public async initialize(
    sharedGpuDevice?: GPUDevice | null,
    options: { safeMode?: boolean; forceWebGpu?: boolean } = {},
  ): Promise<YoloEngineStatus> {
    const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
    const isIos = /iPhone|iPad|iPod/i.test(ua);
    const isMobile = isIos || /Android/i.test(ua);
    this.isIosDevice = isIos;
    this.isMobileDevice = isMobile;

    const safeMode = Boolean(options.safeMode);
    const useWasmOnly =
      safeMode ||
      (isIos && !options.forceWebGpu) ||
      typeof navigator === 'undefined' ||
      !('gpu' in navigator);

    if (useWasmOnly) {
      const workerRes = await this.tryInitWasmWorker();
      if (workerRes.ok) {
        this.status = {
          ready: true,
          provider: 'wasm-worker',
          segModelName: workerRes.segModelName,
          inputSize: workerRes.inputSize,
          poseLoaded: false,
          lastError: null,
        };
        return this.getStatus();
      }
    }

    const ort = await this.loadOrtRuntime(useWasmOnly);
    this.ort = ort;
    ort.env.wasm.wasmPaths = new URL('/ort-rt/', window.location.origin).href;

    const hasWebGpu = !useWasmOnly;
    ort.env.wasm.numThreads =
      hasWebGpu || isMobile || safeMode
        ? 1
        : self.crossOriginIsolated
          ? Math.min(4, navigator.hardwareConcurrency || 2)
          : 1;

    const modelChoice = await resolveSegModelChoice(isMobile);
    let activeProviders: OrtApi.InferenceSession.ExecutionProviderConfig[] = ['wasm'];

    // Attempt 1: Shared GPUDevice Zero-Copy (Desktop & Android Chrome WebGPU!)
    if (hasWebGpu && sharedGpuDevice) {
      let createdSession: OrtApi.InferenceSession | null = null;
      try {
        (ort.env.webgpu as unknown as { device?: GPUDevice }).device = sharedGpuDevice;
        createdSession = await ort.InferenceSession.create(modelChoice.url, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
          preferredOutputLocation: {
            output0: 'cpu',
            output1: 'gpu-buffer',
          },
        });
        const detectedSize = inspectSessionInputSize(createdSession);
        this.setInputSize(detectedSize);

        const actualOrtDevice =
          (ort.env.webgpu as unknown as { device?: GPUDevice }).device ?? sharedGpuDevice;
        this.gpuCompute = new WebGpuVisionComputePipeline(actualOrtDevice, detectedSize);
        this.segSession = createdSession;
        this.output1OnGpu = true;
        activeProviders = ['webgpu'];
        this.status = {
          ready: true,
          provider: 'webgpu-zero-copy',
          segModelName: modelChoice.modelName,
          inputSize: detectedSize,
          poseLoaded: false,
          lastError: null,
        };
        if (actualOrtDevice?.lost) {
          void actualOrtDevice.lost.then(() => {
            if (this.status.provider !== 'wasm' && this.status.provider !== 'wasm-worker') {
              void this.fallbackToWasmSession();
            }
          });
        }
      } catch {
        this.gpuCompute?.dispose();
        this.gpuCompute = null;
        this.output1OnGpu = false;
        if (createdSession) {
          await createdSession.release().catch(() => {});
        }
        this.segSession = null;
        (ort.env.webgpu as unknown as { device?: GPUDevice }).device = undefined;
      }
    }

    // Attempt 2: Dedicated WebGPU Execution Provider
    if (!this.segSession && hasWebGpu) {
      try {
        this.segSession = await ort.InferenceSession.create(modelChoice.url, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        const detectedSize = inspectSessionInputSize(this.segSession);
        this.setInputSize(detectedSize);
        activeProviders = ['webgpu'];
        this.status = {
          ready: true,
          provider: 'webgpu',
          segModelName: modelChoice.modelName,
          inputSize: detectedSize,
          poseLoaded: false,
          lastError: null,
        };
      } catch {
        this.segSession = null;
      }
    }

    // Attempt 3: Dedicated Off-Main-Thread WASM Worker
    if (!this.segSession && !this.wasmWorker) {
      const workerRes = await this.tryInitWasmWorker();
      if (workerRes.ok) {
        this.status = {
          ready: true,
          provider: 'wasm-worker',
          segModelName: workerRes.segModelName,
          inputSize: workerRes.inputSize,
          poseLoaded: false,
          lastError: null,
        };
        return this.getStatus();
      }
    }

    // Attempt 4: Main-thread Single-Thread WASM SIMD fallback
    if (!this.segSession) {
      try {
        this.segSession = await ort.InferenceSession.create(modelChoice.url, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
          enableMemPattern: true,
          enableCpuMemArena: true,
        });
        const detectedSize = inspectSessionInputSize(this.segSession);
        this.setInputSize(detectedSize);
        activeProviders = ['wasm'];
        this.status = {
          ready: true,
          provider: 'wasm',
          segModelName: modelChoice.modelName,
          inputSize: detectedSize,
          poseLoaded: false,
          lastError: null,
        };
      } catch (wasmErr) {
        this.status.lastError = wasmErr instanceof Error ? wasmErr.message : String(wasmErr);
        throw wasmErr;
      }
    }

    const devMem = (navigator as unknown as { deviceMemory?: number }).deviceMemory;
    const allowPoseModel = !isMobile && !safeMode && (typeof devMem !== 'number' || devMem > 3);
    if (allowPoseModel) {
      window.setTimeout(() => {
        void this.loadPoseModelInBackground(activeProviders);
      }, 2000);
    }
    return this.getStatus();
  }

  private async loadPoseModelInBackground(
    providers: OrtApi.InferenceSession.ExecutionProviderConfig[],
  ): Promise<void> {
    const ort = this.ort;
    if (!ort) return;
    try {
      this.poseSession = await ort.InferenceSession.create('/models/yolo26n-pose.onnx', {
        executionProviders: providers,
        graphOptimizationLevel: 'all',
      });
      this.status.poseLoaded = true;
    } catch {
      try {
        this.poseSession = await ort.InferenceSession.create('/models/yolo26n-pose.onnx', {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        this.status.poseLoaded = true;
      } catch {
        this.status.poseLoaded = false;
      }
    }
  }

  private async fallbackToWasmSession(): Promise<void> {
    if (this.recoveringToWasm || this.status.provider === 'wasm' || this.status.provider === 'wasm-worker') return;
    this.recoveringToWasm = true;
    try {
      this.output1OnGpu = false;
      this.gpuCompute?.dispose();
      this.gpuCompute = null;
      const oldSeg = this.segSession;
      this.segSession = null;
      if (oldSeg) {
        await oldSeg.release().catch(() => {});
      }
      const workerRes = await this.tryInitWasmWorker();
      if (workerRes.ok) {
        this.consecutiveRunErrors = 0;
        this.status = {
          ready: true,
          provider: 'wasm-worker',
          segModelName: workerRes.segModelName,
          inputSize: workerRes.inputSize,
          poseLoaded: this.status.poseLoaded,
          lastError: null,
        };
        return;
      }
      const ort = this.ort ?? (await this.loadOrtRuntime(true));
      this.ort = ort;
      if (ort.env.webgpu) {
        (ort.env.webgpu as unknown as { device?: GPUDevice }).device = undefined;
      }
      ort.env.wasm.numThreads = 1;
      const modelChoice = await resolveSegModelChoice(this.isMobileDevice);
      this.segSession = await ort.InferenceSession.create(modelChoice.url, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
        enableMemPattern: true,
        enableCpuMemArena: true,
      });
      const detectedSize = inspectSessionInputSize(this.segSession);
      this.setInputSize(detectedSize);
      this.consecutiveRunErrors = 0;
      this.status = {
        ready: true,
        provider: 'wasm',
        segModelName: modelChoice.modelName,
        inputSize: detectedSize,
        poseLoaded: this.status.poseLoaded,
        lastError: null,
      };
    } catch (err) {
      this.status.lastError = err instanceof Error ? err.message : String(err);
    } finally {
      this.recoveringToWasm = false;
    }
  }

  public async runFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    options: {
      runPose?: boolean;
      bilateralTightening?: boolean;
      maxMaskSide?: number;
      cropUv?: NormalizedRect;
    } = {},
  ): Promise<CvInferenceResult | null> {
    if ((!this.segSession && !this.wasmWorker) || this.busy || this.recoveringToWasm) return null;

    const rawW = source instanceof HTMLVideoElement ? source.videoWidth : source.width;
    const rawH = source instanceof HTMLVideoElement ? source.videoHeight : source.height;
    if (rawW < 32 || rawH < 32) return null;

    this.busy = true;
    this.frameCounter++;
    // Record EXACT camera capture timestamp BEFORE createImageBitmap / GPU preprocess!
    const captureTsMs = performance.now();

    const cropUv = options.cropUv ?? FULL_CROP;
    const srcWidth = Math.max(32, Math.round(rawW * cropUv.w));
    const srcHeight = Math.max(32, Math.round(rawH * cropUv.h));

    const scale = Math.min(this.inputSize / srcWidth, this.inputSize / srcHeight);
    const drawW = Math.round(srcWidth * scale);
    const drawH = Math.round(srcHeight * scale);
    const padX = Math.floor((this.inputSize - drawW) * 0.5);
    const padY = Math.floor((this.inputSize - drawH) * 0.5);
    const lb: LetterboxMeta = {
      scale,
      padX,
      padY,
      inputSize: this.inputSize,
      srcWidth,
      srcHeight,
      cropUv,
    };

    try {
      if (this.wasmWorker) {
        const wRes = await this.runWorkerWasmFrame(
          source,
          rawW,
          rawH,
          cropUv,
          lb,
          drawW,
          drawH,
          options.maxMaskSide ?? (this.isIosDevice ? 160 : 200),
          captureTsMs,
        );
        this.consecutiveRunErrors = 0;
        return wRes;
      }

      if (this.gpuCompute && this.output1OnGpu) {
        try {
          const res = await this.runZeroCopyGpuFrame(source, rawW, rawH, cropUv, lb, captureTsMs, options);
          this.consecutiveRunErrors = 0;
          return res;
        } catch {
          await this.fallbackToWasmSession();
          return null;
        }
      }

      const cpuRes = await this.runCpuPreprocessFrame(
        source,
        rawW,
        rawH,
        cropUv,
        lb,
        drawW,
        drawH,
        captureTsMs,
        options,
      );
      this.consecutiveRunErrors = 0;
      return cpuRes;
    } catch (err) {
      this.consecutiveRunErrors++;
      if (this.consecutiveRunErrors >= 2 && this.status.provider !== 'wasm' && this.status.provider !== 'wasm-worker') {
        await this.fallbackToWasmSession();
        return null;
      }
      throw err;
    } finally {
      this.busy = false;
    }
  }

  private async runZeroCopyGpuFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    rawW: number,
    rawH: number,
    cropUv: NormalizedRect,
    lb: LetterboxMeta,
    captureTsMs: number,
    options: { runPose?: boolean; bilateralTightening?: boolean; maxMaskSide?: number },
  ): Promise<CvInferenceResult> {
    const ort = this.ort!;
    const gpu = this.gpuCompute!;
    const segSession = this.segSession!;
    const maxMaskSide = options.maxMaskSide ?? 320;

    const { usedExternalTexture } = gpu.preprocessSourceToGpu(source, lb, maxMaskSide, rawW, rawH);

    const inputTensor = ort.Tensor.fromGpuBuffer(gpu.getNchwGpuBuffer(), {
      dataType: 'float32',
      dims: [1, 3, this.inputSize, this.inputSize],
    });

    let protoTensor: OrtApi.Tensor | null = null;
    try {
      const segOutputs = await segSession.run({ [segSession.inputNames[0]]: inputTensor });
      const detTensor = segOutputs[segSession.outputNames[0]];
      protoTensor = segOutputs[segSession.outputNames[1]];

      const detData = (await detTensor.getData()) as Float32Array;
      const candidates = extractYoloSegBoxCandidates(detData, detTensor.dims, lb, 0.18, 6);
      detTensor.dispose();

      const protoH = protoTensor.dims[2] ?? 160;
      const protoW = protoTensor.dims[3] ?? 160;
      const gpuDetUploads: GpuDetectionUpload[] = candidates.map((c) => ({
        x1: c.bbox.x,
        y1: c.bbox.y,
        x2: c.bbox.x + c.bbox.w,
        y2: c.bbox.y + c.bbox.h,
        coeffs: c.coeffs,
      }));

      const packedRes = await gpu.assembleAndTightenMasksOnGpu(
        protoTensor.gpuBuffer,
        protoW,
        protoH,
        gpuDetUploads,
        lb,
        options.bilateralTightening !== false,
        usedExternalTexture,
      );

      protoTensor.dispose();
      protoTensor = null;

      // Pose model runs at 640x640 only; skip if seg inputSize != 640
      const shouldRunPose =
        options.runPose !== false &&
        this.poseSession !== null &&
        this.inputSize === 640 &&
        candidates.length > 0 &&
        this.frameCounter > 5 &&
        this.frameCounter % 3 === 0;

      if (shouldRunPose && this.poseSession) {
        try {
          const poseOutputs = await this.poseSession.run({ [this.poseSession.inputNames[0]]: inputTensor });
          const poseTensor = poseOutputs[this.poseSession.outputNames[0]];
          const poseData = (await poseTensor.getData()) as Float32Array;
          this.lastCachedPoses = parseYolo26PoseOutput(poseData, poseTensor.dims, lb, 0.30, 6);
          poseTensor.dispose();
        } catch {
          // Never abort segmentation frame if pose hiccups
        }
      } else if (candidates.length === 0) {
        this.lastCachedPoses = [];
      }

      const { maskW, maskH, packed } = packedRes;
      const totalPx = maskW * maskH;
      const numInst = candidates.length;
      const perInstMasks: Float32Array[] = Array.from({ length: numInst }, () => new Float32Array(totalPx));
      const perInstFgCounts = new Int32Array(numInst);

      for (let i = 0; i < totalPx; i++) {
        const instSlot = packed[i * 2];
        if (instSlot === 0 || instSlot > numInst) continue;
        const prob = packed[i * 2 + 1] / 255;
        perInstMasks[instSlot - 1][i] = prob;
        if (prob >= 0.5) perInstFgCounts[instSlot - 1]++;
      }

      // Ultra-lightweight 96x96 thumbnail for CIE-Lab clothing Re-ID every 2nd frame when targets exist (<0.15ms)
      let reidRgba: Uint8ClampedArray | null = null;
      if (numInst > 0 && this.frameCounter % 2 === 1) {
        const sx = Math.floor(cropUv.x * rawW);
        const sy = Math.floor(cropUv.y * rawH);
        const sw = Math.max(16, Math.round(cropUv.w * rawW));
        const sh = Math.max(16, Math.round(cropUv.h * rawH));
        this.reidCtx.drawImage(source, sx, sy, sw, sh, 0, 0, 96, 96);
        reidRgba = this.reidCtx.getImageData(0, 0, 96, 96).data;
      }

      const instances: PersonInstance[] = [];
      for (let k = 0; k < numInst; k++) {
        const cand = candidates[k];
        const mask = { width: maskW, height: maskH, data: perInstMasks[k] };
        const boxPx = Math.max(1, cand.bbox.w * maskW * cand.bbox.h * maskH);

        let matchedKeypoints = null;
        let bestPoseIoU = 0.28;
        for (const p of this.lastCachedPoses) {
          const iou = computeIoU(cand.bbox, p.bbox);
          if (iou > bestPoseIoU) {
            bestPoseIoU = iou;
            matchedKeypoints = applyMaskGatingToKeypoints(p.keypoints, mask);
          }
        }

        const { distM, isPartiallyOccluded } = estimateMetricDistanceM(cand.bbox, matchedKeypoints);
        const clothingLab6 = reidRgba
          ? extractMaskClothingLab6(reidRgba, 96, 96, mask, cand.bbox, isPartiallyOccluded)
          : null;

        instances.push({
          id: this.nextInstanceId++,
          score: cand.score,
          bbox: cand.bbox,
          mask,
          maskCoverageRatio: Math.min(1, perInstFgCounts[k] / boxPx),
          keypoints: matchedKeypoints,
          estDistanceM: distM,
          isPartiallyOccluded,
          clothingLab6,
        });
      }

      return {
        instances,
        inferenceMs: performance.now() - captureTsMs,
        captureTsMs,
        cropUv,
        ambientRgb: packedRes.ambientRgb,
        ambientLuminance: packedRes.ambientLuminance,
        usedZeroCopyGpu: true,
        maskDims: [maskW, maskH],
      };
    } finally {
      if (protoTensor) protoTensor.dispose();
      inputTensor.dispose();
    }
  }

  private lastCpuAmbientRgb: [number, number, number] = [0.6, 0.6, 0.6];
  private lastCpuAmbientLum = 0.6;

  private async runCpuPreprocessFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    rawW: number,
    rawH: number,
    cropUv: NormalizedRect,
    lb: LetterboxMeta,
    drawW: number,
    drawH: number,
    captureTsMs: number,
    options: { runPose?: boolean; bilateralTightening?: boolean; maxMaskSide?: number },
  ): Promise<CvInferenceResult> {
    const ort = this.ort!;
    const segSession = this.segSession!;
    const sx = Math.floor(cropUv.x * rawW);
    const sy = Math.floor(cropUv.y * rawH);
    const sw = Math.max(16, Math.round(cropUv.w * rawW));
    const sh = Math.max(16, Math.round(cropUv.h * rawH));

    this.prepCtx.fillStyle = '#727272';
    this.prepCtx.fillRect(0, 0, this.inputSize, this.inputSize);
    this.prepCtx.drawImage(source, sx, sy, sw, sh, lb.padX, lb.padY, drawW, drawH);

    const imgData = this.prepCtx.getImageData(0, 0, this.inputSize, this.inputSize).data;
    const planeSize = this.inputSize * this.inputSize;
    const buf = this.inputFloatBuffer;
    const inv255 = 1 / 255;

    for (let i = 0; i < planeSize; i++) {
      const p = i * 4;
      buf[i] = imgData[p] * inv255;
      buf[planeSize + i] = imgData[p + 1] * inv255;
      buf[planeSize * 2 + i] = imgData[p + 2] * inv255;
    }

    const inputTensor = new ort.Tensor('float32', buf, [1, 3, this.inputSize, this.inputSize]);
    let detTensor: OrtApi.Tensor | null = null;
    let protoTensor: OrtApi.Tensor | null = null;
    let rawSegs: ReturnType<typeof parseYoloSegOutputs> = [];
    const maxCpuMaskSide = Math.min(this.isIosDevice ? 160 : 200, options.maxMaskSide ?? 200);

    try {
      const segOutputs = await segSession.run({ [segSession.inputNames[0]]: inputTensor });
      detTensor = segOutputs[segSession.outputNames[0]];
      protoTensor = segOutputs[segSession.outputNames[1]];

      const detData = (await detTensor.getData()) as Float32Array;
      const protoData = (await protoTensor.getData()) as Float32Array;
      rawSegs = parseYoloSegOutputs(
        detData,
        detTensor.dims,
        protoData,
        protoTensor.dims,
        lb,
        0.18,
        6,
        maxCpuMaskSide,
      );
    } finally {
      detTensor?.dispose();
      protoTensor?.dispose();
    }

    const { maskW: guideW, maskH: guideH } =
      rawSegs.length > 0
        ? { maskW: rawSegs[0].maskW, maskH: rawSegs[0].maskH }
        : computeAspectNormalizedMaskDims(lb.srcWidth, lb.srcHeight, maxCpuMaskSide);

    const useBilateral = !this.isIosDevice && options.bilateralTightening !== false && rawSegs.length > 0;
    const needGuideRead = useBilateral || this.frameCounter % 6 === 1;
    let guideRgba: Uint8ClampedArray | null = null;

    if (needGuideRead) {
      if (this.guideCanvas.width !== guideW || this.guideCanvas.height !== guideH) {
        this.guideCanvas.width = guideW;
        this.guideCanvas.height = guideH;
      }
      this.guideCtx.drawImage(source, sx, sy, sw, sh, 0, 0, guideW, guideH);
      guideRgba = this.guideCtx.getImageData(0, 0, guideW, guideH).data;

      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let count = 0;
      for (let i = 0; i < guideRgba.length; i += 64) {
        rSum += guideRgba[i];
        gSum += guideRgba[i + 1];
        bSum += guideRgba[i + 2];
        count++;
      }
      if (count > 0) {
        const ambR = rSum / (count * 255);
        const ambG = gSum / (count * 255);
        const ambB = bSum / (count * 255);
        this.lastCpuAmbientRgb = [ambR, ambG, ambB];
        this.lastCpuAmbientLum = 0.2126 * ambR + 0.7152 * ambG + 0.0722 * ambB;
      }
    }

    const shouldRunPose =
      options.runPose !== false &&
      this.poseSession !== null &&
      this.inputSize === 640 &&
      rawSegs.length > 0 &&
      this.frameCounter > 5 &&
      this.frameCounter % 3 === 0;

    if (shouldRunPose && this.poseSession) {
      try {
        const poseOutputs = await this.poseSession.run({ [this.poseSession.inputNames[0]]: inputTensor });
        const poseTensor = poseOutputs[this.poseSession.outputNames[0]];
        const poseData = (await poseTensor.getData()) as Float32Array;
        this.lastCachedPoses = parseYolo26PoseOutput(poseData, poseTensor.dims, lb, 0.30, 6);
        poseTensor.dispose();
      } catch {
        // Ignore transient pose error
      }
    } else if (rawSegs.length === 0) {
      this.lastCachedPoses = [];
    }
    inputTensor.dispose();

    const instances: PersonInstance[] = [];

    for (const seg of rawSegs) {
      const tightened =
        useBilateral && guideRgba
          ? tightenMaskBilateral(seg.rawMask, guideRgba, seg.maskW, seg.maskH, {
              radius: 2,
              sigmaSpatial: 2.0,
              sigmaRange: 0.075,
              roi: seg.maskRoi,
            })
          : seg.rawMask;

      // Scale-Adaptive Erosion: erode 1px ONLY on close/large targets (>= 28 mask px wide)
      const targetMaskWidthPx = seg.bbox.w * seg.maskW;
      const safeMaskData =
        targetMaskWidthPx >= ADAPTIVE_EROSION_MIN_MASK_WIDTH_PX
          ? erodeMaskBorder(tightened, seg.maskW, seg.maskH, 1, seg.maskRoi)
          : tightened;
      const mask = { width: seg.maskW, height: seg.maskH, data: safeMaskData };

      let matchedKeypoints = null;
      let bestPoseIoU = 0.28;
      for (const p of this.lastCachedPoses) {
        const iou = computeIoU(seg.bbox, p.bbox);
        if (iou > bestPoseIoU) {
          bestPoseIoU = iou;
          matchedKeypoints = applyMaskGatingToKeypoints(p.keypoints, mask);
        }
      }

      const { distM, isPartiallyOccluded } = estimateMetricDistanceM(seg.bbox, matchedKeypoints);
      const clothingLab6 = extractMaskClothingLab6(
        imgData,
        this.inputSize,
        this.inputSize,
        mask,
        seg.bbox,
        isPartiallyOccluded,
        lb,
      );

      instances.push({
        id: this.nextInstanceId++,
        score: seg.score,
        bbox: seg.bbox,
        mask,
        maskCoverageRatio: seg.maskCoverageRatio,
        keypoints: matchedKeypoints,
        estDistanceM: distM,
        isPartiallyOccluded,
        clothingLab6,
      });
    }

    return {
      instances,
      inferenceMs: performance.now() - captureTsMs,
      captureTsMs,
      cropUv,
      ambientRgb: this.lastCpuAmbientRgb,
      ambientLuminance: this.lastCpuAmbientLum,
      usedZeroCopyGpu: false,
      maskDims: [guideW, guideH],
    };
  }
}
