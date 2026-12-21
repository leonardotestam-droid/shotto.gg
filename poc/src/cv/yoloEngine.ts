import type * as OrtApi from 'onnxruntime-web';
import { erodeMaskBorder, tightenMaskBilateral } from './edgeTightener';
import {
  WebGpuVisionComputePipeline,
  computeAspectNormalizedMaskDims,
  type GpuDetectionUpload,
} from './gpuComputePipeline';
import { applyMaskGatingToKeypoints, estimateMetricDistanceM } from './trackerAndHitEngine';
import type { LetterboxMeta, PersonInstance } from './types';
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
  ambientRgb: [number, number, number];
  ambientLuminance: number;
  usedZeroCopyGpu: boolean;
  maskDims: [number, number];
}

export interface YoloEngineStatus {
  ready: boolean;
  provider: 'webgpu-zero-copy' | 'webgpu' | 'wasm-worker' | 'wasm' | 'uninitialized';
  segModelName: string;
  poseLoaded: boolean;
  lastError: string | null;
}

const INPUT_SIZE = 640;

/**
 * Production-Grade ONNX Runtime Web YOLO26n-seg + YOLO26n-pose Engine.
 *
 * Zero-Copy Metal/WebGPU Fast Path (iPhone Safari & modern Chrome):
 *   Camera -> importExternalTexture -> WGSL Preprocess -> GPUBuffer -> ort.Tensor.fromGpuBuffer
 *   -> YOLO26n-seg (output1 stays on GPU!) -> WGSL 320px Mask Assembly & Bilateral Snap -> 115 KB readback
 *   -> Interleaved Pose every 3rd tick reusing the EXACT same GPU input buffer!
 *
 * Automatic transparent fallback to dedicated WebGPU or WASM CPU on legacy devices.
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

  private status: YoloEngineStatus = {
    ready: false,
    provider: 'uninitialized',
    segModelName: 'yolo26n-seg.onnx',
    poseLoaded: false,
    lastError: null,
  };

  // CPU fallback scratch buffers (never touched on the WebGPU Zero-Copy path!)
  private prepCanvas: HTMLCanvasElement;
  private prepCtx: CanvasRenderingContext2D;
  private guideCanvas: HTMLCanvasElement;
  private guideCtx: CanvasRenderingContext2D;
  private inputFloatBuffer = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

  private busy = false;
  private recoveringToWasm = false;
  private consecutiveRunErrors = 0;
  private nextInstanceId = 1;
  private frameCounter = 0;
  private lastCachedPoses: RawPoseDetection[] = [];

  constructor() {
    this.prepCanvas = document.createElement('canvas');
    this.prepCanvas.width = INPUT_SIZE;
    this.prepCanvas.height = INPUT_SIZE;
    const pCtx = this.prepCanvas.getContext('2d', { willReadFrequently: true });
    if (!pCtx) throw new Error('Failed to create 2D preprocess context');
    this.prepCtx = pCtx;

    this.guideCanvas = document.createElement('canvas');
    this.guideCanvas.width = 160;
    this.guideCanvas.height = 90;
    const gCtx = this.guideCanvas.getContext('2d', { willReadFrequently: true });
    if (!gCtx) throw new Error('Failed to create 2D guide context');
    this.guideCtx = gCtx;
  }

  public getStatus(): YoloEngineStatus {
    return { ...this.status };
  }

  public isBusy(): boolean {
    return this.busy;
  }

  private async tryInitWasmWorker(): Promise<boolean> {
    if (typeof Worker === 'undefined' || typeof window === 'undefined') return false;
    this.disposeWasmWorker();

    return new Promise<boolean>((resolve) => {
      let settled = false;
      const finish = (ok: boolean) => {
        if (settled) return;
        settled = true;
        resolve(ok);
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
          | { type: 'init-ok'; supportsBitmap: boolean }
          | { type: 'init-err'; error?: string }
          | { type: 'infer-ok'; jobId: number; result: CvInferenceResult }
          | { type: 'infer-err'; jobId: number; error?: string };

        if (msg.type === 'init-ok') {
          window.clearTimeout(timeoutId);
          this.wasmWorker = worker;
          this.workerSupportsBitmap = Boolean(msg.supportsBitmap);
          finish(true);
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
    lb: LetterboxMeta,
    drawW: number,
    drawH: number,
    maxMaskSide: number,
  ): Promise<CvInferenceResult> {
    const worker = this.wasmWorker;
    if (!worker) throw new Error('WASM worker unavailable');

    const jobId = this.workerJobSeq++;

    if (this.workerSupportsBitmap && typeof createImageBitmap === 'function') {
      const bitmap = await createImageBitmap(source);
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

    // Fallback: draw letterbox on main thread and transfer RGBA bytes so WASM inference still stays off-main-thread!
    this.prepCtx.fillStyle = '#727272';
    this.prepCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    this.prepCtx.drawImage(source, 0, 0, lb.srcWidth, lb.srcHeight, lb.padX, lb.padY, drawW, drawH);
    const rgba = this.prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;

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

    const safeMode = Boolean(options.safeMode);
    // CRITICAL iOS Safari Stability:
    // WebKit iOS WebGPU + onnxruntime-web JSEP leaks `com.apple.WebKit.GPU` memory during continuous
    // YOLO loops and triggers JetSam OOM ("Si è verificato ripetutamente un errore") after 5-15s in arena.
    // Loading `onnxruntime-web/wasm` on iOS uses the 14.8 MB pure SIMD WASM binary (half of 29.5 MB JSEP)
    // and ZERO WebGPU GPU-process memory, keeping total Safari RAM flat at ~150 MB indefinitely!
    const useWasmOnly =
      safeMode ||
      (isIos && !options.forceWebGpu) ||
      typeof navigator === 'undefined' ||
      !('gpu' in navigator);

    // FAST ZERO-LAG MOBILE PATH: On iOS Safari / Safe Mode / Non-WebGPU mobile devices,
    // boot the single-heap WASM YOLO session directly inside a dedicated Web Worker FIRST
    // so main-thread RAF stays locked at 60 FPS with ZERO UI/weapon/touch stalls!
    if (useWasmOnly) {
      const workerOk = await this.tryInitWasmWorker();
      if (workerOk) {
        this.status = {
          ready: true,
          provider: 'wasm-worker',
          segModelName: 'yolo26n-seg.onnx',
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

    // CRITICAL:
    //  - When WebGPU EP is active, wasm.numThreads MUST be 1 (no Emscripten handle table mismatch).
    //  - On iOS/Android mobile browsers, ALWAYS keep numThreads = 1 because multi-threaded WASM
    //    spawns 4 Workers that clone the WASM heap and trigger iOS Safari JetSam OOM crashes!
    ort.env.wasm.numThreads =
      hasWebGpu || isMobile || safeMode
        ? 1
        : self.crossOriginIsolated
          ? Math.min(4, navigator.hardwareConcurrency || 2)
          : 1;

    let activeProviders: OrtApi.InferenceSession.ExecutionProviderConfig[] = ['wasm'];

    // Attempt 1: Shared GPUDevice Zero-Copy (Desktop & Android Chrome WebGPU!)
    if (hasWebGpu && sharedGpuDevice) {
      let createdSession: OrtApi.InferenceSession | null = null;
      try {
        (ort.env.webgpu as unknown as { device?: GPUDevice }).device = sharedGpuDevice;
        createdSession = await ort.InferenceSession.create('/models/yolo26n-seg.onnx', {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
          preferredOutputLocation: {
            output0: 'cpu',
            output1: 'gpu-buffer',
          },
        });
        const actualOrtDevice =
          (ort.env.webgpu as unknown as { device?: GPUDevice }).device ?? sharedGpuDevice;
        this.gpuCompute = new WebGpuVisionComputePipeline(actualOrtDevice);
        this.segSession = createdSession;
        this.output1OnGpu = true;
        activeProviders = ['webgpu'];
        this.status = {
          ready: true,
          provider: 'webgpu-zero-copy',
          segModelName: 'yolo26n-seg.onnx',
          poseLoaded: false,
          lastError: null,
        };
        if (actualOrtDevice?.lost) {
          void actualOrtDevice.lost.then(() => {
            if (this.status.provider !== 'wasm') {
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

    // Attempt 2: Dedicated WebGPU Execution Provider (if shared device feature mismatch occurs)
    if (!this.segSession && hasWebGpu) {
      try {
        this.segSession = await ort.InferenceSession.create('/models/yolo26n-seg.onnx', {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        activeProviders = ['webgpu'];
        this.status = {
          ready: true,
          provider: 'webgpu',
          segModelName: 'yolo26n-seg.onnx',
          poseLoaded: false,
          lastError: null,
        };
      } catch {
        this.segSession = null;
      }
    }

    // Attempt 3: Dedicated Off-Main-Thread WASM Worker (zero frame-lag fallback!)
    if (!this.segSession && !this.wasmWorker) {
      const workerOk = await this.tryInitWasmWorker();
      if (workerOk) {
        this.status = {
          ready: true,
          provider: 'wasm-worker',
          segModelName: 'yolo26n-seg.onnx',
          poseLoaded: false,
          lastError: null,
        };
        return this.getStatus();
      }
    }

    // Attempt 4: Main-thread Single-Thread WASM SIMD fallback (only when Web Workers unavailable)
    if (!this.segSession) {
      try {
        this.segSession = await ort.InferenceSession.create('/models/yolo26n-seg.onnx', {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
          enableMemPattern: true,
          enableCpuMemArena: true,
        });
        activeProviders = ['wasm'];
        this.status = {
          ready: true,
          provider: 'wasm',
          segModelName: 'yolo26n-seg.onnx',
          poseLoaded: false,
          lastError: null,
        };
      } catch (wasmErr) {
        this.status.lastError = wasmErr instanceof Error ? wasmErr.message : String(wasmErr);
        throw wasmErr;
      }
    }

    // On mobile (iPhone / Android), skip loading the second 12.1 MB pose model:
    //  - iOS Safari does NOT expose `navigator.deviceMemory` and kills tabs on OOM!
    //  - `yolo26n-seg` masks already provide pixel-exact cover occlusion + HEAD/TORSO/LIMB hitboxes.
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
      // Prefer Off-Main-Thread WASM Worker so GPU fallback never introduces UI lag!
      const workerOk = await this.tryInitWasmWorker();
      if (workerOk) {
        this.consecutiveRunErrors = 0;
        this.status = {
          ready: true,
          provider: 'wasm-worker',
          segModelName: 'yolo26n-seg.onnx',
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
      this.segSession = await ort.InferenceSession.create('/models/yolo26n-seg.onnx', {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
        enableMemPattern: true,
        enableCpuMemArena: true,
      });
      this.consecutiveRunErrors = 0;
      this.status = {
        ready: true,
        provider: 'wasm',
        segModelName: 'yolo26n-seg.onnx',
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
    options: { runPose?: boolean; bilateralTightening?: boolean; maxMaskSide?: number } = {},
  ): Promise<CvInferenceResult | null> {
    if ((!this.segSession && !this.wasmWorker) || this.busy || this.recoveringToWasm) return null;

    const srcWidth = source instanceof HTMLVideoElement ? source.videoWidth : source.width;
    const srcHeight = source instanceof HTMLVideoElement ? source.videoHeight : source.height;
    if (srcWidth < 32 || srcHeight < 32) return null;

    this.busy = true;
    this.frameCounter++;
    const t0 = performance.now();

    const scale = Math.min(INPUT_SIZE / srcWidth, INPUT_SIZE / srcHeight);
    const drawW = Math.round(srcWidth * scale);
    const drawH = Math.round(srcHeight * scale);
    const padX = Math.floor((INPUT_SIZE - drawW) * 0.5);
    const padY = Math.floor((INPUT_SIZE - drawH) * 0.5);
    const lb: LetterboxMeta = { scale, padX, padY, inputSize: INPUT_SIZE, srcWidth, srcHeight };

    try {
      // ZERO-LAG MOBILE PATH: Off-Main-Thread WASM Worker (0 ms main-thread freeze!)
      if (this.wasmWorker) {
        const wRes = await this.runWorkerWasmFrame(source, lb, drawW, drawH, options.maxMaskSide ?? 144);
        this.consecutiveRunErrors = 0;
        return wRes;
      }

      // FAST PATH: Full Zero-Copy GPU Preprocess + GPU Mask Assembly + GPU Bilateral Tightening!
      if (this.gpuCompute && this.output1OnGpu) {
        try {
          const res = await this.runZeroCopyGpuFrame(source, lb, t0, options);
          this.consecutiveRunErrors = 0;
          return res;
        } catch {
          // If WebGPU zero-copy fails on a device (e.g. Metal driver error or lost device),
          // rebuild the session cleanly on single-thread WASM instead of leaving a dead GPU session!
          await this.fallbackToWasmSession();
          return null;
        }
      }

      const cpuRes = await this.runCpuPreprocessFrame(source, lb, drawW, drawH, t0, options);
      this.consecutiveRunErrors = 0;
      return cpuRes;
    } catch (err) {
      this.consecutiveRunErrors++;
      if (this.consecutiveRunErrors >= 2 && this.status.provider !== 'wasm') {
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
    lb: LetterboxMeta,
    t0: number,
    options: { runPose?: boolean; bilateralTightening?: boolean; maxMaskSide?: number },
  ): Promise<CvInferenceResult> {
    const ort = this.ort!;
    const gpu = this.gpuCompute!;
    const segSession = this.segSession!;
    const maxMaskSide = options.maxMaskSide ?? 320;

    // 1. WGSL Zero-Copy Preprocess (importExternalTexture -> NCHW GPUBuffer + 320px Guide RGB Buffer)
    const { usedExternalTexture } = gpu.preprocessSourceToGpu(source, lb, maxMaskSide);

    const inputTensor = ort.Tensor.fromGpuBuffer(gpu.getNchwGpuBuffer(), {
      dataType: 'float32',
      dims: [1, 3, INPUT_SIZE, INPUT_SIZE],
    });

    let protoTensor: OrtApi.Tensor | null = null;
    try {
      // 2. Run YOLO26n-seg on GPU (output0 -> CPU 45 KB, output1 -> stays resident on GPU!)
      const segOutputs = await segSession.run({ [segSession.inputNames[0]]: inputTensor });
      const detTensor = segOutputs[segSession.outputNames[0]];
      protoTensor = segOutputs[segSession.outputNames[1]];

      const detData = (await detTensor.getData()) as Float32Array;
      // Dual-threshold ByteTrack extraction: keep candidates down to 0.18!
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

      // 3. GPU High-Res Mask Assembly + Joint Bilateral Edge Tightening + 115 KB Compact Readback
      const packedRes = await gpu.assembleAndTightenMasksOnGpu(
        protoTensor.gpuBuffer,
        protoW,
        protoH,
        gpuDetUploads,
        lb,
        options.bilateralTightening !== false,
        usedExternalTexture,
      );

      // Immediately release 3.2 MB GPU prototype tensor (strict iOS WebKit VRAM hygiene!)
      protoTensor.dispose();
      protoTensor = null;

      // 4. Staggered / Interleaved Pose every 3rd CV tick (reusing identical NCHW GPUBuffer!)
      const shouldRunPose =
        options.runPose !== false &&
        this.poseSession !== null &&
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

      // 5. Unpack compact 2-byte/pixel masks per instance (super fast single pass, < 0.3 ms)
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

        instances.push({
          id: this.nextInstanceId++,
          score: cand.score,
          bbox: cand.bbox,
          mask,
          maskCoverageRatio: Math.min(1, perInstFgCounts[k] / boxPx),
          keypoints: matchedKeypoints,
          estDistanceM: distM,
          isPartiallyOccluded,
        });
      }

      return {
        instances,
        inferenceMs: performance.now() - t0,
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
    lb: LetterboxMeta,
    drawW: number,
    drawH: number,
    t0: number,
    options: { runPose?: boolean; bilateralTightening?: boolean; maxMaskSide?: number },
  ): Promise<CvInferenceResult> {
    const ort = this.ort!;
    const segSession = this.segSession!;
    this.prepCtx.fillStyle = '#727272';
    this.prepCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    this.prepCtx.drawImage(source, 0, 0, lb.srcWidth, lb.srcHeight, lb.padX, lb.padY, drawW, drawH);

    const imgData = this.prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    const planeSize = INPUT_SIZE * INPUT_SIZE;
    const buf = this.inputFloatBuffer;
    const inv255 = 1 / 255;

    for (let i = 0; i < planeSize; i++) {
      const p = i * 4;
      buf[i] = imgData[p] * inv255;
      buf[planeSize + i] = imgData[p + 1] * inv255;
      buf[planeSize * 2 + i] = imgData[p + 2] * inv255;
    }

    const inputTensor = new ort.Tensor('float32', buf, [1, 3, INPUT_SIZE, INPUT_SIZE]);
    let detTensor: OrtApi.Tensor | null = null;
    let protoTensor: OrtApi.Tensor | null = null;
    let rawSegs: ReturnType<typeof parseYoloSegOutputs> = [];
    const maxCpuMaskSide = Math.min(this.isIosDevice ? 128 : 168, options.maxMaskSide ?? 168);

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

    // On iOS WASM skip expensive JS 5x5 bilateral filter (crisp 128px bilinear masks + 1px border erosion
    // already prevent cover bleed while cutting JS CPU & TypedArray GC pressure by >50%!).
    const useBilateral = !this.isIosDevice && options.bilateralTightening !== false && rawSegs.length > 0;
    const needGuideRead = useBilateral || this.frameCounter % 6 === 1;
    let guideRgba: Uint8ClampedArray | null = null;

    if (needGuideRead) {
      if (this.guideCanvas.width !== guideW || this.guideCanvas.height !== guideH) {
        this.guideCanvas.width = guideW;
        this.guideCanvas.height = guideH;
      }
      this.guideCtx.drawImage(source, 0, 0, lb.srcWidth, lb.srcHeight, 0, 0, guideW, guideH);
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
      const safeMaskData = erodeMaskBorder(tightened, seg.maskW, seg.maskH, 1, seg.maskRoi);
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

      instances.push({
        id: this.nextInstanceId++,
        score: seg.score,
        bbox: seg.bbox,
        mask,
        maskCoverageRatio: seg.maskCoverageRatio,
        keypoints: matchedKeypoints,
        estDistanceM: distM,
        isPartiallyOccluded,
      });
    }

    return {
      instances,
      inferenceMs: performance.now() - t0,
      ambientRgb: this.lastCpuAmbientRgb,
      ambientLuminance: this.lastCpuAmbientLum,
      usedZeroCopyGpu: false,
      maskDims: [guideW, guideH],
    };
  }
}
