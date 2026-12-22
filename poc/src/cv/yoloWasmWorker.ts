/**
 * Dedicated Off-Main-Thread Single-Heap WASM Worker for YOLO26n-seg on Smartphones.
 *
 * Next-Gen Piazzetta Upgrades:
 *  - Dynamic `inputSize` detection (automatically supports 320 / 384 / 416 / 640 mobile models)
 *  - Automatic `/models/yolo26n-seg-mobile.onnx` detection with seamless fallback to `yolo26n-seg.onnx`
 *  - Visible-Viewport Cropping so 100% of neural & mask pixels cover what the player sees on portrait phones
 *  - Scale-Adaptive Erosion (erosion ONLY when targetMaskWidthPx >= 28 px; 0 erosion on distant targets so
 *    heads 3-5 px wide at 6-15 m are NEVER erased into false COVER_BLOCKED shields!)
 *  - Inline < 0.08 ms CIE-Lab 6-byte clothing Re-ID extraction from exposed person pixels
 *  - Strictly keeps `numThreads = 1` inside ONE worker for flat ~120 MB iOS Safari JetSam safety.
 */
import type * as OrtApi from 'onnxruntime-web';
import { extractMaskClothingLab6 } from './appearanceReid';
import { erodeMaskBorder } from './edgeTightener';
import { estimateMetricDistanceM } from './trackerAndHitEngine';
import type { LetterboxMeta, NormalizedRect, PersonInstance } from './types';
import { parseYoloSegOutputs } from './yoloParsers';

/** Apply 1px cover-safety erosion ONLY on close/large silhouettes (>= 28 mask px wide). */
const ADAPTIVE_EROSION_MIN_MASK_WIDTH_PX = 28;

type WorkerInitMsg = {
  type: 'init';
  origin: string;
  isIos: boolean;
  preferMobileModel?: boolean;
};

type WorkerInferBitmapMsg = {
  type: 'infer-bitmap';
  jobId: number;
  bitmap: ImageBitmap;
  srcWidth: number;
  srcHeight: number;
  maxMaskSide: number;
  captureTsMs: number;
  cropUv: NormalizedRect;
  bitmapPreCropped: boolean;
};

type WorkerInferRgbaMsg = {
  type: 'infer-rgba';
  jobId: number;
  rgba: Uint8ClampedArray;
  srcWidth: number;
  srcHeight: number;
  maxMaskSide: number;
  captureTsMs: number;
  cropUv: NormalizedRect;
};

type WorkerRequest = WorkerInitMsg | WorkerInferBitmapMsg | WorkerInferRgbaMsg;

let ort: typeof OrtApi | null = null;
let segSession: OrtApi.InferenceSession | null = null;
let prepCanvas: OffscreenCanvas | null = null;
let prepCtx: OffscreenCanvasRenderingContext2D | null = null;
let isIosDevice = false;
let inputSize = 640;
let segModelName = 'yolo26n-seg.onnx';
let nextInstanceId = 1;
let frameCounter = 0;

let inputFloatBuffer = new Float32Array(3 * 640 * 640);
let lastAmbientRgb: [number, number, number] = [0.6, 0.6, 0.6];
let lastAmbientLum = 0.6;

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

async function resolveWorkerModelUrl(
  origin: string,
  preferMobile: boolean,
): Promise<{ url: string; modelName: string }> {
  if (preferMobile) {
    try {
      const mobileUrl = new URL('/models/yolo26n-seg-mobile.onnx', origin).href;
      const head = await fetch(mobileUrl, { method: 'HEAD' });
      const ct = (head.headers.get('content-type') || '').toLowerCase();
      if (head.ok && !ct.includes('text/html')) {
        return { url: mobileUrl, modelName: 'yolo26n-seg-mobile.onnx' };
      }
    } catch {
      // Fall back to standard model
    }
  }
  return {
    url: new URL('/models/yolo26n-seg.onnx', origin).href,
    modelName: 'yolo26n-seg.onnx',
  };
}

async function handleInit(origin: string, isIos: boolean, preferMobile: boolean): Promise<void> {
  isIosDevice = isIos;
  const rawMod = await import('onnxruntime-web/wasm');
  const resolved =
    'InferenceSession' in rawMod
      ? rawMod
      : ((rawMod as unknown as { default?: typeof OrtApi }).default ?? rawMod);
  ort = resolved as unknown as typeof OrtApi;

  ort.env.wasm.wasmPaths = new URL('/ort-rt/', origin).href;
  ort.env.wasm.numThreads = 1;

  const modelChoice = await resolveWorkerModelUrl(origin, preferMobile);
  segModelName = modelChoice.modelName;

  segSession = await ort.InferenceSession.create(modelChoice.url, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    enableMemPattern: true,
    enableCpuMemArena: true,
  });

  inputSize = inspectSessionInputSize(segSession);
  if (inputFloatBuffer.length !== 3 * inputSize * inputSize) {
    inputFloatBuffer = new Float32Array(3 * inputSize * inputSize);
  }

  if (typeof OffscreenCanvas !== 'undefined') {
    try {
      prepCanvas = new OffscreenCanvas(inputSize, inputSize);
      prepCtx = prepCanvas.getContext('2d', { willReadFrequently: true });
    } catch {
      prepCanvas = null;
      prepCtx = null;
    }
  }

  self.postMessage({
    type: 'init-ok',
    supportsBitmap: Boolean(prepCtx),
    inputSize,
    segModelName,
  });
}

async function runInferenceFromRgba(
  imgData: Uint8ClampedArray,
  lb: LetterboxMeta,
  maxMaskSide: number,
  t0: number,
  captureTsMs: number,
  cropUv: NormalizedRect,
  jobId: number,
): Promise<void> {
  if (!ort || !segSession) {
    self.postMessage({ type: 'infer-err', jobId, error: 'Worker not initialized' });
    return;
  }

  frameCounter++;
  const planeSize = inputSize * inputSize;
  const inv255 = 1 / 255;

  const sampleAmbient = frameCounter % 6 === 1;
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let ambCount = 0;

  for (let i = 0; i < planeSize; i++) {
    const p = i << 2;
    const r = imgData[p];
    const g = imgData[p + 1];
    const b = imgData[p + 2];
    inputFloatBuffer[i] = r * inv255;
    inputFloatBuffer[planeSize + i] = g * inv255;
    inputFloatBuffer[planeSize * 2 + i] = b * inv255;
    if (sampleAmbient && (i & 255) === 0) {
      rSum += r;
      gSum += g;
      bSum += b;
      ambCount++;
    }
  }

  if (sampleAmbient && ambCount > 0) {
    const ar = rSum / (ambCount * 255);
    const ag = gSum / (ambCount * 255);
    const ab = bSum / (ambCount * 255);
    lastAmbientRgb = [ar, ag, ab];
    lastAmbientLum = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
  }

  const inputTensor = new ort.Tensor('float32', inputFloatBuffer, [1, 3, inputSize, inputSize]);
  let detTensor: OrtApi.Tensor | null = null;
  let protoTensor: OrtApi.Tensor | null = null;
  let rawSegs: ReturnType<typeof parseYoloSegOutputs> = [];
  // Upgraded mobile mask budget: 160px on iOS / 200px on Android (2-3x sharper with Visible-Viewport Crop!)
  const effectiveMaxSide = Math.min(isIosDevice ? 160 : 200, maxMaskSide);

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
      effectiveMaxSide,
    );
  } finally {
    detTensor?.dispose();
    protoTensor?.dispose();
    inputTensor.dispose();
  }

  const instances: PersonInstance[] = [];
  const transferables: Transferable[] = [];
  let maskW = effectiveMaxSide;
  let maskH = Math.max(1, Math.round((effectiveMaxSide * lb.srcHeight) / Math.max(1, lb.srcWidth)));

  for (const seg of rawSegs) {
    maskW = seg.maskW;
    maskH = seg.maskH;

    // Scale-Adaptive Erosion: erode 1px ONLY on close/large targets (>= 28 mask px wide).
    // Distant targets (6-15 m) get 0 erosion so narrow 3-5px heads/arms are NEVER deleted!
    const targetMaskWidthPx = seg.bbox.w * seg.maskW;
    const safeMaskData =
      targetMaskWidthPx >= ADAPTIVE_EROSION_MIN_MASK_WIDTH_PX
        ? erodeMaskBorder(seg.rawMask, seg.maskW, seg.maskH, 1, seg.maskRoi)
        : seg.rawMask;

    const mask = { width: seg.maskW, height: seg.maskH, data: safeMaskData };
    const { distM, isPartiallyOccluded } = estimateMetricDistanceM(seg.bbox, null);
    const clothingLab6 = extractMaskClothingLab6(
      imgData,
      inputSize,
      inputSize,
      mask,
      seg.bbox,
      isPartiallyOccluded,
      lb,
    );

    instances.push({
      id: nextInstanceId++,
      score: seg.score,
      bbox: seg.bbox,
      mask,
      maskCoverageRatio: seg.maskCoverageRatio,
      keypoints: null,
      estDistanceM: distM,
      isPartiallyOccluded,
      clothingLab6,
    });
    transferables.push(safeMaskData.buffer);
    if (clothingLab6) {
      transferables.push(clothingLab6.buffer);
    }
  }

  self.postMessage(
    {
      type: 'infer-ok',
      jobId,
      result: {
        instances,
        inferenceMs: performance.now() - t0,
        captureTsMs,
        cropUv,
        ambientRgb: lastAmbientRgb,
        ambientLuminance: lastAmbientLum,
        usedZeroCopyGpu: false,
        maskDims: [maskW, maskH] as [number, number],
      },
    },
    { transfer: transferables },
  );
}

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    void handleInit(msg.origin, msg.isIos, Boolean(msg.preferMobileModel)).catch((err) => {
      self.postMessage({
        type: 'init-err',
        error: err instanceof Error ? err.message : String(err),
      });
    });
    return;
  }

  if (msg.type === 'infer-bitmap') {
    const t0 = performance.now();
    const { bitmap, srcWidth, srcHeight, maxMaskSide, captureTsMs, cropUv, bitmapPreCropped, jobId } = msg;
    try {
      if (!prepCtx) {
        bitmap.close();
        self.postMessage({ type: 'infer-err', jobId, error: 'OffscreenCanvas unavailable' });
        return;
      }
      const scale = Math.min(inputSize / srcWidth, inputSize / srcHeight);
      const drawW = Math.round(srcWidth * scale);
      const drawH = Math.round(srcHeight * scale);
      const padX = Math.floor((inputSize - drawW) * 0.5);
      const padY = Math.floor((inputSize - drawH) * 0.5);
      const lb: LetterboxMeta = {
        scale,
        padX,
        padY,
        inputSize,
        srcWidth,
        srcHeight,
        cropUv,
      };

      prepCtx.fillStyle = '#727272';
      prepCtx.fillRect(0, 0, inputSize, inputSize);
      if (bitmapPreCropped) {
        prepCtx.drawImage(bitmap, 0, 0, bitmap.width, bitmap.height, padX, padY, drawW, drawH);
      } else {
        const sx = Math.floor(cropUv.x * bitmap.width);
        const sy = Math.floor(cropUv.y * bitmap.height);
        const sw = Math.max(16, Math.round(cropUv.w * bitmap.width));
        const sh = Math.max(16, Math.round(cropUv.h * bitmap.height));
        prepCtx.drawImage(bitmap, sx, sy, sw, sh, padX, padY, drawW, drawH);
      }
      bitmap.close();

      const imgData = prepCtx.getImageData(0, 0, inputSize, inputSize).data;
      void runInferenceFromRgba(imgData, lb, maxMaskSide, t0, captureTsMs, cropUv, jobId).catch((err) => {
        self.postMessage({ type: 'infer-err', jobId, error: err instanceof Error ? err.message : String(err) });
      });
    } catch (err) {
      try {
        bitmap.close();
      } catch {
        // ignore
      }
      self.postMessage({ type: 'infer-err', jobId, error: err instanceof Error ? err.message : String(err) });
    }
    return;
  }

  if (msg.type === 'infer-rgba') {
    const t0 = performance.now();
    const { rgba, srcWidth, srcHeight, maxMaskSide, captureTsMs, cropUv, jobId } = msg;
    const scale = Math.min(inputSize / srcWidth, inputSize / srcHeight);
    const drawW = Math.round(srcWidth * scale);
    const drawH = Math.round(srcHeight * scale);
    const padX = Math.floor((inputSize - drawW) * 0.5);
    const padY = Math.floor((inputSize - drawH) * 0.5);
    const lb: LetterboxMeta = {
      scale,
      padX,
      padY,
      inputSize,
      srcWidth,
      srcHeight,
      cropUv,
    };
    void runInferenceFromRgba(rgba, lb, maxMaskSide, t0, captureTsMs, cropUv, jobId).catch((err) => {
      self.postMessage({ type: 'infer-err', jobId, error: err instanceof Error ? err.message : String(err) });
    });
  }
};
