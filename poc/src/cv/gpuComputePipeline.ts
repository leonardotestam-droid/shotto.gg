import type { LetterboxMeta } from './types';

export interface GpuDetectionUpload {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  coeffs: Float32Array; // 32 floats
}

export interface PackedMaskReadback {
  maskW: number;
  maskH: number;
  /** Interleaved 2 bytes per pixel: [instanceId (0=bg, 1..N), tightenedProbByte (0..255)] */
  packed: Uint8Array;
  ambientRgb: [number, number, number];
  ambientLuminance: number;
  usedExternalTexture: boolean;
}

const INPUT_SIZE = 640;
const MAX_GPU_INSTANCES = 6;
const PROTO_C = 32;

/**
 * WGSL Shader 1A: Zero-Copy HTMLVideoElement (texture_external) ->
 *   1) Letterboxed 640x640 NCHW Float32 GPUBuffer (directly wrapped by ort.Tensor.fromGpuBuffer)
 *   2) Sharp Guide RGB texture (e.g. 320x180 landscape or 180x320 portrait) for Bilateral Edge Tightening
 */
const PREPROCESS_EXTERNAL_WGSL = /* wgsl */ `
struct PrepParams {
  srcW: f32,
  srcH: f32,
  scale: f32,
  padX: f32,
  padY: f32,
  inputSize: u32,
  guideW: u32,
  guideH: u32,
};

@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var extTex: texture_external;
@group(0) @binding(3) var<storage, read_write> nchwOut: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.inputSize || gid.y >= p.inputSize) {
    return;
  }
  let fx = (f32(gid.x) + 0.5 - p.padX) / (p.srcW * p.scale);
  let fy = (f32(gid.y) + 0.5 - p.padY) / (p.srcH * p.scale);

  var rgb = vec3<f32>(0.447, 0.447, 0.447); // YOLO letterbox gray 114/255
  if (fx >= 0.0 && fx <= 1.0 && fy >= 0.0 && fy <= 1.0) {
    rgb = textureSampleBaseClampToEdge(extTex, samp, vec2<f32>(fx, fy)).rgb;
  }

  let plane = p.inputSize * p.inputSize;
  let idx = gid.y * p.inputSize + gid.x;
  nchwOut[idx] = rgb.r;
  nchwOut[plane + idx] = rgb.g;
  nchwOut[plane * 2u + idx] = rgb.b;
}
`;

const GUIDE_EXTERNAL_WGSL = /* wgsl */ `
struct GuideParams {
  guideW: u32,
  guideH: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> p: GuideParams;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var extTex: texture_external;
@group(0) @binding(3) var<storage, read_write> guideRgbOut: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.guideW || gid.y >= p.guideH) {
    return;
  }
  let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(p.guideW), (f32(gid.y) + 0.5) / f32(p.guideH));
  let c = clamp(textureSampleBaseClampToEdge(extTex, samp, uv).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let r = u32(round(c.r * 255.0));
  let g = u32(round(c.g * 255.0));
  let b = u32(round(c.b * 255.0));
  guideRgbOut[gid.y * p.guideW + gid.x] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
`;

/**
 * WGSL Shader 1B: Fallback 2D Texture Preprocess (used when source is a Canvas or importExternalTexture unavailable).
 */
const PREPROCESS_TEX2D_WGSL = /* wgsl */ `
struct PrepParams {
  srcW: f32,
  srcH: f32,
  scale: f32,
  padX: f32,
  padY: f32,
  inputSize: u32,
  guideW: u32,
  guideH: u32,
};

@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var srcTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> nchwOut: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.inputSize || gid.y >= p.inputSize) {
    return;
  }
  let fx = (f32(gid.x) + 0.5 - p.padX) / (p.srcW * p.scale);
  let fy = (f32(gid.y) + 0.5 - p.padY) / (p.srcH * p.scale);

  var rgb = vec3<f32>(0.447, 0.447, 0.447);
  if (fx >= 0.0 && fx <= 1.0 && fy >= 0.0 && fy <= 1.0) {
    rgb = textureSampleLevel(srcTex, samp, vec2<f32>(fx, fy), 0.0).rgb;
  }

  let plane = p.inputSize * p.inputSize;
  let idx = gid.y * p.inputSize + gid.x;
  nchwOut[idx] = rgb.r;
  nchwOut[plane + idx] = rgb.g;
  nchwOut[plane * 2u + idx] = rgb.b;
}
`;

const GUIDE_TEX2D_WGSL = /* wgsl */ `
struct GuideParams {
  guideW: u32,
  guideH: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> p: GuideParams;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var srcTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> guideRgbOut: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.guideW || gid.y >= p.guideH) {
    return;
  }
  let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(p.guideW), (f32(gid.y) + 0.5) / f32(p.guideH));
  let c = clamp(textureSampleLevel(srcTex, samp, uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let r = u32(round(c.r * 255.0));
  let g = u32(round(c.g * 255.0));
  let b = u32(round(c.b * 255.0));
  guideRgbOut[gid.y * p.guideW + gid.x] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
`;

/**
 * WGSL Shader 2: High-Res (320px longest side) Prototype Mask Assembly directly from ONNX output1 GPU buffer!
 * Outputs per-pixel best instance slot (1..N) + raw sigmoid probability, eliminating 3.2 MB output1 CPU readback!
 */
const MASK_ASSEMBLE_WGSL = /* wgsl */ `
struct MaskParams {
  maskW: u32,
  maskH: u32,
  protoW: u32,
  protoH: u32,
  numInstances: u32,
  inputSize: f32,
  srcW: f32,
  srcH: f32,
  scale: f32,
  padX: f32,
  padY: f32,
  _pad0: f32,
};

// Each instance = 36 floats: [x1, y1, x2, y2, c0..c31]
@group(0) @binding(0) var<uniform> p: MaskParams;
@group(0) @binding(1) var<storage, read> protos: array<f32>;
@group(0) @binding(2) var<storage, read> instData: array<f32>;
@group(0) @binding(3) var<storage, read_write> rawProbOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> instIdOut: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.maskW || gid.y >= p.maskH) {
    return;
  }
  let outIdx = gid.y * p.maskW + gid.x;
  let uNorm = (f32(gid.x) + 0.5) / f32(p.maskW);
  let vNorm = (f32(gid.y) + 0.5) / f32(p.maskH);

  var bestId: u32 = 0u;
  var bestProb: f32 = 0.0;

  // Map video UV -> letterboxed model space -> prototype 160x160 grid (bilinear)
  let xModel = p.padX + uNorm * p.srcW * p.scale;
  let yModel = p.padY + vNorm * p.srcH * p.scale;
  let pxF = (xModel / p.inputSize) * f32(p.protoW) - 0.5;
  let pyF = (yModel / p.inputSize) * f32(p.protoH) - 0.5;
  let px0 = u32(clamp(floor(pxF), 0.0, f32(p.protoW - 1u)));
  let py0 = u32(clamp(floor(pyF), 0.0, f32(p.protoH - 1u)));
  let px1 = min(p.protoW - 1u, px0 + 1u);
  let py1 = min(p.protoH - 1u, py0 + 1u);
  let wx = clamp(pxF - f32(px0), 0.0, 1.0);
  let wy = clamp(pyF - f32(py0), 0.0, 1.0);

  let plane = p.protoW * p.protoH;
  let i00 = py0 * p.protoW + px0;
  let i10 = py0 * p.protoW + px1;
  let i01 = py1 * p.protoW + px0;
  let i11 = py1 * p.protoW + px1;

  for (var k: u32 = 0u; k < p.numInstances; k = k + 1u) {
    let base = k * 36u;
    let x1 = instData[base];
    let y1 = instData[base + 1u];
    let x2 = instData[base + 2u];
    let y2 = instData[base + 3u];

    if (uNorm < x1 || uNorm > x2 || vNorm < y1 || vNorm > y2) {
      continue;
    }

    var acc: f32 = 0.0;
    for (var c: u32 = 0u; c < 32u; c = c + 1u) {
      let cBase = c * plane;
      let top = mix(protos[cBase + i00], protos[cBase + i10], wx);
      let bot = mix(protos[cBase + i01], protos[cBase + i11], wx);
      acc = acc + instData[base + 4u + c] * mix(top, bot, wy);
    }

    let prob = 1.0 / (1.0 + exp(-acc));
    if (prob > bestProb) {
      bestProb = prob;
      bestId = k + 1u;
    }
  }

  rawProbOut[outIdx] = bestProb;
  instIdOut[outIdx] = bestId;
}
`;

/**
 * WGSL Shader 3: High-Res Joint Bilateral RGB-Guided Edge Tightening + Contrast-Aware Cover Snap + Compact Packing!
 * Packs output into 1 u32 per 2 pixels (16 bits per pixel: low 8 bits = instId, high 8 bits = prob 0..255),
 * cutting GPU->CPU readback to ~115 KB total for all detected players!
 */
const MASK_BILATERAL_PACK_WGSL = /* wgsl */ `
struct BilatParams {
  maskW: u32,
  maskH: u32,
  enableBilateral: u32,
  radius: i32,
  sigmaSpatialInv2: f32,
  sigmaRangeInv2: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> p: BilatParams;
@group(0) @binding(1) var<storage, read> rawProb: array<f32>;
@group(0) @binding(2) var<storage, read> instId: array<u32>;
@group(0) @binding(3) var<storage, read> guideRgb: array<u32>;
@group(0) @binding(4) var<storage, read_write> packedOut: array<u32>;

fn unpackRgb(v: u32) -> vec3<f32> {
  return vec3<f32>(
    f32(v & 255u) / 255.0,
    f32((v >> 8u) & 255u) / 255.0,
    f32((v >> 16u) & 255u) / 255.0
  );
}

fn evalPixel(cx: i32, cy: i32) -> u32 {
  let idx = u32(cy) * p.maskW + u32(cx);
  let id = instId[idx];
  let centerProb = rawProb[idx];

  if (p.enableBilateral == 0u) {
    let pb = u32(round(clamp(centerProb, 0.0, 1.0) * 255.0));
    return (id & 255u) | ((pb & 255u) << 8u);
  }

  // Only execute 5x5 bilateral filter near silhouette boundaries (huge GPU savings!)
  var isEdge = centerProb > 0.03 && centerProb < 0.96;
  if (!isEdge) {
    let l = rawProb[u32(cy) * p.maskW + u32(max(cx - 1, 0))];
    let r = rawProb[u32(cy) * p.maskW + u32(min(cx + 1, i32(p.maskW) - 1))];
    let u = rawProb[u32(max(cy - 1, 0)) * p.maskW + u32(cx)];
    let d = rawProb[u32(min(cy + 1, i32(p.maskH) - 1)) * p.maskW + u32(cx)];
    if (abs(centerProb - l) > 0.14 || abs(centerProb - r) > 0.14 || abs(centerProb - u) > 0.14 || abs(centerProb - d) > 0.14) {
      isEdge = true;
    }
  }

  var finalProb = centerProb;
  var finalId = id;

  if (isEdge) {
    let cRgb = unpackRgb(guideRgb[idx]);
    var acc: f32 = 0.0;
    var wSum: f32 = 0.0;
    var fgCount: u32 = 0u;
    var dominantId: u32 = id;
    let rad = p.radius;

    for (var dy = -rad; dy <= rad; dy = dy + 1) {
      let ny = clamp(cy + dy, 0, i32(p.maskH) - 1);
      let row = u32(ny) * p.maskW;
      for (var dx = -rad; dx <= rad; dx = dx + 1) {
        let nx = clamp(cx + dx, 0, i32(p.maskW) - 1);
        let nIdx = row + u32(nx);
        let nRgb = unpackRgb(guideRgb[nIdx]);
        let dRgb = cRgb - nRgb;
        let dist2 = f32(dx * dx + dy * dy);
        let col2 = dot(dRgb, dRgb);
        let w = exp(-dist2 * p.sigmaSpatialInv2 - col2 * p.sigmaRangeInv2);
        let nProb = rawProb[nIdx];
        acc = acc + w * nProb;
        wSum = wSum + w;
        if (nProb >= 0.55) {
          fgCount = fgCount + 1u;
          if (dominantId == 0u) {
            dominantId = instId[nIdx];
          }
        }
      }
    }

    if (wSum > 1e-6) {
      finalProb = acc / wSum;
    }
    // Contrast-aware morphological polish: suppress isolated 1px sofa-bleed specks
    if (finalProb >= 0.45 && fgCount <= 3u) {
      finalProb = finalProb * 0.4;
    }
    if (finalProb >= 0.50 && finalId == 0u) {
      finalId = dominantId;
    }
  }

  let pb = u32(round(clamp(finalProb, 0.0, 1.0) * 255.0));
  return (finalId & 255u) | ((pb & 255u) << 8u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pairIdx = gid.x;
  let p0 = pairIdx * 2u;
  let total = p.maskW * p.maskH;
  if (p0 >= total) {
    return;
  }
  let x0 = i32(p0 % p.maskW);
  let y0 = i32(p0 / p.maskW);
  let lo = evalPixel(x0, y0);

  var hi: u32 = 0u;
  let p1 = p0 + 1u;
  if (p1 < total) {
    let x1 = i32(p1 % p.maskW);
    let y1 = i32(p1 / p.maskW);
    hi = evalPixel(x1, y1);
  }

  packedOut[pairIdx] = lo | (hi << 16u);
}
`;

/**
 * Compute optimal mask grid dimensions normalized by longest side (`maxSide`)
 * so portrait iPhone (720x1280 -> 180x320) and landscape desktop (1280x720 -> 320x180)
 * maintain identical pixel budget and crisp aspect-true resolution!
 */
export function computeAspectNormalizedMaskDims(
  srcW: number,
  srcH: number,
  maxSide = 320,
): { maskW: number; maskH: number } {
  const safeW = Math.max(1, srcW);
  const safeH = Math.max(1, srcH);
  const scale = maxSide / Math.max(safeW, safeH);
  // Round to even numbers for clean u32 pair packing
  const maskW = Math.max(32, Math.round((safeW * scale) / 2) * 2);
  const maskH = Math.max(32, Math.round((safeH * scale) / 2) * 2);
  return { maskW, maskH };
}

/**
 * Full WebGPU Zero-Copy Compute Pipeline running on the shared Three.js + ORT GPUDevice.
 * Eliminates:
 *  - 640x640 CPU getImageData() stalls on Main Thread
 *  - 4.9 MB CPU->GPU NCHW tensor upload
 *  - 3.2 MB GPU->CPU output1 prototype readback
 *  - JS mask assembly & 5x5 bilateral loops
 */
export class WebGpuVisionComputePipeline {
  private sampler: GPUSampler;
  private prepExtPipe: GPUComputePipeline;
  private guideExtPipe: GPUComputePipeline;
  private prepTexPipe: GPUComputePipeline;
  private guideTexPipe: GPUComputePipeline;
  private maskAssemblePipe: GPUComputePipeline;
  private maskBilateralPipe: GPUComputePipeline;

  // Persistent GPU buffers (zero per-frame allocations)
  private nchwBuffer: GPUBuffer;
  private prepUniformBuf: GPUBuffer;
  private guideUniformBuf: GPUBuffer;
  private maskUniformBuf: GPUBuffer;
  private bilatUniformBuf: GPUBuffer;
  private instUploadBuf: GPUBuffer;

  // Dynamic size-matched buffers for current aspect ratio (e.g. 320x180 or 180x320)
  private maskW = 0;
  private maskH = 0;
  private guideRgbBuf: GPUBuffer | null = null;
  private rawProbBuf: GPUBuffer | null = null;
  private instIdBuf: GPUBuffer | null = null;
  private packedMaskBuf: GPUBuffer | null = null;
  private packedReadStaging: GPUBuffer | null = null;
  private guideReadStaging: GPUBuffer | null = null;
  private cachedBilatBg: GPUBindGroup | null = null;

  // Fallback 2D source texture for canvas or browsers where importExternalTexture rejects/blanks frame
  private fallbackSrcTex: GPUTexture | null = null;
  private fallbackSrcW = 0;
  private fallbackSrcH = 0;
  private cachedPrepTexBg: GPUBindGroup | null = null;
  private cachedGuideTexBg: GPUBindGroup | null = null;
  private externalTextureDisabled = false;
  private externalTextureVerified = false;
  private consecutiveBlackExtFrames = 0;
  private ambientFrameCounter = 0;
  private cachedAmbientRgb: [number, number, number] = [0.6, 0.6, 0.6];
  private cachedAmbientLum = 0.6;

  constructor(private device: GPUDevice) {
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.prepExtPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: PREPROCESS_EXTERNAL_WGSL }), entryPoint: 'main' },
    });
    this.guideExtPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: GUIDE_EXTERNAL_WGSL }), entryPoint: 'main' },
    });
    this.prepTexPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: PREPROCESS_TEX2D_WGSL }), entryPoint: 'main' },
    });
    this.guideTexPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: GUIDE_TEX2D_WGSL }), entryPoint: 'main' },
    });
    this.maskAssemblePipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: MASK_ASSEMBLE_WGSL }), entryPoint: 'main' },
    });
    this.maskBilateralPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: MASK_BILATERAL_PACK_WGSL }), entryPoint: 'main' },
    });

    this.nchwBuffer = device.createBuffer({
      size: 3 * INPUT_SIZE * INPUT_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.prepUniformBuf = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.guideUniformBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.maskUniformBuf = device.createBuffer({
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.bilatUniformBuf = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.instUploadBuf = device.createBuffer({
      size: MAX_GPU_INSTANCES * (4 + PROTO_C) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  public getNchwGpuBuffer(): GPUBuffer {
    return this.nchwBuffer;
  }

  private ensureMaskBuffers(maskW: number, maskH: number): void {
    if (this.maskW === maskW && this.maskH === maskH && this.guideRgbBuf) return;
    this.guideRgbBuf?.destroy();
    this.rawProbBuf?.destroy();
    this.instIdBuf?.destroy();
    this.packedMaskBuf?.destroy();
    this.packedReadStaging?.destroy();
    this.guideReadStaging?.destroy();

    this.maskW = maskW;
    this.maskH = maskH;
    const pixels = maskW * maskH;
    const packedBytes = Math.ceil(pixels / 2) * 4; // 2 bytes per pixel packed into u32 pairs

    this.guideRgbBuf = this.device.createBuffer({
      size: pixels * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.rawProbBuf = this.device.createBuffer({
      size: pixels * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.instIdBuf = this.device.createBuffer({
      size: pixels * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.packedMaskBuf = this.device.createBuffer({
      size: packedBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.packedReadStaging = this.device.createBuffer({
      size: packedBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    // Small sample slice of guide buffer for ambient room light estimation (~4 KB every 6th tick)
    this.guideReadStaging = this.device.createBuffer({
      size: Math.min(pixels * 4, 4096),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    // Cache static bilateral BindGroup once per mask resolution (eliminates per-frame GPU BindGroup churn!)
    this.cachedBilatBg = this.device.createBindGroup({
      layout: this.maskBilateralPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bilatUniformBuf } },
        { binding: 1, resource: { buffer: this.rawProbBuf } },
        { binding: 2, resource: { buffer: this.instIdBuf } },
        { binding: 3, resource: { buffer: this.guideRgbBuf } },
        { binding: 4, resource: { buffer: this.packedMaskBuf } },
      ],
    });
    this.cachedGuideTexBg = null;
  }

  /**
   * Executes Zero-Copy WGSL Preprocessing (Video/Canvas -> NCHW GPU Buffer + High-Res RGB Guide Buffer).
   */
  public preprocessSourceToGpu(
    source: HTMLVideoElement | HTMLCanvasElement,
    lb: LetterboxMeta,
    maxMaskSide = 320,
  ): { maskW: number; maskH: number; usedExternalTexture: boolean } {
    const { maskW, maskH } = computeAspectNormalizedMaskDims(lb.srcWidth, lb.srcHeight, maxMaskSide);
    this.ensureMaskBuffers(maskW, maskH);

    // Upload uniforms
    const prepData = new ArrayBuffer(32);
    const prepF = new Float32Array(prepData);
    const prepU = new Uint32Array(prepData);
    prepF[0] = lb.srcWidth;
    prepF[1] = lb.srcHeight;
    prepF[2] = lb.scale;
    prepF[3] = lb.padX;
    prepF[4] = lb.padY;
    prepU[5] = lb.inputSize;
    prepU[6] = maskW;
    prepU[7] = maskH;
    this.device.queue.writeBuffer(this.prepUniformBuf, 0, prepData);

    const guideU = new Uint32Array([maskW, maskH, 0, 0]);
    this.device.queue.writeBuffer(this.guideUniformBuf, 0, guideU);

    let usedExternalTexture = false;
    let extTex: GPUExternalTexture | null = null;

    // Fast path: True Zero-Copy importExternalTexture on HTMLVideoElement (iOS Safari Metal & Android Chrome!)
    // Automatically bypassed if WebKit returns blank all-zero frames for 3 consecutive checks.
    if (
      !this.externalTextureDisabled &&
      source instanceof HTMLVideoElement &&
      source.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
      typeof this.device.importExternalTexture === 'function'
    ) {
      try {
        extTex = this.device.importExternalTexture({ source });
        usedExternalTexture = true;
      } catch {
        extTex = null;
        this.externalTextureDisabled = true;
      }
    }

    const encoder = this.device.createCommandEncoder();

    if (extTex) {
      const prepBg = this.device.createBindGroup({
        layout: this.prepExtPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.prepUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: extTex },
          { binding: 3, resource: { buffer: this.nchwBuffer } },
        ],
      });
      const guideBg = this.device.createBindGroup({
        layout: this.guideExtPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.guideUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: extTex },
          { binding: 3, resource: { buffer: this.guideRgbBuf! } },
        ],
      });

      const pass = encoder.beginComputePass();
      pass.setPipeline(this.prepExtPipe);
      pass.setBindGroup(0, prepBg);
      pass.dispatchWorkgroups(Math.ceil(INPUT_SIZE / 8), Math.ceil(INPUT_SIZE / 8));

      pass.setPipeline(this.guideExtPipe);
      pass.setBindGroup(0, guideBg);
      pass.dispatchWorkgroups(Math.ceil(maskW / 8), Math.ceil(maskH / 8));
      pass.end();
    } else {
      // GPU Texture2D path via copyExternalImageToTexture (still 0 CPU getImageData!)
      if (
        !this.fallbackSrcTex ||
        this.fallbackSrcW !== lb.srcWidth ||
        this.fallbackSrcH !== lb.srcHeight
      ) {
        this.fallbackSrcTex?.destroy();
        this.fallbackSrcTex = this.device.createTexture({
          size: [lb.srcWidth, lb.srcHeight],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.fallbackSrcW = lb.srcWidth;
        this.fallbackSrcH = lb.srcHeight;
        this.cachedPrepTexBg = null;
        this.cachedGuideTexBg = null;
      }
      this.device.queue.copyExternalImageToTexture(
        { source },
        { texture: this.fallbackSrcTex },
        [lb.srcWidth, lb.srcHeight],
      );

      if (!this.cachedPrepTexBg || !this.cachedGuideTexBg) {
        const srcView = this.fallbackSrcTex.createView();
        this.cachedPrepTexBg = this.device.createBindGroup({
          layout: this.prepTexPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.prepUniformBuf } },
            { binding: 1, resource: this.sampler },
            { binding: 2, resource: srcView },
            { binding: 3, resource: { buffer: this.nchwBuffer } },
          ],
        });
        this.cachedGuideTexBg = this.device.createBindGroup({
          layout: this.guideTexPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.guideUniformBuf } },
            { binding: 1, resource: this.sampler },
            { binding: 2, resource: srcView },
            { binding: 3, resource: { buffer: this.guideRgbBuf! } },
          ],
        });
      }

      const pass = encoder.beginComputePass();
      pass.setPipeline(this.prepTexPipe);
      pass.setBindGroup(0, this.cachedPrepTexBg);
      pass.dispatchWorkgroups(Math.ceil(INPUT_SIZE / 8), Math.ceil(INPUT_SIZE / 8));

      pass.setPipeline(this.guideTexPipe);
      pass.setBindGroup(0, this.cachedGuideTexBg);
      pass.dispatchWorkgroups(Math.ceil(maskW / 8), Math.ceil(maskH / 8));
      pass.end();
    }

    this.device.queue.submit([encoder.finish()]);
    return { maskW, maskH, usedExternalTexture };
  }

  /**
   * Executes GPU Prototype Mask Assembly + High-Res Joint Bilateral Edge Tightening + Compact Packing
   * directly on the ONNX `output1` GPU buffer without ever downloading 3.2 MB of prototypes to CPU!
   */
  public async assembleAndTightenMasksOnGpu(
    protoGpuBuffer: GPUBuffer,
    protoW: number,
    protoH: number,
    detections: GpuDetectionUpload[],
    lb: LetterboxMeta,
    enableBilateral: boolean,
    usedExternalTexture: boolean,
  ): Promise<PackedMaskReadback> {
    const numInst = Math.min(detections.length, MAX_GPU_INSTANCES);
    const maskW = this.maskW;
    const maskH = this.maskH;

    if (numInst === 0) {
      // Verify on initial empty frames that importExternalTexture isn't returning an all-zero blank frame on iOS WebKit!
      if (usedExternalTexture && !this.externalTextureVerified && this.guideReadStaging && this.guideRgbBuf) {
        const enc = this.device.createCommandEncoder();
        const sampleOffset = Math.floor(Math.max(0, this.guideRgbBuf.size - this.guideReadStaging.size) * 0.5) & ~3;
        enc.copyBufferToBuffer(this.guideRgbBuf, sampleOffset, this.guideReadStaging, 0, this.guideReadStaging.size);
        this.device.queue.submit([enc.finish()]);
        await this.readAmbientAndVerifyExternalTexture(true);
      }
      return {
        maskW,
        maskH,
        packed: new Uint8Array(maskW * maskH * 2),
        ambientRgb: this.cachedAmbientRgb,
        ambientLuminance: this.cachedAmbientLum,
        usedExternalTexture,
      };
    }

    // Upload compact per-instance [x1, y1, x2, y2, coeff0..31] (<= 864 bytes!)
    const instArray = new Float32Array(numInst * 36);
    for (let k = 0; k < numInst; k++) {
      const off = k * 36;
      const d = detections[k];
      instArray[off] = d.x1;
      instArray[off + 1] = d.y1;
      instArray[off + 2] = d.x2;
      instArray[off + 3] = d.y2;
      instArray.set(d.coeffs.subarray(0, 32), off + 4);
    }
    this.device.queue.writeBuffer(this.instUploadBuf, 0, instArray);

    // Mask assembly uniforms (48 bytes)
    const mBuf = new ArrayBuffer(48);
    const mU = new Uint32Array(mBuf);
    const mF = new Float32Array(mBuf);
    mU[0] = maskW;
    mU[1] = maskH;
    mU[2] = protoW;
    mU[3] = protoH;
    mU[4] = numInst;
    mF[5] = lb.inputSize;
    mF[6] = lb.srcWidth;
    mF[7] = lb.srcHeight;
    mF[8] = lb.scale;
    mF[9] = lb.padX;
    mF[10] = lb.padY;
    mF[11] = 0;
    this.device.queue.writeBuffer(this.maskUniformBuf, 0, mBuf);

    // Bilateral edge tightening uniforms (32 bytes)
    const bBuf = new ArrayBuffer(32);
    const bU = new Uint32Array(bBuf);
    const bI = new Int32Array(bBuf);
    const bF = new Float32Array(bBuf);
    bU[0] = maskW;
    bU[1] = maskH;
    bU[2] = enableBilateral ? 1 : 0;
    bI[3] = 2; // 5x5 high-res kernel on 320px grid
    bF[4] = 1 / (2 * 2.0 * 2.0); // sigmaS = 2.0
    bF[5] = 1 / (2 * 0.075 * 0.075); // sigmaR = 0.075 (razor sharp RGB color edge snap!)
    this.device.queue.writeBuffer(this.bilatUniformBuf, 0, bBuf);

    const assembleBg = this.device.createBindGroup({
      layout: this.maskAssemblePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.maskUniformBuf } },
        { binding: 1, resource: { buffer: protoGpuBuffer } },
        { binding: 2, resource: { buffer: this.instUploadBuf } },
        { binding: 3, resource: { buffer: this.rawProbBuf! } },
        { binding: 4, resource: { buffer: this.instIdBuf! } },
      ],
    });

    const bilatBg = this.cachedBilatBg!;

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    pass.setPipeline(this.maskAssemblePipe);
    pass.setBindGroup(0, assembleBg);
    pass.dispatchWorkgroups(Math.ceil(maskW / 8), Math.ceil(maskH / 8));

    pass.setPipeline(this.maskBilateralPipe);
    pass.setBindGroup(0, bilatBg);
    pass.dispatchWorkgroups(Math.ceil(Math.ceil((maskW * maskH) / 2) / 64));

    pass.end();

    const packedBytes = this.packedMaskBuf!.size;
    encoder.copyBufferToBuffer(this.packedMaskBuf!, 0, this.packedReadStaging!, 0, packedBytes);

    const sampleAmbient = ++this.ambientFrameCounter % 6 === 1 || (usedExternalTexture && !this.externalTextureVerified);
    if (sampleAmbient && this.guideReadStaging && this.guideRgbBuf) {
      const sampleOffset = Math.floor(Math.max(0, this.guideRgbBuf.size - this.guideReadStaging.size) * 0.5) & ~3;
      encoder.copyBufferToBuffer(this.guideRgbBuf, sampleOffset, this.guideReadStaging, 0, this.guideReadStaging.size);
    }

    this.device.queue.submit([encoder.finish()]);

    // Compact ~115 KB readback (vs 3.2 MB prototypes!)
    await this.packedReadStaging!.mapAsync(GPUMapMode.READ);
    const packedCopy = new Uint8Array(this.packedReadStaging!.getMappedRange()).slice(0, maskW * maskH * 2);
    this.packedReadStaging!.unmap();

    if (sampleAmbient && this.guideReadStaging) {
      await this.readAmbientAndVerifyExternalTexture(usedExternalTexture);
    }

    return {
      maskW,
      maskH,
      packed: packedCopy,
      ambientRgb: this.cachedAmbientRgb,
      ambientLuminance: this.cachedAmbientLum,
      usedExternalTexture,
    };
  }

  private async readAmbientAndVerifyExternalTexture(usedExternalTexture: boolean): Promise<void> {
    if (!this.guideReadStaging) return;
    await this.guideReadStaging.mapAsync(GPUMapMode.READ);
    const rgbU32 = new Uint32Array(this.guideReadStaging.getMappedRange());
    let rS = 0;
    let gS = 0;
    let bS = 0;
    let cnt = 0;
    for (let i = 0; i < rgbU32.length; i += 8) {
      const v = rgbU32[i];
      rS += v & 255;
      gS += (v >> 8) & 255;
      bS += (v >> 16) & 255;
      cnt++;
    }
    this.guideReadStaging.unmap();
    if (cnt > 0) {
      const totalLuma = rS + gS + bS;
      if (usedExternalTexture) {
        if (totalLuma > 0) {
          this.externalTextureVerified = true;
          this.consecutiveBlackExtFrames = 0;
        } else if (++this.consecutiveBlackExtFrames >= 3) {
          // WebKit returned all-black pixels from importExternalTexture -> auto-switch to Texture2D upload!
          this.externalTextureDisabled = true;
        }
      }
      if (totalLuma > 0) {
        const r = rS / (cnt * 255);
        const g = gS / (cnt * 255);
        const b = bS / (cnt * 255);
        this.cachedAmbientRgb = [r, g, b];
        this.cachedAmbientLum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      }
    }
  }

  public dispose(): void {
    this.nchwBuffer.destroy();
    this.prepUniformBuf.destroy();
    this.guideUniformBuf.destroy();
    this.maskUniformBuf.destroy();
    this.bilatUniformBuf.destroy();
    this.instUploadBuf.destroy();
    this.guideRgbBuf?.destroy();
    this.rawProbBuf?.destroy();
    this.instIdBuf?.destroy();
    this.packedMaskBuf?.destroy();
    this.packedReadStaging?.destroy();
    this.guideReadStaging?.destroy();
    this.fallbackSrcTex?.destroy();
  }
}
