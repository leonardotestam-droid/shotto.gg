/**
 * Joint Bilateral RGB-Guided Mask Edge Tightening + Cover-Edge Safety Erosion.
 * Snaps soft segmentation prototype borders tightly onto real sofa/wall RGB gradients,
 * eliminating "sofa-bleed" false hits.
 *
 * Includes both:
 *  1) Production WGSL Compute Shader source for WebGPU shared-device execution
 *  2) Fast zero-allocation typed-array CPU implementation for deterministic fallback & unit tests
 */

export const BILATERAL_TIGHTEN_WGSL = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  radius: i32,
  sigmaSpatialInv2: f32,
  sigmaRangeInv2: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> rawMask: array<f32>;
@group(0) @binding(2) var rgbTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> outMask: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let cx = i32(gid.x);
  let cy = i32(gid.y);
  let centerIdx = gid.y * params.width + gid.x;
  let centerVal = rawMask[centerIdx];

  // Fast skip deep interior / background pixels (only refine boundary band)
  if (centerVal <= 0.02 || centerVal >= 0.98) {
    outMask[centerIdx] = centerVal;
    return;
  }

  let centerRgb = textureLoad(rgbTex, vec2<i32>(cx, cy), 0).rgb;
  var acc: f32 = 0.0;
  var wSum: f32 = 0.0;
  let r = params.radius;

  for (var dy = -r; dy <= r; dy = dy + 1) {
    let ny = clamp(cy + dy, 0, i32(params.height) - 1);
    for (var dx = -r; dx <= r; dx = dx + 1) {
      let nx = clamp(cx + dx, 0, i32(params.width) - 1);
      let nIdx = u32(ny) * params.width + u32(nx);
      let nRgb = textureLoad(rgbTex, vec2<i32>(nx, ny), 0).rgb;
      let dRgb = centerRgb - nRgb;
      let dist2 = f32(dx * dx + dy * dy);
      let color2 = dot(dRgb, dRgb);
      let w = exp(-dist2 * params.sigmaSpatialInv2 - color2 * params.sigmaRangeInv2);
      acc = acc + w * rawMask[nIdx];
      wSum = wSum + w;
    }
  }

  outMask[centerIdx] = select(centerVal, acc / wSum, wSum > 1e-6);
}
`;

export interface BilateralOptions {
  radius?: number;
  sigmaSpatial?: number;
  sigmaRange?: number;
  /** Optional ROI bounds in mask pixel coordinates to avoid scanning empty background */
  roi?: { x0: number; y0: number; x1: number; y1: number };
}

/**
 * Joint Bilateral RGB-Guided refinement matching Section 2.1 of the Core Algorithm Spec.
 * @param rawMask Float32Array [0..1] of length width * height
 * @param rgbRGBA Uint8ClampedArray RGBA guide image of same width * height
 * @param width mask width
 * @param height mask height
 * @param options filter parameters (defaults: radius=2, sigmaSpatial=2.0, sigmaRange=0.08)
 */
export function tightenMaskBilateral(
  rawMask: Float32Array,
  rgbRGBA: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  options: BilateralOptions = {},
): Float32Array {
  const radius = options.radius ?? 2;
  const sigmaS = options.sigmaSpatial ?? 2.0;
  const sigmaR = options.sigmaRange ?? 0.08;
  const inv2SigmaS2 = 1 / (2 * sigmaS * sigmaS);
  const inv2SigmaR2 = 1 / (2 * sigmaR * sigmaR);
  const inv255 = 1 / 255;

  const out = new Float32Array(rawMask);

  const x0 = Math.max(0, options.roi ? Math.floor(options.roi.x0) : 0);
  const y0 = Math.max(0, options.roi ? Math.floor(options.roi.y0) : 0);
  const x1 = Math.min(width - 1, options.roi ? Math.ceil(options.roi.x1) : width - 1);
  const y1 = Math.min(height - 1, options.roi ? Math.ceil(options.roi.y1) : height - 1);

  // Precompute spatial Gaussian lookup table
  const kSize = radius * 2 + 1;
  const spatialLut = new Float32Array(kSize * kSize);
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      spatialLut[(dy + radius) * kSize + (dx + radius)] = Math.exp(-(dx * dx + dy * dy) * inv2SigmaS2);
    }
  }

  for (let y = y0; y <= y1; y++) {
    const rowOff = y * width;
    for (let x = x0; x <= x1; x++) {
      const idx = rowOff + x;
      const centerVal = rawMask[idx];

      // Check if pixel is in or adjacent to a transition band (avoid wasting time on flat 0 or flat 1)
      let isEdgeBand = centerVal > 0.03 && centerVal < 0.97;
      if (!isEdgeBand) {
        const left = x > 0 ? rawMask[idx - 1] : centerVal;
        const right = x < width - 1 ? rawMask[idx + 1] : centerVal;
        const up = y > 0 ? rawMask[idx - width] : centerVal;
        const down = y < height - 1 ? rawMask[idx + width] : centerVal;
        if (
          Math.abs(centerVal - left) > 0.15 ||
          Math.abs(centerVal - right) > 0.15 ||
          Math.abs(centerVal - up) > 0.15 ||
          Math.abs(centerVal - down) > 0.15
        ) {
          isEdgeBand = true;
        }
      }
      if (!isEdgeBand) continue;

      const cRgba = idx * 4;
      const cr = rgbRGBA[cRgba] * inv255;
      const cg = rgbRGBA[cRgba + 1] * inv255;
      const cb = rgbRGBA[cRgba + 2] * inv255;

      let acc = 0;
      let wSum = 0;

      for (let dy = -radius; dy <= radius; dy++) {
        const ny = y + dy < 0 ? 0 : y + dy >= height ? height - 1 : y + dy;
        const nRow = ny * width;
        const lutRow = (dy + radius) * kSize;
        for (let dx = -radius; dx <= radius; dx++) {
          const nx = x + dx < 0 ? 0 : x + dx >= width ? width - 1 : x + dx;
          const nIdx = nRow + nx;
          const nRgba = nIdx * 4;
          const dr = cr - rgbRGBA[nRgba] * inv255;
          const dg = cg - rgbRGBA[nRgba + 1] * inv255;
          const db = cb - rgbRGBA[nRgba + 2] * inv255;
          const color2 = dr * dr + dg * dg + db * db;
          const w = spatialLut[lutRow + (dx + radius)] * Math.exp(-color2 * inv2SigmaR2);
          acc += w * rawMask[nIdx];
          wSum += w;
        }
      }

      out[idx] = wSum > 1e-6 ? acc / wSum : centerVal;
    }
  }

  return out;
}

/**
 * Safety border erosion (min-filter of radius `erosionPx`, default 1px on 160px mask ≈ 2-3px on 720p)
 * so grazing shots on sofa corners never falsely penetrate physical cover.
 */
export function erodeMaskBorder(
  mask: Float32Array,
  width: number,
  height: number,
  erosionPx = 1,
  roi?: { x0: number; y0: number; x1: number; y1: number },
): Float32Array {
  if (erosionPx <= 0) return new Float32Array(mask);
  const out = new Float32Array(mask);
  const x0 = Math.max(0, roi ? Math.floor(roi.x0) : 0);
  const y0 = Math.max(0, roi ? Math.floor(roi.y0) : 0);
  const x1 = Math.min(width - 1, roi ? Math.ceil(roi.x1) : width - 1);
  const y1 = Math.min(height - 1, roi ? Math.ceil(roi.y1) : height - 1);

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const idx = y * width + x;
      if (mask[idx] <= 0.01) {
        out[idx] = 0;
        continue;
      }
      let minV = mask[idx];
      for (let dy = -erosionPx; dy <= erosionPx; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) {
          minV = 0;
          break;
        }
        for (let dx = -erosionPx; dx <= erosionPx; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) {
            minV = 0;
            break;
          }
          const v = mask[ny * width + nx];
          if (v < minV) minV = v;
        }
      }
      out[idx] = minV;
    }
  }
  return out;
}
