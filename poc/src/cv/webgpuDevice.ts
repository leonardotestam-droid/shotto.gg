/**
 * Lightweight Native WebGPU Device Acquisition (Zero Three.js dependency).
 *
 * Acquires a standalone `GPUDevice` strictly on WebGPU-capable non-iOS browsers
 * (or when `?gpu=1` is explicitly forced) so `YoloWebGpuEngine` preserves its
 * `webgpu-zero-copy` WGSL compute fast-path even after removing Three.js.
 */
export async function acquireNativeWebGpuDevice(
  options: { safeMode?: boolean; forceWebGpu?: boolean } = {},
): Promise<{ backend: 'webgpu' | 'wasm'; sharedDevice: GPUDevice | null }> {
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const isIos = /iPhone|iPad|iPod/i.test(ua);
  const skipWebGpu =
    Boolean(options.safeMode) ||
    (isIos && !options.forceWebGpu) ||
    typeof navigator === 'undefined' ||
    !('gpu' in navigator) ||
    !navigator.gpu;

  if (skipWebGpu) {
    return { backend: 'wasm', sharedDevice: null };
  }

  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      return { backend: 'wasm', sharedDevice: null };
    }

    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('shader-f16')) {
      requiredFeatures.push('shader-f16');
    }

    const device = await adapter.requestDevice({
      requiredFeatures: requiredFeatures.length > 0 ? requiredFeatures : undefined,
    });
    return { backend: 'webgpu', sharedDevice: device };
  } catch {
    return { backend: 'wasm', sharedDevice: null };
  }
}
