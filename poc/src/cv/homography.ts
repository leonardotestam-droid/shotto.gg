/**
 * Gyroscopic Homography (H_dt = K * R_dt^T * K^-1) and Ego-Motion Velocity Compensation.
 * Matches specification in 02-core-algorithm-z-mif-and-occlusion.md Section 1.
 *
 * Camera coordinate convention (right-handed, matching image UV space):
 *  +X_cam = right (+u), +Y_cam = down (+v), +Z_cam = forward (rear camera optical axis).
 *  +wx (dPitch) = pitch camera UP   -> static world point moves DOWN (+v)
 *  +wy (dYaw)   = yaw camera RIGHT  -> static world point moves LEFT (-u)
 *  +wz (dRoll)  = roll camera CW    -> static world point rotates CCW
 */

export type Mat3 = [
  number, number, number,
  number, number, number,
  number, number, number,
];

export function identityMat3(): Mat3 {
  return [1, 0, 0, 0, 1, 0, 0, 0, 1];
}

export function mulMat3(a: Mat3, b: Mat3): Mat3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],

    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],

    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

export function invertMat3(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-10) return identityMat3();
  const inv = 1 / det;
  return [
    A * inv, D * inv, G * inv,
    B * inv, E * inv, H * inv,
    C * inv, F * inv, I * inv,
  ];
}

/**
 * Estimates realistic smartphone rear-camera vertical FoV based on frame aspect ratio:
 *  - Portrait (~9:16): ~66° vertical FoV (long axis is vertical)
 *  - Landscape (~16:9): ~56° vertical FoV (short axis is vertical)
 */
export function estimateVerticalFovDeg(aspect: number): number {
  if (aspect < 0.85) return 66;
  if (aspect > 1.2) return 56;
  return 62;
}

/**
 * Normalized UV camera intrinsic matrix K (operating directly in [0..1] UV coordinates).
 * @param aspect width / height (e.g. 16/9 or 9/16)
 * @param verticalFovDeg camera vertical FoV in degrees (typical mobile rear ~56-66 deg)
 */
export function buildNormalizedIntrinsics(aspect: number, verticalFovDeg = 62): Mat3 {
  const fy = 0.5 / Math.tan(((verticalFovDeg * Math.PI) / 180) * 0.5);
  const fx = fy / Math.max(aspect, 0.25);
  return [
    fx, 0, 0.5,
    0, fy, 0.5,
    0, 0, 1,
  ];
}

/**
 * Rodrigues rotation matrix directly from integrated camera angles [rx=dPitch, ry=dYaw, rz=dRoll] in radians.
 */
export function rotationMatrixFromAngles(rx: number, ry: number, rz: number): Mat3 {
  const theta = Math.hypot(rx, ry, rz);
  if (theta < 1e-7) return identityMat3();

  const kx = rx / theta;
  const ky = ry / theta;
  const kz = rz / theta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const v = 1 - c;

  return [
    kx * kx * v + c,       kx * ky * v - kz * s,  kx * kz * v + ky * s,
    ky * kx * v + kz * s,  ky * ky * v + c,       ky * kz * v - kx * s,
    kz * kx * v - ky * s,  kz * ky * v + kx * s,  kz * kz * v + c,
  ];
}

/**
 * Rodrigues rotation matrix for incremental camera angular rate (wx=pitch, wy=yaw, wz=roll) over dtSec.
 */
export function rotationMatrixFromGyro(wx: number, wy: number, wz: number, dtSec: number): Mat3 {
  return rotationMatrixFromAngles(wx * dtSec, wy * dtSec, wz * dtSec);
}

/**
 * Computes rotational homography directly from integrated camera rotation angles [dPitch, dYaw, dRoll] (rad):
 * H = K * R_dt^T * K^-1 (maps normalized UV coordinates from frame t_capture to t_now).
 */
export function computeGyroHomographyFromAngles(
  aspect: number,
  dPitchRad: number,
  dYawRad: number,
  dRollRad: number,
  verticalFovDeg = 62,
): Mat3 {
  if (Math.abs(dPitchRad) < 1e-7 && Math.abs(dYawRad) < 1e-7 && Math.abs(dRollRad) < 1e-7) {
    return identityMat3();
  }
  const K = buildNormalizedIntrinsics(aspect, verticalFovDeg);
  const Kinv = invertMat3(K);
  // Camera rotates by R_dt => static world points rotate by R_dt^T = R(-dPitch, -dYaw, -dRoll) in camera frame
  const Rinv = rotationMatrixFromAngles(-dPitchRad, -dYawRad, -dRollRad);
  return mulMat3(mulMat3(K, Rinv), Kinv);
}

/**
 * Computes rotational homography mapping normalized UV coordinates from frame t_0 to t_1
 * under camera rotation rate w over dtSec: H = K * R_dt^T * K^-1.
 */
export function computeGyroHomography(
  aspect: number,
  wx: number,
  wy: number,
  wz: number,
  dtSec: number,
  verticalFovDeg = 62,
): Mat3 {
  return computeGyroHomographyFromAngles(
    aspect,
    wx * dtSec,
    wy * dtSec,
    wz * dtSec,
    verticalFovDeg,
  );
}

export function applyHomography(H: Mat3, u: number, v: number): [number, number] {
  const x = H[0] * u + H[1] * v + H[2];
  const y = H[3] * u + H[4] * v + H[5];
  const w = H[6] * u + H[7] * v + H[8];
  if (Math.abs(w) < 1e-7) return [u, v];
  return [x / w, y / w];
}

/**
 * Subtracts shooter's rotational ego-motion flow from observed target UV velocity.
 * Ensures a stationary target produces v_true ~= [0, 0] even during rapid camera panning.
 */
export function subtractEgoMotionVelocity(
  rawVelUVPerSec: [number, number],
  prevU: number,
  prevV: number,
  H: Mat3,
  dtSec: number,
): [number, number] {
  if (dtSec <= 1e-4) return [0, 0];
  const [warpedU, warpedV] = applyHomography(H, prevU, prevV);
  const egoVx = (warpedU - prevU) / dtSec;
  const egoVy = (warpedV - prevV) / dtSec;
  return [rawVelUVPerSec[0] - egoVx, rawVelUVPerSec[1] - egoVy];
}
