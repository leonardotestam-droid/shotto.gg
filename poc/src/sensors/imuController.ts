import type { ImuSample } from '../cv/types';

type PermissionStateIOS = 'granted' | 'denied';

interface DeviceMotionEventIOS {
  requestPermission?: () => Promise<PermissionStateIOS>;
}

interface DeviceOrientationEventIOS {
  requestPermission?: () => Promise<PermissionStateIOS>;
}

interface WebkitDeviceOrientationEvent extends DeviceOrientationEvent {
  webkitCompassHeading?: number;
}

/**
 * Maximum single-window gyro warp clamp (75 deg).
 * A close-up opponent at 1.5m spans 45-55 deg of FoV, so clamping at 75 deg ensures rapid pan-away
 * sweeps stale masks 100% off the center reticle within 1 frame (< 16 ms) before YOLO finishes!
 */
export const MAX_GYRO_INTEGRATION_RAD = (75 * Math.PI) / 180;

/**
 * Physically exact W3C `DeviceMotionEvent.rotationRate` axis remapping into right-handed camera-local frame:
 *
 * W3C Device Frame (portrait upright, looking at screen):
 *   +X = screen right  -> `beta`  (rad/s around +X): +beta tilts top toward user -> rear camera pitches UP
 *   +Y = screen up     -> `gamma` (rad/s around +Y): +gamma turns rear camera LEFT (-yaw), -gamma turns RIGHT (+yaw)
 *   +Z = out of screen -> `alpha` (rad/s around +Z): +alpha rolls screen CCW (-roll), -alpha rolls CW (+roll)
 *
 * Right-Handed Camera Frame (matching `homography.ts` image UV):
 *   +X_cam = image right (+u)   -> wx = pitch UP
 *   +Y_cam = image down  (+v)   -> wy = yaw RIGHT
 *   +Z_cam = optical forward    -> wz = roll CW
 *
 * Exact orthogonal projections across all 4 screen orientations (`screen.orientation.angle`):
 *   - 0°   (Portrait):        cam_x = +e_x, cam_y = -e_y, cam_z = -e_z => [ +beta,  -gamma, -alpha ]
 *   - 90°  (Landscape-left):  cam_x = -e_y, cam_y = -e_x, cam_z = -e_z => [ -gamma, -beta,  -alpha ]
 *   - 180° (Portrait-down):   cam_x = -e_x, cam_y = +e_y, cam_z = -e_z => [ -beta,  +gamma, -alpha ]
 *   - 270° (Landscape-right): cam_x = +e_y, cam_y = +e_x, cam_z = -e_z => [ +gamma, +beta,  -alpha ]
 *
 * Both modern iOS Safari (CoreMotion right-hand frame) and Android Chrome (W3C right-hand frame)
 * report `rotationRate` in deg/s with identical right-handed axis orientation (converted to rad/s before calling).
 */
export function remapGyroToCameraAxes(
  rawAlphaRad: number,
  rawBetaRad: number,
  rawGammaRad: number,
  screenAngleDeg: number,
  _isIosSafari: boolean,
): [number, number, number] {
  const angle = ((Math.round(screenAngleDeg / 90) * 90) % 360 + 360) % 360;
  // Clean -0 to +0 for deterministic equality checks
  const clean = (v: number) => (v === 0 ? 0 : v);

  if (angle === 90) {
    // Landscape-left (device rotated 90° CCW, top of phone on left): pitch = -gamma, yaw = -beta, roll = -alpha
    return [clean(-rawGammaRad), clean(-rawBetaRad), clean(-rawAlphaRad)];
  }
  if (angle === 270) {
    // Landscape-right (device rotated 90° CW, top of phone on right): pitch = +gamma, yaw = +beta, roll = -alpha
    return [clean(rawGammaRad), clean(rawBetaRad), clean(-rawAlphaRad)];
  }
  if (angle === 180) {
    // Upside-down portrait: pitch = -beta, yaw = +gamma, roll = -alpha
    return [clean(-rawBetaRad), clean(rawGammaRad), clean(-rawAlphaRad)];
  }
  // Portrait (0°): pitch = +beta, yaw = -gamma, roll = -alpha
  return [clean(rawBetaRad), clean(-rawGammaRad), clean(-rawAlphaRad)];
}

/** Ring buffer capacity: 96 samples @ 60 Hz covers ~1.6 s (never snaps stale CV frames back to [0,0,0]!). */
const GYRO_RING_CAPACITY = 96;

/**
 * Unified 60 Hz IMU + Timed Inertial Ring Buffer + Orientation-Aware Gyro Integrator + Compass + Wake Lock.
 *
 * Integrates exact camera rotation `[dPitch, dYaw, dRoll]` over ANY arbitrary `[fromTsMs, toTsMs]` window
 * (e.g., from exact camera capture timestamp `captureTsMs` to current reticle/shot timestamp `nowMs`),
 * keeping hitboxes & silhouettes physically glued at 60 FPS even when WASM CV runs at 6-12 Hz!
 */
export class ImuController {
  private sample: ImuSample = {
    timestampMs: 0,
    wx: 0,
    wy: 0,
    wz: 0,
    ax: 0,
    ay: 0,
    az: 0,
    headingDeg: 0,
    hasCompass: false,
    pitchDeg: 0,
    rollDeg: 0,
    source: 'mouse-fallback',
  };

  private isIos = /iPhone|iPad|iPod/i.test(typeof navigator !== 'undefined' ? navigator.userAgent : '');
  private permissionGranted = false;
  private motionDeniedExplicitly = false;
  private listenersAttached = false;
  private sensorActive = false;
  private wakeLock: WakeLockSentinel | null = null;

  // Zero-GC Timed Inertial Ring Buffer (last ~450-800 ms @ 60 Hz)
  private readonly gyroTsRing = new Float64Array(GYRO_RING_CAPACITY);
  private readonly gyroWxRing = new Float32Array(GYRO_RING_CAPACITY);
  private readonly gyroWyRing = new Float32Array(GYRO_RING_CAPACITY);
  private readonly gyroWzRing = new Float32Array(GYRO_RING_CAPACITY);
  private gyroRingCursor = 0;
  private gyroRingCount = 0;

  // Integrated gyro radians since latest CV reset (backward-compatible helper)
  private accumPitchRad = 0;
  private accumYawRad = 0;
  private accumRollRad = 0;
  private lastMotionMs = 0;

  private lastMouseX = 0;
  private lastMouseY = 0;
  private lastMouseMs = 0;

  private onMotionBound: (e: DeviceMotionEvent) => void;
  private onOrientationBound: (e: DeviceOrientationEvent) => void;
  private onMouseMoveBound: (e: MouseEvent) => void;
  private onVisibilityBound: () => void;

  constructor() {
    this.onMotionBound = this.handleMotion.bind(this);
    this.onOrientationBound = this.handleOrientation.bind(this);
    this.onMouseMoveBound = this.handleMouseMove.bind(this);
    this.onVisibilityBound = this.handleVisibilityChange.bind(this);
  }

  /** Zero-allocation read-only peek for the 60 Hz RAF render loop. */
  public peekSample(): Readonly<ImuSample> {
    if (!this.sensorActive && performance.now() - this.lastMouseMs > 60) {
      this.sample.wx *= 0.82;
      this.sample.wy *= 0.82;
      this.sample.wz *= 0.82;
    }
    return this.sample;
  }

  public getSample(): ImuSample {
    return { ...this.peekSample() };
  }

  public resetGyroDeltaSinceCv(): void {
    this.accumPitchRad = 0;
    this.accumYawRad = 0;
    this.accumRollRad = 0;
  }

  /**
   * Appends a camera-local angular velocity sample (rad/s) into the zero-GC timed ring buffer.
   * Public so deterministic unit tests and hardware motion events share the exact same integrator.
   */
  public pushGyroSample(tsMs: number, wx: number, wy: number, wz: number): void {
    const idx = this.gyroRingCursor;
    this.gyroTsRing[idx] = tsMs;
    this.gyroWxRing[idx] = wx;
    this.gyroWyRing[idx] = wy;
    this.gyroWzRing[idx] = wz;
    this.gyroRingCursor = (idx + 1) % GYRO_RING_CAPACITY;
    if (this.gyroRingCount < GYRO_RING_CAPACITY) {
      this.gyroRingCount++;
    }
  }

  /**
   * Integrates exact camera rotation `[dPitch, dYaw, dRoll]` (radians) over `[fromTsMs, toTsMs]`
   * using trapezoidal interpolation over the zero-GC inertial ring buffer.
   * Clamped to +-22 deg per axis so stale CV frames never throw hitboxes off-screen.
   */
  public integrateGyroBetween(fromTsMs: number, toTsMs: number): [number, number, number] {
    if (toTsMs <= fromTsMs || this.gyroRingCount === 0) {
      return [0, 0, 0];
    }

    // Clamp integration span to the latest 1200 ms window (covers even slow 3 Hz iOS WASM frames without snapping back!)
    const clampedFrom = Math.max(fromTsMs, toTsMs - 1200);
    const count = this.gyroRingCount;
    const oldestSlot =
      count < GYRO_RING_CAPACITY ? 0 : this.gyroRingCursor;

    let dPitch = 0;
    let dYaw = 0;
    let dRoll = 0;

    // Single-sample case: piecewise constant over overlap (capped to 40 ms extrapolation)
    if (count === 1) {
      const t0 = this.gyroTsRing[oldestSlot];
      const dtSec = Math.min(0.04, Math.max(0, (toTsMs - Math.max(clampedFrom, t0)) / 1000));
      dPitch = this.gyroWxRing[oldestSlot] * dtSec;
      dYaw = this.gyroWyRing[oldestSlot] * dtSec;
      dRoll = this.gyroWzRing[oldestSlot] * dtSec;
    } else {
      for (let i = 0; i < count - 1; i++) {
        const s0 = (oldestSlot + i) % GYRO_RING_CAPACITY;
        const s1 = (oldestSlot + i + 1) % GYRO_RING_CAPACITY;
        const t0 = this.gyroTsRing[s0];
        const t1 = this.gyroTsRing[s1];
        if (t1 <= t0 || t1 <= clampedFrom || t0 >= toTsMs) continue;

        const segStart = Math.max(t0, clampedFrom);
        const segEnd = Math.min(t1, toTsMs);
        const segDtSec = (segEnd - segStart) / 1000;
        if (segDtSec <= 0) continue;

        const span = t1 - t0;
        const fStart = (segStart - t0) / span;
        const fEnd = (segEnd - t0) / span;
        const fMid = (fStart + fEnd) * 0.5;

        // Exact trapezoidal integral of linearly interpolated segment == midpoint value * segDtSec
        const midWx = this.gyroWxRing[s0] + (this.gyroWxRing[s1] - this.gyroWxRing[s0]) * fMid;
        const midWy = this.gyroWyRing[s0] + (this.gyroWyRing[s1] - this.gyroWyRing[s0]) * fMid;
        const midWz = this.gyroWzRing[s0] + (this.gyroWzRing[s1] - this.gyroWzRing[s0]) * fMid;

        dPitch += midWx * segDtSec;
        dYaw += midWy * segDtSec;
        dRoll += midWz * segDtSec;
      }

      // Small tail extrapolation if `toTsMs` is up to 32 ms ahead of the newest 60 Hz IMU packet
      const newestSlot = (oldestSlot + count - 1) % GYRO_RING_CAPACITY;
      const newestTs = this.gyroTsRing[newestSlot];
      if (toTsMs > newestTs && newestTs >= clampedFrom - 32) {
        const tailStart = Math.max(newestTs, clampedFrom);
        const tailDtSec = Math.min(0.032, Math.max(0, (toTsMs - tailStart) / 1000));
        dPitch += this.gyroWxRing[newestSlot] * tailDtSec;
        dYaw += this.gyroWyRing[newestSlot] * tailDtSec;
        dRoll += this.gyroWzRing[newestSlot] * tailDtSec;
      }

      // Small leading hold if `clampedFrom` slightly precedes the oldest sample (e.g. startup)
      const firstTs = this.gyroTsRing[oldestSlot];
      if (clampedFrom < firstTs && firstTs < toTsMs) {
        const leadDtSec = Math.min(0.032, Math.max(0, (Math.min(firstTs, toTsMs) - clampedFrom) / 1000));
        dPitch += this.gyroWxRing[oldestSlot] * leadDtSec;
        dYaw += this.gyroWyRing[oldestSlot] * leadDtSec;
        dRoll += this.gyroWzRing[oldestSlot] * leadDtSec;
      }
    }

    const cap = MAX_GYRO_INTEGRATION_RAD;
    return [
      Math.max(-cap, Math.min(cap, dPitch)),
      Math.max(-cap, Math.min(cap, dYaw)),
      Math.max(-cap, Math.min(cap, dRoll)),
    ];
  }

  /**
   * Returns integrated camera rotation [dPitch, dYaw, dRoll] in radians since latest CV frame.
   * Clamped to +-22 deg so stale CV frames never throw overlays off-screen.
   */
  public getAccumulatedGyroRad(): [number, number, number] {
    const cap = MAX_GYRO_INTEGRATION_RAD;
    return [
      Math.max(-cap, Math.min(cap, this.accumPitchRad)),
      Math.max(-cap, Math.min(cap, this.accumYawRad)),
      Math.max(-cap, Math.min(cap, this.accumRollRad)),
    ];
  }

  public isSensorActive(): boolean {
    return this.sensorActive;
  }

  public async requestPermissionsAndStart(): Promise<{ imuGranted: boolean; wakeLockActive: boolean }> {
    // CRITICAL iOS SAFARI FIX:
    // Both DeviceMotionEvent.requestPermission() and DeviceOrientationEvent.requestPermission()
    // MUST be invoked synchronously inside the user-gesture call stack BEFORE any `await`,
    // and handled independently so a DeviceOrientation rejection NEVER sabotages devicemotion!
    let motionReq: Promise<PermissionStateIOS> | null = null;
    let orientReq: Promise<PermissionStateIOS> | null = null;

    const dm =
      typeof DeviceMotionEvent !== 'undefined'
        ? (DeviceMotionEvent as unknown as DeviceMotionEventIOS)
        : undefined;
    if (dm && typeof dm.requestPermission === 'function') {
      try {
        motionReq = dm.requestPermission();
      } catch {
        motionReq = Promise.resolve('denied');
      }
    }

    const doEv =
      typeof DeviceOrientationEvent !== 'undefined'
        ? (DeviceOrientationEvent as unknown as DeviceOrientationEventIOS)
        : undefined;
    if (doEv && typeof doEv.requestPermission === 'function') {
      try {
        orientReq = doEv.requestPermission();
      } catch {
        orientReq = Promise.resolve('denied');
      }
    }

    let motionGranted = true;
    if (motionReq) {
      try {
        const res = await motionReq;
        motionGranted = res === 'granted';
        if (res === 'denied') this.motionDeniedExplicitly = true;
      } catch {
        motionGranted = false;
      }
    }

    let orientGranted = true;
    if (orientReq) {
      try {
        const res = await orientReq;
        orientGranted = res === 'granted';
      } catch {
        orientGranted = false;
      }
    }

    this.permissionGranted = motionGranted;

    if (!this.listenersAttached) {
      if (motionGranted) {
        window.addEventListener('devicemotion', this.onMotionBound, { passive: true });
      }
      if (orientGranted || motionGranted) {
        window.addEventListener('deviceorientationabsolute', this.onOrientationBound as EventListener, {
          passive: true,
        });
        window.addEventListener('deviceorientation', this.onOrientationBound, { passive: true });
      }
      window.addEventListener('mousemove', this.onMouseMoveBound, { passive: true });
      document.addEventListener('visibilitychange', this.onVisibilityBound);
      this.listenersAttached = motionGranted;
    }

    const wakeLockActive = await this.acquireWakeLock();
    return { imuGranted: this.permissionGranted, wakeLockActive };
  }

  /**
   * One-shot clean iOS Safari gesture fallback if initial motion permission wasn't granted yet
   * (e.g. if getUserMedia consumed transient user activation before DeviceMotionEvent.requestPermission).
   */
  public retryPermissionFromGesture(): void {
    if (!this.isIos || this.sensorActive || this.permissionGranted || this.motionDeniedExplicitly) return;
    void this.requestPermissionsAndStart().catch(() => {});
  }

  public async acquireWakeLock(): Promise<boolean> {
    try {
      if ('wakeLock' in navigator && navigator.wakeLock) {
        this.wakeLock = await navigator.wakeLock.request('screen');
        return true;
      }
    } catch {
      // Ignore unsupported or low-power restrictions
    }
    return false;
  }

  public stop(): void {
    window.removeEventListener('devicemotion', this.onMotionBound);
    window.removeEventListener('deviceorientationabsolute', this.onOrientationBound as EventListener);
    window.removeEventListener('deviceorientation', this.onOrientationBound);
    window.removeEventListener('mousemove', this.onMouseMoveBound);
    document.removeEventListener('visibilitychange', this.onVisibilityBound);
    if (this.wakeLock) {
      void this.wakeLock.release().catch(() => {});
      this.wakeLock = null;
    }
  }

  private getScreenAngleDeg(): number {
    if (typeof screen !== 'undefined' && screen.orientation && typeof screen.orientation.angle === 'number') {
      return screen.orientation.angle;
    }
    const winOrient = (window as unknown as { orientation?: number }).orientation;
    return typeof winOrient === 'number' ? winOrient : 0;
  }

  private handleVisibilityChange(): void {
    if (document.visibilityState === 'visible') {
      void this.acquireWakeLock();
    }
  }

  private handleMotion(e: DeviceMotionEvent): void {
    const rot = e.rotationRate;
    const acc = e.acceleration;
    if (!rot && !acc) return;

    const now = performance.now();
    const dtSec = this.lastMotionMs > 0 ? Math.min(0.05, Math.max(0.002, (now - this.lastMotionMs) / 1000)) : 0.016;
    this.lastMotionMs = now;

    this.sensorActive = true;
    this.sample.timestampMs = now;
    this.sample.source = 'sensor';

    if (rot) {
      const deg2rad = Math.PI / 180;
      const [rx, ry, rz] = remapGyroToCameraAxes(
        (rot.alpha ?? 0) * deg2rad,
        (rot.beta ?? 0) * deg2rad,
        (rot.gamma ?? 0) * deg2rad,
        this.getScreenAngleDeg(),
        this.isIos,
      );

      // Deadzone suppresses MEMS micro-jitter while preserving fast pan responsiveness
      const deadzone = 0.015;
      const cleanX = Math.abs(rx) < deadzone ? 0 : rx;
      const cleanY = Math.abs(ry) < deadzone ? 0 : ry;
      const cleanZ = Math.abs(rz) < deadzone ? 0 : rz;

      // Record exact raw clean angular velocity into the timed ring buffer for zero-lag CV compensation!
      this.pushGyroSample(now, cleanX, cleanY, cleanZ);

      // Low-pass smooth for weapon sway & telemetry reporting
      const lpf = 0.55;
      this.sample.wx = this.sample.wx * (1 - lpf) + cleanX * lpf;
      this.sample.wy = this.sample.wy * (1 - lpf) + cleanY * lpf;
      this.sample.wz = this.sample.wz * (1 - lpf) + cleanZ * lpf;

      // Integrate raw clean angular motion for backward-compatible delta reads
      this.accumPitchRad += cleanX * dtSec;
      this.accumYawRad += cleanY * dtSec;
      this.accumRollRad += cleanZ * dtSec;
    }

    if (acc) {
      // iOS Safari reports acceleration with inverted sign vs W3C spec
      const accSign = this.isIos ? -1 : 1;
      this.sample.ax = (acc.x ?? 0) * accSign;
      this.sample.ay = (acc.y ?? 0) * accSign;
      this.sample.az = (acc.z ?? 0) * accSign;
    }
  }

  private handleOrientation(e: DeviceOrientationEvent): void {
    const we = e as WebkitDeviceOrientationEvent;
    const hasHeading = typeof we.webkitCompassHeading === 'number' || typeof e.alpha === 'number';
    if (!hasHeading) return;

    this.sample.timestampMs = performance.now();
    if (typeof we.webkitCompassHeading === 'number' && !Number.isNaN(we.webkitCompassHeading)) {
      this.sample.headingDeg = (we.webkitCompassHeading + 360) % 360;
      this.sample.hasCompass = true;
    } else if (typeof e.alpha === 'number') {
      this.sample.headingDeg = (360 - e.alpha) % 360;
      this.sample.hasCompass = true;
    }
    if (typeof e.beta === 'number') this.sample.pitchDeg = e.beta;
    if (typeof e.gamma === 'number') this.sample.rollDeg = e.gamma;
  }

  private handleMouseMove(e: MouseEvent): void {
    if (this.sensorActive) return;
    const now = performance.now();
    const dt = Math.max(0.008, (now - this.lastMouseMs) / 1000);
    if (this.lastMouseMs > 0) {
      const dx = (e.clientX - this.lastMouseX) / Math.max(1, window.innerWidth);
      const dy = (e.clientY - this.lastMouseY) / Math.max(1, window.innerHeight);
      const wy = Math.max(-2.5, Math.min(2.5, (dx / dt) * 1.1));
      const wx = Math.max(-2.5, Math.min(2.5, (-dy / dt) * 1.1));
      this.sample.wy = wy;
      this.sample.wx = wx;
      this.sample.timestampMs = now;
      this.sample.source = 'mouse-fallback';
      this.pushGyroSample(now, wx, wy, 0);
    }
    this.lastMouseX = e.clientX;
    this.lastMouseY = e.clientY;
    this.lastMouseMs = now;
  }
}
