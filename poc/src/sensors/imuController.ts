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
 * Maps raw device rotationRate (alpha=X, beta=Y, gamma=Z in rad/s) into camera-local
 * (wx=pitch-up, wy=yaw-right, wz=roll) accounting for screen orientation (portrait 0, landscape +-90)
 * and iOS Safari sign conventions.
 */
export function remapGyroToCameraAxes(
  rawAlphaRad: number,
  rawBetaRad: number,
  rawGammaRad: number,
  screenAngleDeg: number,
  isIosSafari: boolean,
): [number, number, number] {
  // iOS Safari reports rotationRate in deg/s (converted before calling) with opposite screen-X sign on some axes
  const iosSign = isIosSafari ? 1 : 1;
  const angle = ((screenAngleDeg % 360) + 360) % 360;

  // Device held upright looking through rear camera:
  // Portrait (0 deg): pitch around device X (alpha), yaw around device Y (beta), roll around device Z (gamma)
  if (angle === 90) {
    // Landscape-left (home bar on right): pitch is device -Y, yaw is device X
    return [-rawBetaRad * iosSign, rawAlphaRad * iosSign, rawGammaRad];
  }
  if (angle === 270) {
    // Landscape-right (home bar on left): pitch is device Y, yaw is device -X
    return [rawBetaRad * iosSign, -rawAlphaRad * iosSign, rawGammaRad];
  }
  if (angle === 180) {
    return [-rawAlphaRad * iosSign, -rawBetaRad * iosSign, rawGammaRad];
  }
  return [rawAlphaRad * iosSign, rawBetaRad * iosSign, rawGammaRad];
}

/**
 * Unified 60 Hz IMU + Orientation-Aware Gyro Integrator + Compass + Screen Wake Lock Controller.
 * Integrates incremental gyro rotation between CV ticks so 60 Hz silhouette warping stays
 * physically glued to moving/panned camera views on iPhone Safari (portrait & landscape).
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
  private sensorActive = false;
  private wakeLock: WakeLockSentinel | null = null;

  // Integrated gyro radians since latest CV frame (for exact 60 Hz mask warping!)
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
   * Returns integrated camera rotation [dPitch, dYaw, dRoll] in radians since latest CV frame.
   * Clamped to +-18 deg so stale CV frames never throw overlays off-screen.
   */
  public getAccumulatedGyroRad(): [number, number, number] {
    const cap = 0.31; // ~18 deg max warp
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
    let imuGranted = true;

    try {
      const dm = DeviceMotionEvent as unknown as DeviceMotionEventIOS;
      if (typeof dm !== 'undefined' && typeof dm.requestPermission === 'function') {
        const res = await dm.requestPermission();
        imuGranted = res === 'granted';
      }
      const doEv = DeviceOrientationEvent as unknown as DeviceOrientationEventIOS;
      if (typeof doEv !== 'undefined' && typeof doEv.requestPermission === 'function') {
        const res = await doEv.requestPermission();
        imuGranted = imuGranted && res === 'granted';
      }
    } catch {
      imuGranted = false;
    }

    this.permissionGranted = imuGranted;

    if (imuGranted) {
      window.addEventListener('devicemotion', this.onMotionBound, { passive: true });
      window.addEventListener('deviceorientationabsolute', this.onOrientationBound as EventListener, {
        passive: true,
      });
      window.addEventListener('deviceorientation', this.onOrientationBound, { passive: true });
    }

    window.addEventListener('mousemove', this.onMouseMoveBound, { passive: true });
    document.addEventListener('visibilitychange', this.onVisibilityBound);

    const wakeLockActive = await this.acquireWakeLock();
    return { imuGranted: this.permissionGranted, wakeLockActive };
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
      const deadzone = 0.016;
      const cleanX = Math.abs(rx) < deadzone ? 0 : rx;
      const cleanY = Math.abs(ry) < deadzone ? 0 : ry;
      const cleanZ = Math.abs(rz) < deadzone ? 0 : rz;

      // Low-pass smooth for weapon sway & velocity estimation
      const lpf = 0.55;
      this.sample.wx = this.sample.wx * (1 - lpf) + cleanX * lpf;
      this.sample.wy = this.sample.wy * (1 - lpf) + cleanY * lpf;
      this.sample.wz = this.sample.wz * (1 - lpf) + cleanZ * lpf;

      // Integrate raw clean angular motion for exact 60 Hz silhouette warping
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
      this.sample.wy = Math.max(-2.5, Math.min(2.5, (dx / dt) * 1.1));
      this.sample.wx = Math.max(-2.5, Math.min(2.5, (-dy / dt) * 1.1));
      this.sample.timestampMs = now;
      this.sample.source = 'mouse-fallback';
    }
    this.lastMouseX = e.clientX;
    this.lastMouseY = e.clientY;
    this.lastMouseMs = now;
  }
}
