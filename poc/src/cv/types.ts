export type HitZone = 'MISS' | 'COVER_BLOCKED' | 'HEAD' | 'TORSO' | 'LIMB';

export interface BBoxNorm {
  /** Normalized top-left x in [0, 1] */
  x: number;
  /** Normalized top-left y in [0, 1] */
  y: number;
  /** Normalized width in [0, 1] */
  w: number;
  /** Normalized height in [0, 1] */
  h: number;
}

export interface Keypoint {
  /** Normalized x in [0, 1] */
  x: number;
  /** Normalized y in [0, 1] */
  y: number;
  /** Pose detector confidence in [0, 1] */
  conf: number;
  /** True iff conf >= threshold AND refined pixel mask at (x,y) >= maskThreshold */
  maskGatedValid: boolean;
}

/** 17 COCO keypoints order: 0 nose, 1-2 eyes, 3-4 ears, 5-6 shoulders, 7-8 elbows, 9-10 wrists, 11-12 hips, 13-14 knees, 15-16 ankles */
export type Keypoints17 = Keypoint[];

export interface PersonMask {
  width: number;
  height: number;
  /** Soft/tightened foreground probability in [0, 1] per pixel (length = width * height) */
  data: Float32Array;
}

export interface PersonInstance {
  id: number;
  score: number;
  bbox: BBoxNorm;
  /** Refined person silhouette mask (covering full video UV space at maskWidth x maskHeight) */
  mask: PersonMask;
  /** Fraction of bbox area filled by refined person mask */
  maskCoverageRatio: number;
  /** Optional 17 COCO keypoints matched by IoU and gated by mask */
  keypoints: Keypoints17 | null;
  /** Estimated metric distance in meters (smaller = closer to camera) */
  estDistanceM: number;
  /** True when only upper silhouette is visible (e.g. peeking over a sofa) */
  isPartiallyOccluded: boolean;
}

export interface TrackedTarget extends PersonInstance {
  trackId: number;
  ageFrames: number;
  missedFrames: number;
  /** Normalized center [u, v] */
  center: [number, number];
  /** Ego-motion compensated velocity in normalized UV / second */
  velTrue: [number, number];
  /** Vertical acceleration proxy (crouch / peek / jump signature) */
  vertAccel: number;
  /** Probability [0..1] that person is holding a smartphone up aiming */
  phoneUpScore: number;
  /** Probability [0..1] that person is facing toward the shooter camera (for Z-MIF mutual LoS) */
  facingScore?: number;
  /** Estimated shoulder/torso orientation angle in radians (for Z-MIF visual yaw rate) */
  shoulderAngleRad?: number;
  /** Last timestamp (ms) when CV updated this track */
  lastCvTimestampMs: number;
}

export interface HitEvaluation {
  hit: boolean;
  hitZone: HitZone;
  damageMultiplier: number;
  damage: number;
  targetTrackId: number | null;
  estDistanceM: number | null;
  maskStencilHits: number;
  reticleCvUV: [number, number];
  reason: string;
}

export interface ImuSample {
  timestampMs: number;
  /** Gyroscope rotation rates in rad/s (camera local frame: pitch X, yaw Y, roll Z) */
  wx: number;
  wy: number;
  wz: number;
  /** Linear acceleration (m/s^2) */
  ax: number;
  ay: number;
  az: number;
  /** Compass heading in degrees [0, 360) if available */
  headingDeg: number;
  /** True iff live magnetometer/orientation heading has been received from device sensors */
  hasCompass?: boolean;
  pitchDeg: number;
  rollDeg: number;
  source: 'sensor' | 'mouse-fallback';
}

export type GovernorLevel = 'L0_ULTRA' | 'L1_BALANCED' | 'L2_WARM_SAVER' | 'L3_THERMAL_GUARD';

export interface GovernorState {
  level: GovernorLevel;
  targetCvHz: number;
  enablePose: boolean;
  dprScale: number;
  cvDriftRatio: number;
  renderP95Ms: number;
}

export interface LetterboxMeta {
  scale: number;
  padX: number;
  padY: number;
  inputSize: number;
  srcWidth: number;
  srcHeight: number;
}
