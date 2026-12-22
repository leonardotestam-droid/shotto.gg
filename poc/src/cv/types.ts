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

/** Normalized sub-rectangle inside the raw camera video frame [0..1]. */
export interface NormalizedRect {
  x: number;
  y: number;
  w: number;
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

/** Contour-derived anatomy extracted directly from the exposed silhouette mask (used when Pose is off). */
export interface MaskAnatomyProfile {
  headCx: number;
  headCy: number;
  headRadiusU: number;
  headRadiusV: number;
  neckV: number;
  shoulderV: number;
  torsoCx: number;
  torsoHalfW: number;
  torsoBottomV: number;
  topVisV: number;
  botVisV: number;
}

/** True physical cover cut analysis derived from silhouette geometry (separates real cover from open air). */
export interface MaskOcclusionProfile {
  hasBottomCover: boolean;
  /** Normalized V coordinate of a sharp horizontal lower-body occlusion cut (sofa, wall, car hood) */
  bottomCutV: number | null;
  bottomSpanMinU: number;
  bottomSpanMaxU: number;
  bottomShadowMaxV: number;
  hasLeftCover: boolean;
  /** Normalized U coordinate of a sharp vertical left-edge occlusion cut (wall corner, pillar, tree) */
  leftCutU: number | null;
  hasRightCover: boolean;
  /** Normalized U coordinate of a sharp vertical right-edge occlusion cut (wall corner, pillar, tree) */
  rightCutU: number | null;
  lateralSpanMinV: number;
  lateralSpanMaxV: number;
  lateralShadowWidthU: number;
}

export interface PersonInstance {
  id: number;
  score: number;
  bbox: BBoxNorm;
  /** Refined person silhouette mask (covering active CV crop UV space at maskWidth x maskHeight) */
  mask: PersonMask;
  /** Fraction of bbox area filled by refined person mask */
  maskCoverageRatio: number;
  /** Optional 17 COCO keypoints matched by IoU and gated by mask */
  keypoints: Keypoints17 | null;
  /** Estimated metric distance in meters (smaller = closer to camera) */
  estDistanceM: number;
  /** True when only upper silhouette is visible (e.g. peeking over a sofa) */
  isPartiallyOccluded: boolean;
  /** Real-time 6-byte CIE-Lab clothing descriptor [L_up, a_up, b_up, L_lo, a_lo, b_lo] */
  clothingLab6?: Uint8Array | null;
  /** Cached contour-derived anatomy (computed lazily or per CV frame) */
  anatomyProfile?: MaskAnatomyProfile;
  /** Cached physical cover occlusion profile (computed lazily or per CV frame) */
  occlusionProfile?: MaskOcclusionProfile;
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
  /** Exact camera capture timestamp (ms, performance.now()) when this CV frame was sampled */
  captureTsMs?: number;
  /** Last timestamp (ms) when CV updated this track (kept synced with captureTsMs for backward compatibility) */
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
  /** Gyroscope rotation rates in rad/s (camera local frame: wx=pitch-up, wy=yaw-right, wz=roll-cw) */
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
  /** Optional normalized visible-viewport crop inside raw video [0..1] */
  cropUv?: NormalizedRect;
}
