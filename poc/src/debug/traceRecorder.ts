import type { GovernorState, HitEvaluation, ImuSample, TrackedTarget } from '../cv/types';

export interface TraceFrameEntry {
  tMs: number;
  mode: 'camera' | 'simulator';
  imu: Pick<ImuSample, 'wx' | 'wy' | 'wz' | 'ax' | 'ay' | 'az' | 'headingDeg' | 'source'>;
  cvMs: number;
  governorLevel: GovernorState['level'];
  targets: Array<{
    trackId: number;
    bbox: [number, number, number, number];
    estDistanceM: number;
    maskCoverageRatio: number;
    isPartiallyOccluded: boolean;
    velTrue: [number, number];
    phoneUpScore: number;
    validKeypointsCount: number;
  }>;
}

export interface TraceShotEntry {
  tMs: number;
  loadout: string;
  eval: HitEvaluation;
}

export interface ArFpsTraceDump {
  formatVersion: '1.0.0';
  createdAtIso: string;
  userAgent: string;
  backend: string;
  frames: TraceFrameEntry[];
  shots: TraceShotEntry[];
}

/**
 * Phase 1 Deterministic Trace Recorder (`.arfps-trace.json`).
 * Captures synchronized CV tracks, IMU 60Hz samples, Governor state, and shot evaluations
 * for offline KPI regression testing (Section 2 of 04-reliability-testing-and-commercial-roadmap.md).
 */
export class TraceRecorder {
  private recording = false;
  private startMs = 0;
  private frames: TraceFrameEntry[] = [];
  private shots: TraceShotEntry[] = [];
  private maxFrames = 1800; // ~90s @ 20 Hz

  public isRecording(): boolean {
    return this.recording;
  }

  public getCounts(): { frames: number; shots: number } {
    return { frames: this.frames.length, shots: this.shots.length };
  }

  public start(): void {
    this.recording = true;
    this.startMs = performance.now();
    this.frames = [];
    this.shots = [];
  }

  public stop(): void {
    this.recording = false;
  }

  public recordFrame(
    mode: 'camera' | 'simulator',
    imu: ImuSample,
    cvMs: number,
    gov: GovernorState,
    targets: TrackedTarget[],
  ): void {
    if (!this.recording || this.frames.length >= this.maxFrames) return;
    this.frames.push({
      tMs: Math.round(performance.now() - this.startMs),
      mode,
      imu: {
        wx: Number(imu.wx.toFixed(4)),
        wy: Number(imu.wy.toFixed(4)),
        wz: Number(imu.wz.toFixed(4)),
        ax: Number(imu.ax.toFixed(3)),
        ay: Number(imu.ay.toFixed(3)),
        az: Number(imu.az.toFixed(3)),
        headingDeg: Number(imu.headingDeg.toFixed(1)),
        source: imu.source,
      },
      cvMs: Number(cvMs.toFixed(2)),
      governorLevel: gov.level,
      targets: targets.map((t) => ({
        trackId: t.trackId,
        bbox: [
          Number(t.bbox.x.toFixed(4)),
          Number(t.bbox.y.toFixed(4)),
          Number(t.bbox.w.toFixed(4)),
          Number(t.bbox.h.toFixed(4)),
        ],
        estDistanceM: Number(t.estDistanceM.toFixed(2)),
        maskCoverageRatio: Number(t.maskCoverageRatio.toFixed(3)),
        isPartiallyOccluded: t.isPartiallyOccluded,
        velTrue: [Number(t.velTrue[0].toFixed(4)), Number(t.velTrue[1].toFixed(4))],
        phoneUpScore: Number(t.phoneUpScore.toFixed(2)),
        validKeypointsCount: t.keypoints ? t.keypoints.filter((k) => k.maskGatedValid).length : 0,
      })),
    });
  }

  public recordShot(loadout: string, evaluation: HitEvaluation): void {
    if (!this.recording) return;
    this.shots.push({
      tMs: Math.round(performance.now() - this.startMs),
      loadout,
      eval: evaluation,
    });
  }

  public exportDownload(backend: string): void {
    const dump: ArFpsTraceDump = {
      formatVersion: '1.0.0',
      createdAtIso: new Date().toISOString(),
      userAgent: navigator.userAgent,
      backend,
      frames: this.frames,
      shots: this.shots,
    };
    const blob = new Blob([JSON.stringify(dump, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `session-${Date.now()}.arfps-trace.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}
