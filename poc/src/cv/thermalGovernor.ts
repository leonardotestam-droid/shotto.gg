import type { GovernorLevel, GovernorState } from './types';

interface LevelConfig {
  targetCvHz: number;
  enablePose: boolean;
  dprScale: number;
}

const LEVEL_CONFIGS: Record<GovernorLevel, LevelConfig> = {
  L0_ULTRA: { targetCvHz: 30, enablePose: true, dprScale: 1.5 },
  L1_BALANCED: { targetCvHz: 22, enablePose: true, dprScale: 1.25 },
  L2_WARM_SAVER: { targetCvHz: 15, enablePose: false, dprScale: 1.0 },
  L3_THERMAL_GUARD: { targetCvHz: 12, enablePose: false, dprScale: 0.85 },
};

const LEVEL_ORDER: GovernorLevel[] = [
  'L0_ULTRA',
  'L1_BALANCED',
  'L2_WARM_SAVER',
  'L3_THERMAL_GUARD',
];

const WARMUP_SKIP_TICKS = 6;

/**
 * Closed-Loop Adaptive Thermal & Quality Governor.
 * Ignores initial WebGPU/Metal shader compilation warmup ticks so it never falsely trips to L3 on startup.
 */
export class AdaptiveThermalGovernor {
  private level: GovernorLevel = 'L1_BALANCED';
  private warmupSeen = 0;
  private cvBaselineMs: number | null = null;
  private baselineSamples: number[] = [];
  private cvEmaMs = 16;
  // Zero-GC fixed ring buffer + cached P95 (never clones/sorts 120 floats at 60 Hz!)
  private readonly renderRing = new Float32Array(120);
  private readonly renderSortScratch = new Float32Array(120);
  private renderCount = 0;
  private renderCursor = 0;
  private renderDirtyFrames = 0;
  private cachedRenderP95 = 16.6;
  private hotDurationMs = 0;
  private coolDurationMs = 0;
  private lastEvalMs = 0;

  public reset(): void {
    this.level = 'L1_BALANCED';
    this.warmupSeen = 0;
    this.cvBaselineMs = null;
    this.baselineSamples = [];
    this.cvEmaMs = 16;
    this.renderCount = 0;
    this.renderCursor = 0;
    this.renderDirtyFrames = 0;
    this.cachedRenderP95 = 16.6;
    this.hotDurationMs = 0;
    this.coolDurationMs = 0;
    this.lastEvalMs = 0;
  }

  public recordRenderFrame(frameMs: number): void {
    this.renderRing[this.renderCursor] = frameMs;
    this.renderCursor = (this.renderCursor + 1) % this.renderRing.length;
    if (this.renderCount < this.renderRing.length) this.renderCount++;
    this.renderDirtyFrames++;
  }

  public recordCvTick(cvMs: number, nowMs: number): GovernorState {
    // Skip initial WebGPU/Metal shader compilation warmup spikes
    if (this.warmupSeen < WARMUP_SKIP_TICKS) {
      this.warmupSeen++;
      this.lastEvalMs = nowMs;
      return this.getState();
    }

    // Establish median baseline over next 10 steady-state ticks
    if (this.cvBaselineMs === null) {
      this.baselineSamples.push(cvMs);
      this.cvEmaMs = cvMs;
      if (this.baselineSamples.length >= 10) {
        const sorted = [...this.baselineSamples].sort((a, b) => a - b);
        this.cvBaselineMs = Math.max(8, sorted[Math.floor(sorted.length / 2)]);
        if (this.cvBaselineMs <= 14 && this.computeRenderP95() < 17.5) {
          this.level = 'L0_ULTRA';
        }
      }
      this.lastEvalMs = nowMs;
      return this.getState();
    }

    this.cvEmaMs = this.cvEmaMs * 0.85 + cvMs * 0.15;
    const dtMs = this.lastEvalMs > 0 ? Math.max(0, nowMs - this.lastEvalMs) : 50;
    this.lastEvalMs = nowMs;

    const rCv = this.cvEmaMs / this.cvBaselineMs;
    const renderP95 = this.computeRenderP95();

    const severeHot = rCv > 1.55;
    const warmHot = rCv > 1.25 || renderP95 > 21.5;

    if (severeHot || warmHot) {
      this.hotDurationMs += dtMs;
      this.coolDurationMs = 0;
      if (this.hotDurationMs >= 9000) {
        if (severeHot) {
          this.level = 'L3_THERMAL_GUARD';
        } else {
          const idx = LEVEL_ORDER.indexOf(this.level);
          if (idx < LEVEL_ORDER.length - 1) {
            this.level = LEVEL_ORDER[idx + 1];
          }
        }
        this.hotDurationMs = 0;
      }
    } else if (rCv < 1.10 && renderP95 < 18.0) {
      this.coolDurationMs += dtMs;
      this.hotDurationMs = 0;
      if (this.coolDurationMs >= 30000) {
        const idx = LEVEL_ORDER.indexOf(this.level);
        if (idx > 0) {
          this.level = LEVEL_ORDER[idx - 1];
        }
        this.coolDurationMs = 0;
      }
    } else {
      this.hotDurationMs = Math.max(0, this.hotDurationMs - dtMs * 0.5);
      this.coolDurationMs = 0;
    }

    return this.getState();
  }

  public computeRenderP95(): number {
    if (this.renderCount === 0) return 16.6;
    if (this.renderDirtyFrames > 0) {
      const n = this.renderCount;
      for (let i = 0; i < n; i++) {
        this.renderSortScratch[i] = this.renderRing[i];
      }
      const view = this.renderSortScratch.subarray(0, n);
      view.sort();
      const idx = Math.min(n - 1, Math.floor(n * 0.95));
      this.cachedRenderP95 = view[idx];
      this.renderDirtyFrames = 0;
    }
    return this.cachedRenderP95;
  }

  public getState(): GovernorState {
    const cfg = LEVEL_CONFIGS[this.level];
    const rCv = this.cvBaselineMs ? this.cvEmaMs / this.cvBaselineMs : 1.0;
    return {
      level: this.level,
      targetCvHz: cfg.targetCvHz,
      enablePose: cfg.enablePose,
      dprScale: cfg.dprScale,
      cvDriftRatio: rCv,
      renderP95Ms: this.cachedRenderP95,
    };
  }
}
