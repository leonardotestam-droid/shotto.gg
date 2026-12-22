import { applyHomography, computeGyroHomographyFromAngles, estimateVerticalFovDeg } from '../cv/homography';
import { analyzeMaskOcclusion, extractMaskAnatomyProfile } from '../cv/trackerAndHitEngine';
import type { TrackedTarget } from '../cv/types';
import type { ZmifAssignment } from '../zmif/zmifEngine';

export interface XrayTelemetrySnapshot {
  cvHz: number;
  cvMs: number;
  provider: string;
  inputSize: number;
  rttMs: number;
  icePath: string;
  zmifSummary: string;
  lastShotSummary: string;
  soloMode: boolean;
  imuActive?: boolean;
}

export interface XrayRenderContext {
  targets: TrackedTarget[];
  assignments: Map<number, ZmifAssignment>;
  cvRect: { x: number; y: number; w: number; h: number };
  aspect: number;
  nowMs: number;
  getGyroDelta: (fromTsMs: number, toTsMs: number) => [number, number, number];
  telemetry: XrayTelemetrySnapshot;
}

/**
 * Opt-in X-Ray Field Diagnostic HUD (0.00 ms CPU/GPU cost when disabled!).
 *
 * Activated strictly via `?debug=1` or 5 rapid taps on the top center scoreboard:
 *  - Draws real-time gyro-warped person silhouette contours (Cyan exposed body)
 *  - Draws contour-derived HEAD circle (Flame Orange) & neck boundary
 *  - Draws active Physical Cover cut lines & shadow zones (Amber dashed)
 *  - Displays compact top-left field telemetry pill:
 *      `CV: 14 Hz (72 ms) | wasm-worker | RTT: 14 ms (LAN) | Z-MIF: P2 94% | Ultimo colpo: ...`
 */
export class XrayDebugOverlay {
  private readonly canvas: HTMLCanvasElement | null;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly pillEl: HTMLElement | null;
  private enabled = false;
  private lastPillUpdateMs = 0;

  constructor(
    canvasEl?: HTMLCanvasElement | null,
    pillEl?: HTMLElement | null,
  ) {
    this.canvas =
      canvasEl !== undefined
        ? canvasEl
        : (document.getElementById('xray-debug-canvas') as HTMLCanvasElement | null);
    this.ctx = this.canvas?.getContext('2d') ?? null;
    this.pillEl =
      pillEl !== undefined ? pillEl : document.getElementById('xray-telemetry-pill');
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  public setEnabled(next: boolean): void {
    if (this.enabled === next) return;
    this.enabled = next;
    this.canvas?.classList.toggle('hidden', !next);
    this.pillEl?.classList.toggle('hidden', !next);
    if (next) {
      this.resize();
    } else if (this.ctx && this.canvas) {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  public toggle(): boolean {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  public resize(): void {
    if (!this.canvas || !this.enabled) return;
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  public render(rc: XrayRenderContext): void {
    if (!this.enabled) return;

    // 1. Update compact telemetry pill at ~8 Hz (avoids string churn at 60 Hz)
    if (this.pillEl && rc.nowMs - this.lastPillUpdateMs >= 120) {
      this.lastPillUpdateMs = rc.nowMs;
      const t = rc.telemetry;
      const shortProvider =
        t.provider === 'wasm-worker'
          ? 'wasm'
          : t.provider === 'webgpu-zero-copy'
            ? 'webgpu'
            : t.provider === 'uninitialized'
              ? 'idle'
              : t.provider;
      const shortIce = t.icePath
        .replace('_HOST', '')
        .replace('_SRFLX', '')
        .replace('_RELAY', '')
        .replace('CONNECTING', 'WAIT');
      const netTxt = t.soloMode ? 'SOLO' : `RTT: ${Math.round(t.rttMs)} ms (${shortIce})`;
      const imuTxt = t.imuActive === false ? 'NO-IMU' : 'IMU';
      this.pillEl.textContent =
        `CV: ${t.cvHz.toFixed(0)} Hz (${Math.round(t.cvMs)} ms) · ${shortProvider} ${t.inputSize} · ${imuTxt} · ${netTxt}\nZ-MIF: ${t.zmifSummary} · Ultimo: ${t.lastShotSummary}`;
    }

    if (!this.ctx || !this.canvas) return;
    this.resize();

    const ctx = this.ctx;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    ctx.clearRect(0, 0, cw, ch);

    const { cvRect, aspect, nowMs, getGyroDelta } = rc;
    const fovDeg = estimateVerticalFovDeg(aspect);

    for (const target of rc.targets) {
      if (target.missedFrames > 0) continue;
      const refTs = target.captureTsMs ?? target.lastCvTimestampMs;
      const dtSec = Math.min(0.22, Math.max(0, (nowMs - refTs) / 1000));
      const [dP, dY, dR] = getGyroDelta(refTs, nowMs);
      const H = computeGyroHomographyFromAngles(aspect, dP, dY, dR, fovDeg);
      const dx = target.velTrue[0] * dtSec;
      const dy = target.velTrue[1] * dtSec;

      const toScreen = (u: number, v: number): [number, number] => {
        const [wu, wv] = applyHomography(H, u + dx, v + dy);
        return [cvRect.x + wu * cvRect.w, cvRect.y + wv * cvRect.h];
      };

      const assign = rc.assignments.get(target.trackId);
      const isBystander = assign?.status === 'BYSTANDER';
      const bodyStroke = isBystander ? 'rgba(148, 163, 184, 0.72)' : 'rgba(26, 200, 237, 0.92)';
      const bodyFill = isBystander ? 'rgba(148, 163, 184, 0.14)' : 'rgba(26, 200, 237, 0.16)';

      // 1. Draw gyro-warped silhouette contour directly from mask rows (fast polygon!)
      const mask = target.mask;
      const mw = mask.width;
      const mh = mask.height;
      const x0 = Math.max(0, Math.floor(target.bbox.x * mw));
      const x1 = Math.min(mw - 1, Math.ceil((target.bbox.x + target.bbox.w) * mw));
      const y0 = Math.max(0, Math.floor(target.bbox.y * mh));
      const y1 = Math.min(mh - 1, Math.ceil((target.bbox.y + target.bbox.h) * mh));
      const rowStep = Math.max(1, Math.floor((y1 - y0) / 36));

      const leftPts: Array<[number, number]> = [];
      const rightPts: Array<[number, number]> = [];

      for (let my = y0; my <= y1; my += rowStep) {
        const rowOff = my * mw;
        let l = -1;
        let r = -1;
        for (let mx = x0; mx <= x1; mx++) {
          if (mask.data[rowOff + mx] >= 0.48) {
            if (l < 0) l = mx;
            r = mx;
          }
        }
        if (l >= 0) {
          const v = (my + 0.5) / mh;
          leftPts.push(toScreen((l + 0.5) / mw, v));
          rightPts.push(toScreen((r + 0.5) / mw, v));
        }
      }

      if (leftPts.length >= 2) {
        ctx.beginPath();
        ctx.moveTo(leftPts[0][0], leftPts[0][1]);
        for (let i = 1; i < leftPts.length; i++) {
          ctx.lineTo(leftPts[i][0], leftPts[i][1]);
        }
        for (let i = rightPts.length - 1; i >= 0; i--) {
          ctx.lineTo(rightPts[i][0], rightPts[i][1]);
        }
        ctx.closePath();
        ctx.fillStyle = bodyFill;
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = bodyStroke;
        ctx.stroke();
      }

      // 2. Draw computed HEAD zone circle (Flame Orange)
      const anatomy =
        target.anatomyProfile ??
        extractMaskAnatomyProfile(mask, target.bbox, target.isPartiallyOccluded);
      const [hx, hy] = toScreen(anatomy.headCx, anatomy.headCy);
      const [hrEdgeX] = toScreen(anatomy.headCx + anatomy.headRadiusU, anatomy.headCy);
      const [, hrEdgeY] = toScreen(anatomy.headCx, anatomy.headCy + anatomy.headRadiusV);
      const rx = Math.max(6, Math.abs(hrEdgeX - hx));
      const ry = Math.max(6, Math.abs(hrEdgeY - hy));

      ctx.beginPath();
      ctx.ellipse(hx, hy, rx, ry, 0, 0, Math.PI * 2);
      ctx.strokeStyle = '#ff6b1a';
      ctx.lineWidth = 2;
      ctx.stroke();

      // 3. Draw active Physical Cover cut lines & shadow regions (Amber)
      const occl =
        target.occlusionProfile ??
        analyzeMaskOcclusion(mask, target.bbox, target.keypoints, target.isPartiallyOccluded);

      ctx.save();
      ctx.strokeStyle = '#f59e0b';
      ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);

      if (occl.hasBottomCover && occl.bottomCutV !== null) {
        const [bx0, by0] = toScreen(occl.bottomSpanMinU, occl.bottomCutV);
        const [bx1, by1] = toScreen(occl.bottomSpanMaxU, occl.bottomCutV);
        const [, bBot] = toScreen(occl.bottomSpanMinU, occl.bottomShadowMaxV);
        ctx.fillRect(Math.min(bx0, bx1), Math.min(by0, by1), Math.abs(bx1 - bx0), Math.max(4, bBot - by0));
        ctx.beginPath();
        ctx.moveTo(bx0, by0);
        ctx.lineTo(bx1, by1);
        ctx.stroke();
      }

      if (occl.hasLeftCover && occl.leftCutU !== null) {
        const [lx, ly0] = toScreen(occl.leftCutU, occl.lateralSpanMinV);
        const [, ly1] = toScreen(occl.leftCutU, occl.lateralSpanMaxV);
        const [lOut] = toScreen(occl.leftCutU - occl.lateralShadowWidthU, occl.lateralSpanMinV);
        ctx.fillRect(Math.min(lOut, lx), ly0, Math.abs(lx - lOut), Math.max(4, ly1 - ly0));
        ctx.beginPath();
        ctx.moveTo(lx, ly0);
        ctx.lineTo(lx, ly1);
        ctx.stroke();
      }

      if (occl.hasRightCover && occl.rightCutU !== null) {
        const [rxCut, ry0] = toScreen(occl.rightCutU, occl.lateralSpanMinV);
        const [, ry1] = toScreen(occl.rightCutU, occl.lateralSpanMaxV);
        const [rOut] = toScreen(occl.rightCutU + occl.lateralShadowWidthU, occl.lateralSpanMinV);
        ctx.fillRect(Math.min(rxCut, rOut), ry0, Math.abs(rOut - rxCut), Math.max(4, ry1 - ry0));
        ctx.beginPath();
        ctx.moveTo(rxCut, ry0);
        ctx.lineTo(rxCut, ry1);
        ctx.stroke();
      }
      ctx.restore();

      // 4. Compact track tag above head
      const tag = assign
        ? `T${target.trackId} ${assign.assignedPeerId !== null ? `P${assign.assignedPeerId}` : assign.status} ${Math.round(assign.posterior * 100)}% • ${target.estDistanceM.toFixed(1)}m`
        : `T${target.trackId} • ${target.estDistanceM.toFixed(1)}m`;
      ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = 'rgba(6, 10, 18, 0.78)';
      const tw = ctx.measureText(tag).width + 10;
      ctx.fillRect(hx - tw * 0.5, hy - ry - 20, tw, 16);
      ctx.fillStyle = isBystander ? '#94a3b8' : '#d6f6ff';
      ctx.fillText(tag, hx - tw * 0.5 + 5, hy - ry - 8);
    }
  }
}
