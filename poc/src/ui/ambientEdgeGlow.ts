import type { HitZone } from '../cv/types';

export type EdgeGlowChannel = 'head' | 'body' | 'cover' | 'miss';

const ALL_GLOW_CLASSES = ['glow--head', 'glow--body', 'glow--cover', 'glow--miss'] as const;

/**
 * Pure deterministic mapping from CV HitZone + Z-MIF bystander state to perimeter light channel:
 *  - HEAD (non-bystander)         -> 'head'  (Incandescent Flame Orange)
 *  - TORSO / LIMB (non-bystander) -> 'body'  (Electric Ocean Blue / Cyan)
 *  - COVER_BLOCKED                -> 'cover' (Warm Muted Amber)
 *  - MISS or Z-MIF BYSTANDER      -> 'miss'  (Ultra-subtle Deep Midnight Blue)
 */
export function resolveEdgeGlowChannel(hitZone: HitZone, isBystander = false): EdgeGlowChannel {
  if (isBystander) return 'miss';
  if (hitZone === 'HEAD') return 'head';
  if (hitZone === 'TORSO' || hitZone === 'LIMB') return 'body';
  if (hitZone === 'COVER_BLOCKED') return 'cover';
  return 'miss';
}

export interface EdgeGlowElements {
  root: HTMLElement | null;
}

/**
 * Ultra-Lightweight GPU-Composited Ambient Perimeter Edge Glow Controller.
 *
 * Mobile Stability & 60 FPS Guarantees:
 *  - Uses ONE single perimeter container of 4 thin edge bars (< 2 MB GPU VRAM on 3x iPhone Retina),
 *    avoiding iOS Safari JetSam OOM crashes caused by multiple fullscreen `will-change` textures.
 *  - Pure GPU opacity + transform transitions (zero layout reflow at 60 Hz).
 *  - State-diffed at 60 Hz: performs ZERO DOM writes when aim channel is unchanged.
 */
export class AmbientEdgeGlowController {
  private readonly rootEl: HTMLElement | null;
  private enabled = false;
  private liveAimChannel: EdgeGlowChannel = 'miss';
  private displayedChannel: EdgeGlowChannel = 'miss';
  private pulsing = false;
  private pulseClearTimer = 0;

  constructor(elements?: EdgeGlowElements) {
    this.rootEl = elements ? elements.root : document.getElementById('ambient-edge-glow');
  }

  public setEnabled(enabled: boolean): void {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    if (!enabled) {
      this.clearAll();
    } else if (this.rootEl) {
      this.rootEl.classList.add('is-active');
      this.applyChannelClass(this.liveAimChannel);
    }
  }

  /** Updates real-time aim edge glow (called at 60 Hz; zero DOM writes if unchanged). */
  public setAimState(hitZone: HitZone, isBystander = false): void {
    if (!this.enabled) return;
    const next = resolveEdgeGlowChannel(hitZone, isBystander);
    this.liveAimChannel = next;
    if (this.pulsing) return;
    this.applyChannelClass(next);
  }

  /** Triggers an intense compositor-only perimeter pulse on shot fire or host hit confirmation. */
  public triggerShotPulse(hitZone: HitZone, isBystander = false, durationMs?: number): void {
    if (!this.enabled || !this.rootEl) return;
    const channel = resolveEdgeGlowChannel(hitZone, isBystander);
    const holdMs = durationMs ?? (channel === 'head' ? 230 : channel === 'body' ? 185 : 145);

    window.clearTimeout(this.pulseClearTimer);
    this.pulsing = true;
    this.applyChannelClass(channel);
    this.rootEl.classList.add('is-pulse');

    this.pulseClearTimer = window.setTimeout(() => {
      this.pulsing = false;
      this.rootEl?.classList.remove('is-pulse');
      if (this.enabled) {
        this.applyChannelClass(this.liveAimChannel);
      }
    }, holdMs);
  }

  public clearAll(): void {
    window.clearTimeout(this.pulseClearTimer);
    this.pulsing = false;
    this.liveAimChannel = 'miss';
    if (!this.rootEl) return;
    this.rootEl.classList.remove('is-active', 'is-pulse');
    this.applyChannelClass('miss');
  }

  private applyChannelClass(channel: EdgeGlowChannel): void {
    if (!this.rootEl || channel === this.displayedChannel) return;
    this.rootEl.classList.remove(...ALL_GLOW_CLASSES);
    this.rootEl.classList.add(`glow--${channel}`);
    this.displayedChannel = channel;
  }
}
