import type { HitZone } from '../cv/types';

export type DamagePopKind = 'torso' | 'limb' | 'head';

export interface HitFeedbackOptions {
  damage: number;
  zone: HitZone;
  isElim?: boolean;
  /** Optional screen-space anchor override (defaults to viewport center / reticle). */
  screenX?: number;
  screenY?: number;
}

export interface DamagePopState {
  el: HTMLElement | null;
  numEl: HTMLElement | null;
  badgeEl: HTMLElement | null;
  active: boolean;
  kind: DamagePopKind;
  isElim: boolean;
  damage: number;
  age: number;
  duration: number;
  baseX: number;
  baseY: number;
  vx: number;
  vy: number;
  gravity: number;
  shakeAmp: number;
  currentX: number;
  currentY: number;
  currentScale: number;
  currentOpacity: number;
}

export interface HitFeedbackElements {
  layer: HTMLElement | null;
  hitMarker: HTMLElement | null;
  hitRing: HTMLElement | null;
  coverBadge: HTMLElement | null;
  elimBadge: HTMLElement | null;
}

/**
 * Pure deterministic visual classification for damage numbers & hitmarkers:
 *  - HEAD            -> 'head'  (Red crimson critical)
 *  - TORSO           -> 'torso' (Pure white normal hit)
 *  - LIMB            -> 'limb'  (Crisp cool-white compact normal hit)
 *  - MISS / COVER    -> null    (No damage popup)
 */
export function resolveDamagePopKind(zone: HitZone): DamagePopKind | null {
  if (zone === 'HEAD') return 'head';
  if (zone === 'TORSO') return 'torso';
  if (zone === 'LIMB') return 'limb';
  return null;
}

/**
 * Radial stagger table (xOffsetPx, yOffsetPx, launchVx, launchVy) so rapid consecutive
 * pistol shots fan out cleanly around the reticle and never overlap into an unreadable pile.
 */
const STAGGER_SLOTS: ReadonlyArray<readonly [number, number, number, number]> = [
  [18, -20, 22, -62],
  [-20, -22, -24, -64],
  [24, -12, 28, -54],
  [-24, -14, -28, -56],
  [10, -28, 12, -70],
  [-12, -28, -14, -68],
  [26, -24, 30, -64],
  [-26, -24, -30, -64],
];

const HEADSHOT_SVG =
  '<svg viewBox="0 0 18 18" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" aria-hidden="true">' +
  '<circle cx="9" cy="9" r="5.2" />' +
  '<line x1="9" y1="1.2" x2="9" y2="4.2" />' +
  '<line x1="9" y1="13.8" x2="9" y2="16.8" />' +
  '<line x1="1.2" y1="9" x2="4.2" y2="9" />' +
  '<line x1="13.8" y1="9" x2="16.8" y2="9" />' +
  '<circle cx="9" cy="9" r="1.4" fill="currentColor" stroke="none" />' +
  '</svg>';

/**
 * Commercial AAA Zero-GC Hit Feedback & Floating Damage Number Controller.
 *
 * Performance guarantees:
 *  - Pre-allocates a fixed pool of 10 DOM damage popup elements at construction.
 *  - Animates exclusively via GPU compositor `transform: translate3d(...) scale(...)` and `opacity`.
 *  - Zero forced layout reflow (`offsetWidth` is never read) and zero per-shot DOM creation/removal.
 *  - Early-exits `update(dtSec)` in O(1) when idle (0.000 ms CPU cost).
 */
export class HitFeedbackController {
  private readonly layerEl: HTMLElement | null;
  private readonly hitMarkerEl: HTMLElement | null;
  private readonly hitRingEl: HTMLElement | null;
  private readonly coverBadgeEl: HTMLElement | null;
  private readonly elimBadgeEl: HTMLElement | null;

  private readonly pool: DamagePopState[] = [];
  private readonly poolSize: number;
  private staggerCursor = 0;
  private activePopCount = 0;

  // Hitmarker & badge timers (driven cleanly by RAF `update(dtSec)`, zero setTimeout jitter)
  private markerTimer = 0;
  private markerDuration = 0.16;
  private markerIsHead = false;
  private markerIsElim = false;
  private markerIsOptimistic = false;

  private ringTimer = 0;
  private ringDuration = 0.2;
  private ringIsHead = false;

  private coverTimer = 0;
  private readonly coverDuration = 0.3;

  private elimTimer = 0;
  private readonly elimDuration = 0.62;

  private anchorX = typeof window !== 'undefined' ? window.innerWidth * 0.5 : 195;
  private anchorY = typeof window !== 'undefined' ? window.innerHeight * 0.5 : 422;

  constructor(elements?: HitFeedbackElements, poolSize = 10) {
    this.poolSize = Math.max(4, poolSize);
    if (elements) {
      this.layerEl = elements.layer;
      this.hitMarkerEl = elements.hitMarker;
      this.hitRingEl = elements.hitRing;
      this.coverBadgeEl = elements.coverBadge;
      this.elimBadgeEl = elements.elimBadge;
    } else if (typeof document !== 'undefined') {
      this.layerEl = document.getElementById('hit-feedback-layer');
      this.hitMarkerEl = document.getElementById('hit-marker');
      this.hitRingEl = document.getElementById('hit-ring');
      this.coverBadgeEl = document.getElementById('hit-cover-badge');
      this.elimBadgeEl = document.getElementById('hit-elim-badge');
    } else {
      this.layerEl = null;
      this.hitMarkerEl = null;
      this.hitRingEl = null;
      this.coverBadgeEl = null;
      this.elimBadgeEl = null;
    }

    this.initPool();
  }

  public setAnchor(screenX: number, screenY: number): void {
    this.anchorX = screenX;
    this.anchorY = screenY;
  }

  /** Triggers white (normal) or red (headshot) hitmarker + animated floating damage popup. */
  public triggerHit(opts: HitFeedbackOptions): void {
    const { zone, damage, isElim = false } = opts;

    if (zone === 'COVER_BLOCKED') {
      this.triggerCoverBlocked();
      return;
    }

    const kind = resolveDamagePopKind(zone);
    if (!kind) return;

    const isHead = kind === 'head';
    const x = opts.screenX ?? this.anchorX;
    const y = opts.screenY ?? this.anchorY;

    // 1. Reticle Hitmarker & Shockwave Ring (full authoritative confirmation upgrades any optimistic preview)
    this.markerIsHead = isHead;
    this.markerIsElim = isElim;
    this.markerIsOptimistic = false;
    this.markerDuration = isHead || isElim ? 0.24 : 0.16;
    this.markerTimer = this.markerDuration;
    this.applyHitMarkerClasses(true, isHead, isElim);

    this.ringIsHead = isHead || isElim;
    this.ringDuration = isHead || isElim ? 0.25 : 0.17;
    this.ringTimer = this.ringDuration;
    if (this.hitRingEl) {
      this.hitRingEl.classList.toggle('hit-ring--head', this.ringIsHead);
      this.hitRingEl.style.opacity = '1';
      this.hitRingEl.style.transform = 'translate(-50%, -50%) scale(0.35)';
    }

    if (isElim) {
      this.elimTimer = this.elimDuration;
      if (this.elimBadgeEl) {
        this.elimBadgeEl.style.opacity = '1';
        this.elimBadgeEl.style.transform = 'translate(-50%, 0) scale(1.18)';
      }
    }

    // 2. Pooled Floating Damage Number (only if damage > 0)
    if (damage > 0) {
      this.spawnDamagePopup(Math.round(damage), kind, isElim, x, y);
    }
  }

  /**
   * Sub-16ms optimistic local micro-prediction flash (opacity 0.55) when firing on a live locked target.
   * Upgraded seamlessly to full hitmarker + damage popup once Host's PKT_HIT_CONFIRM arrives (~15-40 ms).
   */
  public triggerOptimisticHit(zone: HitZone): void {
    const kind = resolveDamagePopKind(zone);
    if (!kind) return;
    const isHead = kind === 'head';
    this.markerIsHead = isHead;
    this.markerIsElim = false;
    this.markerIsOptimistic = true;
    this.markerDuration = 0.095;
    this.markerTimer = this.markerDuration;
    this.applyHitMarkerClasses(true, isHead, false);
    if (this.hitMarkerEl) {
      this.hitMarkerEl.style.opacity = '0.55';
      this.hitMarkerEl.style.transform = `scale(${isHead ? '1.14' : '1.04'}) rotate(45deg)`;
    }
  }

  /** Cancels an unconfirmed optimistic flash if the Host rejects the shot (e.g. spawn shield or cover). */
  public cancelOptimisticHit(): void {
    if (!this.markerIsOptimistic) return;
    this.markerIsOptimistic = false;
    this.markerTimer = 0;
    if (this.hitMarkerEl) {
      this.applyHitMarkerClasses(false, false, false);
      this.hitMarkerEl.style.opacity = '0';
      this.hitMarkerEl.style.transform = 'scale(0.65) rotate(45deg)';
    }
  }

  /** Shows a muted amber cover-deflect indicator beside the reticle (zero damage number). */
  public triggerCoverBlocked(): void {
    this.cancelOptimisticHit();
    this.coverTimer = this.coverDuration;
    if (this.coverBadgeEl) {
      this.coverBadgeEl.style.opacity = '1';
      this.coverBadgeEl.style.transform = 'translate(-50%, -50%) scale(1.08)';
    }
  }

  /** Advances all active damage popups, hitmarker decay, and shockwave rings (Zero-GC, 60 Hz). */
  public update(dtSec: number): void {
    const dt = Math.min(0.05, Math.max(0.001, dtSec));

    // Fast O(1) idle exit
    if (
      this.activePopCount === 0 &&
      this.markerTimer <= 0 &&
      this.ringTimer <= 0 &&
      this.coverTimer <= 0 &&
      this.elimTimer <= 0
    ) {
      return;
    }

    // 1. Reticle Hitmarker animation (crisp punch-out -> settle -> fade)
    if (this.markerTimer > 0) {
      this.markerTimer = Math.max(0, this.markerTimer - dt);
      if (this.hitMarkerEl) {
        const p = 1 - this.markerTimer / this.markerDuration;
        if (this.markerTimer <= 0) {
          this.markerIsOptimistic = false;
          this.applyHitMarkerClasses(false, false, false);
          this.hitMarkerEl.style.opacity = '0';
          this.hitMarkerEl.style.transform = 'scale(0.65) rotate(45deg)';
        } else {
          const peakScale = this.markerIsOptimistic
            ? this.markerIsHead
              ? 1.18
              : 1.06
            : this.markerIsHead
              ? 1.46
              : this.markerIsElim
                ? 1.42
                : 1.24;
          const settleScale = this.markerIsHead ? 1.12 : 1.0;
          const scale =
            p < 0.22
              ? 0.72 + (peakScale - 0.72) * (p / 0.22)
              : peakScale + (settleScale - peakScale) * Math.min(1, (p - 0.22) / 0.45);
          const baseAlpha = this.markerIsOptimistic ? 0.55 : 1.0;
          const alpha = (p < 0.58 ? 1 : Math.max(0, 1 - (p - 0.58) / 0.42)) * baseAlpha;
          this.hitMarkerEl.style.opacity = alpha.toFixed(3);
          this.hitMarkerEl.style.transform = `scale(${scale.toFixed(3)}) rotate(45deg)`;
        }
      }
    }

    // 2. Reticle Shockwave Ring
    if (this.ringTimer > 0) {
      this.ringTimer = Math.max(0, this.ringTimer - dt);
      if (this.hitRingEl) {
        const p = 1 - this.ringTimer / this.ringDuration;
        if (this.ringTimer <= 0) {
          this.hitRingEl.style.opacity = '0';
        } else {
          const easeOut = 1 - (1 - p) * (1 - p);
          const maxScale = this.ringIsHead ? 1.85 : 1.38;
          const scale = 0.35 + (maxScale - 0.35) * easeOut;
          const alpha = Math.max(0, (1 - p) * (this.ringIsHead ? 0.95 : 0.72));
          this.hitRingEl.style.opacity = alpha.toFixed(3);
          this.hitRingEl.style.transform = `translate(-50%, -50%) scale(${scale.toFixed(3)})`;
        }
      }
    }

    // 3. Cover Blocked micro-badge (deflect horizontal shake)
    if (this.coverTimer > 0) {
      this.coverTimer = Math.max(0, this.coverTimer - dt);
      if (this.coverBadgeEl) {
        const p = 1 - this.coverTimer / this.coverDuration;
        if (this.coverTimer <= 0) {
          this.coverBadgeEl.style.opacity = '0';
        } else {
          const shakeX = Math.sin(p * Math.PI * 5) * (1 - p) * 6;
          const alpha = p < 0.6 ? 1 : Math.max(0, 1 - (p - 0.6) / 0.4);
          this.coverBadgeEl.style.opacity = alpha.toFixed(3);
          this.coverBadgeEl.style.transform = `translate3d(calc(-50% + ${shakeX.toFixed(1)}px), -50%, 0) scale(${(1.06 - p * 0.1).toFixed(3)})`;
        }
      }
    }

    // 4. Elimination (KO) micro-badge
    if (this.elimTimer > 0) {
      this.elimTimer = Math.max(0, this.elimTimer - dt);
      if (this.elimBadgeEl) {
        const p = 1 - this.elimTimer / this.elimDuration;
        if (this.elimTimer <= 0) {
          this.elimBadgeEl.style.opacity = '0';
        } else {
          const scale = p < 0.16 ? 0.65 + (p / 0.16) * 0.58 : 1.23 - Math.min(1, (p - 0.16) / 0.25) * 0.23;
          const riseY = -p * 12;
          const alpha = p < 0.65 ? 1 : Math.max(0, 1 - (p - 0.65) / 0.35);
          this.elimBadgeEl.style.opacity = alpha.toFixed(3);
          this.elimBadgeEl.style.transform = `translate3d(-50%, ${riseY.toFixed(1)}px, 0) scale(${scale.toFixed(3)})`;
        }
      }
    }

    // 5. Floating Damage Number Pool (ballistic arc + elastic punch + headshot shake)
    for (let i = 0; i < this.pool.length; i++) {
      const pop = this.pool[i];
      if (!pop.active) continue;

      pop.age += dt;
      if (pop.age >= pop.duration) {
        pop.active = false;
        pop.currentOpacity = 0;
        this.activePopCount = Math.max(0, this.activePopCount - 1);
        if (pop.el) {
          pop.el.style.opacity = '0';
        }
        continue;
      }

      const t = pop.age;
      const norm = t / pop.duration;

      // Ballistic upward float with gentle gravity deceleration
      const drag = 1 - Math.exp(-t * 3.8);
      const dx = pop.vx * (t * 0.65 + drag * 0.14);
      const dy = pop.vy * t + 0.5 * pop.gravity * t * t;

      // Micro horizontal shake on headshot impact (first 90 ms)
      const shakeX =
        pop.shakeAmp > 0 && t < 0.095
          ? Math.sin(t * 95) * pop.shakeAmp * (1 - t / 0.095)
          : 0;

      // Elastic scale overshoot: fast explosive punch-in -> hang-time -> crisp settle
      const isHead = pop.kind === 'head';
      const peakScale = isHead ? 1.54 : pop.kind === 'limb' ? 1.14 : 1.26;
      const baseScale = isHead ? 1.12 : pop.kind === 'limb' ? 0.9 : 1.0;
      let scale: number;
      if (t < 0.065) {
        const u = t / 0.065;
        scale = 0.42 + (peakScale - 0.42) * (1 - (1 - u) * (1 - u));
      } else if (t < 0.175) {
        const u = (t - 0.065) / 0.11;
        scale = peakScale + (baseScale - peakScale) * u;
      } else {
        scale = baseScale;
      }

      // Crisp visibility hang-time (74% full opacity), smooth fade in last 26%
      const opacity = norm < 0.74 ? 1 : Math.max(0, 1 - (norm - 0.74) / 0.26);

      pop.currentX = pop.baseX + dx + shakeX;
      pop.currentY = pop.baseY + dy;
      pop.currentScale = scale;
      pop.currentOpacity = opacity;

      if (pop.el) {
        pop.el.style.opacity = opacity.toFixed(3);
        pop.el.style.transform = `translate3d(${pop.currentX.toFixed(1)}px, ${pop.currentY.toFixed(1)}px, 0) translate(-50%, -50%) scale(${scale.toFixed(3)})`;
      }
    }
  }

  public clear(): void {
    this.activePopCount = 0;
    this.markerTimer = 0;
    this.ringTimer = 0;
    this.coverTimer = 0;
    this.elimTimer = 0;

    for (const pop of this.pool) {
      pop.active = false;
      pop.currentOpacity = 0;
      if (pop.el) pop.el.style.opacity = '0';
    }
    if (this.hitMarkerEl) {
      this.applyHitMarkerClasses(false, false, false);
      this.hitMarkerEl.style.opacity = '0';
    }
    if (this.hitRingEl) this.hitRingEl.style.opacity = '0';
    if (this.coverBadgeEl) this.coverBadgeEl.style.opacity = '0';
    if (this.elimBadgeEl) this.elimBadgeEl.style.opacity = '0';
  }

  /** Diagnostics / unit-test inspection helper (returns shallow snapshot of active popups). */
  public getActivePopups(): ReadonlyArray<{
    damage: number;
    kind: DamagePopKind;
    isElim: boolean;
    x: number;
    y: number;
    scale: number;
    opacity: number;
  }> {
    const out: Array<{
      damage: number;
      kind: DamagePopKind;
      isElim: boolean;
      x: number;
      y: number;
      scale: number;
      opacity: number;
    }> = [];
    for (const p of this.pool) {
      if (p.active) {
        out.push({
          damage: p.damage,
          kind: p.kind,
          isElim: p.isElim,
          x: p.currentX,
          y: p.currentY,
          scale: p.currentScale,
          opacity: p.currentOpacity,
        });
      }
    }
    return out;
  }

  public getPoolSize(): number {
    return this.pool.length;
  }

  private initPool(): void {
    const doc = typeof document !== 'undefined' ? document : null;
    for (let i = 0; i < this.poolSize; i++) {
      let el: HTMLElement | null = null;
      let numEl: HTMLElement | null = null;
      let badgeEl: HTMLElement | null = null;

      if (doc && this.layerEl) {
        el = doc.createElement('div');
        el.className = 'dmg-pop dmg-pop--torso';
        el.style.opacity = '0';

        badgeEl = doc.createElement('span');
        badgeEl.className = 'dmg-pop-badge';
        badgeEl.innerHTML = HEADSHOT_SVG;

        numEl = doc.createElement('span');
        numEl.className = 'dmg-pop-num';

        el.appendChild(badgeEl);
        el.appendChild(numEl);
        this.layerEl.appendChild(el);
      }

      this.pool.push({
        el,
        numEl,
        badgeEl,
        active: false,
        kind: 'torso',
        isElim: false,
        damage: 0,
        age: 0,
        duration: 0.56,
        baseX: 0,
        baseY: 0,
        vx: 0,
        vy: 0,
        gravity: 165,
        shakeAmp: 0,
        currentX: 0,
        currentY: 0,
        currentScale: 1,
        currentOpacity: 0,
      });
    }
  }

  private spawnDamagePopup(
    damage: number,
    kind: DamagePopKind,
    isElim: boolean,
    anchorX: number,
    anchorY: number,
  ): void {
    // Pick free slot or recycle the oldest active slot (strict Zero-GC fixed pool)
    let slot = this.pool[0];
    let foundFree = false;
    let maxAge = -1;
    for (let i = 0; i < this.pool.length; i++) {
      const candidate = this.pool[i];
      if (!candidate.active) {
        slot = candidate;
        foundFree = true;
        break;
      }
      if (candidate.age > maxAge) {
        maxAge = candidate.age;
        slot = candidate;
      }
    }

    if (!foundFree) {
      // Reusing an already active slot -> activePopCount unchanged
    } else {
      this.activePopCount++;
    }

    const stagger = STAGGER_SLOTS[this.staggerCursor % STAGGER_SLOTS.length];
    this.staggerCursor = (this.staggerCursor + 1) & 0xffff;

    const isHead = kind === 'head';
    slot.active = true;
    slot.kind = kind;
    slot.isElim = isElim;
    slot.damage = damage;
    slot.age = 0;
    slot.duration = isHead ? 0.84 : kind === 'limb' ? 0.72 : 0.78;
    // Headshots pop slightly higher and straighter above the crosshair for immediate critical legibility
    slot.baseX = anchorX + (isHead ? stagger[0] * 0.55 : stagger[0]);
    slot.baseY = anchorY + (isHead ? stagger[1] - 12 : stagger[1]);
    slot.vx = isHead ? stagger[2] * 0.45 : stagger[2];
    slot.vy = isHead ? -76 : stagger[3];
    slot.gravity = isHead ? 88 : 110;
    slot.shakeAmp = isHead ? 5.5 : 0;
    slot.currentX = slot.baseX;
    slot.currentY = slot.baseY;
    slot.currentScale = 0.48;
    slot.currentOpacity = 1;

    if (slot.el && slot.numEl && slot.badgeEl) {
      slot.el.className = `dmg-pop dmg-pop--${kind}${isElim ? ' dmg-pop--elim' : ''}`;
      slot.numEl.textContent = `-${damage}`;
      slot.badgeEl.style.display = isHead ? 'inline-flex' : 'none';
      slot.el.style.opacity = '1';
      slot.el.style.transform = `translate3d(${slot.baseX.toFixed(1)}px, ${slot.baseY.toFixed(1)}px, 0) translate(-50%, -50%) scale(0.48)`;
    }
  }

  private applyHitMarkerClasses(active: boolean, isHead: boolean, isElim: boolean): void {
    if (!this.hitMarkerEl) return;
    this.hitMarkerEl.classList.toggle('active', active);
    this.hitMarkerEl.classList.toggle('active--head', active && isHead);
    this.hitMarkerEl.classList.toggle('active--elim', active && isElim);
  }
}
