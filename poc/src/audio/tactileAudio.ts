import type { HitZone } from '../cv/types';

export type LoadoutType = 'rifle' | 'pistol' | 'hands';

/**
 * Procedural WebAudio SFX + Cross-Platform Tactile Feedback.
 * Uses Android `navigator.vibrate` where supported AND synthesizes a 65 Hz sub-bass tactile impulse
 * on iOS Safari (where Apple blocks the Vibration API).
 */
export class TactileAudioEngine {
  private ctx: AudioContext | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private muted = false;

  public unlock(): void {
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (AudioCtx) {
        this.ctx = new AudioCtx();
        this.noiseBuffer = this.createNoiseBuffer(this.ctx);
      }
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
  }

  public setMuted(m: boolean): void {
    this.muted = m;
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public playFire(loadout: LoadoutType): void {
    this.vibrate(loadout === 'rifle' ? [20] : loadout === 'pistol' ? [12] : [8]);
    if (this.muted) return;
    this.unlock();
    if (!this.ctx || !this.noiseBuffer) return;

    const now = this.ctx.currentTime;

    if (loadout === 'hands') {
      // Crisp air-whoosh swipe
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const filter = this.ctx.createBiquadFilter();
      filter.type = 'bandpass';
      filter.frequency.setValueAtTime(620, now);
      filter.frequency.exponentialRampToValueAtTime(180, now + 0.14);
      filter.Q.value = 2.0;

      const gain = this.ctx.createGain();
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.24, now + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.15);

      src.connect(filter).connect(gain).connect(this.ctx.destination);
      src.start(now);
      src.stop(now + 0.16);
      return;
    }

    if (loadout === 'pistol') {
      // AAA 9mm Tactical Pistol: crisp chest sub-bass + sharp supersonic crack + mechanical slide clack
      // 1. Tactile sub-bass impulse (145 Hz -> 52 Hz, physically felt in hand on iPhone!)
      const subOsc = this.ctx.createOscillator();
      const subGain = this.ctx.createGain();
      subOsc.type = 'sine';
      subOsc.frequency.setValueAtTime(148, now);
      subOsc.frequency.exponentialRampToValueAtTime(52, now + 0.075);
      subGain.gain.setValueAtTime(0.48, now);
      subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.095);
      subOsc.connect(subGain).connect(this.ctx.destination);
      subOsc.start(now);
      subOsc.stop(now + 0.105);

      // 2. High-velocity 9mm muzzle crack (bandpass transient)
      const crack = this.ctx.createBufferSource();
      crack.buffer = this.noiseBuffer;
      const bp = this.ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2450, now);
      bp.frequency.exponentialRampToValueAtTime(480, now + 0.085);
      bp.Q.value = 0.72;
      const cGain = this.ctx.createGain();
      cGain.gain.setValueAtTime(0.44, now);
      cGain.gain.exponentialRampToValueAtTime(0.001, now + 0.092);
      crack.connect(bp).connect(cGain).connect(this.ctx.destination);
      crack.start(now);
      crack.stop(now + 0.1);

      // 3. Sharp high-frequency muzzle snap + steel slide cycling clack
      const snap = this.ctx.createBufferSource();
      snap.buffer = this.noiseBuffer;
      const hp = this.ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.setValueAtTime(3400, now);
      const sGain = this.ctx.createGain();
      sGain.gain.setValueAtTime(0.24, now);
      sGain.gain.exponentialRampToValueAtTime(0.001, now + 0.032);
      snap.connect(hp).connect(sGain).connect(this.ctx.destination);
      snap.start(now);
      snap.stop(now + 0.036);

      const slideOsc = this.ctx.createOscillator();
      const slideGain = this.ctx.createGain();
      slideOsc.type = 'triangle';
      slideOsc.frequency.setValueAtTime(3600, now + 0.018);
      slideOsc.frequency.exponentialRampToValueAtTime(1450, now + 0.044);
      slideGain.gain.setValueAtTime(0.001, now);
      slideGain.gain.setValueAtTime(0.11, now + 0.018);
      slideGain.gain.exponentialRampToValueAtTime(0.001, now + 0.048);
      slideOsc.connect(slideGain).connect(this.ctx.destination);
      slideOsc.start(now + 0.018);
      slideOsc.stop(now + 0.052);
      return;
    }

    // 1. Sub-bass tactile speaker thump (65-95 Hz -> felt physically in hand on iPhone!)
    const subOsc = this.ctx.createOscillator();
    const subGain = this.ctx.createGain();
    subOsc.type = 'sine';
    const startHz = 128;
    const endHz = 48;
    subOsc.frequency.setValueAtTime(startHz, now);
    subOsc.frequency.exponentialRampToValueAtTime(endHz, now + 0.09);

    subGain.gain.setValueAtTime(0.55, now);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);
    subOsc.connect(subGain).connect(this.ctx.destination);
    subOsc.start(now);
    subOsc.stop(now + 0.14);

    // 2. High-energy ballistic transient crack
    const noise = this.ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1650, now);
    bp.frequency.exponentialRampToValueAtTime(420, now + 0.11);
    bp.Q.value = 0.85;

    const nGain = this.ctx.createGain();
    nGain.gain.setValueAtTime(0.42, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.12);
    noise.connect(bp).connect(nGain).connect(this.ctx.destination);
    noise.start(now);
    noise.stop(now + 0.13);
  }

  public playHitFeedback(zone: HitZone, isElim = false): void {
    if (isElim) this.vibrate([36, 16, 65]);
    else if (zone === 'HEAD') this.vibrate([30, 14, 46]);
    else if (zone === 'TORSO' || zone === 'LIMB') this.vibrate([18]);
    else if (zone === 'COVER_BLOCKED') this.vibrate([10]);

    if (this.muted) return;
    this.unlock();
    if (!this.ctx) return;

    const now = this.ctx.currentTime + 0.012;

    if (zone === 'HEAD') {
      // Iconic AAA Headshot "dink + metallic crunch"
      if (this.noiseBuffer) {
        const crunch = this.ctx.createBufferSource();
        crunch.buffer = this.noiseBuffer;
        const bp = this.ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.setValueAtTime(3400, now);
        bp.Q.value = 1.6;
        const cGain = this.ctx.createGain();
        cGain.gain.setValueAtTime(0.28, now);
        cGain.gain.exponentialRampToValueAtTime(0.001, now + 0.042);
        crunch.connect(bp).connect(cGain).connect(this.ctx.destination);
        crunch.start(now);
        crunch.stop(now + 0.048);
      }

      for (const [freq, delay, vol, dur] of [
        [1661.22, 0, 0.28, 0.13],
        [2489.02, 0.024, 0.25, 0.16],
        [3322.44, 0.024, 0.13, 0.12],
      ] as const) {
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(freq, now + delay);
        gain.gain.setValueAtTime(vol, now + delay);
        gain.gain.exponentialRampToValueAtTime(0.001, now + delay + dur);
        osc.connect(gain).connect(this.ctx.destination);
        osc.start(now + delay);
        osc.stop(now + delay + dur + 0.01);
      }
    } else if (zone === 'TORSO' || zone === 'LIMB') {
      // Crisp competitive FPS normal hit "thwip-tick"
      if (this.noiseBuffer) {
        const tick = this.ctx.createBufferSource();
        tick.buffer = this.noiseBuffer;
        const hp = this.ctx.createBiquadFilter();
        hp.type = 'bandpass';
        hp.frequency.setValueAtTime(zone === 'TORSO' ? 2900 : 2300, now);
        hp.Q.value = 1.9;
        const tGain = this.ctx.createGain();
        tGain.gain.setValueAtTime(0.22, now);
        tGain.gain.exponentialRampToValueAtTime(0.001, now + 0.028);
        tick.connect(hp).connect(tGain).connect(this.ctx.destination);
        tick.start(now);
        tick.stop(now + 0.032);
      }

      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(zone === 'TORSO' ? 760 : 560, now);
      osc.frequency.exponentialRampToValueAtTime(220, now + 0.06);
      gain.gain.setValueAtTime(0.26, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.07);
      osc.connect(gain).connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + 0.075);
    } else if (zone === 'COVER_BLOCKED') {
      // Muffled cover knock
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(190, now);
      osc.frequency.exponentialRampToValueAtTime(75, now + 0.07);
      gain.gain.setValueAtTime(0.22, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.08);
      osc.connect(gain).connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + 0.09);
    }

    if (isElim && zone !== 'MISS' && zone !== 'COVER_BLOCKED') {
      // Satisfying KO confirmation sub-punch + crisp harmonic chime
      const koDelay = 0.055;
      const sub = this.ctx.createOscillator();
      const sGain = this.ctx.createGain();
      sub.type = 'sine';
      sub.frequency.setValueAtTime(115, now + koDelay);
      sub.frequency.exponentialRampToValueAtTime(46, now + koDelay + 0.16);
      sGain.gain.setValueAtTime(0.32, now + koDelay);
      sGain.gain.exponentialRampToValueAtTime(0.001, now + koDelay + 0.18);
      sub.connect(sGain).connect(this.ctx.destination);
      sub.start(now + koDelay);
      sub.stop(now + koDelay + 0.19);

      const chime = this.ctx.createOscillator();
      const chGain = this.ctx.createGain();
      chime.type = 'triangle';
      chime.frequency.setValueAtTime(1174.66, now + koDelay);
      chime.frequency.setValueAtTime(1760.0, now + koDelay + 0.045);
      chGain.gain.setValueAtTime(0.18, now + koDelay);
      chGain.gain.exponentialRampToValueAtTime(0.001, now + koDelay + 0.19);
      chime.connect(chGain).connect(this.ctx.destination);
      chime.start(now + koDelay);
      chime.stop(now + koDelay + 0.2);
    }
  }

  public playReload(): void {
    this.vibrate([12, 60, 18]);
    if (this.muted) return;
    this.unlock();
    if (!this.ctx) return;

    const now = this.ctx.currentTime;
    for (const [freq, delay] of [
      [420, 0.0],
      [290, 0.28],
      [880, 0.62],
    ] as const) {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(freq, now + delay);
      gain.gain.setValueAtTime(0.11, now + delay);
      gain.gain.exponentialRampToValueAtTime(0.001, now + delay + 0.045);
      osc.connect(gain).connect(this.ctx.destination);
      osc.start(now + delay);
      osc.stop(now + delay + 0.05);
    }
  }

  /**
   * Directional incoming hit SFX + heavy sub-bass speaker impulse (iOS tactile vibration compensation)
   * + Android vibration pattern `[40, 20, 60]` (or elimination burst).
   */
  public playDamageReceived(incomingAngleDeg = 0, isEliminated = false): void {
    this.vibrate(isEliminated ? [75, 30, 120] : [40, 20, 60]);
    if (this.muted) return;
    this.unlock();
    if (!this.ctx || !this.noiseBuffer) return;

    const now = this.ctx.currentTime;
    const panVal = Math.max(-1, Math.min(1, Math.sin((incomingAngleDeg * Math.PI) / 180)));
    let outputNode: AudioNode = this.ctx.destination;
    if (typeof this.ctx.createStereoPanner === 'function') {
      const panner = this.ctx.createStereoPanner();
      panner.pan.setValueAtTime(panVal, now);
      panner.connect(this.ctx.destination);
      outputNode = panner;
    }

    // Heavy 48-85 Hz tactile sub-bass thud
    const subOsc = this.ctx.createOscillator();
    const subGain = this.ctx.createGain();
    subOsc.type = 'sine';
    subOsc.frequency.setValueAtTime(isEliminated ? 95 : 84, now);
    subOsc.frequency.exponentialRampToValueAtTime(isEliminated ? 34 : 46, now + (isEliminated ? 0.32 : 0.16));
    subGain.gain.setValueAtTime(isEliminated ? 0.72 : 0.62, now);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + (isEliminated ? 0.36 : 0.19));
    subOsc.connect(subGain).connect(outputNode);
    subOsc.start(now);
    subOsc.stop(now + (isEliminated ? 0.38 : 0.21));

    // Short impact punch noise
    const noise = this.ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(920, now);
    lp.frequency.exponentialRampToValueAtTime(220, now + 0.12);
    const nGain = this.ctx.createGain();
    nGain.gain.setValueAtTime(0.35, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);
    noise.connect(lp).connect(nGain).connect(outputNode);
    noise.start(now);
    noise.stop(now + 0.14);

    if (isEliminated) {
      // Tactical power-down sweep
      const downOsc = this.ctx.createOscillator();
      const downGain = this.ctx.createGain();
      downOsc.type = 'sawtooth';
      downOsc.frequency.setValueAtTime(360, now + 0.06);
      downOsc.frequency.exponentialRampToValueAtTime(62, now + 0.45);
      downGain.gain.setValueAtTime(0.16, now + 0.06);
      downGain.gain.exponentialRampToValueAtTime(0.001, now + 0.48);
      downOsc.connect(downGain).connect(this.ctx.destination);
      downOsc.start(now + 0.06);
      downOsc.stop(now + 0.5);
    }
  }

  public playRespawnReady(): void {
    this.vibrate([15, 35, 25]);
    if (this.muted) return;
    this.unlock();
    if (!this.ctx) return;

    const now = this.ctx.currentTime;
    for (const [freq, delay] of [
      [523.25, 0],
      [659.25, 0.08],
      [1046.5, 0.17],
    ] as const) {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now + delay);
      gain.gain.setValueAtTime(0.18, now + delay);
      gain.gain.exponentialRampToValueAtTime(0.001, now + delay + 0.14);
      osc.connect(gain).connect(this.ctx.destination);
      osc.start(now + delay);
      osc.stop(now + delay + 0.16);
    }
  }

  public playBystanderBlocked(): void {
    this.vibrate([8, 25, 8]);
    if (this.muted) return;
    this.unlock();
    if (!this.ctx) return;

    const now = this.ctx.currentTime;
    for (const delay of [0, 0.06]) {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(280, now + delay);
      gain.gain.setValueAtTime(0.14, now + delay);
      gain.gain.exponentialRampToValueAtTime(0.001, now + delay + 0.045);
      osc.connect(gain).connect(this.ctx.destination);
      osc.start(now + delay);
      osc.stop(now + delay + 0.05);
    }
  }

  /** Distinct crystalline metallic deflect SFX when hitting an opponent's 1.2s spawn shield. */
  public playShieldDeflect(): void {
    this.vibrate([10, 18, 12]);
    if (this.muted) return;
    this.unlock();
    if (!this.ctx) return;

    const now = this.ctx.currentTime;
    for (const [f0, f1, delay, vol] of [
      [1320, 880, 0, 0.16],
      [1975, 1480, 0.018, 0.12],
    ] as const) {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(f0, now + delay);
      osc.frequency.exponentialRampToValueAtTime(f1, now + delay + 0.095);
      gain.gain.setValueAtTime(vol, now + delay);
      gain.gain.exponentialRampToValueAtTime(0.001, now + delay + 0.105);
      osc.connect(gain).connect(this.ctx.destination);
      osc.start(now + delay);
      osc.stop(now + delay + 0.11);
    }
  }

  /** Ultra-discreet 18 ms optical micro-tick on reticle transition into HEAD lock. */
  public playHeadLockTick(): void {
    if (this.muted || !this.ctx || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(1980, now);
    osc.frequency.exponentialRampToValueAtTime(2420, now + 0.016);
    gain.gain.setValueAtTime(0.032, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.02);
    osc.connect(gain).connect(this.ctx.destination);
    osc.start(now);
    osc.stop(now + 0.024);
  }

  private vibrate(pattern: number[]): void {
    try {
      if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
        navigator.vibrate(pattern);
      }
    } catch {
      // iOS Safari silently unsupported
    }
  }

  private createNoiseBuffer(ctx: AudioContext): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * 0.25);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    return buffer;
  }
}
