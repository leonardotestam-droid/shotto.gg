interface SyncSample {
  rttMs: number;
  offsetMs: number;
  recordedAtMs: number;
}

/**
 * Low-jitter NTP / Cristian-style Clock Synchronizer for WebRTC 1v1 / Mesh games.
 * Maintains a rolling window of recent samples and selects the minimum-RTT cluster
 * to eliminate asymmetric Wi-Fi jitter spikes, converging to < 4 ms LAN clock error.
 *
 * Mobile OS Pause Resilience:
 *  - Detects sudden OS clock jumps (> 250 ms, e.g. iOS Safari pausing performance.now()
 *    during notification or app-switch) and snaps cleanly to the fresh offset on the very
 *    first low-RTT pong instead of taking 8-10 seconds to converge!
 *
 * Convention: `hostTimeMs ≈ localTimeMs + offsetMs`.
 * On the Host itself, `offsetMs = 0`.
 */
export class ClockSynchronizer {
  private samples: SyncSample[] = [];
  private readonly maxSamples = 8;
  private offsetMs = 0;
  private rttMs = 0;
  private synced = false;
  private nextSyncSeq = 1;

  public reset(): void {
    this.samples = [];
    this.offsetMs = 0;
    this.rttMs = 0;
    this.synced = false;
    this.nextSyncSeq = 1;
  }

  /**
   * Clears stale pre-pause samples while keeping current offset until the first fresh resync
   * pong arrives, enabling instant single-pong recovery after iOS/Android clock pauses.
   */
  public prepareFastResync(): void {
    this.samples = [];
  }

  public nextSequence(): number {
    const seq = this.nextSyncSeq;
    this.nextSyncSeq = (this.nextSyncSeq + 1) & 0xffff;
    return seq;
  }

  /**
   * Records a completed round-trip pong from the Host.
   */
  public recordPong(t1ClientSendMs: number, t2HostRecvMs: number, t4ClientRecvMs: number): {
    rttMs: number;
    offsetMs: number;
  } {
    const rttMs = Math.max(0, t4ClientRecvMs - t1ClientSendMs);
    const estOffset = t2HostRecvMs - (t1ClientSendMs + rttMs * 0.5);

    // If an OS pause introduced a sudden large clock step (> 250 ms) on a reasonably symmetric sample,
    // purge pre-jump samples and snap immediately so Guest is NEVER locked out for 8-10 seconds!
    if (this.synced && rttMs < 220 && Math.abs(estOffset - this.offsetMs) > 250) {
      this.samples = [{ rttMs, offsetMs: estOffset, recordedAtMs: t4ClientRecvMs }];
      this.offsetMs = estOffset;
      this.rttMs = rttMs;
      return { rttMs: this.rttMs, offsetMs: this.offsetMs };
    }

    this.samples.push({ rttMs, offsetMs: estOffset, recordedAtMs: t4ClientRecvMs });
    if (this.samples.length > this.maxSamples) {
      this.samples.shift();
    }

    const byRtt = [...this.samples].sort((a, b) => a.rttMs - b.rttMs);
    const keepCount = Math.max(1, Math.ceil(byRtt.length * 0.5));
    const best = byRtt.slice(0, keepCount);

    const offsets = best.map((s) => s.offsetMs).sort((a, b) => a - b);
    const mid = Math.floor(offsets.length / 2);
    const medianOffset =
      offsets.length % 2 === 1 ? offsets[mid] : (offsets[mid - 1] + offsets[mid]) * 0.5;

    if (!this.synced) {
      this.offsetMs = medianOffset;
      this.rttMs = best[0].rttMs;
      this.synced = true;
    } else {
      const delta = medianOffset - this.offsetMs;
      this.offsetMs += Math.abs(delta) > 80 ? delta * 0.55 : delta * 0.35;
      this.rttMs = this.rttMs * 0.65 + best[0].rttMs * 0.35;
    }

    return { rttMs: this.rttMs, offsetMs: this.offsetMs };
  }

  public isSynced(): boolean {
    return this.synced;
  }

  public getOffsetMs(): number {
    return this.offsetMs;
  }

  public getRttMs(): number {
    return this.rttMs;
  }

  /** Converts a local `performance.now()` timestamp to shared Host clock time (ms). */
  public toHostTime(localNowMs: number): number {
    return localNowMs + this.offsetMs;
  }

  /** Converts a Host clock timestamp back into this device's local clock domain (ms). */
  public toLocalTime(hostTimeMs: number): number {
    return hostTimeMs - this.offsetMs;
  }
}
