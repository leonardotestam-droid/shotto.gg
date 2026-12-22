import type { LoadoutType } from '../audio/tactileAudio';
import { ZONE_MULTIPLIERS } from '../cv/trackerAndHitEngine';
import {
  HIT_FLAG_ELIMINATED,
  HIT_FLAG_MATCH_OVER,
  HIT_FLAG_RESPAWNED,
  HIT_FLAG_RESYNC_CLOCK,
  HIT_FLAG_SHOOTER_WINS,
  ID_TO_HIT_ZONE,
  ID_TO_WEAPON,
  POSTURE_FLAG_CROUCHING,
  POSTURE_FLAG_FIRING,
  POSTURE_FLAG_RELOADING,
  RES_MODE_IMMEDIATE,
  RES_MODE_MATCH_RESET,
  RES_MODE_REJECTED_ANTICHEAT,
  RES_MODE_REJECTED_COVER,
  RES_MODE_REJECTED_SPAWN_SHIELD,
  RES_MODE_REJECTED_VICTIM_DEAD,
  RES_MODE_RESPAWN_SYNC,
  RES_MODE_RETROACTIVE,
  type HitConfirmPacket,
  type ShotEventPacket,
  type StateSyncPacket,
  unpackOcclFlags,
} from '../net/binaryProtocol';

export interface WeaponSpec {
  id: number;
  loadout: LoadoutType;
  maxAmmo: number;
  cooldownMs: number;
  damage: number;
  reloadMs: number;
}

export const WEAPON_SPECS_BY_ID: Record<number, WeaponSpec> = {
  0: { id: 0, loadout: 'rifle', maxAmmo: 30, cooldownMs: 115, damage: 34, reloadMs: 920 },
  1: { id: 1, loadout: 'pistol', maxAmmo: 12, cooldownMs: 145, damage: 28, reloadMs: 920 },
  2: { id: 2, loadout: 'hands', maxAmmo: 999, cooldownMs: 280, damage: 45, reloadMs: 0 },
};

export interface MatchConfig {
  maxHp: number;
  targetScore: number;
  respawnDelayMs: number;
  spawnInvulnMs: number;
  maxRewindMs: number;
  maxTimestampDriftMs: number;
  maxRetroactiveAgeMs: number;
}

export const DEFAULT_MATCH_CONFIG: MatchConfig = {
  maxHp: 100,
  targetScore: 5,
  respawnDelayMs: 4000,
  spawnInvulnMs: 1200,
  maxRewindMs: 200,
  maxTimestampDriftMs: 450,
  maxRetroactiveAgeMs: 1750,
};

export interface PlayerRewindSnapshot {
  tsMs: number;
  alive: boolean;
  spawnInvuln: boolean;
  headingDeg: number;
  pitchDeg: number;
  crouching: boolean;
}

export interface PlayerMatchState {
  peerId: number;
  callsign: string;
  hp: number;
  maxHp: number;
  alive: boolean;
  respawnAtMs: number;
  spawnInvulnUntilMs: number;
  score: number;
  deaths: number;
  activeWeaponId: number;
  ammoByWeapon: Record<number, number>;
  reloadingUntilMs: number;
  wasReloading: boolean;
  lastShotTsMs: number;
  lastShotHostRecvMs: number;
  antiCheatViolations: number;
  rewindHistory: PlayerRewindSnapshot[];
}

export interface ShotValidationOutcome {
  duplicate: boolean;
  accepted: boolean;
  reason: string;
  confirmPacket: Omit<HitConfirmPacket, 'type'> | null;
}

const REWIND_RETENTION_MS = 2200;

/**
 * Authoritative 1v1 Tactical Duel Host Engine (Bulletproof Piazzetta Edition).
 *
 * Key Invariants:
 *  - Dynamic Spawn Protection: `sampleRewindState` ALWAYS computes `spawnInvuln = targetTsMs < player.spawnInvulnUntilMs`
 *    (eliminating permanent post-respawn God-Mode when UDP telemetry skips!).
 *  - Shoot-to-Break Spawn Protection: firing immediately cancels the shooter's own spawn shield.
 *  - Chronologically Sorted Rewind Buffer: absorbs out-of-order UDP `telemetry-unreliable` datagrams cleanly.
 *  - Bug-Free Ammo & Reload Tracking: rising-edge reload detection, non-destructive rejected shots,
 *    and exact `prevShotTsMs` preservation before update.
 *  - Distinct Rejection Modes: `RES_MODE_REJECTED_SPAWN_SHIELD`, `RES_MODE_REJECTED_VICTIM_DEAD`,
 *    `RES_MODE_REJECTED_COVER`, plus `HIT_FLAG_RESYNC_CLOCK` for rapid ClockSync recovery on OS drift.
 *  - 2 Hz Authoritative State Sync Heartbeat (`buildStateSyncPacket`).
 */
export class MatchAuthority {
  private config: MatchConfig;
  private players = new Map<number, PlayerMatchState>();
  private processedShots = new Set<string>();
  private processedShotOrder: string[] = [];
  private matchOver = false;
  private winnerPeerId: number | null = null;
  private stateCounter = 1;

  constructor(config: Partial<MatchConfig> = {}) {
    this.config = { ...DEFAULT_MATCH_CONFIG, ...config };
  }

  public getConfig(): MatchConfig {
    return { ...this.config };
  }

  public isMatchOver(): boolean {
    return this.matchOver;
  }

  public getWinnerPeerId(): number | null {
    return this.winnerPeerId;
  }

  public registerPlayer(peerId: number, callsign: string, nowMs: number): PlayerMatchState {
    const existing = this.players.get(peerId);
    if (existing) {
      existing.callsign = callsign;
      return existing;
    }

    const player: PlayerMatchState = {
      peerId,
      callsign,
      hp: this.config.maxHp,
      maxHp: this.config.maxHp,
      alive: true,
      respawnAtMs: 0,
      spawnInvulnUntilMs: 0,
      score: 0,
      deaths: 0,
      activeWeaponId: 0,
      ammoByWeapon: {
        0: WEAPON_SPECS_BY_ID[0].maxAmmo,
        1: WEAPON_SPECS_BY_ID[1].maxAmmo,
        2: WEAPON_SPECS_BY_ID[2].maxAmmo,
      },
      reloadingUntilMs: 0,
      wasReloading: false,
      lastShotTsMs: -10000,
      lastShotHostRecvMs: -10000,
      antiCheatViolations: 0,
      rewindHistory: [
        {
          tsMs: nowMs,
          alive: true,
          spawnInvuln: false,
          headingDeg: 0,
          pitchDeg: 0,
          crouching: false,
        },
      ],
    };
    this.players.set(peerId, player);
    return player;
  }

  public removePlayer(peerId: number): void {
    this.players.delete(peerId);
  }

  public getPlayer(peerId: number): PlayerMatchState | undefined {
    return this.players.get(peerId);
  }

  public getAllPlayers(): PlayerMatchState[] {
    return Array.from(this.players.values());
  }

  /**
   * Immediately cancels a player's spawn invulnerability when they fire ANY shot (hit, cover, or miss)
   * so post-respawn duels are instantaneously fair (AAA Shoot-to-Break rule).
   */
  public breakSpawnProtection(peerId: number): void {
    const p = this.players.get(peerId);
    if (!p || !p.alive) return;
    p.spawnInvulnUntilMs = 0;
  }

  /** Records a 20 Hz telemetry snapshot into the player's sorted Lag Compensation Rewind Buffer. */
  public recordPlayerTelemetry(
    peerId: number,
    syncedTsMs: number,
    headingDeg: number,
    pitchDeg: number,
    postureFlags: number,
  ): void {
    const p = this.players.get(peerId);
    if (!p) return;

    const spec = WEAPON_SPECS_BY_ID[p.activeWeaponId] ?? WEAPON_SPECS_BY_ID[0];
    const isReloading = (postureFlags & POSTURE_FLAG_RELOADING) !== 0;

    // Rising-edge reload trigger ONLY (prevents mid-reload re-extension bug!)
    if (isReloading && !p.wasReloading) {
      p.reloadingUntilMs = Math.max(p.reloadingUntilMs, syncedTsMs + spec.reloadMs);
    } else if (!isReloading && p.wasReloading) {
      // Falling-edge reload completion -> refill magazine cleanly when reload window elapsed
      if (p.reloadingUntilMs > 0 && syncedTsMs >= p.reloadingUntilMs - 160) {
        p.ammoByWeapon[spec.id] = spec.maxAmmo;
        p.reloadingUntilMs = 0;
      }
    } else if (p.reloadingUntilMs > 0 && syncedTsMs >= p.reloadingUntilMs) {
      p.ammoByWeapon[spec.id] = spec.maxAmmo;
      p.reloadingUntilMs = 0;
    }
    p.wasReloading = isReloading;

    // Shoot-to-break spawn shield if player is firing
    if (p.alive && (postureFlags & POSTURE_FLAG_FIRING) !== 0 && p.spawnInvulnUntilMs > 0) {
      p.spawnInvulnUntilMs = 0;
    }

    this.pushRewindSnapshot(p, {
      tsMs: syncedTsMs,
      alive: p.alive,
      spawnInvuln: syncedTsMs < p.spawnInvulnUntilMs,
      headingDeg,
      pitchDeg,
      crouching: (postureFlags & POSTURE_FLAG_CROUCHING) !== 0,
    });
  }

  /**
   * Tracks a MISS or COVER_BLOCKED shot on Host so the shooter's authoritative magazine
   * stays 100% in sync with the client (prevents false "Munizioni esaurite" rejections!).
   */
  public recordNonHitShot(peerId: number, weaponId: number, shotSeq: number, nowMs: number): void {
    const dedupKey = `miss:${peerId}:${shotSeq}`;
    if (this.processedShots.has(dedupKey)) return;
    this.rememberProcessedShot(dedupKey);

    const p = this.players.get(peerId);
    if (!p || !p.alive) return;
    p.spawnInvulnUntilMs = 0;

    const spec = WEAPON_SPECS_BY_ID[weaponId];
    if (!spec || spec.loadout === 'hands') return;
    p.activeWeaponId = spec.id;

    if (p.reloadingUntilMs > 0 && nowMs >= p.reloadingUntilMs) {
      p.ammoByWeapon[spec.id] = spec.maxAmmo;
      p.reloadingUntilMs = 0;
    }
    const cur = p.ammoByWeapon[spec.id] ?? spec.maxAmmo;
    const next = cur <= 0 ? Math.max(0, spec.maxAmmo - 1) : cur - 1;
    p.ammoByWeapon[spec.id] = next;
    if (next === 0) {
      p.reloadingUntilMs = nowMs + spec.reloadMs;
    }
  }

  /** Records explicit reload trigger (for Host's own local player or synced reload). */
  public recordPlayerReload(peerId: number, weaponId: number, nowMs: number): void {
    const p = this.players.get(peerId);
    if (!p) return;
    const spec = WEAPON_SPECS_BY_ID[weaponId] ?? WEAPON_SPECS_BY_ID[0];
    p.activeWeaponId = spec.id;
    p.reloadingUntilMs = nowMs + spec.reloadMs;
    p.wasReloading = true;
  }

  /** Validates and applies a PKT_SHOT_EVENT on the authoritative Host. */
  public processShotEvent(pkt: ShotEventPacket, hostNowMs: number): ShotValidationOutcome {
    const dedupKey = `${pkt.shooterId}:${pkt.shotSeq}`;
    if (this.processedShots.has(dedupKey)) {
      return {
        duplicate: true,
        accepted: false,
        reason: 'Dual-Send duplicate ignored',
        confirmPacket: null,
      };
    }
    this.rememberProcessedShot(dedupKey);

    const shooter = this.players.get(pkt.shooterId);
    const victim = this.players.get(pkt.cand1Id);
    if (!shooter || !victim || pkt.shooterId === pkt.cand1Id) {
      return {
        duplicate: false,
        accepted: false,
        reason: 'Shooter o vittima non validi',
        confirmPacket: null,
      };
    }

    if (this.matchOver) {
      return this.rejectShot(shooter, victim, pkt, hostNowMs, RES_MODE_REJECTED_ANTICHEAT, 'Match concluso');
    }

    const occl = unpackOcclFlags(pkt.occlFlags);
    const isRetroactive = occl.retroactiveResolved;

    // 1. Timestamp replay & rewind window validation
    const ageMs = hostNowMs - pkt.clientShotTs;
    if (isRetroactive) {
      if (ageMs < -60 || ageMs > this.config.maxRetroactiveAgeMs) {
        shooter.antiCheatViolations++;
        return this.rejectShot(
          shooter,
          victim,
          pkt,
          hostNowMs,
          RES_MODE_REJECTED_ANTICHEAT,
          'Timestamp retroattivo fuori finestra (>1.5s)',
          HIT_FLAG_RESYNC_CLOCK,
        );
      }
    } else if (Math.abs(ageMs) > this.config.maxTimestampDriftMs) {
      shooter.antiCheatViolations++;
      // Signal client to trigger immediate 4-ping ClockSync resync burst when drift < 4s (OS pause)
      const resyncFlag = Math.abs(ageMs) < 4000 ? HIT_FLAG_RESYNC_CLOCK : 0;
      return this.rejectShot(
        shooter,
        victim,
        pkt,
        hostNowMs,
        RES_MODE_REJECTED_ANTICHEAT,
        'Drift timestamp anomalo (resync orologio)',
        resyncFlag,
      );
    }

    // Standard Lag Compensation clamps rewind to <= 200 ms; retroactive evaluates at original shot timestamp
    const evalTsMs = isRetroactive
      ? pkt.clientShotTs
      : Math.max(hostNowMs - this.config.maxRewindMs, Math.min(hostNowMs + 25, pkt.clientShotTs));

    // 2. Shooter alive check at evalTsMs (prevents post-mortem ghost kills)
    const shooterSnap = this.sampleRewindState(shooter, evalTsMs);
    if (!shooterSnap.alive) {
      return this.rejectShot(
        shooter,
        victim,
        pkt,
        hostNowMs,
        RES_MODE_REJECTED_ANTICHEAT,
        'Tiratore già eliminato al momento dello sparo',
      );
    }

    // Shoot-to-Break: alive shooter pulling the trigger immediately drops their own spawn shield!
    if (shooter.spawnInvulnUntilMs > 0) {
      shooter.spawnInvulnUntilMs = 0;
    }

    // 3. Weapon fire-rate & ammo anti-cheat check (NON-DESTRUCTIVE until validated!)
    const spec = WEAPON_SPECS_BY_ID[pkt.weaponId];
    if (!spec) {
      shooter.antiCheatViolations++;
      return this.rejectShot(shooter, victim, pkt, hostNowMs, RES_MODE_REJECTED_ANTICHEAT, 'Arma non valida');
    }

    const prevShotTsMs = shooter.lastShotTsMs;
    const prevHostRecvMs = shooter.lastShotHostRecvMs;
    if (!isRetroactive) {
      // Allow 35% margin + max(clientDelta, hostRecvDelta) so normal ClockSync offset nudges (-25..50ms)
      // NEVER falsely reject rapid legitimate taps on Guest while still blocking macro/auto-clickers!
      const minIntervalMs = spec.cooldownMs * 0.65;
      const clientDeltaMs = pkt.clientShotTs - prevShotTsMs;
      const hostDeltaMs = hostNowMs - prevHostRecvMs;
      const effectiveIntervalMs = Math.max(clientDeltaMs, hostDeltaMs);
      if (effectiveIntervalMs < minIntervalMs) {
        shooter.antiCheatViolations++;
        return this.rejectShot(
          shooter,
          victim,
          pkt,
          hostNowMs,
          RES_MODE_REJECTED_ANTICHEAT,
          `Rate-limit violato (${Math.round(effectiveIntervalMs)}ms < ${Math.round(minIntervalMs)}ms)`,
        );
      }
    }

    shooter.activeWeaponId = spec.id;
    if (shooter.reloadingUntilMs > 0 && evalTsMs >= shooter.reloadingUntilMs) {
      shooter.ammoByWeapon[spec.id] = spec.maxAmmo;
      shooter.reloadingUntilMs = 0;
    }

    let nextAmmo = shooter.ammoByWeapon[spec.id] ?? spec.maxAmmo;
    if (spec.loadout !== 'hands') {
      if (nextAmmo <= 0) {
        // Now reachable because prevShotTsMs was saved BEFORE overwriting shooter.lastShotTsMs!
        if (evalTsMs - prevShotTsMs >= spec.reloadMs * 0.85) {
          nextAmmo = spec.maxAmmo - 1;
        } else {
          shooter.antiCheatViolations++;
          return this.rejectShot(
            shooter,
            victim,
            pkt,
            hostNowMs,
            RES_MODE_REJECTED_ANTICHEAT,
            'Munizioni esaurite (reload in corso)',
          );
        }
      } else {
        nextAmmo = nextAmmo - 1;
      }
    }

    // 4. Mask-Gate & Physical Cover Integrity check
    const hitZone = ID_TO_HIT_ZONE[pkt.hitZoneId] ?? 'MISS';
    if (hitZone === 'MISS' || hitZone === 'COVER_BLOCKED' || occl.maskStencilHits < 3) {
      return this.rejectShot(
        shooter,
        victim,
        pkt,
        hostNowMs,
        RES_MODE_REJECTED_COVER,
        `Bloccato da copertura (${occl.maskStencilHits}/5 mask px)`,
      );
    }

    // 5. Lag-Rewind Victim Alive & Dynamic Spawn Protection Check
    const victimSnap = this.sampleRewindState(victim, evalTsMs);
    if (!victimSnap.alive) {
      return this.rejectShot(
        shooter,
        victim,
        pkt,
        hostNowMs,
        RES_MODE_REJECTED_VICTIM_DEAD,
        'Avversario in respawn',
      );
    }
    if (victimSnap.spawnInvuln) {
      return this.rejectShot(
        shooter,
        victim,
        pkt,
        hostNowMs,
        RES_MODE_REJECTED_SPAWN_SHIELD,
        'Vittima in protezione spawn',
      );
    }

    // Commit shooter fire-rate & ammo ONLY once all validation gates pass!
    if (!isRetroactive) {
      shooter.lastShotTsMs = pkt.clientShotTs;
      shooter.lastShotHostRecvMs = hostNowMs;
    }
    if (spec.loadout !== 'hands') {
      shooter.ammoByWeapon[spec.id] = nextAmmo;
      if (nextAmmo === 0) {
        shooter.reloadingUntilMs = evalTsMs + spec.reloadMs;
      }
    }

    // 6. Server-Authoritative Damage Computation
    const dmg = Math.round(spec.damage * ZONE_MULTIPLIERS[hitZone]);
    victim.hp = Math.max(0, victim.hp - dmg);

    let matchFlags = 0;
    if (victim.hp === 0 && victim.alive) {
      victim.alive = false;
      victim.deaths++;
      shooter.score++;
      victim.respawnAtMs = hostNowMs + this.config.respawnDelayMs;
      victim.spawnInvulnUntilMs = 0;
      matchFlags |= HIT_FLAG_ELIMINATED;

      this.pushRewindSnapshot(victim, {
        tsMs: hostNowMs,
        alive: false,
        spawnInvuln: false,
        headingDeg: victimSnap.headingDeg,
        pitchDeg: victimSnap.pitchDeg,
        crouching: victimSnap.crouching,
      });

      if (shooter.score >= this.config.targetScore) {
        this.matchOver = true;
        this.winnerPeerId = shooter.peerId;
        matchFlags |= HIT_FLAG_MATCH_OVER | HIT_FLAG_SHOOTER_WINS;
      }
    }

    const incomingAngleDeg = (((pkt.aimHeadingDeg + 180 - victimSnap.headingDeg) % 360) + 360) % 360;

    const confirmPacket: Omit<HitConfirmPacket, 'type'> = {
      shooterId: shooter.peerId,
      victimId: victim.peerId,
      hitZoneId: pkt.hitZoneId,
      shotSeq: pkt.shotSeq,
      dmg,
      victimHp: victim.hp,
      serverTs: hostNowMs >>> 0,
      resMode: isRetroactive ? RES_MODE_RETROACTIVE : RES_MODE_IMMEDIATE,
      confByte: pkt.cand1Prob,
      stateHash: this.computeStateHash(),
      shooterScore: shooter.score,
      victimScore: victim.score,
      matchFlags,
      incomingAngleDeg,
    };

    return {
      duplicate: false,
      accepted: true,
      reason: `CONFERMATO ${hitZone} -${dmg} HP (residui ${victim.hp})`,
      confirmPacket,
    };
  }

  /** Periodic tick (e.g. 20 Hz on Host) handling automatic player respawns. */
  public tick(hostNowMs: number): Array<Omit<HitConfirmPacket, 'type'>> {
    if (this.matchOver) return [];
    const events: Array<Omit<HitConfirmPacket, 'type'>> = [];

    for (const p of this.players.values()) {
      if (!p.alive && p.respawnAtMs > 0 && hostNowMs >= p.respawnAtMs) {
        p.alive = true;
        p.hp = p.maxHp;
        p.respawnAtMs = 0;
        p.spawnInvulnUntilMs = hostNowMs + this.config.spawnInvulnMs;
        p.reloadingUntilMs = 0;
        p.wasReloading = false;
        p.ammoByWeapon[0] = WEAPON_SPECS_BY_ID[0].maxAmmo;
        p.ammoByWeapon[1] = WEAPON_SPECS_BY_ID[1].maxAmmo;
        p.ammoByWeapon[2] = WEAPON_SPECS_BY_ID[2].maxAmmo;

        const latestHeading = p.rewindHistory[p.rewindHistory.length - 1]?.headingDeg ?? 0;
        this.pushRewindSnapshot(p, {
          tsMs: hostNowMs,
          alive: true,
          spawnInvuln: true,
          headingDeg: latestHeading,
          pitchDeg: 0,
          crouching: false,
        });

        const other = Array.from(this.players.values()).find((x) => x.peerId !== p.peerId);
        events.push({
          shooterId: other?.peerId ?? p.peerId,
          victimId: p.peerId,
          hitZoneId: 0,
          shotSeq: 0,
          dmg: 0,
          victimHp: p.hp,
          serverTs: hostNowMs >>> 0,
          resMode: RES_MODE_RESPAWN_SYNC,
          confByte: 255,
          stateHash: this.computeStateHash(),
          shooterScore: other?.score ?? 0,
          victimScore: p.score,
          matchFlags: HIT_FLAG_RESPAWNED,
          incomingAngleDeg: 0,
        });
      }
    }

    return events;
  }

  /** Builds a 24-byte authoritative State Sync heartbeat packet for 2 Hz reconciliation across both peers. */
  public buildStateSyncPacket(hostPeerId: number, hostNowMs: number): Omit<StateSyncPacket, 'type'> | null {
    const host = this.players.get(hostPeerId);
    if (!host) return null;
    const guest = Array.from(this.players.values()).find((p) => p.peerId !== hostPeerId) ?? null;

    const hostRespawnLeftMs =
      !host.alive && host.respawnAtMs > hostNowMs ? Math.round(host.respawnAtMs - hostNowMs) : 0;
    const guestRespawnLeftMs =
      guest && !guest.alive && guest.respawnAtMs > hostNowMs
        ? Math.round(guest.respawnAtMs - hostNowMs)
        : 0;

    const hostInvulnLeftMs =
      host.alive && host.spawnInvulnUntilMs > hostNowMs
        ? Math.round(host.spawnInvulnUntilMs - hostNowMs)
        : 0;
    const guestInvulnLeftMs =
      guest && guest.alive && guest.spawnInvulnUntilMs > hostNowMs
        ? Math.round(guest.spawnInvulnUntilMs - hostNowMs)
        : 0;

    return {
      hostPeerId: host.peerId,
      guestPeerId: guest?.peerId ?? 0,
      hostHp: host.hp,
      guestHp: guest?.hp ?? this.config.maxHp,
      hostAlive: host.alive,
      guestAlive: guest?.alive ?? true,
      hostScore: host.score,
      guestScore: guest?.score ?? 0,
      hostRespawnLeftMs,
      guestRespawnLeftMs,
      hostInvulnLeftMs,
      guestInvulnLeftMs,
      matchOver: this.matchOver,
      winnerPeerId: this.winnerPeerId ?? 0,
      serverTs: hostNowMs >>> 0,
    };
  }

  /** Resets match scores & restores all players for an instant rematch. */
  public resetMatch(hostNowMs: number): Omit<HitConfirmPacket, 'type'> {
    this.matchOver = false;
    this.winnerPeerId = null;
    this.processedShots.clear();
    this.processedShotOrder = [];

    for (const p of this.players.values()) {
      p.hp = p.maxHp;
      p.alive = true;
      p.respawnAtMs = 0;
      p.spawnInvulnUntilMs = 0;
      p.score = 0;
      p.deaths = 0;
      p.reloadingUntilMs = 0;
      p.wasReloading = false;
      p.lastShotTsMs = -10000;
      p.lastShotHostRecvMs = -10000;
      p.ammoByWeapon[0] = WEAPON_SPECS_BY_ID[0].maxAmmo;
      p.ammoByWeapon[1] = WEAPON_SPECS_BY_ID[1].maxAmmo;
      p.ammoByWeapon[2] = WEAPON_SPECS_BY_ID[2].maxAmmo;
      p.rewindHistory = [
        {
          tsMs: hostNowMs,
          alive: true,
          spawnInvuln: false,
          headingDeg: 0,
          pitchDeg: 0,
          crouching: false,
        },
      ];
    }

    const ids = Array.from(this.players.keys());
    return {
      shooterId: ids[0] ?? 1,
      victimId: ids[1] ?? ids[0] ?? 1,
      hitZoneId: 0,
      shotSeq: 0,
      dmg: 0,
      victimHp: this.config.maxHp,
      serverTs: hostNowMs >>> 0,
      resMode: RES_MODE_MATCH_RESET,
      confByte: 255,
      stateHash: this.computeStateHash(),
      shooterScore: 0,
      victimScore: 0,
      matchFlags: 0,
      incomingAngleDeg: 0,
    };
  }

  /**
   * Samples player's state at `targetTsMs`.
   * CRITICAL FIX: ALWAYS evaluates `spawnInvuln` dynamically against `targetTsMs < player.spawnInvulnUntilMs`
   * (never trusts a stale `spawnInvuln: true` boolean frozen in an old snapshot!).
   */
  public sampleRewindState(player: PlayerMatchState, targetTsMs: number): PlayerRewindSnapshot {
    const dynamicInvuln = player.spawnInvulnUntilMs > 0 && targetTsMs < player.spawnInvulnUntilMs;
    const hist = player.rewindHistory;
    if (hist.length === 0) {
      return {
        tsMs: targetTsMs,
        alive: player.alive,
        spawnInvuln: dynamicInvuln,
        headingDeg: 0,
        pitchDeg: 0,
        crouching: false,
      };
    }

    let best = hist[0];
    for (let i = hist.length - 1; i >= 0; i--) {
      if (hist[i].tsMs <= targetTsMs) {
        best = hist[i];
        break;
      }
    }

    return {
      ...best,
      spawnInvuln: dynamicInvuln,
    };
  }

  /** Maintains strictly monotonic chronological `tsMs` order even when UDP datagrams arrive out of order. */
  private pushRewindSnapshot(player: PlayerMatchState, snap: PlayerRewindSnapshot): void {
    const hist = player.rewindHistory;
    if (hist.length === 0 || snap.tsMs >= hist[hist.length - 1].tsMs) {
      hist.push(snap);
    } else {
      const newestTs = hist[hist.length - 1].tsMs;
      if (snap.tsMs < newestTs - REWIND_RETENTION_MS) {
        return; // Discard very stale out-of-order datagram
      }
      let insertIdx = hist.length - 1;
      while (insertIdx > 0 && hist[insertIdx - 1].tsMs > snap.tsMs) {
        insertIdx--;
      }
      hist.splice(insertIdx, 0, snap);
    }

    const latestTs = hist[hist.length - 1].tsMs;
    const cutoff = latestTs - REWIND_RETENTION_MS;
    while (hist.length > 2 && hist[0].tsMs < cutoff) {
      hist.shift();
    }
  }

  private rejectShot(
    shooter: PlayerMatchState,
    victim: PlayerMatchState,
    pkt: ShotEventPacket,
    hostNowMs: number,
    resMode: number,
    reason: string,
    extraFlags = 0,
  ): ShotValidationOutcome {
    const confirmPacket: Omit<HitConfirmPacket, 'type'> = {
      shooterId: shooter.peerId,
      victimId: victim.peerId,
      hitZoneId: pkt.hitZoneId,
      shotSeq: pkt.shotSeq,
      dmg: 0,
      victimHp: victim.hp,
      serverTs: hostNowMs >>> 0,
      resMode,
      confByte: pkt.cand1Prob,
      stateHash: this.computeStateHash(),
      shooterScore: shooter.score,
      victimScore: victim.score,
      matchFlags: (this.matchOver ? HIT_FLAG_MATCH_OVER : 0) | extraFlags,
      incomingAngleDeg: 0,
    };

    return {
      duplicate: false,
      accepted: false,
      reason,
      confirmPacket,
    };
  }

  private rememberProcessedShot(key: string): void {
    this.processedShots.add(key);
    this.processedShotOrder.push(key);
    if (this.processedShotOrder.length > 256) {
      const oldest = this.processedShotOrder.shift()!;
      this.processedShots.delete(oldest);
    }
  }

  private computeStateHash(): number {
    this.stateCounter = (this.stateCounter + 1) >>> 0;
    let h = 2166136261 ^ this.stateCounter;
    for (const p of this.players.values()) {
      h = Math.imul(h ^ (p.peerId | (p.hp << 8) | (p.score << 16)), 16777619);
    }
    return h >>> 0;
  }
}

export function getWeaponSpecByLoadout(loadout: LoadoutType): WeaponSpec {
  for (const spec of Object.values(WEAPON_SPECS_BY_ID)) {
    if (spec.loadout === loadout) return spec;
  }
  return WEAPON_SPECS_BY_ID[0];
}

export function getLoadoutByWeaponId(weaponId: number): LoadoutType {
  return ID_TO_WEAPON[weaponId] ?? 'rifle';
}
