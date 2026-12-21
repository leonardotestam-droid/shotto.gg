import type { LoadoutType } from '../audio/tactileAudio';
import { ZONE_MULTIPLIERS } from '../cv/trackerAndHitEngine';
import {
  HIT_FLAG_ELIMINATED,
  HIT_FLAG_MATCH_OVER,
  HIT_FLAG_RESPAWNED,
  HIT_FLAG_SHOOTER_WINS,
  ID_TO_HIT_ZONE,
  ID_TO_WEAPON,
  POSTURE_FLAG_CROUCHING,
  POSTURE_FLAG_RELOADING,
  RES_MODE_IMMEDIATE,
  RES_MODE_MATCH_RESET,
  RES_MODE_REJECTED_ANTICHEAT,
  RES_MODE_REJECTED_COVER,
  RES_MODE_RESPAWN_SYNC,
  RES_MODE_RETROACTIVE,
  type HitConfirmPacket,
  type ShotEventPacket,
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
  lastShotTsMs: number;
  antiCheatViolations: number;
  rewindHistory: PlayerRewindSnapshot[];
}

export interface ShotValidationOutcome {
  duplicate: boolean;
  accepted: boolean;
  reason: string;
  confirmPacket: Omit<HitConfirmPacket, 'type'> | null;
}

const REWIND_RETENTION_MS = 2200; // Covers 200ms standard rewind + 1.5s retroactive resolution

/**
 * Authoritative 1v1 Tactical Duel Host Engine.
 *
 * Implements:
 *  - Synchronized HP (100), score, elimination, 4s respawn countdown & victory condition (first to 5)
 *  - 200 ms Lag Compensation Rewind Buffer for fair LAN/4G hit registration without ghost kills
 *  - Dual-Send PKT_SHOT_EVENT deduplication via bounded (shooterId, shotSeq) set
 *  - Host-Authoritative Anti-Cheat: weapon fire-rate, ammo/reload tracking, mask stencil >= 3,
 *    server-side damage calculation, and timestamp replay bounds.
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
      lastShotTsMs: -10000,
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

  /** Records a 20 Hz telemetry snapshot into the player's Lag Compensation Rewind Buffer. */
  public recordPlayerTelemetry(
    peerId: number,
    syncedTsMs: number,
    headingDeg: number,
    pitchDeg: number,
    postureFlags: number,
  ): void {
    const p = this.players.get(peerId);
    if (!p) return;

    const isReloading = (postureFlags & POSTURE_FLAG_RELOADING) !== 0;
    if (isReloading && p.reloadingUntilMs < syncedTsMs) {
      const spec = WEAPON_SPECS_BY_ID[p.activeWeaponId] ?? WEAPON_SPECS_BY_ID[0];
      p.reloadingUntilMs = syncedTsMs + spec.reloadMs;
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

  /** Records explicit reload trigger (for Host's own local player or synced reload). */
  public recordPlayerReload(peerId: number, weaponId: number, nowMs: number): void {
    const p = this.players.get(peerId);
    if (!p) return;
    const spec = WEAPON_SPECS_BY_ID[weaponId] ?? WEAPON_SPECS_BY_ID[0];
    p.activeWeaponId = spec.id;
    p.reloadingUntilMs = nowMs + spec.reloadMs;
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
        );
      }
    } else if (Math.abs(ageMs) > this.config.maxTimestampDriftMs) {
      shooter.antiCheatViolations++;
      return this.rejectShot(
        shooter,
        victim,
        pkt,
        hostNowMs,
        RES_MODE_REJECTED_ANTICHEAT,
        'Drift timestamp anomalo (anti-replay)',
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

    // 3. Weapon fire-rate & ammo anti-cheat check
    const spec = WEAPON_SPECS_BY_ID[pkt.weaponId];
    if (!spec) {
      shooter.antiCheatViolations++;
      return this.rejectShot(shooter, victim, pkt, hostNowMs, RES_MODE_REJECTED_ANTICHEAT, 'Arma non valida');
    }

    if (!isRetroactive) {
      const minIntervalMs = spec.cooldownMs * 0.85;
      if (pkt.clientShotTs - shooter.lastShotTsMs < minIntervalMs) {
        shooter.antiCheatViolations++;
        return this.rejectShot(
          shooter,
          victim,
          pkt,
          hostNowMs,
          RES_MODE_REJECTED_ANTICHEAT,
          `Rate-limit violato (${Math.round(pkt.clientShotTs - shooter.lastShotTsMs)}ms < ${Math.round(minIntervalMs)}ms)`,
        );
      }
      shooter.lastShotTsMs = pkt.clientShotTs;
    }

    shooter.activeWeaponId = spec.id;
    if (shooter.reloadingUntilMs > 0 && evalTsMs >= shooter.reloadingUntilMs) {
      shooter.ammoByWeapon[spec.id] = spec.maxAmmo;
      shooter.reloadingUntilMs = 0;
    }

    if (spec.loadout !== 'hands') {
      const curAmmo = shooter.ammoByWeapon[spec.id] ?? spec.maxAmmo;
      if (curAmmo <= 0) {
        // Allow seamless reload completion if enough reload time elapsed since last fire
        if (evalTsMs - shooter.lastShotTsMs >= spec.reloadMs * 0.85) {
          shooter.ammoByWeapon[spec.id] = spec.maxAmmo - 1;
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
        shooter.ammoByWeapon[spec.id] = curAmmo - 1;
        if (shooter.ammoByWeapon[spec.id] === 0) {
          shooter.reloadingUntilMs = evalTsMs + spec.reloadMs;
        }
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

    // 5. Lag-Rewind Victim Alive & Spawn Protection Check
    const victimSnap = this.sampleRewindState(victim, evalTsMs);
    if (!victimSnap.alive) {
      return this.rejectShot(
        shooter,
        victim,
        pkt,
        hostNowMs,
        RES_MODE_REJECTED_ANTICHEAT,
        'Vittima già eliminata (Lag-Rewind check)',
      );
    }
    if (victimSnap.spawnInvuln) {
      return this.rejectShot(
        shooter,
        victim,
        pkt,
        hostNowMs,
        RES_MODE_REJECTED_ANTICHEAT,
        'Vittima in protezione spawn',
      );
    }

    // 6. Server-Authoritative Damage Computation (never trust raw client damage!)
    const dmg = Math.round(spec.damage * ZONE_MULTIPLIERS[hitZone]);
    victim.hp = Math.max(0, victim.hp - dmg);

    let matchFlags = 0;
    if (victim.hp === 0 && victim.alive) {
      victim.alive = false;
      victim.deaths++;
      shooter.score++;
      victim.respawnAtMs = hostNowMs + this.config.respawnDelayMs;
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

    // Directional incoming angle relative to victim's facing direction (0°=front, 90°=right, 180°=back, 270°=left)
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

        // Find opponent score for clean sync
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
      p.lastShotTsMs = -10000;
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

  public sampleRewindState(player: PlayerMatchState, targetTsMs: number): PlayerRewindSnapshot {
    const hist = player.rewindHistory;
    if (hist.length === 0) {
      return {
        tsMs: targetTsMs,
        alive: player.alive,
        spawnInvuln: targetTsMs < player.spawnInvulnUntilMs,
        headingDeg: 0,
        pitchDeg: 0,
        crouching: false,
      };
    }

    // Find latest snapshot with tsMs <= targetTsMs
    let best = hist[0];
    for (let i = hist.length - 1; i >= 0; i--) {
      if (hist[i].tsMs <= targetTsMs) {
        best = hist[i];
        break;
      }
    }
    return best;
  }

  private pushRewindSnapshot(player: PlayerMatchState, snap: PlayerRewindSnapshot): void {
    player.rewindHistory.push(snap);
    const cutoff = snap.tsMs - REWIND_RETENTION_MS;
    while (player.rewindHistory.length > 2 && player.rewindHistory[0].tsMs < cutoff) {
      player.rewindHistory.shift();
    }
  }

  private rejectShot(
    shooter: PlayerMatchState,
    victim: PlayerMatchState,
    pkt: ShotEventPacket,
    hostNowMs: number,
    resMode: number,
    reason: string,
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
      matchFlags: this.matchOver ? HIT_FLAG_MATCH_OVER : 0,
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
