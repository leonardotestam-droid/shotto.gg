import {
  HIT_FLAG_ELIMINATED,
  HIT_FLAG_MATCH_OVER,
  RES_MODE_IMMEDIATE,
  RES_MODE_MATCH_RESET,
  RES_MODE_RESPAWN_SYNC,
  RES_MODE_RETROACTIVE,
  type HitConfirmPacket,
  type StateSyncPacket,
} from '../net/binaryProtocol';

export interface PvpHudSyncState {
  localHp: number;
  localAlive: boolean;
  oppHp: number;
  oppAlive: boolean;
  myScore: number;
  oppScore: number;
  matchOver: boolean;
  localRespawnLeftMs: number;
  oppRespawnLeftMs: number;
  localInvulnLeftMs: number;
  oppInvulnLeftMs: number;
}

export function createInitialPvpHudState(maxHp = 100): PvpHudSyncState {
  return {
    localHp: maxHp,
    localAlive: true,
    oppHp: maxHp,
    oppAlive: true,
    myScore: 0,
    oppScore: 0,
    matchOver: false,
    localRespawnLeftMs: 0,
    oppRespawnLeftMs: 0,
    localInvulnLeftMs: 0,
    oppInvulnLeftMs: 0,
  };
}

/**
 * Deterministic 1v1 Dual-HP & Scoreboard state transition from authoritative `PKT_HIT_CONFIRM`.
 */
export function applyHitConfirmToHudState(
  prev: PvpHudSyncState,
  pkt: HitConfirmPacket,
  localPeerId: number,
  maxHp = 100,
  respawnDelayMs = 4000,
  spawnInvulnMs = 1200,
): PvpHudSyncState {
  if (pkt.resMode === RES_MODE_MATCH_RESET) {
    return createInitialPvpHudState(maxHp);
  }

  if (pkt.resMode === RES_MODE_RESPAWN_SYNC) {
    const clampedHp = Math.max(0, Math.min(maxHp, pkt.victimHp));
    if (pkt.victimId === localPeerId) {
      return {
        ...prev,
        localHp: clampedHp,
        localAlive: true,
        localRespawnLeftMs: 0,
        localInvulnLeftMs: spawnInvulnMs,
        myScore: pkt.victimScore,
        oppScore: pkt.shooterScore,
      };
    }
    return {
      ...prev,
      oppHp: clampedHp,
      oppAlive: true,
      oppRespawnLeftMs: 0,
      oppInvulnLeftMs: spawnInvulnMs,
      myScore: pkt.shooterScore,
      oppScore: pkt.victimScore,
    };
  }

  if (pkt.resMode !== RES_MODE_IMMEDIATE && pkt.resMode !== RES_MODE_RETROACTIVE) {
    return prev;
  }

  const clampedVictimHp = Math.max(0, Math.min(maxHp, pkt.victimHp));
  const isElim = (pkt.matchFlags & HIT_FLAG_ELIMINATED) !== 0 || clampedVictimHp === 0;
  const isMatchOver = (pkt.matchFlags & HIT_FLAG_MATCH_OVER) !== 0;

  if (pkt.shooterId === localPeerId) {
    return {
      ...prev,
      oppHp: clampedVictimHp,
      oppAlive: !isElim && clampedVictimHp > 0,
      oppRespawnLeftMs: isElim && !isMatchOver ? respawnDelayMs : 0,
      oppInvulnLeftMs: 0,
      localInvulnLeftMs: 0, // Shoot-to-break
      myScore: pkt.shooterScore,
      oppScore: pkt.victimScore,
      matchOver: prev.matchOver || isMatchOver,
    };
  }

  if (pkt.victimId === localPeerId) {
    return {
      ...prev,
      localHp: clampedVictimHp,
      localAlive: !isElim && clampedVictimHp > 0,
      localRespawnLeftMs: isElim && !isMatchOver ? respawnDelayMs : 0,
      localInvulnLeftMs: 0,
      oppInvulnLeftMs: 0, // Opponent fired -> broke spawn shield
      myScore: pkt.victimScore,
      oppScore: pkt.shooterScore,
      matchOver: prev.matchOver || isMatchOver,
    };
  }

  return prev;
}

/**
 * Reconciles local & opponent HP, alive state, scores, respawn countdowns, and spawn shields
 * directly from the Host's 2 Hz authoritative `PKT_STATE_SYNC` heartbeat.
 */
export function applyStateSyncToHudState(
  prev: PvpHudSyncState,
  pkt: StateSyncPacket,
  localPeerId: number,
  maxHp = 100,
): PvpHudSyncState {
  const isHost = localPeerId === pkt.hostPeerId;
  const clampHp = (v: number) => Math.max(0, Math.min(maxHp, v));

  if (isHost) {
    return {
      localHp: clampHp(pkt.hostHp),
      localAlive: pkt.hostAlive,
      oppHp: clampHp(pkt.guestHp),
      oppAlive: pkt.guestAlive,
      myScore: pkt.hostScore,
      oppScore: pkt.guestScore,
      matchOver: pkt.matchOver,
      localRespawnLeftMs: pkt.hostRespawnLeftMs,
      oppRespawnLeftMs: pkt.guestRespawnLeftMs,
      localInvulnLeftMs: pkt.hostInvulnLeftMs,
      oppInvulnLeftMs: pkt.guestInvulnLeftMs,
    };
  }

  if (pkt.guestPeerId === 0 || localPeerId === pkt.guestPeerId) {
    return {
      localHp: clampHp(pkt.guestHp),
      localAlive: pkt.guestAlive,
      oppHp: clampHp(pkt.hostHp),
      oppAlive: pkt.hostAlive,
      myScore: pkt.guestScore,
      oppScore: pkt.hostScore,
      matchOver: pkt.matchOver,
      localRespawnLeftMs: pkt.guestRespawnLeftMs,
      oppRespawnLeftMs: pkt.hostRespawnLeftMs,
      localInvulnLeftMs: pkt.guestInvulnLeftMs,
      oppInvulnLeftMs: pkt.hostInvulnLeftMs,
    };
  }

  return prev;
}
