import {
  HIT_FLAG_ELIMINATED,
  HIT_FLAG_MATCH_OVER,
  RES_MODE_IMMEDIATE,
  RES_MODE_MATCH_RESET,
  RES_MODE_RESPAWN_SYNC,
  RES_MODE_RETROACTIVE,
  type HitConfirmPacket,
} from '../net/binaryProtocol';

export interface PvpHudSyncState {
  localHp: number;
  localAlive: boolean;
  oppHp: number;
  oppAlive: boolean;
  myScore: number;
  oppScore: number;
  matchOver: boolean;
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
  };
}

/**
 * Deterministic 1v1 Dual-HP & Scoreboard state transition from authoritative `PKT_HIT_CONFIRM`.
 * Keeps both Host and Guest symmetrically synchronized on:
 *  - Confirmed damage (`RES_MODE_IMMEDIATE` / `RES_MODE_RETROACTIVE`) -> updates localHp or oppHp + scores
 *  - Eliminations (`HIT_FLAG_ELIMINATED` / `victimHp === 0`) -> marks eliminated side as not alive (KO)
 *  - Respawns (`RES_MODE_RESPAWN_SYNC`) -> restores victim's HP & alive state on BOTH peers
 *  - Rematch (`RES_MODE_MATCH_RESET`) -> resets both players' HP, alive state, and scores cleanly
 */
export function applyHitConfirmToHudState(
  prev: PvpHudSyncState,
  pkt: HitConfirmPacket,
  localPeerId: number,
  maxHp = 100,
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
        myScore: pkt.victimScore,
        oppScore: pkt.shooterScore,
      };
    }
    return {
      ...prev,
      oppHp: clampedHp,
      oppAlive: true,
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
      myScore: pkt.victimScore,
      oppScore: pkt.shooterScore,
      matchOver: prev.matchOver || isMatchOver,
    };
  }

  return prev;
}
