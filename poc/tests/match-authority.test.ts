import { describe, expect, it } from 'vitest';
import { MatchAuthority } from '../src/game/matchAuthority';
import {
  HIT_FLAG_ELIMINATED,
  HIT_FLAG_MATCH_OVER,
  HIT_ZONE_TO_ID,
  PKT_TYPE_SHOT_EVENT,
  POSTURE_FLAG_ALIVE,
  RES_MODE_IMMEDIATE,
  RES_MODE_MATCH_RESET,
  RES_MODE_REJECTED_ANTICHEAT,
  RES_MODE_REJECTED_COVER,
  RES_MODE_RESPAWN_SYNC,
  packOcclFlags,
  type ShotEventPacket,
} from '../src/net/binaryProtocol';

function makeShot(overrides: Partial<ShotEventPacket> = {}): ShotEventPacket {
  return {
    type: PKT_TYPE_SHOT_EVENT,
    shooterId: 1,
    shotSeq: 1,
    clientShotTs: 1000,
    weaponId: 0, // rifle (34 base)
    hitZoneId: HIT_ZONE_TO_ID.TORSO,
    cand1Id: 2,
    cand1Prob: 240,
    cand2Id: 0,
    cand2Prob: 0,
    trackLocalId: 1,
    aimHeadingDeg: 0,
    aimPitchDeg: 0,
    estDistCm: 320,
    maskCovX1000: 850,
    reidHash8: new Uint8Array(8),
    frameHash: 12345,
    shooterYawRateDegPerSec: 0,
    depthConfX1000: 900,
    occlFlags: packOcclFlags({ isPartiallyOccluded: false, phoneUp: true, maskStencilHits: 5 }),
    ...overrides,
  };
}

describe('1v1 MatchAuthority: Damage, Lag-Rewind (200ms) & Host Anti-Cheat', () => {
  it('computes authoritative HEAD/TORSO/LIMB damage, directional incoming angle, and deduplicates Dual-Send shots', () => {
    const auth = new MatchAuthority();
    auth.registerPlayer(1, 'ALPHA', 1000);
    auth.registerPlayer(2, 'BRAVO', 1000);

    // Victim faces North (0 deg), Shooter stands East looking West (aimHeading = 270 deg) -> hit from Right (90 deg)!
    auth.recordPlayerTelemetry(2, 1000, 0, 0, POSTURE_FLAG_ALIVE);

    const shot1 = makeShot({ shotSeq: 1, clientShotTs: 1000, hitZoneId: HIT_ZONE_TO_ID.HEAD, aimHeadingDeg: 270 });
    const res1 = auth.processShotEvent(shot1, 1015);
    expect(res1.accepted).toBe(true);
    expect(res1.duplicate).toBe(false);
    expect(res1.confirmPacket!.resMode).toBe(RES_MODE_IMMEDIATE);
    expect(res1.confirmPacket!.dmg).toBe(68); // 34 * 2.0
    expect(res1.confirmPacket!.victimHp).toBe(32);
    expect(res1.confirmPacket!.incomingAngleDeg).toBeCloseTo(90, 0);

    // Exact same Dual-Send packet arrives 12 ms later on Reliable channel -> MUST be deduplicated!
    const dup = auth.processShotEvent(shot1, 1027);
    expect(dup.duplicate).toBe(true);
    expect(dup.confirmPacket).toBeNull();
    expect(auth.getPlayer(2)!.hp).toBe(32);

    // Follow-up LIMB shot (34 * 0.6 = 20) -> 32 - 20 = 12 HP
    const shot2 = makeShot({ shotSeq: 2, clientShotTs: 1200, hitZoneId: HIT_ZONE_TO_ID.LIMB });
    const res2 = auth.processShotEvent(shot2, 1210);
    expect(res2.accepted).toBe(true);
    expect(res2.confirmPacket!.dmg).toBe(20);
    expect(res2.confirmPacket!.victimHp).toBe(12);
  });

  it('enforces Host Anti-Cheat: fire-rate limit, ammo exhaustion, cover stencil >= 3, and timestamp replay', () => {
    const auth = new MatchAuthority();
    auth.registerPlayer(1, 'ALPHA', 1000);
    auth.registerPlayer(2, 'BRAVO', 1000);

    // 1. Valid first shot
    const ok1 = auth.processShotEvent(makeShot({ shotSeq: 1, clientShotTs: 1000 }), 1010);
    expect(ok1.accepted).toBe(true);

    // 2. Fire-rate exploit: 2nd rifle shot only 30ms later (< 115 * 0.85 = 97.75ms) -> REJECTED!
    const rapid = auth.processShotEvent(makeShot({ shotSeq: 2, clientShotTs: 1030 }), 1035);
    expect(rapid.accepted).toBe(false);
    expect(rapid.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_ANTICHEAT);
    expect(rapid.confirmPacket!.dmg).toBe(0);

    // 3. Cover / sofa bypass: only 2/5 mask pixels visible -> REJECTED_COVER!
    const coverShot = auth.processShotEvent(
      makeShot({
        shotSeq: 3,
        clientShotTs: 1300,
        occlFlags: packOcclFlags({ isPartiallyOccluded: true, phoneUp: true, maskStencilHits: 2 }),
      }),
      1310,
    );
    expect(coverShot.accepted).toBe(false);
    expect(coverShot.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_COVER);
    expect(coverShot.confirmPacket!.dmg).toBe(0);

    // 4. Stale replay attack (clientShotTs 900ms old) -> REJECTED!
    const replay = auth.processShotEvent(makeShot({ shotSeq: 4, clientShotTs: 1500 }), 2400);
    expect(replay.accepted).toBe(false);
    expect(replay.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_ANTICHEAT);

    // 5. Ammo exhaustion on pistol (max 12 rounds): fire 12 valid shots then 13th immediately without reload
    const authAmmo = new MatchAuthority({ maxHp: 1000 });
    authAmmo.registerPlayer(1, 'A', 1000);
    authAmmo.registerPlayer(2, 'B', 1000);
    let ts = 1000;
    for (let i = 1; i <= 12; i++) {
      ts += 200;
      const r = authAmmo.processShotEvent(makeShot({ shotSeq: i, weaponId: 1, clientShotTs: ts }), ts + 5);
      expect(r.accepted).toBe(true);
    }
    // 13th shot only 200ms later (reload takes 920ms!) -> REJECTED!
    ts += 200;
    const overAmmo = authAmmo.processShotEvent(makeShot({ shotSeq: 13, weaponId: 1, clientShotTs: ts }), ts + 5);
    expect(overAmmo.accepted).toBe(false);
    expect(overAmmo.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_ANTICHEAT);
  });

  it('uses 200ms Lag Compensation Rewind Buffer to reject post-mortem ghost kills and respect respawn/victory', () => {
    const auth = new MatchAuthority({ targetScore: 2, respawnDelayMs: 4000, spawnInvulnMs: 1200 });
    auth.registerPlayer(1, 'ALPHA', 1000);
    auth.registerPlayer(2, 'BRAVO', 1000);

    // Two headshots eliminate Player 2 at t = 1200 ms
    auth.processShotEvent(makeShot({ shotSeq: 1, clientShotTs: 1000, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 1010);
    const kill1 = auth.processShotEvent(
      makeShot({ shotSeq: 2, clientShotTs: 1190, hitZoneId: HIT_ZONE_TO_ID.HEAD }),
      1200,
    );
    expect(kill1.accepted).toBe(true);
    expect(kill1.confirmPacket!.victimHp).toBe(0);
    expect(kill1.confirmPacket!.matchFlags & HIT_FLAG_ELIMINATED).toBe(HIT_FLAG_ELIMINATED);
    expect(kill1.confirmPacket!.shooterScore).toBe(1);

    // Post-mortem shot from dead Player 2 at t = 1260 ms -> REJECTED by Rewind Buffer!
    const ghostShot = auth.processShotEvent(
      makeShot({ shooterId: 2, cand1Id: 1, shotSeq: 1, clientShotTs: 1260 }),
      1270,
    );
    expect(ghostShot.accepted).toBe(false);
    expect(ghostShot.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_ANTICHEAT);

    // Before 4s respawn (t = 4000ms): no respawn yet
    expect(auth.tick(4000)).toHaveLength(0);

    // At t = 5200ms (>= 1200 + 4000): Player 2 respawns with 100 HP + 1.2s spawn invulnerability
    const respawns = auth.tick(5200);
    expect(respawns).toHaveLength(1);
    expect(respawns[0].resMode).toBe(RES_MODE_RESPAWN_SYNC);
    expect(respawns[0].victimHp).toBe(100);

    // Shot during spawn protection (t = 5500 < 6400) -> rejected!
    const spawnCamp = auth.processShotEvent(
      makeShot({ shotSeq: 3, clientShotTs: 5500, hitZoneId: HIT_ZONE_TO_ID.HEAD }),
      5510,
    );
    expect(spawnCamp.accepted).toBe(false);

    // After spawn invulnerability (t = 6600): record telemetry & score 2nd elimination -> MATCH OVER!
    auth.recordPlayerTelemetry(2, 6500, 0, 0, POSTURE_FLAG_ALIVE);
    auth.processShotEvent(makeShot({ shotSeq: 4, clientShotTs: 6600, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 6610);
    const winKill = auth.processShotEvent(
      makeShot({ shotSeq: 5, clientShotTs: 6800, hitZoneId: HIT_ZONE_TO_ID.HEAD }),
      6810,
    );
    expect(winKill.accepted).toBe(true);
    expect(winKill.confirmPacket!.matchFlags & HIT_FLAG_MATCH_OVER).toBe(HIT_FLAG_MATCH_OVER);
    expect(auth.isMatchOver()).toBe(true);
    expect(auth.getWinnerPeerId()).toBe(1);

    // Rematch resets everything cleanly
    const resetPkt = auth.resetMatch(7500);
    expect(resetPkt.resMode).toBe(RES_MODE_MATCH_RESET);
    expect(auth.isMatchOver()).toBe(false);
    expect(auth.getPlayer(1)!.score).toBe(0);
    expect(auth.getPlayer(2)!.hp).toBe(100);
  });
});
