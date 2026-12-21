import { describe, expect, it } from 'vitest';
import { MatchAuthority } from '../src/game/matchAuthority';
import { applyHitConfirmToHudState, createInitialPvpHudState } from '../src/game/pvpHudState';
import {
  HIT_ZONE_TO_ID,
  PKT_TYPE_HIT_CONFIRM,
  PKT_TYPE_SHOT_EVENT,
  RES_MODE_REJECTED_COVER,
  packOcclFlags,
  type HitConfirmPacket,
  type ShotEventPacket,
} from '../src/net/binaryProtocol';
import { resolveEdgeGlowChannel } from '../src/ui/ambientEdgeGlow';

function makeShot(overrides: Partial<ShotEventPacket> = {}): ShotEventPacket {
  return {
    type: PKT_TYPE_SHOT_EVENT,
    shooterId: 1,
    shotSeq: 1,
    clientShotTs: 1000,
    weaponId: 0,
    hitZoneId: HIT_ZONE_TO_ID.TORSO,
    cand1Id: 2,
    cand1Prob: 245,
    cand2Id: 0,
    cand2Prob: 0,
    trackLocalId: 1,
    aimHeadingDeg: 0,
    aimPitchDeg: 0,
    estDistCm: 300,
    maskCovX1000: 880,
    reidHash8: new Uint8Array(8),
    frameHash: 42,
    shooterYawRateDegPerSec: 0,
    depthConfX1000: 900,
    occlFlags: packOcclFlags({ isPartiallyOccluded: false, phoneUp: true, maskStencilHits: 5 }),
    ...overrides,
  };
}

describe('1v1 Dual-HP HUD Synchronization (Host & Guest symmetric state)', () => {
  it('syncs localHp, oppHp, KO state, respawn sync, and rematch reset identically across Host and Guest', () => {
    const auth = new MatchAuthority({ targetScore: 2, respawnDelayMs: 4000, spawnInvulnMs: 1200 });
    auth.registerPlayer(1, 'ALPHA', 1000);
    auth.registerPlayer(2, 'BRAVO', 1000);

    let hostHud = createInitialPvpHudState();
    let guestHud = createInitialPvpHudState();

    const applyBoth = (raw: Omit<HitConfirmPacket, 'type'>) => {
      const pkt: HitConfirmPacket = { type: PKT_TYPE_HIT_CONFIRM, ...raw };
      hostHud = applyHitConfirmToHudState(hostHud, pkt, 1);
      guestHud = applyHitConfirmToHudState(guestHud, pkt, 2);
    };

    // 1. Host hits Guest in TORSO (-34 HP -> Guest 66 HP)
    const r1 = auth.processShotEvent(makeShot({ shotSeq: 1, clientShotTs: 1000, hitZoneId: HIT_ZONE_TO_ID.TORSO }), 1010);
    expect(r1.accepted).toBe(true);
    applyBoth(r1.confirmPacket!);

    expect(hostHud.localHp).toBe(100);
    expect(hostHud.oppHp).toBe(66);
    expect(hostHud.oppAlive).toBe(true);
    expect(guestHud.localHp).toBe(66);
    expect(guestHud.oppHp).toBe(100);
    expect(guestHud.localAlive).toBe(true);

    // 2. Rejected cover shot leaves both HP bars untouched
    const cov = auth.processShotEvent(
      makeShot({
        shotSeq: 2,
        clientShotTs: 1200,
        occlFlags: packOcclFlags({ isPartiallyOccluded: true, phoneUp: true, maskStencilHits: 1 }),
      }),
      1210,
    );
    expect(cov.confirmPacket!.resMode).toBe(RES_MODE_REJECTED_COVER);
    applyBoth(cov.confirmPacket!);
    expect(hostHud.oppHp).toBe(66);
    expect(guestHud.localHp).toBe(66);

    // 3. Host lands HEADSHOT (-68 HP -> Guest 0 HP, eliminated, Host score 1-0)
    const r2 = auth.processShotEvent(makeShot({ shotSeq: 3, clientShotTs: 1400, hitZoneId: HIT_ZONE_TO_ID.HEAD }), 1410);
    expect(r2.accepted).toBe(true);
    applyBoth(r2.confirmPacket!);

    expect(hostHud.oppHp).toBe(0);
    expect(hostHud.oppAlive).toBe(false);
    expect(hostHud.myScore).toBe(1);
    expect(hostHud.oppScore).toBe(0);

    expect(guestHud.localHp).toBe(0);
    expect(guestHud.localAlive).toBe(false);
    expect(guestHud.myScore).toBe(0);
    expect(guestHud.oppScore).toBe(1);

    // 4. Guest respawns after 4s -> RES_MODE_RESPAWN_SYNC restores oppHp on Host AND localHp on Guest!
    const respawnEvents = auth.tick(5500);
    expect(respawnEvents).toHaveLength(1);
    applyBoth(respawnEvents[0]);

    expect(hostHud.oppHp).toBe(100);
    expect(hostHud.oppAlive).toBe(true);
    expect(hostHud.myScore).toBe(1);
    expect(guestHud.localHp).toBe(100);
    expect(guestHud.localAlive).toBe(true);
    expect(guestHud.oppScore).toBe(1);

    // 5. Rematch reset -> RES_MODE_MATCH_RESET restores 100/100 HP and 0-0 scores on both peers
    const resetPkt = auth.resetMatch(6000);
    applyBoth(resetPkt);

    expect(hostHud).toEqual(createInitialPvpHudState());
    expect(guestHud).toEqual(createInitialPvpHudState());
  });
});

describe('Ambient Edge Glow Channel Mapping (Zero Person Overlays)', () => {
  it('maps HEAD -> head (Magenta/Neon Red), TORSO/LIMB -> body (Electric Cyan), COVER_BLOCKED -> cover, MISS/BYSTANDER -> miss', () => {
    expect(resolveEdgeGlowChannel('HEAD', false)).toBe('head');
    expect(resolveEdgeGlowChannel('TORSO', false)).toBe('body');
    expect(resolveEdgeGlowChannel('LIMB', false)).toBe('body');
    expect(resolveEdgeGlowChannel('COVER_BLOCKED', false)).toBe('cover');
    expect(resolveEdgeGlowChannel('MISS', false)).toBe('miss');

    // Bystanders MUST always fall back to subtle neutral/miss edge glow, never glowing hit colors!
    expect(resolveEdgeGlowChannel('HEAD', true)).toBe('miss');
    expect(resolveEdgeGlowChannel('TORSO', true)).toBe('miss');
    expect(resolveEdgeGlowChannel('LIMB', true)).toBe('miss');
  });
});

describe('1v1 Mobile Seg-Only Mode (No Pose Keypoints)', () => {
  it('never misclassifies sole 1v1 opponent as bystander when mobile skips pose model (keypoints=null, phoneUp=0.5)', async () => {
    const { ZmifIdentityEngine } = await import('../src/zmif/zmifEngine');
    const zmif = new ZmifIdentityEngine();
    zmif.registerPeer(1, 'HOST');

    const dummyMask = { width: 10, height: 10, data: new Float32Array(100) };
    const selfImu = {
      timestampMs: 0,
      wx: 0,
      wy: 0,
      wz: 0,
      ax: 0,
      ay: 0,
      az: 0,
      headingDeg: 0,
      hasCompass: false,
      pitchDeg: 0,
      rollDeg: 0,
      source: 'sensor' as const,
    };

    let now = 1000;
    for (let i = 0; i < 20; i++) {
      now += 50;
      zmif.update(
        [
          {
            id: 1,
            trackId: 1,
            score: 0.9,
            bbox: { x: 0.4, y: 0.2, w: 0.2, h: 0.5 },
            mask: dummyMask,
            maskCoverageRatio: 0.85,
            keypoints: null,
            estDistanceM: 3.0,
            isPartiallyOccluded: false,
            ageFrames: i + 1,
            missedFrames: 0,
            center: [0.5, 0.45],
            velTrue: [0.18, 0], // Opponent walking across room while pose model is disabled
            vertAccel: 0.1,
            phoneUpScore: 0.5,
            facingScore: 0.5,
            shoulderAngleRad: 0,
            lastCvTimestampMs: now,
          },
        ],
        selfImu,
        now,
      );
    }

    const assign = zmif.getAssignment(1)!;
    expect(assign.status).not.toBe('BYSTANDER');
    expect(resolveEdgeGlowChannel('TORSO', assign.status === 'BYSTANDER')).toBe('body');
    expect(resolveEdgeGlowChannel('HEAD', assign.status === 'BYSTANDER')).toBe('head');

    const shotEval = zmif.evaluateShotIdentity(
      {
        id: 1,
        trackId: 1,
        score: 0.9,
        bbox: { x: 0.4, y: 0.2, w: 0.2, h: 0.5 },
        mask: dummyMask,
        maskCoverageRatio: 0.85,
        keypoints: null,
        estDistanceM: 3.0,
        isPartiallyOccluded: false,
        ageFrames: 20,
        missedFrames: 0,
        center: [0.5, 0.45],
        velTrue: [0.18, 0],
        vertAccel: 0.1,
        phoneUpScore: 0.5,
        facingScore: 0.5,
        shoulderAngleRad: 0,
        lastCvTimestampMs: now,
      },
      {
        shotSeq: 1,
        shotLocalTsMs: now,
        shotSyncedTsMs: now,
        hitZone: 'HEAD',
        weaponId: 0,
        maskStencilHits: 5,
        aimHeadingDeg: 0,
        aimPitchDeg: 0,
        shooterYawRateDegPerSec: 0,
      },
    );
    expect(shotEval.decision).toBe('IMMEDIATE_LOCK');
    expect(shotEval.victimPeerId).toBe(1);
  });
});
