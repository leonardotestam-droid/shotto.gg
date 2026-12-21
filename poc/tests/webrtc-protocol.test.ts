import { describe, expect, it } from 'vitest';
import {
  HIT_FLAG_ELIMINATED,
  HIT_ZONE_TO_ID,
  PKT_TYPE_CLOCK_SYNC,
  PKT_TYPE_HIT_CONFIRM,
  PKT_TYPE_KINEMATIC_TELEMETRY,
  PKT_TYPE_REID_SIGNATURE,
  PKT_TYPE_SHOT_EVENT,
  POSTURE_FLAG_ALIVE,
  POSTURE_FLAG_PHONE_UP,
  POSTURE_FLAG_SEEING_TARGET,
  RES_MODE_IMMEDIATE,
  SIZE_CLOCK_SYNC,
  SIZE_HIT_CONFIRM,
  SIZE_KINEMATIC_TELEMETRY,
  SIZE_REID_SIGNATURE,
  SIZE_SHOT_EVENT,
  WEBRTC_DATAGRAM_OVERHEAD_BYTES,
  decodeBinaryPacket,
  decodeClockSync,
  decodeHitConfirm,
  decodeKinematicTelemetry,
  decodeReIdSignature,
  decodeShotEvent,
  encodeClockSync,
  encodeHitConfirm,
  encodeKinematicTelemetry,
  encodeReIdSignature,
  encodeShotEvent,
  packOcclFlags,
  unpackOcclFlags,
} from '../src/net/binaryProtocol';
import { ClockSynchronizer } from '../src/net/clockSync';

describe('WebRTC Binary Protocol (Little-Endian exact byte layouts)', () => {
  it('encodes and decodes PKT_KINEMATIC_TELEMETRY in exactly 44 bytes with CRC-16 validation', () => {
    const stepWin = new Uint16Array([10, 20, 30, 40, 50, 60, 70, 80]);
    const buf = encodeKinematicTelemetry({
      peerId: 2,
      seq: 1024,
      tsMs: 987654,
      headingDeg: -135.42,
      pitchDeg: 14.75,
      yawRateDegPerSec: -182.4,
      accelH: 3.45,
      accelV: -2.18,
      stepFreqHz: 2.35,
      postureFlags: POSTURE_FLAG_ALIVE | POSTURE_FLAG_SEEING_TARGET | POSTURE_FLAG_PHONE_UP,
      visCount: 2,
      primaryBearingDeg: 18.25,
      primaryDistCm: 345,
      compactStepWin: stepWin,
    });

    expect(buf.byteLength).toBe(SIZE_KINEMATIC_TELEMETRY);
    expect(buf.byteLength).toBe(44);

    const decoded = decodeBinaryPacket(buf);
    expect(decoded?.type).toBe(PKT_TYPE_KINEMATIC_TELEMETRY);
    if (!decoded || decoded.type !== PKT_TYPE_KINEMATIC_TELEMETRY) throw new Error('unexpected');

    expect(decoded.peerId).toBe(2);
    expect(decoded.seq).toBe(1024);
    expect(decoded.tsMs).toBe(987654);
    expect(decoded.headingDeg).toBeCloseTo(-135.42, 2);
    expect(decoded.pitchDeg).toBeCloseTo(14.75, 2);
    expect(decoded.yawRateDegPerSec).toBeCloseTo(-182.4, 1);
    expect(decoded.accelH).toBeCloseTo(3.45, 2);
    expect(decoded.accelV).toBeCloseTo(-2.18, 2);
    expect(decoded.stepFreqHz).toBeCloseTo(2.35, 2);
    expect(decoded.visCount).toBe(2);
    expect(decoded.primaryBearingDeg).toBeCloseTo(18.25, 2);
    expect(decoded.primaryDistCm).toBe(345);
    expect(Array.from(decoded.compactStepWin)).toEqual([10, 20, 30, 40, 50, 60, 70, 80]);

    // Flip 1 bit in payload -> CRC-16 MUST reject corrupted packet!
    const corrupted = new Uint8Array(buf.slice(0));
    corrupted[12] ^= 0x04;
    expect(decodeKinematicTelemetry(corrupted.buffer)).toBeNull();
  });

  it('encodes and decodes PKT_SHOT_EVENT in exactly 48 bytes with occlFlags & CRC check', () => {
    const occlFlags = packOcclFlags({
      isPartiallyOccluded: true,
      phoneUp: true,
      retroactivePending: false,
      retroactiveResolved: true,
      maskStencilHits: 4,
    });
    const reidHash = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const buf = encodeShotEvent({
      shooterId: 1,
      shotSeq: 77,
      clientShotTs: 1234567,
      weaponId: 0,
      hitZoneId: HIT_ZONE_TO_ID.HEAD,
      cand1Id: 2,
      cand1Prob: 238,
      cand2Id: 3,
      cand2Prob: 12,
      trackLocalId: 9,
      aimHeadingDeg: 42.5,
      aimPitchDeg: -5.25,
      estDistCm: 420,
      maskCovX1000: 765,
      reidHash8: reidHash,
      frameHash: 0xdeadbeef,
      shooterYawRateDegPerSec: 34.5,
      depthConfX1000: 880,
      occlFlags,
    });

    expect(buf.byteLength).toBe(SIZE_SHOT_EVENT);
    expect(buf.byteLength).toBe(48);

    const decoded = decodeShotEvent(buf);
    expect(decoded).not.toBeNull();
    expect(decoded!.type).toBe(PKT_TYPE_SHOT_EVENT);
    expect(decoded!.shooterId).toBe(1);
    expect(decoded!.cand1Id).toBe(2);
    expect(decoded!.cand1Prob).toBe(238);
    expect(decoded!.frameHash).toBe(0xdeadbeef);
    expect(Array.from(decoded!.reidHash8)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);

    const unpacked = unpackOcclFlags(decoded!.occlFlags);
    expect(unpacked).toEqual({
      isPartiallyOccluded: true,
      phoneUp: true,
      retroactivePending: false,
      retroactiveResolved: true,
      maskStencilHits: 4,
    });

    // Tampered byte rejected by CRC-16
    const bad = new Uint8Array(buf.slice(0));
    bad[9] ^= 0x01;
    expect(decodeShotEvent(bad.buffer)).toBeNull();
  });

  it('encodes and decodes PKT_HIT_CONFIRM (24 B), PKT_REID_SIGNATURE (80 B), and PKT_CLOCK_SYNC (20 B)', () => {
    const hitBuf = encodeHitConfirm({
      shooterId: 1,
      victimId: 2,
      hitZoneId: HIT_ZONE_TO_ID.HEAD,
      shotSeq: 42,
      dmg: 68,
      victimHp: 0,
      serverTs: 555123,
      resMode: RES_MODE_IMMEDIATE,
      confByte: 245,
      stateHash: 0x12345678,
      shooterScore: 3,
      victimScore: 1,
      matchFlags: HIT_FLAG_ELIMINATED,
      incomingAngleDeg: 90,
    });
    expect(hitBuf.byteLength).toBe(SIZE_HIT_CONFIRM);
    expect(hitBuf.byteLength).toBe(24);
    const hit = decodeHitConfirm(hitBuf)!;
    expect(hit.type).toBe(PKT_TYPE_HIT_CONFIRM);
    expect(hit.dmg).toBe(68);
    expect(hit.victimHp).toBe(0);
    expect(hit.shooterScore).toBe(3);
    expect(hit.victimScore).toBe(1);
    expect(hit.matchFlags & HIT_FLAG_ELIMINATED).toBe(HIT_FLAG_ELIMINATED);
    expect(hit.incomingAngleDeg).toBeCloseTo(90, 0);

    const emb = new Int8Array(64);
    for (let i = 0; i < 64; i++) emb[i] = (i % 120) - 60;
    const lab = new Uint8Array([120, 140, 110, 80, 128, 128]);
    const reidBuf = encodeReIdSignature({
      subjectId: 2,
      observerId: 1,
      confByte: 230,
      tsMs: 99900,
      pcaEmb64: emb,
      labUpperLower: lab,
      luxHint: 420,
    });
    expect(reidBuf.byteLength).toBe(SIZE_REID_SIGNATURE);
    expect(reidBuf.byteLength).toBe(80);
    const reid = decodeReIdSignature(reidBuf)!;
    expect(reid.type).toBe(PKT_TYPE_REID_SIGNATURE);
    expect(reid.pcaEmb64[15]).toBe(-45);
    expect(Array.from(reid.labUpperLower)).toEqual([120, 140, 110, 80, 128, 128]);
    expect(reid.luxHint).toBe(420);

    const clkBuf = encodeClockSync({
      senderId: 2,
      syncSeq: 9,
      t1ClientSendMs: 10025.5,
      t2HostRecvMs: 50033.25,
    });
    expect(clkBuf.byteLength).toBe(SIZE_CLOCK_SYNC);
    expect(clkBuf.byteLength).toBe(20);
    const clk = decodeClockSync(clkBuf)!;
    expect(clk.type).toBe(PKT_TYPE_CLOCK_SYNC);
    expect(clk.t1ClientSendMs).toBeCloseTo(10025.5, 4);
    expect(clk.t2HostRecvMs).toBeCloseTo(50033.25, 4);
  });

  it('respects the < 2.5 KB/s upstream bandwidth budget including SCTP/DTLS/UDP overhead', () => {
    const telemetryBps = (SIZE_KINEMATIC_TELEMETRY + WEBRTC_DATAGRAM_OVERHEAD_BYTES) * 20;
    const shotsAvgBps = (SIZE_SHOT_EVENT + WEBRTC_DATAGRAM_OVERHEAD_BYTES) * 3;
    const reidAndSyncBps =
      (SIZE_REID_SIGNATURE + WEBRTC_DATAGRAM_OVERHEAD_BYTES) * 0.4 +
      (SIZE_CLOCK_SYNC + WEBRTC_DATAGRAM_OVERHEAD_BYTES) * 0.5;
    const totalUpstreamKBps = (telemetryBps + shotsAvgBps + reidAndSyncBps) / 1024;
    expect(totalUpstreamKBps).toBeLessThan(2.5);
  });

  it('converges ClockSynchronizer offset to < 2 ms despite asymmetric Wi-Fi jitter spikes', () => {
    const sync = new ClockSynchronizer();
    const trueOffset = 40000; // Host clock is +40,000 ms ahead of Guest

    // Feed 5 symmetric LAN samples (10 ms RTT) and 2 jitter spike samples (95 ms asymmetric)
    const testCases: Array<[number, number, number]> = [
      [1000, 1000 + trueOffset + 5, 1010],
      [2000, 2000 + trueOffset + 6, 2012],
      [3000, 3000 + trueOffset + 80, 3095], // Wi-Fi jitter spike
      [4000, 4000 + trueOffset + 4, 4008],
      [5000, 5000 + trueOffset + 5, 5010],
      [6000, 6000 + trueOffset + 70, 6090], // Wi-Fi jitter spike
      [7000, 7000 + trueOffset + 5, 7010],
    ];

    for (const [t1, t2, t4] of testCases) {
      sync.recordPong(t1, t2, t4);
    }

    expect(sync.isSynced()).toBe(true);
    expect(Math.abs(sync.getOffsetMs() - trueOffset)).toBeLessThan(2.0);
    expect(sync.getRttMs()).toBeLessThan(15);
    expect(sync.toLocalTime(sync.toHostTime(8500))).toBeCloseTo(8500, 4);
  });
});
