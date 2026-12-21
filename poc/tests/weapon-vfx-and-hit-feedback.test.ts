import { describe, expect, it } from 'vitest';
import { AdaptiveThermalGovernor } from '../src/cv/thermalGovernor';
import type { ImuSample } from '../src/cv/types';
import {
  Fake3DWeaponRig,
  WEAPON_POSE_SOURCES,
  resolveReloadPoseIndex,
} from '../src/render/fake3dWeaponRig';
import { HitFeedbackController, resolveDamagePopKind } from '../src/ui/hitFeedbackController';

const CALM_IMU: ImuSample = {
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
  source: 'sensor',
};

describe('AAA Hit Feedback & Floating Damage Numbers (White Normal / Red Headshot)', () => {
  it('classifies TORSO/LIMB as normal white hits, HEAD as red headshot, and suppresses MISS/COVER popups', () => {
    expect(resolveDamagePopKind('TORSO')).toBe('torso');
    expect(resolveDamagePopKind('LIMB')).toBe('limb');
    expect(resolveDamagePopKind('HEAD')).toBe('head');
    expect(resolveDamagePopKind('MISS')).toBeNull();
    expect(resolveDamagePopKind('COVER_BLOCKED')).toBeNull();
  });

  it('spawns pooled white normal & red headshot popups with distinct scale, staggered anti-overlap positions, and clean expiry', () => {
    const controller = new HitFeedbackController(
      { layer: null, hitMarker: null, hitRing: null, coverBadge: null, elimBadge: null },
      8,
    );
    controller.setAnchor(195, 422);

    controller.triggerHit({ damage: 28, zone: 'TORSO' });
    controller.triggerHit({ damage: 56, zone: 'HEAD', isElim: true });
    controller.triggerHit({ damage: 17, zone: 'LIMB' });
    controller.triggerHit({ damage: 28, zone: 'COVER_BLOCKED' });

    controller.update(0.03);
    controller.update(0.03);

    const active = controller.getActivePopups();
    expect(active).toHaveLength(3);

    const torso = active.find((p) => p.kind === 'torso')!;
    const head = active.find((p) => p.kind === 'head')!;
    const limb = active.find((p) => p.kind === 'limb')!;

    expect(torso.damage).toBe(28);
    expect(head.damage).toBe(56);
    expect(head.isElim).toBe(true);
    expect(limb.damage).toBe(17);

    expect(head.scale).toBeGreaterThan(torso.scale);
    expect(torso.scale).toBeGreaterThan(limb.scale);
    expect(Math.hypot(head.x - torso.x, head.y - torso.y)).toBeGreaterThan(10);

    for (let i = 0; i < 20; i++) {
      controller.update(0.04);
    }
    expect(controller.getActivePopups()).toHaveLength(0);
  });

  it('enforces strict fixed Zero-GC pool cap under rapid burst fire', () => {
    const controller = new HitFeedbackController(
      { layer: null, hitMarker: null, hitRing: null, coverBadge: null, elimBadge: null },
      6,
    );
    for (let i = 0; i < 18; i++) {
      controller.triggerHit({ damage: 28, zone: i % 3 === 0 ? 'HEAD' : 'TORSO' });
      controller.update(0.016);
    }
    expect(controller.getPoolSize()).toBe(6);
    expect(controller.getActivePopups().length).toBeLessThanOrEqual(6);
  });
});

describe('Zero-Lag 60 FPS Photorealistic Pistol Pose Rig (Mechanical Blowback & 6-Pose Reload)', () => {
  it('preloads 8 pose frames, triggers crisp mechanical slide blowback with zero fire/smoke VFX, and settles cleanly', () => {
    const rig = new Fake3DWeaponRig(null);
    expect(rig.getLoadout()).toBe('pistol');
    expect(WEAPON_POSE_SOURCES).toHaveLength(8);
    expect(rig.getPhysicsSnapshot().activePoseIndex).toBe(0);

    rig.triggerFire('HEAD');
    const snapPeak = rig.getPhysicsSnapshot();
    expect(snapPeak.activePoseIndex).toBe(1);
    expect(snapPeak.slideBackActive).toBe(true);
    expect(snapPeak.recoilKickPx).toBeGreaterThan(10);
    expect(snapPeak.recoilScale).toBeGreaterThan(1.03);

    for (let i = 0; i < 60; i++) {
      rig.render(1 / 60, CALM_IMU);
    }
    const snapRest = rig.getPhysicsSnapshot();
    expect(snapRest.activePoseIndex).toBe(0);
    expect(snapRest.slideBackActive).toBe(false);
    expect(Math.abs(snapRest.recoilKickPx)).toBeLessThan(0.5);
  });

  it('steps sequentially through all 6 photographic hand-reload poses and returns smoothly to idle', () => {
    expect(resolveReloadPoseIndex(0.05)).toBe(2);
    expect(resolveReloadPoseIndex(0.25)).toBe(3);
    expect(resolveReloadPoseIndex(0.45)).toBe(4);
    expect(resolveReloadPoseIndex(0.65)).toBe(5);
    expect(resolveReloadPoseIndex(0.8)).toBe(6);
    expect(resolveReloadPoseIndex(0.95)).toBe(7);

    const rig = new Fake3DWeaponRig(null);
    const seenPoses = new Set<number>();

    rig.triggerReload();
    seenPoses.add(rig.getPhysicsSnapshot().activePoseIndex);

    for (let i = 0; i < 60; i++) {
      rig.render(1 / 60, CALM_IMU);
      seenPoses.add(rig.getPhysicsSnapshot().activePoseIndex);
    }

    // Must have visited every single one of the 6 sequential reload poses (2..7) and returned to idle (0)
    for (const poseIdx of [2, 3, 4, 5, 6, 7, 0]) {
      expect(seenPoses.has(poseIdx)).toBe(true);
    }
    expect(rig.getPhysicsSnapshot().activePoseIndex).toBe(0);
    expect(rig.getPhysicsSnapshot().reloadProgress).toBe(0);
  });

  it('tracks IMU sway smoothly and keeps AdaptiveThermalGovernor P95 ring buffer accurate without 60 Hz sorting', () => {
    const rig = new Fake3DWeaponRig(null);
    const panningImu: ImuSample = { ...CALM_IMU, wy: 1.4, wx: -0.6 };

    for (let i = 0; i < 10; i++) {
      rig.render(1 / 60, panningImu);
    }
    const swayed = rig.getPhysicsSnapshot();
    expect(swayed.swayX).toBeLessThan(-4);
    expect(swayed.swayY).toBeLessThan(-2);

    const gov = new AdaptiveThermalGovernor();
    for (let i = 0; i < 150; i++) {
      gov.recordRenderFrame(i < 140 ? 16.5 : 22.0);
    }
    expect(gov.computeRenderP95()).toBeCloseTo(22.0, 1);
  });

  it('stays vibration-free after sustained rapid firing, noisy accelerometer taps, and 50 ms frame drops', () => {
    const transforms: Array<{ tx: number; ty: number }> = [];
    const fakeFrame = {
      style: {
        width: '',
        height: '',
        left: '',
        top: '',
        transform: '',
      },
    };
    const rig = new Fake3DWeaponRig(null);
    (rig as unknown as { rigFrameEl: typeof fakeFrame }).rigFrameEl = fakeFrame;

    // Simulate 90 seconds of gameplay with intermittent rapid bursts + noisy phone accelerometer taps
    for (let f = 0; f < 5400; f++) {
      if (f % 180 === 0 || f % 180 === 9 || f % 180 === 18) {
        rig.triggerFire('TORSO');
      }
      const tapNoise = Math.sin(f * 1.7) * 0.85;
      const noisyImu: ImuSample = {
        ...CALM_IMU,
        ax: 0.4 + tapNoise,
        az: 0.35 - tapNoise * 0.6,
        wx: Math.sin(f * 2.3) * 0.02,
        wy: Math.cos(f * 1.9) * 0.02,
      };
      // Include occasional 50ms low-FPS spikes to verify critically-damped recoil stability
      const dt = f % 25 === 0 ? 0.05 : 1 / 60;
      rig.render(dt, noisyImu);

      // Measure frame-to-frame motion after 60s when resting between bursts
      if (f > 5280) {
        const m = fakeFrame.style.transform.match(/translate3d\(([-\d.]+)px,([-\d.]+)px,0\)/);
        if (m) {
          transforms.push({ tx: Number(m[1]), ty: Number(m[2]) });
        }
      }
    }

    // Recoil must never go negative / oscillate under 50ms spikes
    expect(rig.getPhysicsSnapshot().recoilKickPx).toBeGreaterThanOrEqual(0);
    expect(transforms.length).toBeGreaterThan(20);

    // Frame-to-frame delta during idle breathing + noisy accelerometer must remain silky-smooth (< 0.8 px/frame)
    let maxFrameJumpPx = 0;
    for (let i = 1; i < transforms.length; i++) {
      const jump = Math.hypot(
        transforms[i].tx - transforms[i - 1].tx,
        transforms[i].ty - transforms[i - 1].ty,
      );
      if (jump > maxFrameJumpPx) maxFrameJumpPx = jump;
    }
    expect(maxFrameJumpPx).toBeLessThan(0.8);
  });
});
