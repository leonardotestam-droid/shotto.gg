/**
 * All 2D person-overlay graphics (silhouettes, bounding boxes, tactical brackets,
 * keypoints, Z-MIF/distance labels, and target popups) have been intentionally removed
 * so the real-world camera feed stays 100% unobstructed.
 *
 * Visual hit/aim feedback is now handled exclusively by the 100% GPU-composited
 * screen-perimeter Ambient Edge Glow controller (`ambientEdgeGlow.ts`).
 */
export {
  AmbientEdgeGlowController,
  resolveEdgeGlowChannel,
  type EdgeGlowChannel,
  type EdgeGlowElements,
} from './ambientEdgeGlow';
