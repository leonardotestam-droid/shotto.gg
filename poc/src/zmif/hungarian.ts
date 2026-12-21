/**
 * Exact Hungarian Algorithm (Kuhn-Munkres) for rectangular cost matrices (rows <= cols).
 * Solves global 1-to-1 Linear Sum Assignment in O(rows^2 * cols) — takes < 0.1 ms for K <= 12, N <= 12.
 *
 * Returns `rowToCol[r]` giving the assigned column index for each row `r in [0, rows-1]`.
 */
export function solveHungarianAssignment(costMatrix: number[][]): number[] {
  const nRows = costMatrix.length;
  if (nRows === 0) return [];
  const nCols = costMatrix[0].length;
  if (nCols < nRows) {
    throw new Error(`Hungarian solver requires cols (${nCols}) >= rows (${nRows})`);
  }

  // 1-indexed potentials and matching arrays
  const u = new Float64Array(nRows + 1);
  const v = new Float64Array(nCols + 1);
  const p = new Int32Array(nCols + 1);
  const way = new Int32Array(nCols + 1);

  for (let i = 1; i <= nRows; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(nCols + 1);
    minv.fill(Infinity);
    const used = new Uint8Array(nCols + 1);

    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      const row = costMatrix[i0 - 1];

      for (let j = 1; j <= nCols; j++) {
        if (used[j]) continue;
        const cur = row[j - 1] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }

      for (let j = 0; j <= nCols; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);

    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const result = new Array<number>(nRows).fill(-1);
  for (let j = 1; j <= nCols; j++) {
    if (p[j] > 0) {
      result[p[j] - 1] = j - 1;
    }
  }
  return result;
}
