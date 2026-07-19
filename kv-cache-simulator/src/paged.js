// Allocator comparison: naive reservation vs PagedAttention block allocation.
// Pure functions, no DOM.

import { kvBytesPerToken } from './kvmath.js';

/**
 * Naive (pre-vLLM) serving reserves max_seq_len worth of contiguous KV slots
 * per sequence up front, because the tensor must be contiguous and the final
 * length is unknown. Paged allocation grabs fixed-size blocks on demand; the
 * only waste is internal fragmentation in the last block (< blockSize tokens).
 *
 * lengths: actual current lengths of the sequences in flight.
 * Returns bytes {allocated, used, wasted, utilization} per strategy.
 */
export function allocatorStats({ model, kvQuant, maxSeqLen, blockSize = 16, lengths }) {
  const perTok = kvBytesPerToken(model, kvQuant);
  const used = lengths.reduce((a, l) => a + l, 0) * perTok;

  const naiveAllocated = lengths.length * maxSeqLen * perTok;
  const pagedAllocated = lengths.reduce(
    (a, l) => a + Math.ceil(l / blockSize) * blockSize, 0) * perTok;

  const mk = (allocated) => ({
    allocated, used,
    wasted: allocated - used,
    utilization: allocated > 0 ? used / allocated : 1,
  });
  return { naive: mk(naiveAllocated), paged: mk(pagedAllocated), perTok };
}

/**
 * How many concurrent sequences fit in kvBudgetBytes under each allocator,
 * assuming request lengths drawn from `lengths` (cycled). Answers "where
 * PagedAttention wins": naive admits budget/(maxSeq*perTok) sequences no
 * matter how short requests actually are; paged admits by actual footprint.
 */
export function admissionCapacity({ model, kvQuant, maxSeqLen, blockSize = 16, lengths, kvBudgetBytes }) {
  const perTok = kvBytesPerToken(model, kvQuant);
  const naive = Math.floor(kvBudgetBytes / (maxSeqLen * perTok));

  let paged = 0, bytes = 0;
  for (let i = 0; ; i++) {
    const l = lengths[i % lengths.length];
    const cost = Math.ceil(l / blockSize) * blockSize * perTok;
    if (bytes + cost > kvBudgetBytes) break;
    bytes += cost;
    paged++;
    if (paged > 1e6) break; // safety valve for tiny models / huge budgets
  }
  return { naive, paged, gain: naive > 0 ? paged / naive : Infinity };
}

/**
 * Deterministic pseudo-random request-length mix (seeded LCG so the UI is
 * reproducible): roughly lognormal-shaped between min and maxSeqLen.
 */
export function sampleLengths({ n, maxSeqLen, min = 32, seed = 42 }) {
  let s = seed >>> 0;
  const rand = () => ((s = (1664525 * s + 1013904223) >>> 0) / 2 ** 32);
  const out = [];
  for (let i = 0; i < n; i++) {
    // sum of uniforms -> bell; exponentiate for a right skew
    const g = (rand() + rand() + rand()) / 3;
    const l = Math.round(min + (maxSeqLen - min) * g * g);
    out.push(Math.max(min, Math.min(maxSeqLen, l)));
  }
  return out;
}
