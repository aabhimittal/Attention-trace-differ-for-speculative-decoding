// Roofline model of decode: the latency/throughput interaction with KV cache.
// Pure functions, no DOM.
//
// Decode step time = max(memory time, compute time):
//   t_mem     = (weight bytes + total KV bytes read) / (BW * MBU)
//   t_compute = 2 * params * batch FLOPs / (peak FLOPS * MFU)
// Small batch  -> memory-bound (weights dominate; batching is ~free).
// Large batch  -> KV reads and/or compute dominate; latency climbs,
//                 throughput flattens. The memory budget truncates the curve
//                 (OOM) — often before the compute knee. That truncation is
//                 exactly what KV quantization / GQA / PagedAttention move.

import { kvBytesPerToken, weightBytes, kvBudget } from './kvmath.js';

export const DEFAULT_EFF = { mbu: 0.7, mfu: 0.5 };

/** One decode step at batch B where every sequence has ~seqLen tokens of KV. */
export function decodeStep({ model, kvQuant, weightQuant, gpu, batch, seqLen, eff = DEFAULT_EFF }) {
  const wBytes = weightBytes(model, weightQuant);
  const kvBytes = batch * seqLen * kvBytesPerToken(model, kvQuant);
  const tMem = (wBytes + kvBytes) / (gpu.bwGBs * 1e9 * eff.mbu);
  const tCompute = (2 * model.params * 1e9 * batch) / (gpu.tflops * 1e12 * eff.mfu);
  const t = Math.max(tMem, tCompute);
  return {
    stepMs: t * 1e3,                // == inter-token latency for every user
    throughput: batch / t,          // aggregate tokens/s
    perUserTokS: 1 / t,
    bound: tMem >= tCompute ? 'memory' : 'compute',
    kvBytes, wBytes,
  };
}

/**
 * Sweep batch size 1..maxB at fixed seqLen and memory budget.
 * Every point is feasible; the last one sits at the OOM wall.
 * The (latency, throughput) curve IS the Pareto frontier: throughput is
 * non-decreasing and latency non-decreasing in B, so no point dominates
 * another — the sweep exposes the trade, and the budget decides where it ends.
 */
export function paretoSweep({ model, kvQuant, weightQuant, gpu, seqLen, overheadFrac = 0.10, eff = DEFAULT_EFF, maxPoints = 4096 }) {
  const budget = kvBudget({ model, weightQuant, gpuMemGB: gpu.memGB, overheadFrac });
  const perSeq = kvBytesPerToken(model, kvQuant) * seqLen;
  const maxB = Math.min(maxPoints, Math.floor(budget / perSeq));
  const points = [];
  // log-ish spacing keeps the sweep cheap at huge maxB without losing shape
  let b = 1;
  while (b <= maxB) {
    const p = decodeStep({ model, kvQuant, weightQuant, gpu, batch: b, seqLen, eff });
    points.push({ batch: b, ...p });
    b = b < 16 ? b + 1 : Math.max(b + 1, Math.round(b * 1.08));
  }
  if (points.length && points[points.length - 1].batch !== maxB && maxB >= 1) {
    points.push({ batch: maxB, ...decodeStep({ model, kvQuant, weightQuant, gpu, batch: maxB, seqLen, eff }) });
  }
  return { points, maxBatch: maxB, kvBudgetBytes: budget };
}

/** Batch beyond which decode flips from memory- to compute-bound (no budget). */
export function computeKneeBatch({ model, kvQuant, weightQuant, gpu, seqLen, eff = DEFAULT_EFF }) {
  // solve tMem(B) == tCompute(B) for B
  const perTok = kvBytesPerToken(model, kvQuant);
  const w = weightBytes(model, weightQuant);
  const memRate = gpu.bwGBs * 1e9 * eff.mbu;
  const flopRate = gpu.tflops * 1e12 * eff.mfu;
  const cPerB = 2 * model.params * 1e9 / flopRate; // compute time per unit batch
  const denom = cPerB - (seqLen * perTok) / memRate;
  if (denom <= 0) return Infinity;                 // KV reads outgrow compute forever
  return (w / memRate) / denom;
}
