// Exact KV-cache byte accounting. Pure functions, no DOM.

import { ATTN } from './presets.js';

export const GiB = 1024 ** 3;
export const MiB = 1024 ** 2;

/**
 * Bytes of KV cache per token for one full forward pass through all layers.
 * MHA/GQA/MQA: 2 (K and V) * layers * kvHeads * headDim * bytesPerEl.
 * MLA: layers * (dC + dRope) * bytesPerEl — a single compressed latent plus
 * the decoupled RoPE key, shared across all query heads; no separate V cache.
 */
export function kvBytesPerToken(model, kvQuant) {
  const b = kvQuant.bytesPerEl;
  if (model.attn === ATTN.MLA) {
    const { dC, dRope } = model.mla;
    return model.layers * (dC + dRope) * b;
  }
  return 2 * model.layers * model.kvHeads * model.headDim * b;
}

/** What the same model would pay with full MHA (kvHeads = heads). */
export function mhaEquivalentBytesPerToken(model, kvQuant) {
  return 2 * model.layers * model.heads * model.headDim * kvQuant.bytesPerEl;
}

export function kvBytesPerSeq(model, kvQuant, seqLen) {
  return kvBytesPerToken(model, kvQuant) * seqLen;
}

export function kvBytesTotal(model, kvQuant, seqLen, batch) {
  return kvBytesPerSeq(model, kvQuant, seqLen) * batch;
}

export function weightBytes(model, weightQuant) {
  return model.params * 1e9 * weightQuant.bytesPerParam;
}

/**
 * Full device-memory budget breakdown, all in bytes.
 * overheadFrac covers activations, CUDA/framework context, workspace, NCCL
 * buffers etc. (vLLM's gpu_memory_utilization mirrors the same idea).
 */
export function memoryBreakdown({ model, kvQuant, weightQuant, gpuMemGB, seqLen, batch, overheadFrac = 0.10 }) {
  const total = gpuMemGB * GiB;
  const weights = weightBytes(model, weightQuant);
  const overhead = total * overheadFrac;
  const kv = kvBytesTotal(model, kvQuant, seqLen, batch);
  const free = total - weights - overhead - kv;
  return { total, weights, overhead, kv, free, oom: free < 0 };
}

/** KV budget = memory left for cache after weights + overhead. */
export function kvBudget({ model, weightQuant, gpuMemGB, overheadFrac = 0.10 }) {
  const total = gpuMemGB * GiB;
  return Math.max(0, total - weightBytes(model, weightQuant) - total * overheadFrac);
}

/** Largest batch that fits at a given sequence length (0 if even B=1 OOMs). */
export function maxBatch(args, seqLen) {
  const perSeq = kvBytesPerSeq(args.model, args.kvQuant, seqLen);
  if (perSeq <= 0) return Infinity;
  return Math.floor(kvBudget(args) / perSeq);
}

/** Largest sequence length that fits at a given batch size. */
export function maxSeqLen(args, batch) {
  const perTok = kvBytesPerToken(args.model, args.kvQuant) * batch;
  if (perTok <= 0) return Infinity;
  return Math.floor(kvBudget(args) / perTok);
}

export function fmtBytes(bytes) {
  const abs = Math.abs(bytes);
  if (abs >= GiB) return (bytes / GiB).toFixed(2) + ' GiB';
  if (abs >= MiB) return (bytes / MiB).toFixed(2) + ' MiB';
  if (abs >= 1024) return (bytes / 1024).toFixed(2) + ' KiB';
  return Math.round(bytes) + ' B';
}
