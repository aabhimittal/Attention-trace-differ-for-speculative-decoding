import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MODELS, KV_QUANTS, WEIGHT_QUANTS } from '../src/presets.js';
import { kvBytesPerToken, mhaEquivalentBytesPerToken, kvBytesTotal, memoryBreakdown, kvBudget, maxBatch, maxSeqLen, GiB } from '../src/kvmath.js';

const fp16 = KV_QUANTS.fp16;

test('Llama 3 8B FP16: 2*32*8*128*2 = 131072 B/token', () => {
  assert.equal(kvBytesPerToken(MODELS['llama3-8b'], fp16), 131072);
});

test('Llama 3 70B FP16 at 8k ctx, batch 1 = 2.5 GiB', () => {
  const b = kvBytesTotal(MODELS['llama3-70b'], fp16, 8192, 1);
  assert.equal(b / GiB, 2.5); // 2*80*8*128*2*8192 = 2.5 GiB exactly
});

test('GQA ratio: 8B model KV is 4x smaller than MHA equivalent', () => {
  const m = MODELS['llama3-8b'];
  assert.equal(mhaEquivalentBytesPerToken(m, fp16) / kvBytesPerToken(m, fp16), m.heads / m.kvHeads);
});

test('MQA caches a single head', () => {
  const m = MODELS['falcon-7b'];
  assert.equal(kvBytesPerToken(m, fp16), 2 * 32 * 1 * 64 * 2);
});

test('DeepSeek-V3 MLA: 61*(512+64)*2 B/token — ~57x under its MHA dims', () => {
  const m = MODELS['deepseek-v3'];
  assert.equal(kvBytesPerToken(m, fp16), 61 * 576 * 2);
  assert.ok(mhaEquivalentBytesPerToken(m, fp16) / kvBytesPerToken(m, fp16) > 50);
});

test('int4 halves int8, plus identical group-scale overhead', () => {
  const m = MODELS['llama3-8b'];
  const i8 = kvBytesPerToken(m, KV_QUANTS.int8);
  const i4 = kvBytesPerToken(m, KV_QUANTS.int4);
  const raw = kvBytesPerToken(m, fp16) / 2;
  const overhead = 2 * m.layers * m.kvHeads * m.headDim * (2 / 128);
  assert.equal(i8, raw + overhead);
  assert.equal(i4, raw / 2 + overhead);
});

test('memoryBreakdown flags OOM and components sum to total', () => {
  const args = { model: MODELS['llama3-70b'], kvQuant: fp16, weightQuant: WEIGHT_QUANTS.fp16, gpuMemGB: 80, seqLen: 8192, batch: 8, overheadFrac: 0.1 };
  const bd = memoryBreakdown(args); // 141.2GB weights alone > 80GB
  assert.ok(bd.oom);
  assert.ok(Math.abs(bd.weights + bd.overhead + bd.kv + bd.free - bd.total) < 1);
  assert.ok(!memoryBreakdown({ ...args, model: MODELS['llama3-8b'] }).oom);
});

test('maxBatch and maxSeqLen invert each other at the boundary', () => {
  const args = { model: MODELS['llama3-8b'], kvQuant: fp16, weightQuant: WEIGHT_QUANTS.fp16, gpuMemGB: 80, overheadFrac: 0.1 };
  const mb = maxBatch(args, 4096);
  assert.ok(mb > 0);
  assert.ok(maxSeqLen(args, mb) >= 4096);
  assert.ok(maxSeqLen(args, mb + 1) < 4096 || maxBatch(args, 4096) === mb);
  // consistency: mb seqs of 4096 fit the budget, mb+1 don't
  const perSeq = kvBytesPerToken(args.model, fp16) * 4096;
  assert.ok(mb * perSeq <= kvBudget(args));
  assert.ok((mb + 1) * perSeq > kvBudget(args));
});

test('zero budget when weights exceed device memory', () => {
  assert.equal(kvBudget({ model: MODELS['llama3-70b'], weightQuant: WEIGHT_QUANTS.fp16, gpuMemGB: 24 }), 0);
});
