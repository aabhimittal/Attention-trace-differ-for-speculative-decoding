import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MODELS, KV_QUANTS } from '../src/presets.js';
import { allocatorStats, admissionCapacity, sampleLengths } from '../src/paged.js';
import { kvBytesPerToken } from '../src/kvmath.js';

const base = { model: MODELS['llama3-8b'], kvQuant: KV_QUANTS.fp16, maxSeqLen: 8192, blockSize: 16 };
const perTok = kvBytesPerToken(base.model, base.kvQuant);

test('paged waste is bounded by one block per sequence', () => {
  const lengths = [1, 17, 4095, 8192];
  const { paged } = allocatorStats({ ...base, lengths });
  assert.ok(paged.wasted <= lengths.length * base.blockSize * perTok);
  assert.ok(paged.utilization > 0.99 || paged.wasted / perTok < lengths.length * base.blockSize);
});

test('naive reserves maxSeqLen regardless of actual length', () => {
  const { naive } = allocatorStats({ ...base, lengths: [100, 200] });
  assert.equal(naive.allocated, 2 * 8192 * perTok);
  assert.equal(naive.used, 300 * perTok);
});

test('exact multiple of block size wastes nothing under paging', () => {
  const { paged } = allocatorStats({ ...base, lengths: [1600] });
  assert.equal(paged.wasted, 0);
  assert.equal(paged.utilization, 1);
});

test('admission: paged fits strictly more short sequences than naive', () => {
  const lengths = sampleLengths({ n: 256, maxSeqLen: 8192 });
  const cap = admissionCapacity({ ...base, lengths, kvBudgetBytes: 40 * 1024 ** 3 });
  assert.ok(cap.paged > cap.naive);
  assert.ok(cap.gain > 1);
});

test('admission: equal-ish when every sequence uses its full reservation', () => {
  const cap = admissionCapacity({ ...base, lengths: [8192], kvBudgetBytes: 10 * 1024 ** 3 });
  assert.equal(cap.paged, cap.naive); // 8192 is block-aligned → identical cost
});

test('sampleLengths is deterministic and in range', () => {
  const a = sampleLengths({ n: 100, maxSeqLen: 4096 });
  const b = sampleLengths({ n: 100, maxSeqLen: 4096 });
  assert.deepEqual(a, b);
  assert.ok(a.every(l => l >= 32 && l <= 4096));
});
