import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MODELS, GPUS, KV_QUANTS, WEIGHT_QUANTS } from '../src/presets.js';
import { decodeStep, paretoSweep, computeKneeBatch } from '../src/perf.js';

const base = {
  model: MODELS['llama3-8b'], kvQuant: KV_QUANTS.fp16, weightQuant: WEIGHT_QUANTS.fp16,
  gpu: GPUS['a100-80'], seqLen: 4096,
};

test('batch 1 decode is memory-bound and dominated by weights', () => {
  const p = decodeStep({ ...base, batch: 1 });
  assert.equal(p.bound, 'memory');
  assert.ok(p.wBytes > p.kvBytes);
  // sanity: 16GB weights / (2039GB/s * 0.7) ≈ 11ms floor
  assert.ok(p.stepMs > 10 && p.stepMs < 30);
});

test('throughput rises ~linearly while memory-bound, then saturates', () => {
  const t1 = decodeStep({ ...base, batch: 1 }).throughput;
  const t8 = decodeStep({ ...base, batch: 8 }).throughput;
  assert.ok(t8 > 5 * t1); // near-free batching in the weight-dominated regime
  const knee = computeKneeBatch(base);
  if (isFinite(knee)) {
    const big = decodeStep({ ...base, batch: Math.ceil(knee * 4) });
    assert.equal(big.bound, 'compute');
  }
});

test('latency is monotonically non-decreasing in batch', () => {
  let prev = 0;
  for (const b of [1, 2, 4, 8, 16, 32, 64, 128]) {
    const { stepMs } = decodeStep({ ...base, batch: b });
    assert.ok(stepMs >= prev - 1e-9);
    prev = stepMs;
  }
});

test('pareto sweep ends at the OOM wall and stays feasible', () => {
  const sw = paretoSweep(base);
  assert.ok(sw.maxBatch > 0);
  const last = sw.points[sw.points.length - 1];
  assert.equal(last.batch, sw.maxBatch);
  const perSeq = sw.points[0].kvBytes; // batch 1 KV bytes = perSeq
  assert.ok(sw.maxBatch * perSeq <= sw.kvBudgetBytes);
  assert.ok((sw.maxBatch + 1) * perSeq > sw.kvBudgetBytes);
});

test('int4 KV extends max batch ~4x over fp16 at the same budget', () => {
  const f = paretoSweep(base).maxBatch;
  const q = paretoSweep({ ...base, kvQuant: KV_QUANTS.int4 }).maxBatch;
  assert.ok(q / f > 3.5 && q / f < 4.5);
});

test('quantized KV never lowers peak throughput on the frontier', () => {
  const peak = (sw) => Math.max(...sw.points.map(p => p.throughput));
  assert.ok(peak(paretoSweep({ ...base, kvQuant: KV_QUANTS.int4 })) >=
            peak(paretoSweep(base)) - 1e-9);
});

test('knee batch solves tMem == tCompute (short context, finite knee)', () => {
  // at 4k ctx on A100 KV reads outgrow compute per unit batch → knee = ∞;
  // use 512 ctx where a finite crossover exists
  const short = { ...base, seqLen: 512 };
  const knee = computeKneeBatch(short);
  assert.ok(isFinite(knee) && knee > 1);
  const eps = decodeStep({ ...short, batch: knee });
  // at the knee both roofs are equal → bound is ambiguous but times match
  const tMem = (eps.wBytes + eps.kvBytes) / (base.gpu.bwGBs * 1e9 * 0.7);
  const tCmp = 2 * base.model.params * 1e9 * knee / (base.gpu.tflops * 1e12 * 0.5);
  assert.ok(Math.abs(tMem - tCmp) / tMem < 1e-6);
});

test('long context can make decode memory-bound forever (knee = Infinity)', () => {
  const knee = computeKneeBatch({ ...base, seqLen: 131072 });
  assert.equal(knee, Infinity);
});
