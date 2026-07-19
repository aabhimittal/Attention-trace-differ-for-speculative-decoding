import { MODELS, GPUS, KV_QUANTS, WEIGHT_QUANTS, ATTN } from './presets.js';
import { kvBytesPerToken, mhaEquivalentBytesPerToken, kvBytesPerSeq, kvBytesTotal, memoryBreakdown, kvBudget, maxBatch, maxSeqLen, fmtBytes, GiB } from './kvmath.js';
import { allocatorStats, admissionCapacity, sampleLengths } from './paged.js';
import { paretoSweep, decodeStep, computeKneeBatch } from './perf.js';
import { lineChart, stackedBar } from './charts.js';

const $ = (id) => document.getElementById(id);
const QUANT_COLORS = { fp16: '#4c8dff', fp8: '#30a46c', int8: '#f5a623', int4: '#c678dd' };

function fillSelect(sel, entries, selected) {
  sel.innerHTML = Object.entries(entries)
    .map(([k, v]) => `<option value="${k}"${k === selected ? ' selected' : ''}>${v.name}</option>`).join('');
}
fillSelect($('modelPreset'), MODELS, 'llama3-8b');
fillSelect($('gpuPreset'), GPUS, 'a100-80');
fillSelect($('kvQuant'), KV_QUANTS, 'fp16');
fillSelect($('weightQuant'), WEIGHT_QUANTS, 'fp16');

function loadModelPreset(key) {
  const m = MODELS[key];
  $('params').value = m.params; $('layers').value = m.layers;
  $('heads').value = m.heads; $('kvHeads').value = m.kvHeads;
  $('headDim').value = m.headDim; $('attn').value = m.attn;
  if (m.mla) { $('mlaDc').value = m.mla.dC; $('mlaDr').value = m.mla.dRope; }
}
function loadGpuPreset(key) {
  const g = GPUS[key];
  $('gpuMem').value = g.memGB; $('gpuBw').value = g.bwGBs; $('gpuFlops').value = g.tflops;
}
loadModelPreset('llama3-8b');
loadGpuPreset('a100-80');

function readState() {
  const model = {
    params: +$('params').value, layers: +$('layers').value,
    heads: +$('heads').value, kvHeads: +$('kvHeads').value,
    headDim: +$('headDim').value, attn: $('attn').value,
    mla: { dC: +$('mlaDc').value, dRope: +$('mlaDr').value },
  };
  if (model.attn === ATTN.MQA) model.kvHeads = 1;
  if (model.attn === ATTN.MHA) model.kvHeads = model.heads;
  const gpu = { memGB: +$('gpuMem').value, bwGBs: +$('gpuBw').value, tflops: +$('gpuFlops').value };
  return {
    model, gpu,
    kvQuantKey: $('kvQuant').value,
    kvQuant: KV_QUANTS[$('kvQuant').value],
    weightQuant: WEIGHT_QUANTS[$('weightQuant').value],
    overheadFrac: +$('overhead').value,
    batch: 2 ** +$('batch').value,
    seqLen: Math.round(2 ** +$('seq').value),
    maxSeq: 2 ** +$('maxSeq').value,
    blockSize: +$('blockSize').value,
  };
}

function card(k, v, cls = '') {
  return `<div class="card"><div class="v ${cls}">${v}</div><div class="k">${k}</div></div>`;
}

function render() {
  const s = readState();
  $('mlaRow').hidden = s.model.attn !== ATTN.MLA;
  $('batchVal').textContent = s.batch;
  $('seqVal').textContent = s.seqLen.toLocaleString();
  $('maxSeqVal').textContent = s.maxSeq.toLocaleString();

  // GQA hint
  const perTok = kvBytesPerToken(s.model, s.kvQuant);
  const mhaTok = mhaEquivalentBytesPerToken(s.model, s.kvQuant);
  $('gqaHint').textContent = s.model.attn === ATTN.MLA
    ? `MLA latent cache: ${(mhaTok / perTok).toFixed(1)}× smaller than full MHA at these dims.`
    : s.model.kvHeads < s.model.heads
      ? `GQA ${s.model.heads}:${s.model.kvHeads} → KV cache ${(s.model.heads / s.model.kvHeads)}× smaller than MHA.`
      : 'Full MHA: every query head has its own K/V.';

  // headline cards
  const args = { model: s.model, kvQuant: s.kvQuant, weightQuant: s.weightQuant, gpuMemGB: s.gpu.memGB, overheadFrac: s.overheadFrac };
  const bd = memoryBreakdown({ ...args, seqLen: s.seqLen, batch: s.batch });
  const budget = kvBudget(args);
  const mb = maxBatch(args, s.seqLen);
  const ms = maxSeqLen(args, s.batch);
  const step = decodeStep({ ...s, eff: undefined });
  $('headline').innerHTML =
    card('KV bytes / token', fmtBytes(perTok)) +
    card(`KV / seq @ ${s.seqLen.toLocaleString()} tok`, fmtBytes(kvBytesPerSeq(s.model, s.kvQuant, s.seqLen))) +
    card(`KV total @ batch ${s.batch}`, fmtBytes(bd.kv), bd.oom ? 'warn' : '') +
    card('Status', bd.oom ? `OOM by ${fmtBytes(-bd.free)}` : `fits, ${fmtBytes(bd.free)} free`, bd.oom ? 'warn' : 'ok') +
    card('Max batch @ this seq', mb.toLocaleString()) +
    card('Max seq @ this batch', ms.toLocaleString()) +
    card('Decode step', step.stepMs.toFixed(2) + ' ms (' + step.bound + '-bound)') +
    card('Aggregate throughput', Math.round(step.throughput).toLocaleString() + ' tok/s');

  // memory bar
  stackedBar($('memBar'), [
    { label: 'Weights', value: bd.weights, color: '#4c8dff' },
    { label: 'Overhead', value: bd.overhead, color: '#8b93a3' },
    { label: 'KV cache', value: Math.min(bd.kv, Math.max(0, bd.total - bd.weights - bd.overhead)), color: '#f5a623' },
    { label: bd.oom ? 'OVER BUDGET' : 'Free', value: Math.abs(bd.free), color: bd.oom ? '#e5484d' : '#30a46c' },
  ], bd.total + (bd.oom ? -bd.free : 0), fmtBytes);
  $('memNote').textContent = `${s.gpu.memGB} GB device → ${fmtBytes(budget)} available for KV. ` +
    (bd.oom ? 'Current workload does not fit.' : `Current workload uses ${(bd.kv / budget * 100).toFixed(1)}% of the KV budget.`);

  // KV vs seq chart, one line per quant
  const seqPts = [];
  for (let e = 7; e <= 17; e += 0.25) seqPts.push(Math.round(2 ** e));
  lineChart($('scaleChart'), Object.entries(KV_QUANTS).map(([k, q]) => ({
    label: q.name, color: QUANT_COLORS[k],
    points: seqPts.map(x => ({ x, y: kvBytesTotal(s.model, q, x, s.batch) / GiB })),
  })), {
    xLabel: 'sequence length (tokens)', yLabel: `total KV (GiB) @ batch ${s.batch}`, xLog: true,
    hline: budget / GiB, hlineLabel: 'KV budget', markers: [{ x: s.seqLen, label: 'current', color: '#8b93a3' }],
  });

  // Pareto chart: latency vs throughput per quant, curve ends at OOM
  const paretoSeries = Object.entries(KV_QUANTS).map(([k, q]) => {
    const sw = paretoSweep({ model: s.model, kvQuant: q, weightQuant: s.weightQuant, gpu: s.gpu, seqLen: s.seqLen, overheadFrac: s.overheadFrac });
    return { key: k, sw, series: {
      label: `${q.name} (max B=${sw.maxBatch})`, color: QUANT_COLORS[k], endDot: true,
      points: sw.points.map(p => ({ x: p.stepMs, y: p.throughput })),
    } };
  });
  lineChart($('paretoChart'), paretoSeries.map(p => p.series), {
    xLabel: 'inter-token latency (ms) — worse →', yLabel: 'throughput (tok/s)', xLog: true, yLog: true,
  });
  const knee = computeKneeBatch({ model: s.model, kvQuant: s.kvQuant, weightQuant: s.weightQuant, gpu: s.gpu, seqLen: s.seqLen });
  const cur = paretoSeries.find(p => p.key === s.kvQuantKey).sw;
  $('paretoNote').textContent = cur.maxBatch < 1
    ? 'Nothing fits at this context length — shrink the model/weights, quantize, or add memory.'
    : isFinite(knee) && knee < cur.maxBatch
    ? `With ${KV_QUANTS[s.kvQuantKey].name} KV you go compute-bound near batch ${Math.round(knee)} — before the OOM wall at batch ${cur.maxBatch}. Extra memory buys little here.`
    : `With ${KV_QUANTS[s.kvQuantKey].name} KV you hit the OOM wall at batch ${cur.maxBatch} while still memory-bound — memory, not compute, caps throughput. This is where smaller KV (quant/GQA/MLA) pays.`;

  // PagedAttention
  const lengths = sampleLengths({ n: s.batch, maxSeqLen: s.maxSeq });
  const st = allocatorStats({ model: s.model, kvQuant: s.kvQuant, maxSeqLen: s.maxSeq, blockSize: s.blockSize, lengths });
  const capn = admissionCapacity({ model: s.model, kvQuant: s.kvQuant, maxSeqLen: s.maxSeq, blockSize: s.blockSize, lengths: sampleLengths({ n: 512, maxSeqLen: s.maxSeq }), kvBudgetBytes: budget });
  const mkSeg = (a, tag) => [
    { label: `${tag} used`, value: a.used, color: '#30a46c' },
    { label: 'wasted', value: a.wasted, color: '#e5484d' },
  ];
  stackedBar($('pagedBarNaive'), mkSeg(st.naive, 'Naive:'), st.naive.allocated, fmtBytes);
  stackedBar($('pagedBarPaged'), mkSeg(st.paged, 'Paged:'), st.naive.allocated, fmtBytes);
  $('pagedNote').textContent = `${s.batch} in-flight sequences with realistic mixed lengths (mean ${Math.round(lengths.reduce((a, l) => a + l, 0) / lengths.length).toLocaleString()} of max ${s.maxSeq.toLocaleString()}). Naive serving reserves max_seq_len per sequence; PagedAttention allocates ${s.blockSize}-token blocks on demand. Bars share one scale.`;
  $('pagedStats').innerHTML =
    card('Naive utilization', (st.naive.utilization * 100).toFixed(1) + '%', 'warn') +
    card('Paged utilization', (st.paged.utilization * 100).toFixed(1) + '%', 'ok') +
    card('Concurrent seqs, naive', capn.naive.toLocaleString()) +
    card('Concurrent seqs, paged', capn.paged.toLocaleString(), 'ok') +
    card('Admission gain', isFinite(capn.gain) ? capn.gain.toFixed(1) + '×' : '∞');

  // capacity table: max batch per (seq, quant)
  const seqs = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
  $('capTable').innerHTML =
    `<tr><th>Max batch @ seq</th>${Object.values(KV_QUANTS).map(q => `<th>${q.name}</th>`).join('')}</tr>` +
    seqs.map(L => `<tr><td>${L.toLocaleString()}</td>${Object.values(KV_QUANTS).map(q => {
      const b = maxBatch({ ...args, kvQuant: q }, L);
      return `<td class="${b === 0 ? 'oom' : ''}">${b === 0 ? 'OOM' : b.toLocaleString()}</td>`;
    }).join('')}</tr>`).join('');
}

$('modelPreset').addEventListener('change', e => { loadModelPreset(e.target.value); render(); });
$('gpuPreset').addEventListener('change', e => { loadGpuPreset(e.target.value); render(); });
for (const el of document.querySelectorAll('input, select')) {
  if (el.id === 'modelPreset' || el.id === 'gpuPreset') continue;
  el.addEventListener('input', () => {
    if (['params', 'layers', 'heads', 'kvHeads', 'headDim', 'attn', 'mlaDc', 'mlaDr'].includes(el.id)) $('modelPreset').value = 'custom';
    if (['gpuMem', 'gpuBw', 'gpuFlops'].includes(el.id)) $('gpuPreset').value = 'custom';
    render();
  });
}
window.addEventListener('resize', render);
render();
