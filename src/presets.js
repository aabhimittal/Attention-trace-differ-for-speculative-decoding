// Model, GPU and quantization presets.
// All byte math lives in kvmath.js / perf.js — these are pure data.

export const ATTN = { MHA: 'mha', GQA: 'gqa', MQA: 'mqa', MLA: 'mla' };

// params in billions, dims per standard configs.
export const MODELS = {
  'llama3-8b':   { name: 'Llama 3 8B',        params: 8.0,   layers: 32,  heads: 32,  kvHeads: 8,   headDim: 128, attn: ATTN.GQA },
  'llama3-70b':  { name: 'Llama 3 70B',       params: 70.6,  layers: 80,  heads: 64,  kvHeads: 8,   headDim: 128, attn: ATTN.GQA },
  'llama2-7b':   { name: 'Llama 2 7B (MHA)',  params: 6.7,   layers: 32,  heads: 32,  kvHeads: 32,  headDim: 128, attn: ATTN.MHA },
  'mistral-7b':  { name: 'Mistral 7B',        params: 7.2,   layers: 32,  heads: 32,  kvHeads: 8,   headDim: 128, attn: ATTN.GQA },
  'qwen25-72b':  { name: 'Qwen2.5 72B',       params: 72.7,  layers: 80,  heads: 64,  kvHeads: 8,   headDim: 128, attn: ATTN.GQA },
  'qwen25-7b':   { name: 'Qwen2.5 7B',        params: 7.6,   layers: 28,  heads: 28,  kvHeads: 4,   headDim: 128, attn: ATTN.GQA },
  'gemma2-27b':  { name: 'Gemma 2 27B',       params: 27.2,  layers: 46,  heads: 32,  kvHeads: 16,  headDim: 128, attn: ATTN.GQA },
  'phi3-mini':   { name: 'Phi-3 mini 3.8B',   params: 3.8,   layers: 32,  heads: 32,  kvHeads: 32,  headDim: 96,  attn: ATTN.MHA },
  'falcon-7b':   { name: 'Falcon 7B (MQA)',   params: 7.0,   layers: 32,  heads: 71,  kvHeads: 1,   headDim: 64,  attn: ATTN.MQA },
  // MLA caches a compressed latent (dC) + decoupled RoPE key (dRope) per token per layer,
  // shared across heads — kvHeads/headDim are irrelevant to its cache size.
  'deepseek-v3': { name: 'DeepSeek-V3 671B (MLA)', params: 671, layers: 61, heads: 128, kvHeads: 128, headDim: 128, attn: ATTN.MLA, mla: { dC: 512, dRope: 64 } },
  'custom':      { name: 'Custom…',           params: 8.0,   layers: 32,  heads: 32,  kvHeads: 8,   headDim: 128, attn: ATTN.GQA },
};

// memGB = usable HBM/VRAM; bwGBs = memory bandwidth GB/s; tflops = dense FP16/BF16 TFLOPS.
export const GPUS = {
  'h100-sxm': { name: 'H100 SXM 80GB',  memGB: 80,  bwGBs: 3350, tflops: 989 },
  'h100-pcie':{ name: 'H100 PCIe 80GB', memGB: 80,  bwGBs: 2000, tflops: 756 },
  'a100-80':  { name: 'A100 80GB',      memGB: 80,  bwGBs: 2039, tflops: 312 },
  'a100-40':  { name: 'A100 40GB',      memGB: 40,  bwGBs: 1555, tflops: 312 },
  'l40s':     { name: 'L40S 48GB',      memGB: 48,  bwGBs: 864,  tflops: 362 },
  'l4':       { name: 'L4 24GB',        memGB: 24,  bwGBs: 300,  tflops: 121 },
  'rtx4090':  { name: 'RTX 4090 24GB',  memGB: 24,  bwGBs: 1008, tflops: 165 },
  'rtx3090':  { name: 'RTX 3090 24GB',  memGB: 24,  bwGBs: 936,  tflops: 71 },
  'mi300x':   { name: 'MI300X 192GB',   memGB: 192, bwGBs: 5300, tflops: 1307 },
  'custom':   { name: 'Custom…',        memGB: 80,  bwGBs: 2000, tflops: 500 },
};

// bytesPerEl includes per-group scale/zero-point overhead where applicable
// (group size 128, fp16 scale => +2/128 bytes per element).
export const KV_QUANTS = {
  fp16:  { name: 'FP16 / BF16', bytesPerEl: 2 },
  fp8:   { name: 'FP8 (E4M3/E5M2)', bytesPerEl: 1 },
  int8:  { name: 'INT8 (g128 scales)', bytesPerEl: 1 + 2 / 128 },
  int4:  { name: 'INT4 (g128 scales)', bytesPerEl: 0.5 + 2 / 128 },
};

export const WEIGHT_QUANTS = {
  fp16: { name: 'FP16 / BF16', bytesPerParam: 2 },
  fp8:  { name: 'FP8', bytesPerParam: 1 },
  int8: { name: 'INT8', bytesPerParam: 1 + 2 / 128 },
  int4: { name: 'INT4 (AWQ/GPTQ g128)', bytesPerParam: 0.5 + 2 / 128 },
};
