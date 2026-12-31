"use strict";
/* The Start page. Advanced shows every setting of the engine in sections; Guided (GUIDED, the simple mode) writes
   the main choices as one sentence. Both modes share "What you get" at the right: the plan of the settings (the
   panel's memory model, /api/plan) and the Start button. A value changed in Advanced overrides the Guided choice of
   its slot. */

const GUIDED = "Guided";
/* The name of the simple mode, in the mode switch, the links back to it and its notes. */

const START = {
  models: null, inv: null, adapters: [], loaded: false,
  base: null, over: {}, profile: null, guided: null,
  mode: localStorage.getItem("seventy-start-mode") || "guided", countPlans: {}, catalogEntries: [], restoring: false,
  plan: null, planError: null, planSeq: 0, planTimer: null, planRetry: null, guidedError: null, readErrors: {},
  recalc: { plan: false }, blockedPick: null, probeAsked: false,
  profileCheck: null, starting: false, startError: "", open: null, downloads: [], cpuDrafterOff: false,
};
let startPick = null;

/* The settings of the page: the base (Guided's or the model's defaults) with the values set in Advanced. */
function S() { return { ...START.base, ...START.over }; }

/* ---------- help texts of the Start page ---------- */
Object.assign(TIPS, {
  maxlen: ["Maximum context per request", "The longest conversation one request can have, prompt and reply together."],
  seqs: ["Concurrent streams", "How many requests the engine works on at the same time, while other requests wait."],
  util: ["GPU memory budget", "The share of each GPU's memory that seventy may use. Lower it only when another program needs these GPUs."],
  prefill: ["Prompt tokens per step", "How much of a new prompt the engine reads in one step. Larger values read long prompts faster."],
  ngram: ["N-gram table", "Where the large table of Qwen4 and Flash-Next models stays: host memory is the fastest, the file needs the least memory."],
  kv: ["KV cache format", "How the engine stores the memory of each conversation. The 8-bit formats hold about twice the tokens of FP16."],
  think: ["Thinking by default", "When it is on, the model thinks before it answers. A request can still turn it on or off."],
  effort: ["Reasoning effort", "How much the model thinks before it answers, when a request does not say."],
  loop: ["Loop passes", "Runs the middle layers of the model more than once for each token, for hard problems."],
  preserve: ["Keep the thinking of earlier turns", "Keeps the model's earlier thinking in the conversation, so that agents get faster turns."],
  mtp: ["Draft tokens per step", "How many tokens the model's MTP layer guesses ahead in each step."],
  mtpexperts: ["Experts of the MTP layer", "2-bit stores the experts of the MTP layer in less GPU memory."],
  q8: ["Dense weights in 8-bit blocks", "Stores the 16-bit weights in 8-bit blocks, in half the GPU memory."],
  nanofp8: ["Nano's 16-bit weights in FP8", "Stores the 16-bit weights of Mistral 5 Nano in FP8, in about 1.3 GB less GPU memory."],
  mxfp8rows: ["MXFP8 weights with one scale per row", "Uses one scale for each row of the MXFP8 weights instead of one for each 32 values."],
  repeatable: ["Repeatable replies", "A seeded or greedy request gets the same reply whatever else runs, a little slower."],
  exact: ["Exact replies with a drafter", "Each request gets the same reply with and without a drafter, also beside other streams. Slower: attention up to 4.1 times, other parts of steps over 8 rows up to 3.8 times."],
  int8: ["GGUF products with 8-bit activations", "Rounds the inputs of the GGUF experts to 8 bits, which is faster for some models."],
  yarn: ["Longer context with YaRN", "Lets the model read contexts longer than its own limit."],
  reserve: ["Activation reserve", "The GPU memory that the engine keeps free for its largest step."],
  temperature: ["Temperature", "Lower values pick the most likely tokens more often. 0 always picks the most likely token."],
  topp: ["Top-p", "Picks only from the most likely tokens whose chances add up to this value."],
  topk: ["Top-k", "Picks only from this many of the most likely tokens."],
  minp: ["Min-p", "Drops the tokens that are much less likely than the most likely one."],
  presence: ["Presence penalty", "Makes words that are already in the reply less likely. Higher values stop endless repeats."],
  frequency: ["Frequency penalty", "Makes a word less likely each time that it repeats in the reply."],
  repetition: ["Repetition penalty", "Makes the words of the prompt and the reply less likely to repeat. 1 is off."],
  penwin: ["Penalty window", "The penalties count only the last this many tokens of the reply."],
  thinkbudget: ["Thinking budget", "Ends the model's thinking after this many tokens, and the model then answers."],
  maxtok: ["Default reply limit", "The longest reply when a request does not set its own limit."],
  entries: ["Saved prompts per stream", "How many earlier prompts the prefix cache keeps for each stream."],
  hostcache: ["Prefix cache in host memory", "Keeps saved prompts in host memory, so that long conversations come back fast."],
  ctk: ["More chat template options", "Extra options for the model's chat template, as a JSON object, for every request."],
  profile: ["Expert profile", "Tells the engine which experts the model uses most, so that those stay on the GPU."],
  expertcache: ["GPU expert cache", "Keeps the experts that the last tokens used on the GPU, for faster decoding."],
  expertcopy: ["Expert cache copies", "One copy keeps each expert either in host memory or in the GPU expert cache, so it needs less host memory. Two copies also keep the experts of the cache in host memory."],
  prefetch: ["Expert prefetch", "Copies the experts that the next layers will likely need to the GPU ahead of time."],
  images: ["Images per request", "The most images that one request can contain."],
  videos: ["Videos per request", "The most videos that one request can contain."],
  pixels: ["Largest image", "Larger images are made smaller to this many pixels before the model reads them."],
  name: ["Served model name", "The model name that programs send in their API requests."],
  graphs: ["CUDA graphs", "Makes decoding much faster: turn it off only to look for a problem."],
  prefix: ["Prefix cache", "Keeps recent prompts, so that the next turn of a conversation starts sooner."],
  model: ["Model", "The model to serve, from the models on this machine."],
  draft: ["Drafter", "A drafter guesses tokens ahead, so that each step can make several tokens."],
  lora: ["LoRA adapters", "Small add-on files that change how the model answers. A request uses one when it names it as its model."],
  loramem: ["Adapter memory", "GPU memory kept for the adapters on each GPU, also for adapters that you load on Models while the engine runs. Adapters that do not fit wait in host memory until a request uses them."],
  gpus: ["GPUs", "The GPUs that the model runs on: more GPUs give more memory and faster replies."],
  host: ["Listen on", "Who can reach the API: this machine only, or every machine on the network."],
  port: ["API port", "The port of the API."],
  apikey: ["API key", "With a key, only programs that send it can use the API."],
  sampmode: ["Sampling values", "How the engine picks each token of a reply, when a request does not send its own values."],
  thinking: ["Thinking", "How the model thinks before it answers, when a request does not say."],
  offload: ["Experts in host memory", "Keeps this share of the experts in host memory, so that the model fits on fewer GPUs."],
  disk: ["Experts on disk", "Reads this share of the experts from the disk when needed, for models larger than the RAM."],
  visionprec: ["Vision tower precision", "FP32 reads images more exactly, but takes about 5 times as long."],
  cpuexperts: ["CPU computes the host experts", "The CPU computes the experts that stay in host memory, which makes decoding faster."],
});
TIPS.sampling = TIPS.sampmode;
TIPS.vision = ["Vision tower", "The part of the model that reads images: off gives its memory to conversations."];
/* Why the vision tower precision FP32 does not apply to settings s of the model with details d (--vision-precision
   fp32: the families of details.vision_precisions), or null. */
function visionPrecisionBlock(s, d) {
  if (!d.vision) return "This model reads text only.";
  if (!(d.vision_precisions || []).includes("fp32")) return "Only Mistral 5 Nano's vision tower has an FP32 path.";
  if (!s.vision) return "On with the vision tower (above).";
  return null;
}
/* Why the CPU cannot compute the experts in host memory with settings s of the model with details d (--expert-compute
   cpu), or null when it can. */
function cpuExpertsBlock(s, d) {
  if (!d.moe) return "This model is dense: it has no experts.";
  if (!d.cpu_experts_family) return "This model does not have this option.";
  if (!d.cpu_experts) return "Only GGUF builds and NVFP4 or MXFP4 checkpoints of this model have this option.";
  const layers = d.cpu_expert_layers;
  if (layers && !layers.cpu) return `The CPU cannot compute the ${listJoin(layers.refused)} experts of this build.`;
  if (!(START.inv && START.inv.cpu_experts)) return "This CPU does not have AVX2, FMA, F16C and BMI2.";
  if (!(s.expert_offload > 0)) return "On with experts in host memory (above).";
  return null;
}

/* The drafter change that goes with a change of the CPU switch: on, its new state; over and base, the page's values set
   by hand and its base; byCpu, whether the switch set the drafter override that is there now. Returns "none" (the
   drafter becomes None), "auto" (the override goes: the automatic drafter again) or null (no change). On: None when
   the drafter is the automatic one, because a verify step makes the CPU read about 2.3 times the experts of a plain
   step (docs/MOE.md: Mistral 5 Nano UD-IQ2_XXS with its MTP layer decodes 7 to 35 % slower on one V100). Off: the
   automatic drafter again when the switch set None. Another drafter set by hand stays. */
function cpuSwitchDrafter(on, over, base, byCpu) {
  if (on) return !("draft_model" in over) && base.draft_model ? "none" : null;
  return byCpu && over.draft_model === null ? "auto" : null;
}
/* The CPU switch: expert_compute through set, with the drafter change of cpuSwitchDrafter. */
function setCpuExperts(on, set) {
  const change = cpuSwitchDrafter(on, START.over, START.base, START.cpuDrafterOff);
  if (change === "none") START.over.draft_model = null;
  if (change === "auto") delete START.over.draft_model;
  if (change) START.cpuDrafterOff = change === "none";
  set("expert_compute", on ? "cpu" : "gpu");
}

/* Why the GPU expert cache setting does not apply to settings s of the model with details d (--expert-cache), or
   null. */
function expertCacheBlock(s, d) {
  if (!d.moe) return "This model is dense: it has no experts.";
  if (s.expert_compute !== "cpu" || cpuExpertsBlock(s, d)) return "On with CPU computes the host experts (above).";
  const layers = d.cpu_expert_layers;
  if (layers && !layers.cache_on) return "The expert layers that the CPU computes in this build have no GPU expert cache.";
  if (s.expert_disk > 0) return "Not with Experts on disk (below): the CPU reads those experts from the disk buffer, without the cache.";
  return null;
}

/* Why the host copies of the GPU expert cache do not apply to settings s of the model with details d
   (--expert-cache-copy), or null. */
function expertCopyBlock(s, d) {
  const why = expertCacheBlock(s, d), layers = d.cpu_expert_layers;
  if (why) return why;
  if (s.expert_cache === "off") return "On with the GPU expert cache (above).";
  if (s.expert_cache !== "on" && layers && !layers.cache_auto) return "On with the GPU expert cache (above): Automatic is off for this model.";
  return null;
}

/* Why Experts on disk does not apply to settings s of the model with details d (--expert-disk), or null. */
function diskBlock(s, d) {
  if (!d.expert_disk_family) return "Only the mixture-of-experts models of Qwen, MiniCPM5, Mistral 5 Nano and Inkling 2 have this option.";
  if (d.expert_disk_types && d.expert_disk_types.length) return `This option cannot read the ${listJoin(d.expert_disk_types)} experts of this build from its files.`;
  if (!d.expert_disk && d.expert_disk_csf) return "This option cannot read the experts of this checkpoint from its files.";
  if (!d.expert_disk) return d.expert_disk_nvfp4 ? `Only GGUF builds and ${d.expert_disk_nvfp4} checkpoints of this model have this option.` : "Only the GGUF builds of this model have this option.";
  if (!(s.expert_offload > 0)) return "On with experts in host memory (above).";
  return null;
}

/* Why expert prefetch does not apply to settings s of the model with details d, or null. */
function prefetchBlock(s, d) {
  if (!d.moe) return "This model is dense: it has no experts.";
  if (!d.prefetch) return "Only the Qwen mixture-of-experts models with NVFP4 or GGUF experts have this option.";
  if (!(s.expert_offload > 0)) return "On with experts in host memory (above).";
  if (s.expert_disk > 0) return "Off while experts stay in the model files (Experts on disk).";
  return null;
}

/* Why GGUF products with 8-bit activations do not apply to settings s of the model with details d, or null. */
function int8Block(s, d) {
  if (d.weights !== "gguf") return "Only GGUF models have this option.";
  return null;
}
const NANO_FP8_NA = "Only Mistral's checkpoint of Mistral 5 Nano has 16-bit weights with FP8 scales.";
function nanoFp8Block(s, d) { return d.fp8_masters ? null : NANO_FP8_NA; }
const MXFP8_NA = "Only checkpoints with MXFP8 weights have this option.";
function mxfp8Block(s, d) { return d.mxfp8_values ? null : MXFP8_NA; }
/* The KV cache format that the model keeps while LoRA adapters are loaded (details.lora_kv: Family.lora_kv) when s
   picks adapters for it, else null: the start then takes only this format. */
function loraKv(s, d) { return d.lora_kv && (pickedAdapters(s).length || (s.lora_memory !== null && s.lora_memory !== undefined && loraRoom(s).length)) ? d.lora_kv : null; }

/* Why Repeatable replies cannot be on: the model's family has no row-invariant kernels for the chosen KV cache format
   (details.repeatable, Family.row_invariant_gap). The streams and drafter limits are plan errors. */
function repeatableBlock(s, d) {
  const gaps = d.repeatable;
  if (!gaps || !(s.kv_cache_dtype in gaps)) return "This model has no repeatable mode.";
  const gap = gaps[s.kv_cache_dtype];
  return gap ? `Not with the ${KV_LABELS[s.kv_cache_dtype] || s.kv_cache_dtype} KV cache of this model: ${gap}.` : null;
}
/* Why Exact replies with a drafter cannot be on: it changes no step of the model (details.exact_drafts,
   models.exact_drafts_offered), or Repeatable replies (whose verify rows get the bits of their plain rows) are on.
   Without a drafter it gives the reply that a start with a drafter and this setting gives. */
function exactDraftsBlock(s, d) {
  if (!d.exact_drafts) return "This model has no exact mode for drafters.";
  if (s.repeatable) return "Repeatable replies include it.";
  return null;
}
/* Why Draft tokens per step does not apply to settings s of the model with details d, or null. */
function mtpTokensBlock(s, d) {
  if (!d.mtp) return "This model has no MTP layer.";
  if (s.draft_model !== "mtp") return "On with the MTP layer as drafter (above).";
  if (d.mtp_tokens_fixed) return `The ${d.mtp_name || "MTP layer"} drafts ${d.mtp_tokens || "its own count of"} tokens per step; the count is fixed.`;
  return null;
}
/* Why Experts of the MTP layer does not apply to settings s of the model with details d, or null (--mtp-experts q2_0:
   GGUF mixture-of-experts models of the Qwen family, details.mtp_experts_q2). */
function mtpExpertsBlock(s, d) {
  if (!(d.weights === "gguf" && d.moe)) return "Only GGUF mixture-of-experts models have this option.";
  if (!d.mtp_experts_q2) return `Only the MTP layer of Qwen GGUF models can take 2-bit experts; the ${d.mtp_name || "MTP layer"} of ${d.family_name || "this model"} loads as stored.`;
  if (!d.mtp) return "This model has no MTP layer.";
  if (s.draft_model !== "mtp") return "On with the MTP layer as drafter (above).";
  return null;
}

const MILLION_CONTEXT = 1048576;
/* A context length as the charts write it: "1M" and "256K" for whole binary millions and thousands, else fmt.short. */
function contextLabel(n) {
  if (n % MILLION_CONTEXT === 0) return `${n / MILLION_CONTEXT}M`;
  if (n % 1024 === 0) return `${n / 1024}K`;
  return fmt.short(n);
}
/* The longest context that the engine allows with the YaRN factor f (none or 1: off) for the model with details d.
   The engine's factor multiplies an original length: of a configuration that has YaRN, its original length
   (yarn_original; the engine's factor replaces the configuration's factor, and the result is at least max_positions),
   else the model's own limit. */
function yarnTop(d, f) {
  const own = d.max_context || 262144;
  if (!(f > 1)) return own;
  if (d.max_context_yarn && d.yarn_original) return Math.max(d.max_positions || 0, Math.round(d.yarn_original * f));
  return Math.round(own * f);
}
/* The pills of Maximum context per request for settings s of the model with details d: the model's own limit
   (YaRN off); 1M with YaRN (the factor that takes the model's own limit to 1,048,576), blocked when the model reads
   1M with its own limit, when YaRN does not apply, when the model's configuration has YaRN (the engine's factor then
   multiplies the configuration's original length) or when the factor is not a slider step (0.25 up to 8); Set by
   hand. Each pill: [value, text, why it is blocked or null, tooltip]. Also the selected pill (hand: a length set by
   hand, or a YaRN factor of the YaRN slider), the longest context of s (top) and the factor of the 1M pill. */
function contextChoice(s, d) {
  const own = d.max_context || 262144;
  const factor = MILLION_CONTEXT / own;
  const yarn = !d.yarn_problem && s.yarn_factor > 1 ? s.yarn_factor : null;
  const top = yarnTop(d, yarn);
  let why = null;
  if (own >= MILLION_CONTEXT) why = `The model reads ${fmt.int(own)} tokens with Model limit.`;
  else if (d.yarn_problem) why = cap(d.yarn_problem) + ".";
  else if (d.max_context_yarn) why = "The model's configuration has YaRN already: set its factor in Longer context with YaRN.";
  else if (factor > 8 || factor * 4 !== Math.round(factor * 4)) why = `YaRN goes up to 8 times the model's ${fmt.int(own)} tokens, in steps of 0.25; 1M needs ${+factor.toFixed(2)} times.`;
  const value = s.max_model_len ? "hand" : !yarn ? "limit" : !why && yarn === factor ? "1m" : "hand";
  const pills = [
    ["limit", `Model limit (${contextLabel(own)})`, null, `${fmt.int(own)} tokens, ${d.max_context_yarn ? "with the YaRN of the model's configuration" : "the model's native context, without YaRN"}.`],
    ["1m", "1M with YaRN", why, `${fmt.int(MILLION_CONTEXT)} tokens: YaRN ${factor} times the model's ${fmt.int(own)}. Answers at short contexts can change a little.`],
    ["hand", "Set by hand", null, `From 4,096 tokens up to ${fmt.int(top)}, in steps of 4,096.`],
  ];
  return { pills, value, top, factor };
}

/* ---------- the model and its facts ---------- */
const SAMPLING_KEYS = ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"];
const SAMPLING_OFF = { temperature: 1, top_p: 1, top_k: 0, min_p: 0, presence_penalty: 0, frequency_penalty: 0, repetition_penalty: 1 };
const SAMPLING_ROWS = [
  ["temperature", "Temperature", 0, 2, 0.05, null, "temperature"], ["top_p", "Top-p", 0.05, 1, 0.01, "max", "topp"], ["top_k", "Top-k", 0, 200, 1, "min", "topk"],
  ["min_p", "Min-p", 0, 1, 0.01, "min", "minp"], ["presence_penalty", "Presence penalty", -2, 2, 0.05, null, "presence"],
  ["frequency_penalty", "Frequency penalty", -2, 2, 0.05, null, "frequency"], ["repetition_penalty", "Repetition penalty", 0.5, 2, 0.01, null, "repetition"],
];
const targets = () => (START.models || []).filter((m) => m.kind === "target");
const drafters = () => (START.models || []).filter((m) => m.kind === "drafter");
/* The installed LoRA adapters that fit the model at path (their details.targets: the scan's fit check). */
const modelAdapters = (path) => (START.models || []).filter((m) => m.kind === "lora" && m.ok && ((m.details || {}).targets || []).includes(path));
function curModel() { return (START.models || []).find((m) => m.path === S().model); }
function details() { const m = curModel(); return (m && m.details) || {}; }
function modelSampling() { return details().sampling || {}; }
function thinkingMode() { return details().thinking || "switch"; }
function modelAdapter() {
  const d = details();
  return START.adapters.find((a) => a.fits && a.fits.layers === d.layers && a.fits.hidden === d.hidden
    && (a.fits.experts === undefined || a.fits.experts === (d.experts || 0)) && (a.fits.streams || 1) === (d.streams || 1));
}
function fitsTarget(dr, m) { return dr.ok && !!m && Array.isArray(dr.details && dr.details.targets) && dr.details.targets.includes(m.path); }
function hostTotalGib() { return Math.max(1, Math.floor(((START.inv && START.inv.ram_total) || 0) / 2 ** 30)); }
function quarterGib() { return Math.floor(((START.inv && START.inv.ram_available) || 0) / 2 ** 30 / 4); }
function gpuCounts() { return details().gpu_counts || []; }
/* Whether NVLink joins every pair of the GPUs ids: true, false, or null when NVML could not read the links of one. */
function linked(ids) {
  const by = Object.fromEntries(((START.inv && START.inv.gpus) || []).map((g) => [g.id, g]));
  if (ids.some((i) => by[i] && !by[i].links)) return null;
  return ids.every((a) => ids.every((b) => a === b || !by[a] || !by[b] || (by[a].links[b] || 0) > 0));
}
/* The GPUs of a plan for n GPUs, as planner.count_gpus: the n with the most memory (lowest ids among equals), or the
   first set of the same memory sizes whose every pair has NVLink when the first set has a pair without it. */
function firstGpus(n) {
  const gpus = ((START.inv && START.inv.gpus) || []).slice().sort((a, b) => b.memory_total - a.memory_total || a.id - b.id);
  const first = gpus.slice(0, n).map((g) => g.id).sort((a, b) => a - b);
  if (n < 2 || linked(first) !== false) return first;
  const mem = Object.fromEntries(gpus.map((g) => [g.id, g.memory_total]));
  const sizes = JSON.stringify(first.map((i) => mem[i]).sort((a, b) => a - b));
  const ids = gpus.map((g) => g.id).sort((a, b) => a - b);
  const pick = (from, k) => (k === 0 ? [[]] : from.flatMap((x, i) => pick(from.slice(i + 1), k - 1).map((rest) => [x, ...rest])));
  return pick(ids, n).find((c) => JSON.stringify(c.map((i) => mem[i]).sort((a, b) => a - b)) === sizes && linked(c)) || first;
}
/* The GPU count of model m when the user chose none, as planner.default_gpu_count: the most of counts, or over PCIe
   (NVLink does not join every pair of those GPUs) the fewest whose Models page row holds a full request. */
function defaultCount(m, counts) {
  const most = Math.max(...counts);
  if (most < 2 || linked(firstGpus(most)) !== false) return most;
  const rows = ((START.countPlans || {})[m.path] || {}).rows || [];
  return counts.slice().sort((a, b) => a - b).find((n) => (rows.find((r) => r.gpus === n) || {}).state === "yes") || most;
}

/* The settings of a model with nothing changed: the model's own drafter, context, thinking and sampling, the GPUs
   of defaultCount, and the engine's defaults for the rest. */
function modelDefaults(m) {
  const d = (m && m.details) || {};
  const all = ((START.inv && START.inv.gpus) || []).length;
  const counts = (d.gpu_counts || []).filter((n) => n <= all);
  const n = counts.length ? defaultCount(m, counts) : Math.max(1, all);
  return {
    model: m ? m.path : "", draft_model: d.default_drafter || null, mtp_tokens: null, mtp_experts: "model", gguf_int8: false, dense_q8: false, nano_fp8: false, mxfp8_rows: false, repeatable: false, exact_drafts: false,
    ngram_table: "auto", gpus: firstGpus(n), max_model_len: null, max_num_seqs: null, gpu_memory_utilization: 1, prefill_budget: 8192,
    kv_cache_dtype: d.kv_default || "int8", host: "127.0.0.1", port: 8000, api_key: null, served_model_name: null, thinking: true,
    preserve_thinking: d.preserve !== false, max_image_pixels: null, max_images_per_request: 20, max_videos_per_request: 1,
    cuda_graphs: true, prefix_cache: true, vision: true, vision_precision: "fp16", expert_offload: 0, expert_profile: null, expert_compute: "gpu", expert_cache: "auto", expert_cache_copy: "both", expert_disk: 0, expert_prefetch: 0, yarn_factor: null,
    activation_reserve: null, cache_entries: 0, host_cache_gib: null, max_tokens_default: null,
    temperature: null, top_p: null, top_k: null, min_p: null, presence_penalty: null, frequency_penalty: null, repetition_penalty: null,
    penalty_window: null, thinking_budget: null, chat_template_kwargs: null, reasoning_effort: null, loop_adapter: null, loop_passes: 1,
    lora_modules: [], lora_memory: null,
  };
}
/* The settings that stay when the model changes (access, and what the user set for the engine as a whole). */
const KEEP_ON_MODEL_CHANGE = ["host", "port", "api_key", "gpu_memory_utilization", "cuda_graphs", "prefix_cache", "cache_entries",
  "host_cache_gib", "max_num_seqs", "prefill_budget", "max_tokens_default", "thinking_budget", "penalty_window", "repeatable"];
const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

function setModel(path) {
  Object.assign(START, { ctkMine: false, ctkText: null, profileMine: false, profileCheck: null });
  const keep = {};
  for (const k of KEEP_ON_MODEL_CHANGE) if (k in START.over) keep[k] = START.over[k];
  const m = targets().find((x) => x.path === path);
  START.base = modelDefaults(m);
  START.over = {};
  for (const [k, v] of Object.entries(keep)) setValue(k, v, true);
  if (START.over.served_model_name === undefined) delete START.over.served_model_name;
  if (!START.restoring) guidedModelChanged();
}

/* One change of a setting: kept as a value set by hand unless it equals the base. A drafter set this way is the
   user's choice, which the CPU switch then keeps (setCpuExperts). */
function setValue(key, value, quiet) {
  if (key === "draft_model") START.cpuDrafterOff = false;
  if (same(value, START.base[key])) delete START.over[key]; else START.over[key] = value;
  if (!quiet) schedulePlan();
  if (key === "lora_modules" && START.profile) loadGuided().then(() => { if (guidedFresh()) { renderStart(); schedulePlan(); } });
}
function setValues(values) { for (const [k, v] of Object.entries(values)) setValue(k, v, true); schedulePlan(); }

/* The settings of the last start (or the last good one), when its model is still on this machine. */
function restoreSaved() {
  START.restoring = true;
  try { restoreSettings(); } finally { START.restoring = false; }
  const m = curModel();
  START.guided = null;
  if (m && (!START.profile || START.profile.model !== m.path)) START.profile = defaultProfile(m);
}
function restoreSettings() {
  const saved = (state && (state.last_settings || (state.last_good && { ...state.last_good, api_key: null }))) || null;
  const pick = startPick && targets().find((m) => m.path === startPick && m.ok);
  startPick = null;
  if (pick) { setModel(pick.path); START.profile = { ...(START.profile || defaultProfile(pick)), model: pick.path }; return; }
  const m = saved && targets().find((x) => x.path === saved.model && x.ok);
  if (!m) { const first = targets().find((x) => x.ok); setModel(first ? first.path : ""); return; }
  START.base = modelDefaults(m);
  START.over = {};
  if (restoreGuided(saved.guided, m)) return;
  START.profile = profileFromSettings(saved, m);
  for (const k of Object.keys(START.base)) if (k in saved && k !== "model") setValue(k, saved[k], true);
  if (saved.chat_template_kwargs && "preserve_thinking" in saved.chat_template_kwargs) {
    const rest = { ...saved.chat_template_kwargs };
    delete rest.preserve_thinking;
    setValue("chat_template_kwargs", Object.keys(rest).length ? rest : null, true);
  }
  const ms = modelSampling();
  if (SAMPLING_KEYS.every((k) => saved[k] === null || saved[k] === undefined || same(saved[k], ms[k] ?? SAMPLING_OFF[k])))
    for (const k of SAMPLING_KEYS) setValue(k, null, true);
}
function startWithModel(path) {
  startPick = path;
  if (START.loaded) { startPick = null; setModel(path); renderStart(); schedulePlan(); }
}

/* ---------- controls ---------- */
/* The index of the value of a sorted list nearest to v (the first of two that are as near). */
function nearestIndex(values, v) {
  let best = 0;
  values.forEach((x, i) => { if (Math.abs(x - v) < Math.abs(values[best] - v)) best = i; });
  return best;
}
/* A slider with its value in a box. ends: {min: "Off"} or {max: "Model limit"} names the value at that end (sent as
   null). The box takes a typed number too. values: the sorted values that the slider steps through (from o.min to
   o.max); the box takes any number between them. */
function sliderEl(o) {
  const vals = o.values || null;
  const at = (v) => (vals ? nearestIndex(vals, v) : v);
  const of = (p) => (vals ? vals[p] : p);
  const special = (v) => (o.ends && o.ends.min && v <= o.min ? o.ends.min : o.ends && o.ends.max && v >= o.max ? o.ends.max : null);
  const pos = o.value === null || o.value === undefined ? (o.ends && o.ends.max ? o.max : o.min) : Math.min(o.max, Math.max(o.min, o.value));
  const range = el("input", { type: "range", min: vals ? 0 : o.min, max: vals ? vals.length - 1 : o.max, step: vals ? 1 : o.step || 1, value: at(pos), "aria-label": o.label, disabled: o.disabled || null, "data-key": `${o.key}-range` });
  const box = el("input", { type: "text", class: "slider-val", inputmode: "decimal", "aria-label": `${o.label}, value`, disabled: o.disabled || null, "data-key": `${o.key}-box` });
  const show = (v) => {
    const sp = special(v);
    box.value = sp || (o.format ? o.format(v) : String(v));
    box.classList.toggle("special", !!sp);
  };
  const valueOf = (v) => (special(v) ? null : v);
  show(pos);
  range.addEventListener("input", () => { show(of(+range.value)); o.onInput(valueOf(of(+range.value)), true); });
  range.addEventListener("change", () => o.onInput(valueOf(of(+range.value)), false));
  box.addEventListener("focus", () => box.select());
  box.addEventListener("keydown", (e) => { if (e.key === "Enter") box.blur(); });
  box.addEventListener("change", () => {
    const n = parseFloat(box.value.replace(/[, _]/g, ""));
    if (Number.isNaN(n)) { show(of(+range.value)); return; }
    const v = Math.min(o.max, Math.max(o.min, o.parse ? o.parse(n) : n));
    range.value = at(v);
    show(v);
    o.onInput(valueOf(v), false);
  });
  return el("div", { class: "slider" + (o.disabled ? " is-na" : "") }, range, box);
}
/* The stream counts that the Concurrent streams slider steps through up to most (plan.streams_max: the most streams
   whose state leaves the engine's smallest KV cache with these settings): every count up to 16, then four steps for
   each doubling (20, 24, 28, 32, 40, ...), and most. */
function streamSteps(most) {
  const out = [];
  for (let n = 1; n <= Math.min(16, most); n++) out.push(n);
  for (let base = 16; base < most; base *= 2) {
    for (const k of [1.25, 1.5, 1.75, 2]) if (base * k < most) out.push(base * k);
  }
  if (out[out.length - 1] !== most) out.push(most);
  return out;
}
/* A field: its head (label, tip, Guided tag) and its control. The page shows labels only: a text note of the field
   (its state, or why it does not apply) is the last sentence of its help text. Warnings (opts.warn) and notes that are
   elements (status lines, links) show under the control. */
function fieldEl(f, ctl, note, opts = {}) {
  const list = (Array.isArray(note) ? note : [note]).filter(Boolean);
  const text = list.filter((n) => !(n instanceof Node));
  const said = opts.warn ? "" : text.join(" ");
  const head = el("div", { class: "field-head" }, el("span", { class: "field-label", id: `lbl-${f.id}` }, f.label), f.tip ? tipButton(f.tip, f.label, said) : "");
  if (opts.tag) head.append(opts.tag);
  const shown = [...(opts.warn ? text.map((n) => el("div", { class: "field-note warn" }, n)) : []), ...list.filter((n) => n instanceof Node)];
  return el("div", { class: "field" + (opts.na ? " na" : "") + (f.wide ? " wide" : ""), "data-field": f.id }, head, ctl, ...shown);
}
const fmtInt = (v) => fmt.int(v);
const fmtNum = (d) => (v) => (+v).toFixed(d);

/* ---------- the fields of Advanced, by section ---------- */
const GROUPS = [
  ["model", "Model and drafter", false], ["gpus", "GPUs and memory", false], ["conv", "Conversations", false],
  ["think", "Thinking", true], ["sampling", "Sampling", true], ["vision", "Images and video", true], ["access", "Access", true],
];
/* Each field: id, its group g, label, tip, and render(s, d, set) that returns [control, note, options]. */
const FIELDS = [
  { id: "model", g: "model", label: "Model", tip: "model", render(s) {
    const list = targets();
    const sel = el("select", { "aria-labelledby": "lbl-model", "data-key": "model" }, ...list.map((m) => el("option", { value: m.path, selected: m.path === s.model ? true : null, disabled: !m.ok || null },
      `${m.name.split("/").pop()}${m.size ? `, ${fmt.gb(m.size)}` : ""}${m.ok ? "" : ": cannot serve"}`)));
    sel.addEventListener("change", () => { setModel(sel.value); renderStart(); schedulePlan(); });
    return [sel, el("a", { class: "field-note link", href: "#models/installed" }, "More models")];
  } },
  { id: "draft_model", g: "model", label: "Drafter", tip: "draft", render(s, d, set) {
    const m = curModel();
    const opts = [];
    if (d.mtp) opts.push(["mtp", d.mtp_name || "MTP layer"]);
    for (const dr of drafters()) if (fitsTarget(dr, m)) opts.push([dr.path, drafterLabel(dr.details)]);
    const names = new Map();
    for (const [v, t] of opts) names.set(t, (names.get(t) || 0) + 1);
    const label = (v, t) => (names.get(t) > 1 && v !== "mtp" ? `${t} (${modelName(v).split("/").pop()})` : t);
    opts.push(["", "None"]);
    const ctl = pillsEl(opts.map(([v, t]) => [v, label(v, t)]), s.draft_model || "", (v) => set("draft_model", v || null), "Drafter", { "data-key": "draft_model" });
    return [ctl];
  } },
  { id: "lora_modules", g: "model", label: "LoRA adapters", tip: "lora", wide: true, render(s, d, set) {
    const fit = modelAdapters(s.model), on = s.lora_modules || [];
    if (!fit.length) return [pillsEl([["", "None"]], "", () => {}, "LoRA adapters", { "data-key": "lora_modules" }), "No adapters for this model on this machine.", { na: true }];
    const ctl = el("div", { class: "pills", role: "group", "aria-labelledby": "lbl-lora_modules", "data-key": "lora_modules" }, ...fit.map((a) => {
      const picked = on.includes(a.path), name = a.details.name;
      return el("button", { type: "button", class: "pill" + (picked ? " on" : ""), "aria-pressed": String(picked), "data-value": name, "data-label": name, title: a.name,
        onclick: () => set("lora_modules", picked ? on.filter((p) => p !== a.path) : [...on, a.path]) }, name);
    }));
    return [ctl];
  } },
  { id: "lora_memory", g: "model", label: "Adapter memory", tip: "loramem", render(s, d, set) {
    const picked = pickedAdapters(s).length > 0, lp = loraPlanOf(s, START.plan, START.plannedBody), hand = s.lora_memory !== null && s.lora_memory !== undefined;
    const why = !picked && !loraRoom(s).length ? "On with an adapter of this model on this machine (Models)." : !lp ? "Shown when the plan of the adapters is ready." : "";
    const all = lp ? Math.ceil(lp.all / 2 ** 20) : 1, least = lp && picked ? Math.max(1, Math.ceil(lp.largest / 2 ** 20)) : 1;
    const auto = !picked ? "None" : lp ? `Room for every adapter (${(lp.all / 2 ** 20).toFixed(1)} MiB)` : "Room for every adapter";
    const ctl = pillsEl([["auto", auto, why || null], ["hand", "Set by hand", why || null]], hand && !why ? "hand" : "auto",
      (v) => set("lora_memory", v === "hand" ? all / 1024 : null), "Adapter memory", { "data-key": "lora_memory" });
    const extra = sliderEl({ key: "loramem", label: "Adapter memory in MiB", min: least, max: Math.max(least, all), step: 1,
      value: hand ? Math.round(s.lora_memory * 1024) : all, format: (v) => `${v} MiB`, disabled: !!why || !hand,
      onInput: (v, live) => set("lora_memory", v / 1024, live) });
    const note = picked ? (hand ? "The adapters that do not fit wait in host memory." : "")
      : hand ? "Adapters load into this room on Models while the engine runs." : "No adapter loads while the engine runs.";
    return [el("div", { class: "stack tight" + (why ? " is-na" : ""), "data-planned": loraPlanKey(lp) }, ctl, extra),
      why || note, { na: !!why }];
  } },
  { id: "mtp_tokens", g: "model", label: "Draft tokens per step", tip: "mtp", render(s, d, set) {
    const why = mtpTokensBlock(s, d);
    return [sliderEl({ key: "mtp_tokens", label: "Draft tokens per step", min: 1, max: 7, value: why ? d.mtp_tokens ?? 4 : s.mtp_tokens ?? d.mtp_tokens ?? 4, disabled: !!why,
      onInput: (v, live) => set("mtp_tokens", v === (d.mtp_tokens ?? null) ? null : v, live) }),
    why || `The model's own count is ${d.mtp_tokens ?? 4}.`, { na: !!why }];
  } },
  { id: "mtp_experts", g: "model", label: "Experts of the MTP layer", tip: "mtpexperts", render(s, d, set) {
    const why = mtpExpertsBlock(s, d);
    return [pillsEl([["model", "As in the model file"], ["q2_0", "2-bit (Q2_0)", why]], why ? "model" : s.mtp_experts, (v) => set("mtp_experts", v), "Experts of the MTP layer", { "data-key": "mtp_experts" }),
      why || "", { na: !!why }];
  } },
  { id: "loop_passes", g: "model", label: "Loop passes", tip: "loop", render(s, d, set) {
    const a = modelAdapter(), ok = !!(a && a.installed);
    const opts = [[1, "Off"], ...[2, 3, 4].map((n) => [n, String(n), a && a.max_passes && n > a.max_passes ? `The adapter takes at most ${a.max_passes} passes.` : null])];
    const ctl = pillsEl(opts, ok ? s.loop_passes : 1, (v) => setValues({ loop_passes: v, loop_adapter: v > 1 ? a.path : null }), "Loop passes", { "data-key": "loop_passes" });
    const note = ok ? (a.passes ? `The adapter's own count is ${a.passes} passes.` : "")
      : a ? el("a", { class: "field-note link", href: "#models/recommended/qwen" }, "Get the loop adapter")
        : START.readErrors.catalog ? el("div", { class: "field-note bad-ink" }, `The catalog of loop adapters cannot be read: ${START.readErrors.catalog}`) : "Only models with a loop adapter have loop passes.";
    return [ctl, note, { na: !ok }];
  } },
  { id: "dense_q8", g: "model", label: "Dense weights in 8-bit blocks", tip: "q8", render(s, d, set) {
    const gguf = d.weights === "gguf";
    return [switchEl({ "aria-labelledby": "lbl-dense_q8", "data-key": "dense_q8", disabled: gguf || null }, s.dense_q8 && !gguf, (v) => set("dense_q8", v)),
      gguf ? "GGUF weights are already in blocks." : "", { na: gguf }];
  } },
  { id: "gguf_int8", g: "model", label: "GGUF products with 8-bit activations", tip: "int8", render(s, d, set) {
    const why = int8Block(s, d);
    return [switchEl({ "aria-labelledby": "lbl-gguf_int8", "data-key": "gguf_int8", disabled: why ? true : null }, s.gguf_int8 && !why, (v) => set("gguf_int8", v)),
      why || "", { na: !!why }];
  } },
  { id: "nano_fp8", g: "model", label: "Nano's 16-bit weights in FP8", tip: "nanofp8", render(s, d, set) {
    const why = nanoFp8Block(s, d);
    return [switchEl({ "aria-labelledby": "lbl-nano_fp8", "data-key": "nano_fp8", disabled: why ? true : null }, s.nano_fp8 && !why, (v) => set("nano_fp8", v)),
      why || "", { na: !!why }];
  } },
  { id: "mxfp8_rows", g: "model", label: "MXFP8 weights with one scale per row", tip: "mxfp8rows", render(s, d, set) {
    const why = mxfp8Block(s, d);
    return [switchEl({ "aria-labelledby": "lbl-mxfp8_rows", "data-key": "mxfp8_rows", disabled: why ? true : null }, s.mxfp8_rows && !why, (v) => set("mxfp8_rows", v)),
      why || "", { na: !!why }];
  } },
  { id: "ngram_table", g: "model", label: "N-gram table", tip: "ngram", render(s, d, set) {
    const has = (d.streams || 1) > 1;
    const why = has ? null : "Only Qwen4 and Qwen3.8 Flash-Next models have an n-gram table.";
    return [pillsEl([["auto", "Automatic"], ["preload", "Copy in host memory", why], ["mapped", "Read from the file as used", why], ["stream", "Stream from the file", why]], has ? s.ngram_table : "auto",
      (v) => set("ngram_table", v), "N-gram table", { "data-key": "ngram_table" }), why || "", { na: !has }];
  } },
  { id: "gpus", g: "gpus", label: "GPUs", tip: "gpus", wide: true, render(s, d, set) {
    const gpus = (START.inv && START.inv.gpus) || [];
    const ctl = el("div", { class: "gpu-tiles", role: "group", "aria-labelledby": "lbl-gpus" }, ...gpus.map((g) => {
      const on = s.gpus.includes(g.id);
      return el("button", { type: "button", class: "gpu-tile" + (on ? " on" : ""), "aria-pressed": String(on), "data-key": `gpu-${g.id}`, title: g.memory_physical ? `${g.name}, ${fmt.gib(g.memory_physical)}: the panel takes it as a GPU of ${fmt.gib(g.memory_total)} (seventy panel --gpu-memory)` : g.name,
        onclick: () => { const next = on ? s.gpus.filter((x) => x !== g.id) : [...s.gpus, g.id].sort((a, b) => a - b); if (next.length) set("gpus", next); } },
      el("strong", {}, `GPU ${g.id}`), el("span", {}, fmt.gib(g.memory_total)));
    }));
    const counts = gpuCounts(), n = s.gpus.length;
    const busy = gpus.filter((g) => g.memory_held > 1 << 30);
    const notes = [];
    if (counts.length) notes.push(counts.includes(n) ? `This model runs on ${listWords(counts)} GPU${counts.length === 1 && counts[0] === 1 ? "" : "s"}.`
      : el("div", { class: "field-note warn" }, `This model runs on ${listWords(counts)} GPU${counts.length === 1 && counts[0] === 1 ? "" : "s"}, not on ${n}. Choose ${listWords(counts.filter((c) => c <= gpus.length))}.`));
    if (busy.length) notes.push(el("div", { class: "field-note warn" }, `Memory held by other programs or the driver: ${busy.map((g) => `GPU ${g.id} ${fmt.gib(g.memory_held)}`).join(", ")}. The plan leaves it out.`));
    return [ctl, notes];
  } },
  { id: "gpu_memory_utilization", g: "gpus", label: "GPU memory budget", tip: "util", render(s, d, set) {
    return [sliderEl({ key: "util", label: "GPU memory budget", min: 0.5, max: 1, step: 0.01, value: s.gpu_memory_utilization, ends: { max: "All of it" }, format: (v) => `${Math.round(v * 100)} %`, parse: (n) => (n > 1 ? n / 100 : n),
      onInput: (v, live) => set("gpu_memory_utilization", v ?? 1, live) })];
  } },
  { id: "kv_cache_dtype", g: "gpus", label: "KV cache format", tip: "kv", render(s, d, set) {
    const lk = loraKv(s, d), ok = lk ? [lk] : d.kv_dtypes || ["int8", "fp16"];
    const why = lk ? `With LoRA adapters this model runs only with the ${KV_LABELS[lk] || lk} KV cache, which keeps the adapted replies accurate.`
      : `This model runs only with the ${ok.map((x) => KV_LABELS[x] || x).join(" or ")} KV cache.`;
    return [pillsEl(Object.entries(KV_LABELS).map(([v, t]) => [v, t, ok.includes(v) ? null : why]), lk || s.kv_cache_dtype, (v) => set("kv_cache_dtype", v), "KV cache format", { "data-key": "kv_cache_dtype" }),
      ""];
  } },
  { id: "expert_offload", g: "gpus", label: "Experts in host memory", tip: "offload", render(s, d, set) {
    const ok = !!d.offload;
    const ctl = sliderEl({ key: "offload", label: "Experts in host memory", min: 0, max: 100, step: 5, value: Math.round((s.expert_offload || 0) * 100), ends: { min: "None" }, format: (v) => `${v} %`, disabled: !ok,
      onInput: (v, live) => set("expert_offload", (v || 0) / 100, live) });
    return [ctl, ok ? "" : d.moe ? "This model's experts cannot move to host memory." : "This model is dense: it has no experts.", { na: !ok }];
  } },
  { id: "expert_compute", g: "gpus", label: "CPU computes the host experts", tip: "cpuexperts", render(s, d, set) {
    const why = cpuExpertsBlock(s, d), layers = d.cpu_expert_layers;
    const ok = START.base && START.base.draft_model ? "Turning it on sets the automatic drafter to None." : "";
    return [switchEl({ "aria-labelledby": "lbl-expert_compute", "data-key": "expert_compute", disabled: why ? true : null }, s.expert_compute === "cpu" && !why,
      (v) => setCpuExperts(v, set)), why || ok, { na: !!why }];
  } },
  { id: "expert_cache", g: "gpus", label: "GPU expert cache", tip: "expertcache", render(s, d, set) {
    const why = expertCacheBlock(s, d), v = why ? "auto" : s.expert_cache || "auto", layers = d.cpu_expert_layers;
    const pills = pillsEl([["auto", "Automatic"], ["on", "On", why], ["off", "Off", why]], v, (x) => set("expert_cache", x),
      "GPU expert cache", { "data-key": "expert_cache" });
    return [pills, why || (v !== "auto" ? "" : layers && layers.cache_auto ? "Automatic is on for this model." : "Automatic is off for this model."), { na: !!why }];
  } },
  { id: "expert_cache_copy", g: "gpus", label: "Expert cache copies", tip: "expertcopy", render(s, d, set) {
    const why = expertCopyBlock(s, d), v = why ? "both" : s.expert_cache_copy || "both";
    const pills = pillsEl([["both", "Two copies"], ["single", "One copy", why]], v, (x) => set("expert_cache_copy", x),
      "Expert cache copies", { "data-key": "expert_cache_copy" });
    return [pills, why || "", { na: !!why }];
  } },
  { id: "expert_disk", g: "gpus", label: "Experts on disk", tip: "disk", render(s, d, set) {
    const why = diskBlock(s, d), v = why ? 0 : s.expert_disk || 0;
    const opts = [[0, "Off"], [0.25, "25 %", why], [0.5, "50 %", why], [0.75, "75 %", why], [1, "All", why]];
    return [pillsEl(opts, v, (x) => set("expert_disk", x), "Experts on disk", { "data-key": "expert_disk" }), why || "", { na: !!why }];
  } },
  { id: "expert_prefetch", g: "gpus", label: "Expert prefetch", tip: "prefetch", render(s, d, set) {
    const why = prefetchBlock(s, d), v = why ? 0 : s.expert_prefetch || 0;
    const pills = pillsEl([[0, "Off"], [1, "1"], [2, "2"], [4, "4"]].map(([x, t]) => [x, t, x && why ? why : null]), v, (x) => set("expert_prefetch", x),
      "Expert prefetch", { "data-key": "expert_prefetch" });
    return [pills, why || "", { na: !!why }];
  } },
  { id: "expert_profile", g: "gpus", label: "Expert profile", tip: "profile", render(s, d) {
    const why = !d.offload ? "Only models whose experts can stay in host memory have a profile." : !(s.expert_offload > 0) ? "On with experts in host memory (above)." : null;
    const mine = !why && (START.profileMine || !!s.expert_profile);
    const pc = START.profileCheck;
    const own = d.builtin_profile ? "The built-in profile" : "Expert number order";
    const pills = pillsEl([["builtin", d.builtin_profile ? "Built-in profile" : "Expert number order"], ["mine", "My profile file", why]], mine ? "mine" : "builtin", (v) => {
      START.profileMine = v === "mine";
      if (v === "builtin") { START.profileCheck = null; setValue("expert_profile", null); }
      renderStart();
      if (v === "mine") { const box = document.querySelector('[data-key="expert_profile"]'); if (box) box.focus(); }
    }, "Expert profile", { "data-key": "expert_profile_mode" });
    const input = el("input", { type: "text", class: "grow", value: (pc && pc.input) || s.expert_profile || "", placeholder: "/path/to/profile", spellcheck: "false", disabled: mine ? null : true, "aria-labelledby": "lbl-expert_profile", "data-key": "expert_profile" });
    input.addEventListener("input", () => { START.profileCheck = { input: input.value.trim(), state: "unchecked" }; setValue("expert_profile", null); });
    const check = el("button", { class: "btn small", type: "button", disabled: mine ? null : true, onclick: () => checkProfile(input.value.trim()) }, "Check");
    const status = mine && pc && ["checking", "ok", "bad"].includes(pc.state)
      ? el("div", { class: "field-note" + (pc.state === "bad" ? " warn" : "") }, pc.state === "checking" ? "Checking…" : pc.message) : "";
    const words = why || (mine && (!pc || !pc.input) ? `Type the path of your profile file, then select Check. ${own} is used until then.` : "");
    return [el("div", { class: "stack tight" }, pills, el("div", { class: "row" }, input, check)), [words, status], { na: !!why }];
  } },
  { id: "activation_reserve", g: "gpus", label: "Activation reserve", tip: "reserve", render(s, d, set) {
    const hand = s.activation_reserve !== null && s.activation_reserve !== undefined;
    const planned = START.plan && START.plan.reserve ? START.plan.reserve / 2 ** 30 : 1;
    const ctl = pillsEl([["measured", "Measured at start"], ["hand", "Set by hand"]], hand ? "hand" : "measured",
      (v) => set("activation_reserve", v === "hand" ? Math.max(0.25, Math.round(planned * 4) / 4) : null), "Activation reserve", { "data-key": "activation_reserve" });
    const extra = sliderEl({ key: "reserve", label: "Activation reserve in GiB", min: 0.25, max: 16, step: 0.25, value: hand ? s.activation_reserve : Math.max(0.25, Math.round(planned * 4) / 4), format: (v) => `${(+v).toFixed(2)} GiB`, disabled: !hand,
      onInput: (v, live) => set("activation_reserve", v, live) });
    return [el("div", { class: "stack tight" }, ctl, extra), hand ? "Less than the measured value can stop the engine on a long prompt or a large image." : ""];
  } },
  { id: "max_model_len", g: "conv", label: "Maximum context per request", tip: "maxlen", render(s, d, set) {
    const c = contextChoice(s, d);
    const pick = (v) => {
      setValues(v === "limit" ? { max_model_len: null, yarn_factor: null } : v === "1m" ? { max_model_len: null, yarn_factor: c.factor } : { max_model_len: s.max_model_len || c.top });
      renderStart();
    };
    const ctl = pillsEl(c.pills.map(([v, t, b]) => [v, t, b]), c.value, pick, "Maximum context per request", { "data-key": "max_model_len" });
    c.pills.forEach(([, , blocked, tip], i) => { if (!blocked) ctl.children[i].title = tip; });
    const extra = sliderEl({ key: "maxlen", label: "Maximum context per request in tokens", min: 4096, max: c.top, step: 4096, value: s.max_model_len, ends: { max: "Model limit" }, format: fmtInt, disabled: c.value !== "hand",
      onInput: (v, live) => set("max_model_len", v, live) });
    return [el("div", { class: "stack tight" }, ctl, extra), `The model's limit is ${fmt.int(c.top)} tokens.`];
  } },
  { id: "yarn_factor", g: "conv", label: "Longer context with YaRN", tip: "yarn", render(s, d, set) {
    const why = d.yarn_problem ? cap(d.yarn_problem) + "." : null;
    return [sliderEl({ key: "yarn", label: "YaRN factor", min: 1, max: 8, step: 0.25, value: why ? null : s.yarn_factor, ends: { min: "Off" }, format: (v) => `${(+v).toFixed(2).replace(/\.?0+$/, "")} ×`, disabled: !!why,
      onInput: (v, live) => { set("yarn_factor", v, live); if (!live) renderStart(); } }),
    why || (s.yarn_factor > 1 ? `Up to ${fmt.int(yarnTop(d, s.yarn_factor))} tokens.` : ""), { na: !!why }];
  } },
  { id: "max_num_seqs", g: "conv", label: "Concurrent streams", tip: "seqs", render(s, d, set) {
    const hand = s.max_num_seqs !== null && s.max_num_seqs !== undefined;
    const planned = START.plan && START.plan.streams_auto ? START.plan.streams : null;
    const now = hand ? s.max_num_seqs : planned || AUTO_STREAMS;
    const ctl = pillsEl([["auto", "Automatic"], ["hand", "Set by hand"]], hand ? "hand" : "auto",
      (v) => set("max_num_seqs", v === "hand" ? now : null), "Concurrent streams", { "data-key": "max_num_seqs" });
    const fits = START.plan && START.plan.streams_max !== undefined ? START.plan.streams_max : 64;
    const most = Math.max(1, fits, now);
    const extra = sliderEl({ key: "seqs", label: "Concurrent streams", min: 1, max: most, values: streamSteps(most),
      value: now, disabled: !hand, onInput: (v, live) => set("max_num_seqs", Math.round(v), live) });
    return [el("div", { class: "stack tight" }, ctl, extra), !hand && planned ? `Automatic starts ${planned} streams with these settings.` : ""];
  } },
  { id: "prefill_budget", g: "conv", label: "Prompt tokens per step", tip: "prefill", render(s, d, set) {
    return [sliderEl({ key: "prefill", label: "Prompt tokens per step", min: 512, max: 32768, step: 512, value: s.prefill_budget, format: fmtInt, onInput: (v, live) => set("prefill_budget", v, live) })];
  } },
  { id: "max_tokens_default", g: "conv", label: "Default reply limit", tip: "maxtok", render(s, d, set) {
    return [sliderEl({ key: "maxtok", label: "Default reply limit", min: 0, max: 65536, step: 256, value: s.max_tokens_default || 0, ends: { min: "No limit" }, format: fmtInt,
      onInput: (v, live) => set("max_tokens_default", v || null, live) })];
  } },
  { id: "prefix_cache", g: "conv", label: "Prefix cache", tip: "prefix", render(s, d, set) {
    return [switchEl({ "aria-labelledby": "lbl-prefix_cache", "data-key": "prefix_cache" }, s.prefix_cache, (v) => set("prefix_cache", v))];
  } },
  { id: "cache_entries", g: "conv", label: "Saved prompts per stream", tip: "entries", render(s, d, set) {
    const per = s.cache_entries ? Math.max(1, Math.round(s.cache_entries / streamsOf(s))) : 0;
    return [sliderEl({ key: "entries", label: "Saved prompts per stream", min: 0, max: 8, value: per, ends: { min: "Automatic" }, disabled: !s.prefix_cache,
      onInput: (v, live) => set("cache_entries", v ? v * streamsOf(s) : 0, live) }), s.prefix_cache ? "" : "On with the prefix cache.", { na: !s.prefix_cache }];
  } },
  { id: "host_cache_gib", g: "conv", label: "Prefix cache in host memory", tip: "hostcache", render(s, d, set) {
    const v = s.host_cache_gib, mode = v === 0 ? "off" : v === null || v === undefined ? "auto" : "hand";
    const ctl = pillsEl([["off", "Off"], ["auto", `A quarter of free RAM (${quarterGib()} GiB)`], ["hand", "Set by hand"]], mode,
      (m) => set("host_cache_gib", m === "off" ? 0 : m === "auto" ? null : Math.max(1, quarterGib())), "Prefix cache in host memory", { "data-key": "host_cache_gib" });
    const extra = sliderEl({ key: "hostcache", label: "Prefix cache in host memory in GiB", min: 1, max: hostTotalGib(), value: mode === "hand" ? v : Math.max(1, quarterGib()), format: (x) => `${x} GiB`, disabled: !s.prefix_cache || mode !== "hand",
      onInput: (x, live) => set("host_cache_gib", x, live) });
    return [el("div", { class: "stack tight" + (s.prefix_cache ? "" : " is-na") }, ctl, extra), s.prefix_cache ? "The engine locks this RAM while it runs." : "On with the prefix cache.",
      { na: !s.prefix_cache }];
  } },
  { id: "cuda_graphs", g: "conv", label: "CUDA graphs", tip: "graphs", render(s, d, set) {
    return [switchEl({ "aria-labelledby": "lbl-cuda_graphs", "data-key": "cuda_graphs" }, s.cuda_graphs, (v) => set("cuda_graphs", v)), s.cuda_graphs ? "" : "Decoding is much slower without them."];
  } },
  { id: "repeatable", g: "conv", label: "Repeatable replies", tip: "repeatable", render(s, d, set) {
    const why = repeatableBlock(s, d);
    return [switchEl({ "aria-labelledby": "lbl-repeatable", "data-key": "repeatable", disabled: why ? true : null }, s.repeatable && !why, (v) => set("repeatable", v)),
      why || "", { na: !!why }];
  } },
  { id: "exact_drafts", g: "conv", label: "Exact replies with a drafter", tip: "exact", render(s, d, set) {
    const why = exactDraftsBlock(s, d);
    return [switchEl({ "aria-labelledby": "lbl-exact_drafts", "data-key": "exact_drafts", disabled: why ? true : null }, s.exact_drafts && !why, (v) => set("exact_drafts", v)),
      why || "", { na: !!why }];
  } },
  { id: "thinking", g: "think", label: "Thinking", tip: "thinking", render(s, d, set) {
    const mode = thinkingMode();
    if (mode === "effort" && d.efforts) {
      const e = d.efforts, def = e.default || "";
      const opts = e.values.map((v) => [v === def ? "" : v, v === def ? `${v} (the model's default)` : v]);
      return [pillsEl(opts, s.reasoning_effort || "", (v) => set("reasoning_effort", v || null), "Reasoning effort", { "data-key": "reasoning_effort" })];
    }
    if (mode === "always") return [el("div", { class: "small ink2" }, "Always on"), "This model always thinks."];
    return [pillsEl([[true, "On"], [false, "Off"]], s.thinking !== false, (v) => set("thinking", v), "Thinking by default", { "data-key": "thinking" })];
  } },
  { id: "thinking_budget", g: "think", label: "Thinking budget", tip: "thinkbudget", render(s, d, set) {
    return [sliderEl({ key: "thinkbudget", label: "Thinking budget", min: 0, max: 65536, step: 512, value: s.thinking_budget || 0, ends: { min: "No limit" }, format: fmtInt,
      onInput: (v, live) => set("thinking_budget", v || null, live) })];
  } },
  { id: "preserve_thinking", g: "think", label: "Keep the thinking of earlier turns", tip: "preserve", render(s, d, set) {
    const ok = d.preserve !== false;
    return [switchEl({ "aria-labelledby": "lbl-preserve_thinking", "data-key": "preserve_thinking", disabled: !ok || null }, ok && s.preserve_thinking, (v) => set("preserve_thinking", v)),
      ok ? "" : "This model's chat format keeps or drops earlier thinking itself.", { na: !ok }];
  } },
  { id: "chat_template_kwargs", g: "think", label: "More chat template options", tip: "ctk", wide: true, render(s, d, set) {
    const mine = START.ctkMine || !!s.chat_template_kwargs;
    const text = s.chat_template_kwargs ? JSON.stringify(s.chat_template_kwargs) : "";
    const pills = pillsEl([["none", "None"], ["mine", "My options"]], mine ? "mine" : "none", (v) => {
      START.ctkMine = v === "mine";
      if (v === "none") { START.ctkText = null; set("chat_template_kwargs", null); return; }
      renderStart();
      const box = document.querySelector('[data-key="chat_template_kwargs"]');
      if (box) box.focus();
    }, "More chat template options", { "data-key": "chat_template_kwargs_mode" });
    const input = el("input", { type: "text", value: START.ctkText ?? text, placeholder: "{\"reasoning_effort\": \"medium\"}", spellcheck: "false", disabled: mine ? null : true, "aria-labelledby": "lbl-chat_template_kwargs", "data-key": "chat_template_kwargs" });
    const parsed = (t) => { try { const v = JSON.parse(t); return v && typeof v === "object" && !Array.isArray(v) ? v : null; } catch (_) { return null; } };
    const typed = (START.ctkText ?? text).trim();
    const bad = mine && !parsed(typed);
    input.addEventListener("input", () => {
      START.ctkText = input.value;
      const v = parsed(input.value.trim());
      if (v) set("chat_template_kwargs", v, true); else setValue("chat_template_kwargs", null);
    });
    input.addEventListener("change", () => renderStart());
    return [el("div", { class: "stack tight" }, pills, input), bad ? "Type a JSON object." : "", { warn: bad }];
  } },
  { id: "sampling", g: "sampling", label: "Sampling values", tip: "sampmode", wide: true, render(s, d, set) {
    const mine = SAMPLING_KEYS.some((k) => s[k] !== null && s[k] !== undefined);
    const ms = modelSampling();
    const src = d.sampling_source === "model card" ? "the model card" : d.sampling_source ? `the model's ${d.sampling_source}` : "the model";
    const ctl = pillsEl([["model", "The model's values"], ["mine", "My values"]], mine ? "mine" : "model", (v) => {
      const vals = {};
      for (const k of SAMPLING_KEYS) vals[k] = v === "mine" ? ms[k] ?? SAMPLING_OFF[k] : null;
      setValues(vals);
      renderStart();
    }, "Sampling values", { "data-key": "sampling" });
    const rows = el("div", { class: "sampling" }, ...SAMPLING_ROWS.map(([k, label, min, max, step, end, tip]) => el("div", { class: "samp-row" },
      el("span", { class: "row" }, label, tipButton(tip, label)),
      sliderEl({ key: k, label, min, max, step, value: mine ? s[k] ?? ms[k] ?? SAMPLING_OFF[k] : ms[k] ?? SAMPLING_OFF[k], ends: end ? { [end]: "Off" } : null, format: step < 1 ? fmtNum(2) : String, disabled: !mine,
        onInput: (v, live) => set(k, v === null ? SAMPLING_OFF[k] : v, live) }))));
    const differs = SAMPLING_KEYS.filter((k) => !same(s[k] ?? SAMPLING_OFF[k], ms[k] ?? SAMPLING_OFF[k]));
    return [el("div", { class: "stack tight" }, ctl, rows), !mine ? `The model's values come from ${src}.` : differs.length ? `${differs.length} value${differs.length > 1 ? "s differ" : " differs"} from ${src}.` : `The same as ${src}.`];
  } },
  { id: "penalty_window", g: "sampling", label: "Penalty window", tip: "penwin", render(s, d, set) {
    return [sliderEl({ key: "penwin", label: "Penalty window", min: 0, max: 4096, step: 32, value: s.penalty_window || 0, ends: { min: "Whole reply" }, format: fmtInt,
      onInput: (v, live) => set("penalty_window", v || null, live) })];
  } },
  { id: "vision", g: "vision", label: "Vision tower", tip: "vision", render(s, d, set) {
    const has = !!d.vision;
    return [switchEl({ "aria-labelledby": "lbl-vision", "data-key": "vision", disabled: !has || null }, has && s.vision, (v) => set("vision", v)),
      has ? "" : "This model reads text only.", { na: !has }];
  } },
  { id: "vision_precision", g: "vision", label: "Vision tower precision", tip: "visionprec", render(s, d, set) {
    const why = visionPrecisionBlock(s, d);
    return [pillsEl([["fp16", "FP16"], ["fp32", "FP32", why]], why ? "fp16" : s.vision_precision, (v) => set("vision_precision", v), "Vision tower precision", { "data-key": "vision_precision" }),
      why || "", { na: !!why }];
  } },
  { id: "max_images_per_request", g: "vision", label: "Images per request", tip: "images", render(s, d, set) {
    const on = !!d.vision && s.vision;
    return [sliderEl({ key: "images", label: "Images per request", min: 0, max: 64, value: s.max_images_per_request, disabled: !on, onInput: (v, live) => set("max_images_per_request", v ?? 0, live) }), visionOff(s, d), { na: !on }];
  } },
  { id: "max_videos_per_request", g: "vision", label: "Videos per request", tip: "videos", render(s, d, set) {
    const on = !!d.vision && s.vision;
    return [sliderEl({ key: "videos", label: "Videos per request", min: 0, max: 16, value: s.max_videos_per_request, disabled: !on, onInput: (v, live) => set("max_videos_per_request", v ?? 0, live) }), visionOff(s, d), { na: !on }];
  } },
  { id: "max_image_pixels", g: "vision", label: "Largest image", tip: "pixels", render(s, d, set) {
    const on = !!d.vision && s.vision;
    return [sliderEl({ key: "pixels", label: "Largest image in pixels", min: 262144, max: 16777216, step: 262144, value: s.max_image_pixels, ends: { max: "Model limit" }, format: fmtInt, disabled: !on,
      onInput: (v, live) => set("max_image_pixels", v, live) }), visionOff(s, d), { na: !on }];
  } },
  { id: "host", g: "access", label: "Listen on", tip: "host", render(s, d, set) {
    return [pillsEl([["127.0.0.1", "This machine only"], ["0.0.0.0", "The network"]], s.host, (v) => set("host", v), "Listen on", { "data-key": "host" }),
      s.host === "0.0.0.0" && !s.api_key ? "Set an API key: every machine on the network can use the API." : "", { warn: true }];
  } },
  { id: "port", g: "access", label: "API port", tip: "port", render(s, d, set) {
    const input = el("input", { type: "number", min: 1, max: 65535, value: s.port, class: "port", "aria-labelledby": "lbl-port", "data-key": "port" });
    input.addEventListener("change", () => { const v = Math.round(+input.value); if (v >= 1 && v <= 65535) set("port", v); else input.value = s.port; });
    return [input, `The API address is http://${s.host === "0.0.0.0" ? location.hostname : "127.0.0.1"}:${s.port}/v1.`];
  } },
  { id: "api_key", g: "access", label: "API key", tip: "apikey", render(s, d, set) {
    const on = !!s.api_key || START.keyOn;
    const ctl = pillsEl([["none", "No key"], ["key", "Require a key"]], on ? "key" : "none", (v) => {
      START.keyOn = v === "key";
      set("api_key", v === "key" ? s.api_key || newApiKey() : null);
    }, "API key", { "data-key": "api_key" });
    const input = el("input", { type: START.showKey && on ? "text" : "password", class: "grow", value: on ? s.api_key || "" : "", autocomplete: "off", spellcheck: "false", disabled: on ? null : true, "aria-label": "API key", "data-key": "api_key-text" });
    input.addEventListener("input", () => set("api_key", input.value || null, true));
    const row = el("div", { class: "row" }, input,
      el("button", { class: "btn small", type: "button", disabled: on ? null : true, onclick: () => { START.showKey = !START.showKey; renderStart(); } }, START.showKey ? "Hide" : "Show"),
      el("button", { class: "btn small", type: "button", disabled: on ? null : true, onclick: () => { START.showKey = true; set("api_key", newApiKey()); } }, "New key"));
    return [el("div", { class: "stack tight" }, ctl, row)];
  } },
  { id: "served_model_name", g: "access", label: "Served model name", tip: "name", render(s, d, set) {
    const own = (curModel() && curModel().name.split("/").pop()) || "";
    const custom = s.served_model_name !== null && s.served_model_name !== undefined;
    const ctl = pillsEl([["model", `The model's name (${own})`], ["custom", "Another name"]], custom ? "custom" : "model", (v) => {
      set("served_model_name", v === "custom" ? own : null);
      if (v === "custom") { const box = document.querySelector('[data-key="served_model_name-text"]'); if (box) box.focus(); }
    }, "Served model name", { "data-key": "served_model_name" });
    const input = el("input", { type: "text", value: custom ? s.served_model_name : own, spellcheck: "false", disabled: custom ? null : true, "aria-label": "Served model name", "data-key": "served_model_name-text" });
    input.addEventListener("input", () => set("served_model_name", input.value.trim() || own, true));
    return [el("div", { class: "stack tight" }, ctl, input)];
  } },
];
/* Why a field of images does not apply: the vision tower is off, or the model reads text only. */
function visionOff(s, d) { return !d.vision ? "This model reads text only." : !s.vision ? "On with the vision tower." : ""; }
function listWords(items) { return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} or ${items[items.length - 1]}`; }

/* A new API key, made in the browser at once: "sk-" and 24 random bytes in base64url (as POST /api/api_key makes it). */
function newApiKey() {
  const bytes = crypto.getRandomValues(new Uint8Array(24));
  return "sk-" + btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function checkProfile(input) {
  const own = details().builtin_profile ? "The built-in profile" : "Expert number order";
  if (!input) { START.profileCheck = { input: "", state: "bad", message: `Type the path of the profile file first. ${own} is used until then.` }; setValue("expert_profile", null); renderStart(); return; }
  START.profileCheck = { input, state: "checking" };
  renderStart();
  try {
    const r = await api("/api/expert_profile", { body: { path: input, model: S().model } });
    START.profileCheck = { input, state: r.ok ? "ok" : "bad", message: cap(r.message) + (r.ok ? "." : `. ${own} is used.`) };
    setValue("expert_profile", r.ok ? r.path : null);
  } catch (e) { START.profileCheck = { input, state: "bad", message: e.message }; setValue("expert_profile", null); }
  renderStart();
}

/* ---------- the plan ---------- */
/* A change marks What you get as recalculating at once; the plan request follows (coalesced), and only the
   answer to the newest request counts. */
function schedulePlan() {
  clearTimeout(START.planTimer);
  const key = JSON.stringify(body());
  if (key === START.plannedBody && START.plan && !START.recalc.plan) { showRecalc(); return; }
  START.recalc.plan = true;
  showRecalc();
  START.planTimer = setTimeout(runPlan, 150);
}
function body() {
  const s = S();
  const out = { ...s };
  if (out.loop_passes > 1) { const a = modelAdapter(); out.loop_adapter = a && a.installed ? a.path : null; if (!out.loop_adapter) out.loop_passes = 1; } else out.loop_adapter = null;
  if (!curModel() || !(curModel().details || {}).offload) { out.expert_offload = 0; out.expert_profile = null; }
  if (!(out.expert_offload > 0)) out.expert_profile = null;
  const d = details();
  if (out.expert_compute === "cpu" && cpuExpertsBlock(out, d)) out.expert_compute = "gpu";
  if (out.expert_cache !== "auto" && expertCacheBlock(out, d)) out.expert_cache = "auto";
  if (out.expert_cache_copy !== "both" && expertCopyBlock(out, d)) out.expert_cache_copy = "both";
  if (out.expert_disk > 0 && diskBlock(out, d)) out.expert_disk = 0;
  if (out.expert_prefetch && prefetchBlock(out, d)) out.expert_prefetch = 0;
  if (out.gguf_int8 && int8Block(out, d)) out.gguf_int8 = false;
  if (out.nano_fp8 && nanoFp8Block(out, d)) out.nano_fp8 = false;
  if (out.mxfp8_rows && mxfp8Block(out, d)) out.mxfp8_rows = false;
  if (out.repeatable && repeatableBlock(out, d)) out.repeatable = false;
  if (out.exact_drafts && exactDraftsBlock(out, d)) out.exact_drafts = false;
  out.lora_modules = pickedAdapters(out);
  out.lora_room = out.lora_modules.length ? [] : loraRoom(out);
  if (!out.lora_modules.length && !out.lora_room.length) out.lora_memory = null;
  if (loraKv(out, d)) out.kv_cache_dtype = d.lora_kv;
  if (mtpTokensBlock(out, d)) out.mtp_tokens = null;
  if (mtpExpertsBlock(out, d)) out.mtp_experts = "model";
  if (visionPrecisionBlock(out, d)) out.vision_precision = "fp16";
  if (d.yarn_problem) out.yarn_factor = null;
  if ((d.streams || 1) <= 1) out.ngram_table = "auto";
  out.guided = guidedState();
  return out;
}
const LADDER = [1, 2, 4, 8, 16, 32];
/* While a measurement of the weights runs, the page asks only its state (POST /api/probe/status, no plan) every
   PROBE_POLL_MS, and plans once when it ends. A newer plan of the page stops the watch. */
const PROBE_POLL_MS = 3000;
async function watchProbe(seq) {
  if (seq !== START.planSeq) return;
  let st;
  try { st = (await api("/api/probe/status", { body: body() })).probe; } catch (e) { st = `failed: ${e.message}`; }
  if (seq !== START.planSeq) return;
  if (st === "running") START.planRetry = setTimeout(() => watchProbe(seq), PROBE_POLL_MS);
  else runPlan();
}
let planAbort = null;
async function runPlan() {
  const s = body();
  if (!s.model) { START.plan = null; START.recalc.plan = false; renderSide(); return; }
  const seq = ++START.planSeq;
  const key = JSON.stringify(s);
  if (planAbort) planAbort.abort();
  planAbort = new AbortController();
  let p;
  try {
    p = await api("/api/plan", { body: { ...s, probe: false, ladder: [...new Set([...LADDER, s.max_num_seqs].filter(Boolean))] }, signal: planAbort.signal });
    START.planError = null;
  } catch (e) {
    if (e.name === "AbortError" || seq !== START.planSeq) return;
    START.plan = null; START.planError = e.message; START.recalc.plan = false; renderSide(); return;
  }
  if (seq !== START.planSeq) return;
  clearTimeout(START.planRetry);
  if (p.probe && p.probe.startsWith("failed")) START.probeAsked = false;
  if (p.probe === "running") START.planRetry = setTimeout(() => watchProbe(seq), PROBE_POLL_MS);
  START.plan = p;
  START.plannedBody = key;
  START.recalc.plan = false;
  renderSide();
  refreshPlanFields();
}
/* The fields whose shown values come from the plan: drawn again in place when a plan arrives, with the same room,
   without drawing the page again. The stream count while it is automatic; Adapter memory when the plan's adapter
   sizes are not those it shows (it shows sizes only from a plan of the adapters picked now). */
const PLAN_FIELDS = ["max_num_seqs", "lora_memory"];
function planStale(id, s, node) {
  if (id !== "lora_memory") return s[id] === null || s[id] === undefined;
  const drawn = node.querySelector("[data-planned]");
  return !drawn || drawn.dataset.planned !== loraPlanKey(loraPlanOf(s, START.plan, START.plannedBody));
}
/* The picked adapters of s that are adapters of its model on this machine (the ones that a start takes, body). */
function pickedAdapters(s) { return (s.lora_modules || []).filter((p) => modelAdapters(s.model).some((a) => a.path === p)); }
/* The adapters of s's model on this machine when s picks none: the ones that can load while the engine runs, whose
   sizes the plan gives for Adapter memory (the plan body's lora_room). */
function loraRoom(s) { return pickedAdapters(s).length ? [] : modelAdapters(s.model).map((a) => a.path); }
/* The adapter sizes of plan (plan.lora) when plannedBody, the settings it was made for, picks the adapters that s
   picks (or, with none, sizes the same adapters of the model); else null (a plan of other adapters, or none). */
function loraPlanOf(s, plan, plannedBody) {
  if (!plan || !plan.lora || !plannedBody) return null;
  const key = (list) => JSON.stringify([...(list || [])].sort());
  const b = JSON.parse(plannedBody);
  return key(b.lora_modules) === key(pickedAdapters(s)) && key(b.lora_room) === key(loraRoom(s)) ? plan.lora : null;
}
/* The adapter sizes of lp that the Adapter memory field shows, as a key ("" without sizes). */
function loraPlanKey(lp) { return lp ? `${lp.all} ${lp.largest}` : ""; }
function refreshPlanFields() {
  const s = S(), d = details();
  const set = (k, v, live) => { setValue(k, v); if (!live) renderStart(); };
  for (const f of FIELDS.filter((x) => PLAN_FIELDS.includes(x.id))) {
    const node = document.querySelector(`[data-field="${f.id}"]`);
    if (!node || !planStale(f.id, s, node)) continue;
    const [ctl, note, opts = {}] = f.render(s, d, set);
    const tag = fieldTag(f.id);
    if (tag && opts.na) { tag.style.visibility = "hidden"; tag.setAttribute("aria-hidden", "true"); }
    node.replaceWith(fieldEl(f, ctl, note, { ...opts, tag }));
  }
}
/* The recalculation marks of the page, without drawing it again: What you get dims its numbers and says
   Recalculating; the Guided choices do the same while their numbers are those of an earlier profile. */
function showRecalc() {
  const side = document.querySelector("#start-side .section");
  const waiting = !guidedFresh() && !START.guidedError;
  if (side) {
    side.classList.toggle("recalculating", START.recalc.plan || waiting);
    const btn = $("btn-start");
    if (btn && (START.recalc.plan || !guidedFresh())) btn.disabled = true;
  }
  const tray = document.querySelector("#sec-tray");
  if (tray) tray.classList.toggle("recalculating", waiting);
}
function recalcLabel() { return el("span", { class: "recalc-label", role: "status" }, el("i", { class: "spin", "aria-hidden": "true" }), "Recalculating…"); }
async function measureWeights() {
  START.probeAsked = true;
  renderSide();
  try {
    const r = await api("/api/probe", { body: body() });
    if (r.probe !== "running") { START.probeAsked = false; START.startError = r.probe === "waiting" ? "The measurement needs a GPU that no other program uses." : cap(r.probe) + "."; }
  } catch (e) { START.probeAsked = false; START.startError = e.message; }
  schedulePlan();
}

/* The most streams of an automatic count (the engine's memory.AUTO_STREAMS). */
const AUTO_STREAMS = 8;
/* The streams of the settings: the count set by hand, else the plan's automatic count (the engine's rule), else the
   most of an automatic count. */
function streamsOf(s, p = START.plan) { return s.max_num_seqs || (p && p.streams) || AUTO_STREAMS; }
/* What the memory holds, in plain numbers. */
function capacity(s, p) {
  const ctx = p.max_model_len, total = p.kv_tokens, n = streamsOf(s, p);
  const fullAtOnce = Math.floor(total / ctx);
  return { total, streams: n, ctx, each: Math.min(ctx, Math.floor(total / n)), alone: Math.min(ctx, total), fullAtOnce, allFull: fullAtOnce >= n };
}
/* What you get: the room of each conversation when 1, 2, 4, 8, 16 or 32 run at once, from the plans of those
   stream counts with the other settings as they are; the chosen count is marked. */
function wygView(s, p) {
  const c = capacity(s, p), n = c.streams;
  const steps = [...new Set([1, 2, 4, 8, 16, 32, n])].sort((a, b) => a - b);
  const ladder = p.ladder || {};
  const rows = steps.map((k) => {
    const tokens = k === n ? p.kv_tokens : ladder[String(k)];
    const label = k === 1 ? "1 at a time" : `${k} at once`;
    if (tokens === undefined) return el("div", { class: "ladder-row off" }, el("span", {}, label), el("span", { class: "small" }, "…"), el("span"));
    if (!tokens) return el("div", { class: "ladder-row off" }, el("span", {}, label), el("span", { class: "small" }, "does not fit"), el("span"));
    const e = Math.min(c.ctx, Math.floor(tokens / k));
    return el("div", { class: "ladder-row" + (k === n ? " now" : ""), title: `${fmt.int(e)} tokens each` }, el("span", {}, label),
      el("span", { class: "bar" }, el("i", { style: `width:${Math.max(1.5, (e / c.ctx) * 100)}%` })), el("span", { class: "v" }, fmt.short(e)));
  });
  return el("div", { class: "wyg" }, el("div", { class: "wyg-head" }, "Room for each conversation ", el("small", {}, "when all are busy")),
    el("div", { class: "ladder", role: "img", "aria-label": `Room for each conversation: ${n} at once, ${fmt.int(c.each)} tokens each` }, ...rows));
}
function memBar(p) {
  const parts = [
    ["Weights", p.weights, "s1"], ["CUDA and buffers", p.overhead, "s2"],
    ["Activation reserve", p.reserve, "s3"], ["Request state", p.state, "s4"],
    ["KV cache", p.kv, "s5"],
  ].filter(([, v]) => v > 0);
  const total = p.gpu_bytes;
  const bar = el("div", { class: "membar", role: "img", "aria-label": "Memory of one GPU: " + parts.map(([n, v]) => `${n} ${fmt.gib(v)}`).join(", ") });
  for (const [name, v, c] of parts) bar.append(el("span", { class: `seg-m ${c}`, style: `flex:${v / total} 1 0`, title: `${name}: ${fmt.gib(v)}` }, v / total > 0.14 ? fmt.gib(v) : ""));
  const free = total - parts.reduce((a, [, v]) => a + v, 0);
  if (free / total > 0.004) bar.append(el("span", { class: "seg-m s0", style: `flex:${free / total} 1 0`, title: `${p.budget < total ? "Outside the budget" : "Unused"}: ${fmt.gib(free)}` }));
  return el("div", { class: "mem" }, bar, el("div", { class: "memlegend" }, ...parts.map(([n, , c]) => el("span", {}, el("i", { class: c }), n))));
}
/* Plan warnings that the facts above the memory bar already say in plain words. */
const CAPACITY_WARNINGS = [/^the KV cache holds [\d,]+ tokens, less than one request/, /streams at full context need/];
function planSource(p) {
  return p.measured ? "Measured at an earlier start." : p.weights_source === "probe" ? "Weights measured on one GPU."
    : p.probe === "running" ? "Measuring the weights on one GPU…" : "Estimated from the file sizes.";
}
/* What you get in labelled facts: whether the plan fits (a pill; its tooltip says how many conversations reach the
   full context and the host memory that the start takes), the context of each request and the streams. */
function sideFacts(s, p) {
  const c = capacity(s, p);
  const full = c.allFull ? `All ${c.streams} can reach the full ${fmt.int(c.ctx)} tokens at the same time.`
    : c.fullAtOnce >= 1 ? `${c.fullAtOnce === 1 ? "One" : `Up to ${c.fullAtOnce}`} of ${c.streams} can reach the full ${fmt.int(c.ctx)} tokens at the same time.`
      : `One conversation can reach ${fmt.int(c.total)} of the ${fmt.int(c.ctx)} tokens.`;
  const host = (p.host_table || 0) + (p.host_experts || 0) + (p.host_buffers || 0) + (p.host_cache || 0);
  const title = full + (host ? ` It uses ${fmt.gib(host)} of the ${fmt.gib(p.ram_available)} of free host memory.` : "");
  const pill = c.fullAtOnce >= 1 ? el("span", { class: "cell yes", title }, "Yes") : el("span", { class: "cell tight", title }, "With little room");
  return el("dl", { class: "facts-grid wyg-facts" }, el("dt", {}, "Fits"), el("dd", {}, pill),
    el("dt", {}, "Context per request"), el("dd", {}, `${fmt.int(c.ctx)} tokens`),
    el("dt", {}, "Streams"), el("dd", {}, String(c.streams)));
}
/* The line of a start that reads its n-gram table from the model file, or "" when the start copies it. */
function ngramNote(s, p) {
  if (!p.ngram_bytes || !p.ngram_mode || p.ngram_mode === "preload") return "";
  const how = p.ngram_mode === "stream" ? "is streamed from the model file for each step" : "is read from the model file as used";
  return `The n-gram table (${fmt.gib(p.ngram_bytes)}) ${how}${s.ngram_table === "auto" ? ": host memory has no room for a copy" : ""}.`;
}
/* A plan warning on the page: its first clause; the rest is its tooltip. */
function warnEl(w) {
  const [head, ...rest] = w.split("; ");
  return el("div", { class: "msg warn", title: rest.length ? cap(rest.join(". ")) + "." : null }, el("span", {}, cap(head) + "."));
}
function startBar(ok) {
  const live = state && ["starting", "ready", "stopping"].includes(state.status.state);
  const failed = !guidedFresh() && START.guidedError;
  const busy = START.recalc.plan || !guidedFresh();
  const btn = el("button", { class: "btn primary big", type: "button", id: "btn-start", disabled: !ok || live || busy || START.starting || null, onclick: startEngine }, START.starting ? [spinEl(), "Starting…"] : "Start engine");
  const why = live ? "An engine is running: stop it first (top right)." : failed ? "Waits for Guided choices that work." : busy ? "Waits for the new numbers." : START.startError || "";
  return el("div", { class: "startbar" }, btn, why ? el("span", { class: "small " + (START.startError ? "bad-ink" : "muted"), role: "alert" }, why) : "");
}
async function startEngine() {
  START.starting = true;
  START.startError = "";
  renderSide();
  try {
    await api("/api/start", { body: body() });
    START.starting = false;
    await refreshState();
    go("dashboard");
  } catch (e) { START.starting = false; START.startError = e.message; renderSide(); }
}
function renderSide() {
  const box = $("start-side");
  if (!box) return;
  const s = S(), p = START.plan, m = curModel();
  const pick = START.blockedPick;
  let inner;
  if (m && pick) inner = el("div", { class: "stack" }, el("div", { class: "msg bad" }, el("span", {}, el("b", {}, "This cannot start. "), cap(pick.reason) + ".")),
    el("p", { class: "small ink2 flat" }, `Choose another ${SLOT_TITLES[pick.slot].toLowerCase()} to start.`), startBar(false));
  else if (!m) inner = el("div", { class: "stack" }, el("p", { class: "ink2 flat" }, "Nothing to plan yet."), startBar(false));
  else if (!guidedFresh() && START.guidedError) inner = el("div", { class: "stack" }, el("div", { class: "msg bad" }, el("span", {}, el("b", {}, "The Guided choices failed. "), START.guidedError)), startBar(false));
  else if (START.planError) inner = el("div", { class: "stack" }, el("div", { class: "msg bad" }, el("span", {}, el("b", {}, "The plan failed. "), START.planError)), startBar(false));
  else if (!p) inner = el("div", { class: "stack" }, el("p", { class: "muted flat" }, busyEl("Planning…")), startBar(false));
  else if (p.errors.length || !p.kv_tokens) inner = el("div", { class: "stack" }, ...p.errors.map((e) => el("div", { class: "msg bad" }, el("span", {}, el("b", {}, "This cannot start. "), cap(e) + "."))), startBar(false));
  else {
    inner = el("div", { class: "stack wyg-stack" }, sideFacts(s, p), wygView(s, p),
      ...[...p.warnings.filter((w) => !CAPACITY_WARNINGS.some((r) => r.test(w))), ngramNote(s, p)].filter(Boolean).map(warnEl),
      el("div", {}, el("div", { class: "xsmall muted mem-title", title: planSource(p) }, `Memory of one GPU (${fmt.gib(p.gpu_bytes)})`), memBar(p)),
      p.weights_source === "estimate" && p.probe === "none" ? el("div", { class: "row" },
        el("button", { class: "btn small", type: "button", title: "The weights are an estimate from the file sizes. A measurement takes about a minute on a free GPU.", disabled: START.probeAsked || null, onclick: measureWeights },
          ...(START.probeAsked ? [spinEl(), "Measuring the weights…"] : ["Measure the weights"]))) : "",
      p.probe === "running" || p.probe === "waiting" ? el("div", { class: "row" }, busyEl(p.probe === "running" ? "Measuring the weights…" : "Waiting for a free GPU…")) : "",
      p.weights_source === "estimate" && p.probe && p.probe.startsWith("failed") && !p.probe.startsWith("failed: does not fit") ? el("div", { class: "row" },
        el("button", { class: "btn small", type: "button", title: `The last measurement ${p.probe}.`, disabled: START.probeAsked || null, onclick: measureWeights }, "Measure the weights again")) : "",
      startBar(true));
  }
  const meta = m ? `${m.name.split("/").pop()} on ${s.gpus.length} GPU${s.gpus.length > 1 ? "s" : ""}` : "";
  const sec = sectionEl("wyg", "What you get", inner, { collapsible: false, meta, actions: recalcLabel() });
  box.replaceChildren(sec);
  showRecalc();
}

/* ---------- Advanced ---------- */
function renderAdvanced() {
  const s = S(), d = details();
  const set = (k, v, live) => { setValue(k, v); if (!live) renderStart(); };
  const main = [];
  const setup = guidedSetupSection();
  if (setup) main.push(setup);
  for (const [gid, title, shut] of GROUPS) {
    const fields = FIELDS.filter((f) => f.g === gid);
    const grid = el("div", { class: "fields" }, ...fields.map((f) => {
      const [ctl, note, opts = {}] = f.render(s, d, set);
      const tag = fieldTag(f.id);
      if (tag && opts.na) { tag.style.visibility = "hidden"; tag.setAttribute("aria-hidden", "true"); }
      return fieldEl(f, ctl, note, { ...opts, tag });
    }));
    const changed = fields.filter((f) => fieldChanged(f.id)).length;
    const n = fields.length;
    main.push(sectionEl(`adv-${gid}`, title, grid, { collapsed: shut, meta: changed ? `${changed} override${changed > 1 ? "s" : ""}` : `${n} setting${n > 1 ? "s" : ""}`, metaOver: !!changed }));
  }
  return main;
}
/* Whether a field's value differs from the base (Guided's or the model's defaults). */
function fieldChanged(id) {
  if (id === "sampling") return SAMPLING_KEYS.some((k) => k in START.over);
  if (id === "thinking") return "thinking" in START.over || "reasoning_effort" in START.over;
  if (id === "loop_passes") return "loop_passes" in START.over;
  return id in START.over;
}

/* ---------- Guided: the sentence ---------- */
/* The sentence has one fixed frame with five slots; each slot takes one kind of phrase, made from the settings by
   that slot's rule only, so every combination reads as a sentence (the grammar of the design, panel-design
   src/grammar.js). A value set in Advanced that no choice gives shows as itself, in amber. */
const SENTENCE_FRAME = ["Serve ", "model", " on ", "gpus", " for ", "use", ", tuned for ", "priority", ", and let it ", "think", "."];
const SLOTS = ["model", "gpus", "use", "priority", "think"];
const SLOT_TITLES = { model: "Model", gpus: "GPUs", use: "What it is for", priority: "Speed or exactness", think: "Thinking" };
const SLOT_KEYS = {
  gpus: ["gpus", "expert_offload"], use: ["max_num_seqs", "max_model_len", "prefill_budget", "max_tokens_default", "draft_model"],
  priority: ["kv_cache_dtype", "dense_q8", "gguf_int8"], think: ["thinking", "reasoning_effort", "thinking_budget"],
};
const USE_PHRASE = { chat: "one person chatting", agents: "several agents or people", docs: "long documents", jobs: "many short jobs" };
const PRIORITY_PHRASE = { fast: "speed", balanced: "a balance of speed and exactness", exact: "exactness" };
const EFFORT_PHRASE = {
  none: "answer with almost no thinking", minimal: "think very briefly first", low: "think briefly first",
  medium: "think a moderate amount first", high: "think before it answers", xhigh: "think hard before it answers", max: "think as long as it needs",
};
const NORMAL_BUDGET = 16384;
const USES = {
  chat: { get: "The fastest reply for one conversation at a time.", trade: "A third request waits until one of the two running ends." },
  agents: { get: "The most work per minute across many conversations.", trade: "Each reply comes slower than it would alone." },
  docs: { get: "Long prompts load faster, and each conversation can use the model's full context.", trade: "Fewer conversations at once, and a little less memory for them." },
  jobs: { get: "The most requests at once, for batches of short tasks.", trade: "Each request stops at 32,768 tokens, and a reply at 8,192 unless the request sets its own limit." },
};
const PRIORITIES = {
  fast: { get: "Faster replies, and more memory for conversations on some models." },
  balanced: { get: "Fast replies with answers almost the same as the exact ones." },
  exact: { get: "The exact answers of the model." },
};
const THINKS = {
  quick: { get: "Replies start sooner and use fewer tokens.", trade: "Hard questions get weaker answers." },
  normal: { get: "The model thinks before it answers, as its makers intend.", trade: "A budget of 16,384 thinking tokens stops thinking that never ends." },
  deep: { get: "Better answers to hard questions.", trade: "Replies take longer and use more tokens; thinking has no limit." },
};
function priorityTrade(key) {
  const d = details();
  if (key === "exact") return "The KV cache takes twice the memory, so conversations get about half the room.";
  if (key === "balanced") return "The KV cache is stored in 8 bits: twice the room, with a very small effect on answers.";
  return d.weights === "gguf" ? "Answers differ slightly: activations are rounded to 8 bits, as llama.cpp does."
    : "Answers differ slightly from the exact weights, as with a GGUF Q8_0 file.";
}
function listJoin(items) { return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`; }
const SHORT_WEIGHTS = { nvfp4: "NVFP4", modelopt: "NVFP4", mxfp4: "MXFP4", bf16: "BF16", fp16: "FP16", fp8: "FP8" };
function modelPhrase(m) {
  if (!m) return "a model";
  const base = m.name.split("/").pop(), d = m.details || {};
  const g = d.weights === "gguf" && base.match(/^(.*?)-GGUF-(.+)$/);
  if (g) return `${g[1]} (GGUF ${g[2]})`;
  return SHORT_WEIGHTS[d.weights] ? `${base} (${SHORT_WEIGHTS[d.weights]})` : base;
}
function slotRows(slot) { return (START.guided && START.guided.slots[slot]) || []; }
/* The Guided choice of a slot that the settings match (the profile's own first), or null: a value from Advanced. */
function matchChoice(slot, s) {
  const rows = slotRows(slot).filter((r) => r.derived);
  rows.sort((a, b) => (a.key === START.profile[slot] ? -1 : b.key === START.profile[slot] ? 1 : 0));
  const hit = rows.find((r) => SLOT_KEYS[slot].every((k) => same(r.derived[k], s[k])));
  return hit ? hit.key : null;
}
const PHRASE = {
  model: () => modelPhrase(curModel()),
  gpus: (s) => {
    const ids = s.gpus, n = ids.length, total = ((START.inv && START.inv.gpus) || []).length;
    if (n === total && n > 1) return `all ${n} GPUs`;
    if (same(ids, firstGpus(n))) return n === 1 ? "1 GPU" : `${n} GPUs`;
    return n === 1 ? `GPU ${ids[0]}` : `GPUs ${listJoin(ids)}`;
  },
  use: (s) => {
    const k = matchChoice("use", s);
    if (k) return USE_PHRASE[k];
    const mine = START.guided ? START.guided.derived : {};
    const len = s.max_model_len && !same(s.max_model_len, mine.max_model_len) ? ` of up to ${fmt.short(s.max_model_len)} tokens` : "";
    const n = streamsOf(s);
    return n === 1 ? `one conversation${len} at a time` : `${n} conversations${len} at once`;
  },
  priority: (s) => { const k = matchChoice("priority", s); return k ? PRIORITY_PHRASE[k] : "your own mix of speed and exactness"; },
  think: (s) => {
    const d = details(), mode = thinkingMode(), e = d.efforts || {}, values = e.values || [];
    if (mode === "switch" && s.thinking === false) return "answer right away";
    const level = mode === "effort" ? s.reasoning_effort || e.default || "high" : "high";
    if (["none", "minimal", "low", "medium"].includes(level)) return EFFORT_PHRASE[level];
    if (s.thinking_budget && s.thinking_budget !== NORMAL_BUDGET) return `think up to ${fmt.int(s.thinking_budget)} tokens before it answers`;
    const top = mode !== "effort" || level === values[values.length - 1];
    if (!s.thinking_budget && top) return EFFORT_PHRASE.max;
    if (s.thinking_budget === NORMAL_BUDGET && (mode !== "effort" || level === e.default)) return EFFORT_PHRASE.high;
    return EFFORT_PHRASE[level] || EFFORT_PHRASE.high;
  },
};
const QUICK_PHRASE = { switch: "answer right away", effort: "think briefly first", always: "think before it answers" };
function sentenceParts(s) {
  const out = {};
  if (!guidedFresh() && START.profile) {
    const p = START.profile;
    const think = p.think === "quick" ? QUICK_PHRASE[thinkingMode()] : p.think === "deep" ? EFFORT_PHRASE.max : EFFORT_PHRASE.high;
    return { model: { text: PHRASE.model(s), custom: false }, gpus: { text: PHRASE.gpus(s), custom: false },
      use: { text: USE_PHRASE[p.use], custom: false }, priority: { text: PRIORITY_PHRASE[p.priority], custom: false }, think: { text: think, custom: false } };
  }
  for (const slot of SLOTS) {
    const custom = slot === "model" ? false : slot === "gpus" ? !same(s.gpus, START.guided ? START.guided.derived.gpus : s.gpus) : !matchChoice(slot, s);
    out[slot] = { text: PHRASE[slot](s), custom };
  }
  return out;
}
function choicePhrase(slot, key) {
  if (slot === "use") return USE_PHRASE[key];
  if (slot === "priority") return PRIORITY_PHRASE[key];
  const row = slotRows(slot).find((r) => r.key === key);
  return row && row.derived ? PHRASE[slot]({ ...S(), ...row.derived }) : String(key);
}

/* ---------- Guided: the profile and its settings ---------- */
function defaultProfile(m) { return { model: m.path, gpus: null, use: "agents", priority: "balanced", think: "normal" }; }
/* A profile that comes close to settings saved without one (an earlier version of the panel). */
function profileFromSettings(s, m) {
  return { model: m.path, gpus: (s.gpus || []).length || null, use: streamsOf(s) >= 16 ? "jobs" : streamsOf(s) <= 2 ? "chat" : "agents",
    priority: s.kv_cache_dtype === "fp16" ? "exact" : s.dense_q8 || s.gguf_int8 ? "fast" : "balanced",
    think: s.thinking === false ? "quick" : s.thinking_budget === NORMAL_BUDGET ? "normal" : "deep" };
}
let guidedSeq = 0, guidedAbort = null;
/* Whether the Guided choices on the page belong to the profile that is chosen now (else they are being
   recalculated: the page shows the user's choice at once and the numbers of the earlier profile dimmed). */
function guidedFresh() {
  const g = START.guided;
  return !!g && !!START.profile && SLOTS.every((k) => k === "gpus" ? g.profile.gpus === START.profile.gpus : g.profile[k] === START.profile[k])
    && same(g.profile.lora || [], pickedAdapters(S()));
}
async function loadGuided() {
  const m = curModel() || targets().find((x) => x.path === (START.profile && START.profile.model));
  if (!m || !m.ok || !START.profile) { START.guided = null; return; }
  const seq = ++guidedSeq;
  if (guidedAbort) guidedAbort.abort();
  guidedAbort = new AbortController();
  START.guidedError = null;
  let g;
  try { g = await api("/api/guided", { body: { profile: { ...START.profile, model: m.path, lora: pickedAdapters({ ...S(), model: m.path }) } }, signal: guidedAbort.signal }); }
  catch (e) { if (e.name !== "AbortError" && seq === guidedSeq) START.guidedError = e.message; return; }
  if (seq !== guidedSeq) return;
  START.guidedError = null;
  START.guided = g;
  START.profile = { ...g.profile };
  START.base = { ...modelDefaults(m), ...g.derived };
  for (const [k, v] of Object.entries(START.over)) if (same(v, START.base[k])) delete START.over[k];
  if (START.over.gpus && !(details().gpu_counts || []).includes(START.over.gpus.length)) delete START.over.gpus;
  if (START.over.kv_cache_dtype && !(details().kv_dtypes || ["int8", "fp16"]).includes(START.over.kv_cache_dtype)) delete START.over.kv_cache_dtype;
}
/* A Guided choice: the page shows it in the same frame (with the settings that the earlier answer gave for it), then
   asks for the new choices in the background; a newer choice replaces an older request. */
function setProfile(patch) {
  const slot = Object.keys(patch)[0];
  Object.assign(START.profile, patch);
  const row = slotRows(slot).find((r) => r.key === patch[slot]);
  const m = curModel();
  if (row && row.derived && m) START.base = { ...modelDefaults(m), ...row.derived };
  renderStart();
  schedulePlan();
  loadGuided().then(() => { if (guidedFresh()) { renderStart(); schedulePlan(); } });
}
/* A choice that the model's checks or the plan refuse stays chosen, with the reason, and Start stays blocked. */
function pickChoice(slot, key, blocked) {
  START.blockedPick = blocked && !slotRows(slot).some((r) => r.key === key && r.derived) ? { slot, key, reason: blocked } : null;
  clearSlot(slot);
  setProfile({ [slot]: key });
}
function clearSlot(slot) { for (const k of SLOT_KEYS[slot] || []) delete START.over[k]; }
/* The Guided profile for a new model m: the choices of the profile before, with its GPU count only when m runs on
   that count (details.gpu_counts), else none, so that Guided takes the model's own count. */
function profileForModel(profile, m) {
  const counts = (m.details || {}).gpu_counts || [];
  const next = { ...(profile || defaultProfile(m)), model: m.path };
  if (next.gpus && counts.length && !counts.includes(next.gpus)) next.gpus = null;
  return next;
}
function guidedModelChanged() {
  const m = curModel();
  if (!m) return;
  START.profile = profileForModel(START.profile, m);
  START.blockedPick = null;
  renderStart();
  loadGuided().then(() => { if (guidedFresh()) { renderStart(); schedulePlan(); } });
}
function restoreGuided(saved, m) {
  START.base = modelDefaults(m);
  if (saved && saved.profile && saved.profile.model === m.path) {
    START.profile = { ...saved.profile };
    START.over = { ...(saved.over || {}) };
    delete START.over.api_key;
    return true;
  }
  return false;
}
function guidedState() {
  const over = { ...START.over };
  delete over.api_key;
  return { profile: START.profile, over };
}

/* ---------- Guided: the page ---------- */
const SET_LABELS = { reasoning_effort: "Reasoning effort", thinking: "Thinking by default", draft_model: "Drafter", max_num_seqs: "Concurrent streams",
  max_model_len: "Maximum context per request", prefill_budget: "Prompt tokens per step", max_tokens_default: "Default reply limit", kv_cache_dtype: "KV cache format",
  dense_q8: "Dense weights in 8-bit blocks", gguf_int8: "GGUF products with 8-bit activations", thinking_budget: "Thinking budget", gpus: "GPUs",
  expert_offload: "Experts in host memory" };
function valueText(id, s) {
  const d = details(), v = s[id];
  switch (id) {
    case "gpus": return v.length === 1 ? `GPU ${v[0]}` : `GPUs ${v.join(", ")}`;
    case "max_model_len": return v ? fmt.int(v) : `model limit (${fmt.int(d.max_context)})`;
    case "max_num_seqs": return v ? String(v) : `automatic (${streamsOf(s)})`;
    case "prefill_budget": return fmt.int(v);
    case "max_tokens_default": return v ? fmt.int(v) : "no limit";
    case "draft_model": { if (!v) return "none"; if (v === "mtp") return d.mtp_name || "MTP layer"; const dr = drafters().find((x) => x.path === v); return drafterLabel(dr && dr.details); }
    case "kv_cache_dtype": { const k = loraKv(s, d) || v; return KV_LABELS[k] || String(k).toUpperCase(); }
    case "dense_q8": return d.weights === "gguf" ? null : v ? "on" : "off";
    case "gguf_int8": return d.weights === "gguf" ? (v ? "on" : "off") : null;
    case "thinking": return thinkingMode() === "switch" ? (v ? "on" : "off") : null;
    case "reasoning_effort": return thinkingMode() === "effort" ? v || `${(d.efforts || {}).default || "default"} (default)` : null;
    case "thinking_budget": return v ? fmt.int(v) : "no limit";
    case "expert_offload": return v > 0 ? `${Math.round(v * 100)} %` : "none";
    case "lora_memory": return v === null || v === undefined ? (pickedAdapters(s).length ? "room for every adapter" : "none") : `${Math.round(v * 1024)} MiB`;
    case "lora_modules": return (v || []).length ? v.map((p) => { const a = (START.models || []).find((m) => m.path === p); return a ? a.details.name : p.split("/").pop(); }).join(", ") : "none";
    default: return v === null || v === undefined ? "default" : String(v);
  }
}
function setsOf(slot, s) { return (SLOT_KEYS[slot] || []).map((k) => [SET_LABELS[k], valueText(k, s)]).filter(([, v]) => v !== null); }

function blankEl(slot, part, opts = {}) {
  if (opts.off) return el("span", { class: "blank off", "aria-disabled": "true" }, part.text);
  if (opts.wait) return el("span", { class: "blank wait", "aria-disabled": "true", "data-key": `blank-${slot}` }, part.text, el("span", { class: "caret", "aria-hidden": "true" }, "▾"));
  const toggle = () => {
    if (opts.jump) { START.open = slot; go("start/guided"); return; }
    START.open = START.open === slot ? null : slot;
    renderStart();
  };
  return el("span", { role: "button", tabindex: "0", "data-key": `blank-${slot}`, class: "blank" + (part.custom ? " custom" : ""), "aria-expanded": opts.jump ? null : String(START.open === slot),
    title: part.custom ? `A value from Advanced. Choose an option in ${GUIDED} to replace it.` : null,
    onclick: toggle, onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } } }, part.text, opts.jump ? "" : el("span", { class: "caret", "aria-hidden": "true" }, "▾"));
}
function sentenceEl(compact, opts = {}) {
  const parts = sentenceParts(S());
  return el("p", { class: "sentence" + (compact ? " compact" : "") }, ...SENTENCE_FRAME.map((x) => (parts[x] ? blankEl(x, parts[x], opts) : x)));
}
function greySentence() {
  const n = ((START.inv && START.inv.gpus) || []).length;
  const off = (t) => blankEl("x", { text: t }, { off: true });
  return el("p", { class: "sentence" }, "Serve ", off("a model (none installed yet)"), " on ", off(n > 1 ? `all ${n} GPUs` : "1 GPU"), " for ", off(USE_PHRASE.agents),
    ", tuned for ", off(PRIORITY_PHRASE.balanced), ", and let it ", off(EFFORT_PHRASE.high), ".");
}
function optEl(on, title, get, trade, sets, onPick, blocked, extra) {
  return el("button", { type: "button", class: "opt" + (blocked ? " blocked" : ""), role: "radio", "aria-checked": String(on), "data-key": `opt-${cap(title)}`, onclick: () => { if (!on) onPick(); } },
    el("span", { class: "dot" }),
    el("span", { class: "opt-body" },
      el("span", { class: "ot" }, el("span", { class: "on" }, cap(title)), get ? el("span", { class: "og" }, get) : "", extra || ""),
      blocked ? el("span", { class: "why" }, `Not offered: ${blocked}.`) : trade ? el("span", { class: "otr" }, el("b", {}, "Trade-off: "), trade) : "",
      blocked || !sets || !sets.length ? "" : el("span", { class: "sets" }, "Sets: ", ...sets.map(([k, v], i) => el("span", {}, `${k} `, el("b", {}, v), i < sets.length - 1 ? "," : "")))));
}
function trayEl(slot) {
  const s = S(), list = el("div", { class: "tray", role: "radiogroup", "aria-label": SLOT_TITLES[slot] });
  let common = [];
  if (slot === "model") {
    for (const m of targets()) {
      const rows = (START.countPlans[m.path] || {}).rows;
      const pips = rows ? fitPips(rows) : busyEl("Planning…");
      const d = m.details || {};
      const facts = `${fmt.gb(m.size)}, ${d.moe ? "mixture of experts" : "dense"}, ${mediaWords(d)}, up to ${fmt.short(d.max_context)} tokens.`;
      list.append(optEl(m.path === s.model, modelPhrase(m), m.ok ? facts : null, null, null,
        () => { setModel(m.path); }, m.ok ? null : (m.reasons[0] || "cannot serve"), m.ok ? pips : ""));
    }
  } else if (slot === "gpus") {
    const total = ((START.inv && START.inv.gpus) || []).length;
    for (const r of slotRows("gpus")) {
      const n = r.key, host = r.derived && r.derived.expert_offload > 0 ? `, with ${Math.round(r.derived.expert_offload * 100)} % of the experts in host memory` : "";
      const get = r.blocked ? null : `${fmt.short(r.plan.kv_tokens)} tokens of conversation memory${host}.`;
      const trade = n < total ? `Leaves ${total - n} GPU${total - n > 1 ? "s" : ""} free for other work; less room and slower replies.` : "No GPU is left for other work.";
      const title = r.derived ? PHRASE.gpus({ gpus: r.derived.gpus }) : n === 1 ? "1 GPU" : `${n} GPUs`;
      list.append(optEl(!("gpus" in START.over) && START.profile.gpus === n, title, get, trade, null, () => pickChoice("gpus", n, r.blocked), r.blocked));
    }
  } else {
    const rows = slotRows(slot), match = guidedFresh() && !START.blockedPick ? matchChoice(slot, s) : START.profile[slot];
    const offered = rows.filter((r) => !r.blocked).map((r) => setsOf(slot, { ...s, ...r.derived }));
    if (offered.length > 1) common = offered[0].filter(([k, v]) => offered.every((o) => o.some(([k2, v2]) => k2 === k && v2 === v)));
    for (const r of rows) {
      const x = r.derived ? { ...s, ...r.derived } : s;
      const get = slot === "use" ? USES[r.key].get : slot === "priority" ? PRIORITIES[r.key].get : THINKS[r.key].get;
      const trade = slot === "use" ? USES[r.key].trade : slot === "priority" ? priorityTrade(r.key)
        : r.key === "quick" && thinkingMode() === "effort" ? "Hard questions get weaker answers; the model still thinks a little." : THINKS[r.key].trade;
      const sets = setsOf(slot, x).filter(([k, v]) => !common.some(([k2, v2]) => k2 === k && v2 === v));
      list.append(optEl(match === r.key, choicePhrase(slot, r.key), get, trade, sets, () => pickChoice(slot, r.key, r.blocked), r.blocked));
    }
  }
  const meta = common.length ? `Every choice here also sets: ${common.map(([k, v]) => `${k} ${v}`).join(", ")}.` : "";
  return sectionEl("tray", SLOT_TITLES[slot], list, { collapsible: false, meta, actions: el("span", { class: "row" }, recalcLabel(),
    el("button", { class: "btn small quiet", type: "button", onclick: () => { START.open = null; renderStart(); } }, "Close")) });
}
function overridesNote() {
  const ids = Object.keys(START.over).filter((k) => !["api_key", "model"].includes(k));
  if (!ids.length) return null;
  const s = S();
  return el("div", { class: "msg warn" }, el("span", {}, el("b", {}, `${ids.length} setting${ids.length > 1 ? "s" : ""} from Advanced: `),
    ids.map((k) => `${SET_LABELS[k] || fieldLabelOf(k)} ${valueText(k, s) ?? s[k]}`).join(", "), ". They win over the choices below."),
    el("button", { class: "btn small", type: "button", onclick: () => { const keep = START.over.api_key; START.over = keep ? { api_key: keep } : {}; renderStart(); schedulePlan(); } }, "Use the choices instead"));
}
function fieldLabelOf(key) {
  const f = FIELDS.find((x) => x.id === key);
  if (f) return f.label;
  if (SAMPLING_KEYS.includes(key)) return SAMPLING_ROWS.find((r) => r[0] === key)[1];
  return { loop_adapter: "Loop adapter", host: "Listen on", served_model_name: "Served model name", mtp_experts: "Experts of the MTP layer" }[key] || key.replace(/_/g, " ");
}
/* Before the first Guided choices of the model arrive: the sentence of the chosen profile in the same place and size,
   its parts not yet selectable, so the page does not move when the choices arrive. */
function guidedPending() {
  if (!START.profile) return [el("section", { class: "section" }, el("div", { class: "section-body pad-top" }, el("p", { class: "muted flat" }, busyEl("Reading the choices…"))))];
  return [el("section", { class: "section" }, el("div", { class: "section-body pad-top" }, sentenceEl(false, { wait: true }),
    el("p", { class: "sentence-hint" }, START.guidedError ? "The choices cannot be read. The side panel says why." : busyEl("Reading the choices of this model…"))))];
}
function guidedView() {
  if (!START.guided) return guidedPending();
  const main = [];
  const note = overridesNote();
  if (note) main.push(note);
  main.push(el("section", { class: "section" }, el("div", { class: "section-body pad-top" }, sentenceEl(false))));
  if (START.open && SLOTS.includes(START.open)) main.push(trayEl(START.open));
  return main;
}

/* ---------- Guided in Advanced: the setup on top and the tags of the fields ---------- */
function profileLine() {
  const p = START.profile, base = START.base;
  const host = base.expert_offload > 0 ? `, with ${Math.round(base.expert_offload * 100)} % of the experts in host memory` : "";
  return `${modelPhrase(curModel())} on ${PHRASE.gpus(base)}${host}. ${cap(USE_PHRASE[p.use])}, ${streamsOf(base)} at once. Tuned for ${PRIORITY_PHRASE[p.priority]}. ${cap(PHRASE.think(base))}.`;
}
/* The top of Advanced: the Guided profile in one plain line, with the link back to Guided, and the overrides. Before
   the model's first Guided choices arrive, the same box with the profile's words, so the page does not move. */
function guidedSetupSection() {
  if (!START.guided && !START.profile) return null;
  const s = S(), base = START.base, wait = !START.guided;
  const ids = Object.keys(START.over).filter((k) => !["api_key", "model"].includes(k));
  const p = START.profile;
  const line = wait ? `${modelPhrase(curModel())} on ${PHRASE.gpus(base)}. ${cap(USE_PHRASE[p.use])}. Tuned for ${PRIORITY_PHRASE[p.priority]}. Reading the choices of this model…` : profileLine();
  return el("section", { class: "section" }, el("div", { class: "section-body stack profile-box" },
    el("div", {}, el("h2", { class: "box-title" }, `Your ${GUIDED} profile`), el("div", { class: "ink2" + (wait ? " muted" : "") }, line, " ",
      el("button", { class: "btn link", type: "button", disabled: wait || null, onclick: () => { START.open = null; go("start/guided"); } }, `Change it in ${GUIDED}`))),
    el("div", {}, el("h2", { class: "box-title" }, `Overrides (${ids.length})`), ids.length
      ? el("div", { class: "row overrides" }, ...ids.map((k) => el("span", { class: "chip-over" }, `${SET_LABELS[k] || fieldLabelOf(k)}: ${valueText(k, s) ?? s[k]} (${GUIDED}: ${wait ? "…" : valueText(k, base) ?? base[k]})`,
        el("button", { type: "button", "aria-label": `Remove the override of ${SET_LABELS[k] || fieldLabelOf(k)}`, onclick: () => { delete START.over[k]; renderStart(); schedulePlan(); } }, "×"))))
      : el("div", { class: "small muted overrides" }, "None"))));
}
const FIELD_KEYS = { thinking: ["thinking", "reasoning_effort"] };
/* The tag of a field that a Guided slot sets: "Change it in Guided", or the override with Remove. Before the model's
   first Guided choices arrive, the same tag in its place, disabled. */
function fieldTag(fid) {
  if (!START.guided && !START.profile) return null;
  const keys = FIELD_KEYS[fid] || [fid];
  const slot = Object.keys(SLOT_KEYS).find((x) => keys.some((k) => SLOT_KEYS[x].includes(k)));
  if (!slot) return null;
  const wait = !START.guided;
  const over = keys.filter((k) => k in START.over);
  if (over.length) {
    const k = over[0];
    return el("span", { class: "tag-over" }, `Override (${GUIDED}: ${wait ? "…" : valueText(k, START.base) ?? START.base[k]})`,
      el("button", { type: "button", onclick: () => { for (const x of keys) delete START.over[x]; renderStart(); schedulePlan(); } }, "Remove"));
  }
  return el("button", { type: "button", class: "tag", disabled: wait || null, title: wait ? "Reading the choices of this model…" : `Set by ${GUIDED}: ${sentenceParts(S())[slot].text}`,
    onclick: () => { START.open = slot; go("start/guided"); } }, GUIDED);
}

/* ---------- the page ---------- */
function notReady() {
  const pick = START.catalogEntries.find((e) => e.first);
  const tab = pick ? pick.tab : "";
  const running = pick && START.downloads.find((x) => x.repo === pick.repo && x.gguf && x.gguf.variant === pick.variant && ["queued", "running"].includes(x.state));
  const first = pick ? el("div", { class: "small ink2 first-pick" }, "A good first model: ", el("b", {}, `${pick.model}, ${pick.label}`), `, ${fmt.gb(pick.size)}; ${pick.needs}. `,
    running ? el("span", { class: "muted" }, `Downloading: ${running.total ? fmt.gb(running.done) + " of " + fmt.gb(running.total) : "starting"}…`)
      : el("button", { class: "btn small", type: "button", onclick: async (e) => {
        e.currentTarget.disabled = true;
        try { await api("/api/downloads", { body: { repo: pick.repo, variant: pick.variant, mtp: true } }); START.downloads = await api("/api/downloads"); } catch (err) { START.startError = err.message; }
        renderStart();
      } }, `Download (${fmt.gb(pick.size)})`)) : "";
  return el("section", { class: "section" }, el("div", { class: "empty" },
    el("h2", {}, "Start needs a model first"),
    el("p", {}, "There is no model on this machine that seventy can serve, so there is nothing to start. Download a model, or add one that you already have. This page works as soon as one is installed."),
    el("div", { class: "row" }, el("a", { class: "btn primary", href: `#models/recommended/${tab}` }, "Get a recommended model"), el("a", { class: "btn", href: "#models/find" }, "Find and import")),
    first, START.startError ? el("div", { class: "small bad-ink" }, START.startError) : ""));
}
function renderStart() {
  const page = $("page-start");
  if (!START.loaded) { page.replaceChildren(pageHead("Start the engine", "Reading the models and the GPUs…")); return; }
  const focusKey = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.key : null;
  const ready = targets().some((m) => m.ok);
  setNoModel(!ready);
  const mode = START.mode;
  const modes = segEl([["guided", GUIDED], ["advanced", "Advanced"]], mode, (k) => go(`start/${k}`), "Mode");
  const sub = "";
  const empty = [notReady(), el("section", { class: "section dim" }, el("div", { class: "section-body pad-top" }, greySentence(), el("p", { class: "sentence-hint" }, "The choices open once a model is installed.")))];
  const main = el("div", { class: "col-main" + (mode === "advanced" && ready ? " stack tight" : "") }, ...(!ready ? (mode === "guided" ? empty : [notReady()]) : mode === "guided" ? guidedView() : renderAdvanced()));
  const READ_WHAT = { downloads: "the downloads", catalog: "the catalog (first model, loop adapters)", plans: "the plans of each GPU count" };
  const errors = Object.entries(START.readErrors).map(([what, err]) => el("div", { class: "msg bad", "data-read-error": what }, el("span", {}, `The panel cannot read ${READ_WHAT[what] || what}: ${err}`)));
  page.replaceChildren(pageHead("Start the engine", sub, modes), ...errors, el("div", { class: "layout-start" }, main, el("div", { class: "col-side", id: "start-side" })));
  renderSide();
  if (focusKey) { const again = page.querySelector(`[data-key="${CSS.escape(focusKey)}"]`); if (again) again.focus({ preventScroll: true }); }
}

/* The page shows as soon as the models and the GPUs are known; the Guided choices (/api/guided) and then the rows of
   each GPU count of every model (/api/models/plans: the model choices' fit marks) fill in when they arrive, in the
   places that wait for them. The rows come after the choices, so that they do not share the panel's CPU time. A newer
   load replaces the rows of an older one. */
let countPlansSeq = 0;
async function loadStart() {
  try {
    const failed = (what, empty) => (e) => { START.readErrors[what] = e.message; return empty; };
    const read = (what, p) => p.then((v) => { delete START.readErrors[what]; return v; });
    const [inv, models, downloads] = await Promise.all([api("/api/inventory"), api("/api/models"), read("downloads", api("/api/downloads")).catch(failed("downloads", START.downloads || []))]);
    const catalog = await read("catalog", api("/api/catalog?rows=0")).catch(failed("catalog", { entries: [] }));
    Object.assign(START, { inv, models, downloads, catalogEntries: catalog.entries, adapters: catalog.entries.filter((r) => r.adapter), loaded: true });
  } catch (e) { $("page-start").replaceChildren(pageHead("Start the engine"), el("div", { class: "msg bad" }, e.message)); return; }
  if (!START.base || startPick || !targets().some((m) => m.path === S().model)) restoreSaved();
  const ok = targets().filter((m) => m.ok).map((m) => m.path);
  const seq = ++countPlansSeq;
  renderStart();
  await loadGuided();
  renderStart();
  schedulePlan();
  if (!ok.length) { START.countPlans = {}; return; }
  await api("/api/models/plans", { body: { paths: ok } })
    .then((v) => { if (seq !== countPlansSeq) return; START.countPlans = v; delete START.readErrors.plans; renderStart(); })
    .catch((e) => { if (seq !== countPlansSeq) return; START.readErrors.plans = e.message; renderStart(); });
}

PAGES.start = {
  show(args, changed) {
    if (args[0] === "guided" || args[0] === "advanced") { START.mode = args[0]; localStorage.setItem("seventy-start-mode", START.mode); }
    if (changed || !START.loaded) { renderStart(); loadStart(); } else renderStart();
  },
  tick() {
    if (START.loaded && !targets().some((m) => m.ok) && START.downloads.some((d) => ["queued", "running"].includes(d.state))) {
      api("/api/downloads").then((list) => { delete START.readErrors.downloads; const done = list.some((d) => d.state === "done" && START.downloads.some((o) => o.id === d.id && o.state !== "done")); START.downloads = list; if (done) loadStart(); else renderStart(); })
        .catch((e) => { START.readErrors.downloads = e.message; renderStart(); });
    }
    const btn = $("btn-start");
    const live = state && ["starting", "ready", "stopping"].includes(state.status.state);
    if (btn && !!btn.disabled !== !!(live || START.starting || !(START.plan && !START.plan.errors.length && START.plan.kv_tokens))) renderSide();
  },
};
