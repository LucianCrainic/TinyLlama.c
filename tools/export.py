"""
Exporter of the model files the C engine reads (.bin).

Input models (one of --checkpoint, --meta-llama, --hf, --hf-w8a8):
- a PyTorch training checkpoint (.pt) written for the model class in model.py
- original Llama weights (a Meta consolidated checkpoint directory)
- Hugging Face weights (a local snapshot directory)
- a compressed-tensors W8A8 snapshot (per-channel int8 weights), imported exactly

Output versions of the .bin file (--version):
- v0: legacy float32 file: 28-byte header of seven integers, then the weights and the rotary tables
- v2: Q8_0 file in groups of 64 with a 256-byte header of the model sizes only (no rope or norm metadata)
- v3: the default; 256-byte header carrying all model metadata, float32 payload,
  or Q8_0 groups of 64 with --int8
- v4: per-channel INT8 payload (--int8 --per-channel), written with the v3 header layout
"""

import argparse
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import ModelArgs, Transformer, precompute_freqs_cis

# -----------------------------------------------------------------------------
# common utilities


def serialize_fp32(file, tensor):
    """writes one fp32 tensor to file that is open in wb mode"""
    d = tensor.detach().cpu().view(-1).to(torch.float32).numpy()
    b = d.astype("<f4", copy=False).tobytes()
    file.write(b)


def serialize_int8(file, tensor):
    """writes one int8 tensor to file that is open in wb mode"""
    d = tensor.detach().cpu().view(-1).numpy().astype(np.int8)
    b = d.tobytes()
    file.write(b)


def quantize_q80(w, group_size):
    """
    takes a tensor and returns the Q8_0 quantized version
    i.e. symmetric quantization into int8, range [-127,127]
    """
    assert w.numel() % group_size == 0
    ori_shape = w.shape
    w = w.float()  # convert to float32
    w = w.reshape(-1, group_size)
    # find the max in each group
    wmax = torch.abs(w).max(dim=1).values
    # calculate the scaling factor such that float = quant * scale
    scale = wmax / 127.0
    # scale into range [-127, 127]
    quant = w / torch.where(scale > 0, scale, torch.ones_like(scale))[:, None]
    # round to nearest integer
    int8val = torch.round(quant).to(torch.int8)
    # dequantize by rescaling
    fp32val = (int8val.float() * scale[:, None]).view(-1)
    fp32valr = fp32val.reshape(-1, group_size)
    # calculate the max error in each group
    err = torch.abs(fp32valr - w).max(dim=1).values
    # find the max error across all groups
    maxerr = err.max().item()
    return int8val, scale, maxerr


def validate_model(model):
    p = model.params
    kv = p.n_kv_heads or p.n_heads
    if p.hidden_dim is None:
        p.hidden_dim = model.layers[0].feed_forward.w1.weight.shape[0]
    if min(p.dim, p.hidden_dim, p.n_layers, p.n_heads, kv, p.vocab_size, p.max_seq_len) <= 0:
        raise ValueError("architecture dimensions must be positive")
    if p.dim % p.n_heads or p.n_heads % kv or (p.dim // p.n_heads) % 2:
        raise ValueError("unsupported attention dimensions")
    if not np.isfinite(p.norm_eps) or p.norm_eps <= 0 or not np.isfinite(p.rope_theta) or p.rope_theta <= 1:
        raise ValueError("invalid normalization or RoPE metadata")
    expected = {"tok_embeddings.weight": (p.vocab_size, p.dim),
                "output.weight": (p.vocab_size, p.dim), "norm.weight": (p.dim,)}
    kd = p.dim // p.n_heads * kv
    shapes = {"attention_norm.weight": (p.dim,), "ffn_norm.weight": (p.dim,),
              "attention.wq.weight": (p.dim, p.dim), "attention.wk.weight": (kd, p.dim),
              "attention.wv.weight": (kd, p.dim), "attention.wo.weight": (p.dim, p.dim),
              "feed_forward.w1.weight": (p.hidden_dim, p.dim),
              "feed_forward.w2.weight": (p.dim, p.hidden_dim),
              "feed_forward.w3.weight": (p.hidden_dim, p.dim)}
    for i in range(p.n_layers):
        expected.update({f"layers.{i}.{k}": v for k, v in shapes.items()})
    state = model.state_dict()
    for key, shape in expected.items():
        if key not in state or tuple(state[key].shape) != shape:
            raise ValueError(f"invalid tensor {key}: expected {shape}")
        if not torch.isfinite(state[key]).all():
            raise ValueError(f"nonfinite tensor {key}")
    if p.tie_word_embeddings and not torch.equal(model.tok_embeddings.weight, model.output.weight):
        raise ValueError("tied embedding metadata disagrees with output weights")


def version3_header(model, precision, group_size, version=3):
    """The 256-byte v3 header; version 4 is the same header for per-channel INT8 (group_size 0: one scale per output
    channel of each matrix, the row of its embedding or classifier)."""
    p = model.params
    scaling = p.rope_scaling or {}
    kind = scaling.get("rope_type", scaling.get("type", "default"))
    if kind not in ("default", "llama3"):
        raise ValueError(f"unsupported RoPE type {kind}")
    factor = scaling.get("factor", 1.0)
    low, high = scaling.get("low_freq_factor", 1.0), scaling.get("high_freq_factor", 4.0)
    original = scaling.get("original_max_position_embeddings", 8192)
    if not all(np.isfinite(v) for v in (factor, low, high)) or factor < 1 or low <= 0 or high <= low or original <= 0:
        raise ValueError("invalid RoPE scaling parameters")
    for value in (p.bos_token_id, p.eos_token_id):
        if not 0 <= value < p.vocab_size:
            raise ValueError("invalid BOS/EOS metadata")
    for value in (p.eot_token_id, p.eom_token_id):
        if not -1 <= value < p.vocab_size:
            raise ValueError("invalid EOT/EOM metadata")
    header = bytearray(256)
    struct.pack_into("<9I", header, 0, 0x616b3432, version, p.dim, p.hidden_dim, p.n_layers,
                     p.n_heads, p.n_kv_heads or p.n_heads, p.vocab_size, p.max_seq_len)
    struct.pack_into("<3I2fI3f3I4i", header, 36, precision,
                     int(torch.equal(model.tok_embeddings.weight, model.output.weight)), group_size,
                     p.norm_eps, p.rope_theta, int(kind == "llama3"), factor, low, high,
                     original, p.max_seq_len, p.dim // p.n_heads,
                     p.bos_token_id, p.eos_token_id, p.eot_token_id, p.eom_token_id)
    name = p.model_name.encode("utf-8")
    if len(name) > 127:
        raise ValueError("model name must fit 127 UTF-8 bytes")
    header[100:100+len(name)] = name
    return header


# -----------------------------------------------------------------------------
# legacy


def legacy_export(model, filepath, version=0):
    """Float32 export: the legacy file (version 0) or the version 3 header with a float32 payload"""
    out_file = open(filepath, "wb")

    # first write out the header
    hidden_dim = model.layers[0].feed_forward.w1.weight.shape[0]
    p = model.params
    shared_classifier = torch.equal(model.tok_embeddings.weight, model.output.weight)
    # legacy format uses negative/positive vocab size as a shared classifier flag
    signed_vocab_size = p.vocab_size if shared_classifier else -p.vocab_size
    n_kv_heads = p.n_heads if p.n_kv_heads is None else p.n_kv_heads
    header = struct.pack(
        "iiiiiii",
        p.dim,
        hidden_dim,
        p.n_layers,
        p.n_heads,
        n_kv_heads,
        signed_vocab_size,
        p.max_seq_len,
    )
    out_file.write(version3_header(model, 0, 0) if version == 3 else header)

    # next write out the embedding weights
    serialize_fp32(out_file, model.tok_embeddings.weight)

    # now all the layers
    # attention weights
    for layer in model.layers:
        serialize_fp32(out_file, layer.attention_norm.weight)
    for layer in model.layers:
        serialize_fp32(out_file, layer.attention.wq.weight)
    for layer in model.layers:
        serialize_fp32(out_file, layer.attention.wk.weight)
    for layer in model.layers:
        serialize_fp32(out_file, layer.attention.wv.weight)
    for layer in model.layers:
        serialize_fp32(out_file, layer.attention.wo.weight)
    # ffn weights
    for layer in model.layers:
        serialize_fp32(out_file, layer.ffn_norm.weight)
    for layer in model.layers:
        serialize_fp32(out_file, layer.feed_forward.w1.weight)
    for layer in model.layers:
        serialize_fp32(out_file, layer.feed_forward.w2.weight)
    for layer in model.layers:
        serialize_fp32(out_file, layer.feed_forward.w3.weight)
    # final rmsnorm
    serialize_fp32(out_file, model.norm.weight)
    # freqs_cis
    if version == 0:
        cos, sin = precompute_freqs_cis(p.dim // p.n_heads, p.max_seq_len, p.rope_theta)
        serialize_fp32(out_file, cos)
        serialize_fp32(out_file, sin)

    # final classifier weights
    if not shared_classifier:
        serialize_fp32(out_file, model.output.weight)

    # write to binary file
    out_file.close()
    print(f"wrote {filepath}")


# -----------------------------------------------------------------------------
# new version


def version2_export(model, filepath, group_size=64, version=2):
    """
    Export the model weights in Q8_0 into .bin file to be read from C.
    version 4 is per-channel INT8: every matrix is quantized with one scale per output channel (row), i.e. Q8_0 with
    the group spanning the whole row, and the header stores group size 0.
    That is:
    - quantize all weights to symmetric int8, in range [-127, 127]
    - all other tensors (the rmsnorm params) are kept and exported in fp32
    - quantization is done in groups of group_size to reduce the effects of any outliers
    """
    per_channel = version == 4
    if not per_channel and (group_size <= 0 or group_size > 131071):
        raise ValueError("group size must be 1..131071")
    # let's first do some validation for this export type
    while not per_channel and model.params.dim % group_size != 0 or model.layers[0].feed_forward.w1.weight.shape[0] % group_size != 0:
        group_size //= 2
        print(f"BACKOFF: reducing group size to {group_size} to fit hidden_dim")
    weights = [
        model.tok_embeddings.weight,
        *[layer.attention.wq.weight for layer in model.layers],
        *[layer.attention.wk.weight for layer in model.layers],
        *[layer.attention.wv.weight for layer in model.layers],
        *[layer.attention.wo.weight for layer in model.layers],
        *[layer.feed_forward.w1.weight for layer in model.layers],
        *[layer.feed_forward.w2.weight for layer in model.layers],
        *[layer.feed_forward.w3.weight for layer in model.layers],
    ]
    shared_classifier = torch.equal(model.tok_embeddings.weight, model.output.weight)
    if not shared_classifier:
        weights.append(model.output.weight)
    for i, w in enumerate(weights):
        if w.numel() % 4:
            raise ValueError(f"weight {i} requires aligned FP32 scales (element count must be divisible by 4)")
        assert per_channel or (
            w.numel() % group_size == 0
        ), f"weight {i} has numel {w.numel()}, not a multiple of group_size {group_size}"

    # write
    out_file = open(filepath, "wb")
    # first write out the header. the header will be 256 bytes
    # 1) write magic, which will be uint32 of "ak42" in ASCII
    out_file.write(struct.pack("I", 0x616B3432))
    # 2) write version, which will be int
    out_file.write(struct.pack("i", version))
    # 3) write the params, which will be 7 ints
    p = model.params
    hidden_dim = model.layers[0].feed_forward.w1.weight.shape[0]
    n_kv_heads = p.n_heads if p.n_kv_heads is None else p.n_kv_heads
    header = struct.pack(
        "iiiiiii",
        p.dim,
        hidden_dim,
        p.n_layers,
        p.n_heads,
        n_kv_heads,
        p.vocab_size,
        p.max_seq_len,
    )
    out_file.write(header)
    # 4) write some other flags
    out_file.write(struct.pack("B", int(shared_classifier)))
    out_file.write(struct.pack("i", group_size))  # group size used for quantization
    pad = 256 - out_file.tell()  # pad rest with zeros; tell returns current pos
    assert pad >= 0
    out_file.write(b"\0" * pad)
    if version in (3, 4):
        out_file.seek(0)
        out_file.write(version3_header(model, 1, 0 if per_channel else group_size, version))
    # now that the header is done, let's write out the model

    # first let's write out all the params that we are keeping in fp32: the norms
    for layer in model.layers:  # attention norms
        serialize_fp32(out_file, layer.attention_norm.weight)
    for layer in model.layers:  # MLP norms
        serialize_fp32(out_file, layer.ffn_norm.weight)
    serialize_fp32(out_file, model.norm.weight)  # final pre-classifier norm

    # now let's write out all the params that we are quantizing to Q8_0
    # note we skip classifier weights, which are shared with the embedding
    ew = []
    for i, w in enumerate(weights):
        imported = getattr(w, "q8_import", None)  # (int8 values, one scale per row) of an imported W8A8 checkpoint
        if imported is not None and not per_channel:
            raise ValueError("an imported per-channel W8A8 checkpoint exports as per-channel INT8 only (--per-channel)")
        # quantize this weight, or keep the imported values and scales exactly
        q, s, err = (imported[0], imported[1], 0.0) if imported is not None else \
            quantize_q80(w, w.shape[1] if per_channel else group_size)
        # save the int8 weights to file
        serialize_int8(out_file, q)  # save the tensor in int8
        serialize_fp32(out_file, s)  # save scale factors
        # logging
        ew.append((err, w.shape))
        print(
            f"{i+1}/{len(weights)} {'imported' if imported is not None else 'quantized'} {tuple(w.shape)} to "
            f"{'per-channel INT8' if per_channel else 'Q8_0'} with max error {err}"
        )

    # print the highest error across all weights, should be very small, e.g. O(~0.001)
    ew.sort(reverse=True)
    print(f"max quantization group error across all weights: {ew[0][0]}")

    # write to binary file
    out_file.close()
    print(f"wrote {filepath}")


# -----------------------------------------------------------------------------
# Load / import functions


def load_checkpoint(checkpoint):

    # load the provided model checkpoint
    checkpoint_dict = torch.load(checkpoint, map_location="cpu")
    gptconf = ModelArgs(**checkpoint_dict["model_args"])
    model = Transformer(gptconf)
    state_dict = checkpoint_dict["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def load_meta_model(model_path):
    params_path = os.path.join(model_path, "params.json")
    with open(params_path) as f:
        params = json.load(f)
        print(params)

    model_paths = sorted(list(Path(model_path).glob("consolidated.*.pth")))
    if not model_paths:
        raise ValueError("no consolidated.*.pth checkpoints found")
    models = [torch.load(p, map_location="cpu", weights_only=True) for p in model_paths]

    def concat_weights(models):
        state_dict = {}
        for name in list(models[0]):
            tensors = [model[name] for model in models]
            if len(tensors) == 1 or len(tensors[0].shape) == 1:
                state_dict[name] = tensors[0]
                continue
            is_axis_1 = (
                name.startswith("tok_embeddings.")
                or name.endswith(".attention.wo.weight")
                or name.endswith(".feed_forward.w2.weight")
            )
            axis = 1 if is_axis_1 else 0
            state_dict[name] = torch.cat(tensors, dim=axis)
            for model in models:
                del model[name]
        return state_dict

    state_dict = concat_weights(models)
    del models

    # set ModelArgs
    config = ModelArgs()
    config.dim = params["dim"]
    config.n_layers = params["n_layers"]
    config.n_heads = params["n_heads"]
    config.n_kv_heads = params.get("n_kv_heads") or params["n_heads"]
    config.multiple_of = params["multiple_of"]
    config.norm_eps = params["norm_eps"]

    config.vocab_size = state_dict["tok_embeddings.weight"].shape[0]
    config.hidden_dim = state_dict["layers.0.feed_forward.w1.weight"].shape[0]
    config.rope_theta = params.get("rope_theta", 500000.0)
    config.rope_scaling = params.get("rope_scaling")
    if params.get("use_scaled_rope") and not config.rope_scaling:
        raise ValueError("Meta use_scaled_rope requires explicit rope_scaling metadata; use an HF config/export")
    config.max_seq_len = params.get("max_seq_len", params.get("max_position_embeddings", 8192))
    config.tie_word_embeddings = params.get("tie_word_embeddings", False)
    config.model_name = Path(model_path).name

    # create a new Transformer object and set weights
    with torch.device("meta"):
        model = Transformer(config)

    model.tok_embeddings.weight = nn.Parameter(state_dict["tok_embeddings.weight"])
    model.norm.weight = nn.Parameter(state_dict["norm.weight"])

    for layer in model.layers:
        i = layer.layer_id
        layer.attention_norm.weight = nn.Parameter(
            state_dict[f"layers.{i}.attention_norm.weight"]
        )
        layer.attention.wq.weight = nn.Parameter(
            state_dict[f"layers.{i}.attention.wq.weight"]
        )
        layer.attention.wk.weight = nn.Parameter(
            state_dict[f"layers.{i}.attention.wk.weight"]
        )
        layer.attention.wv.weight = nn.Parameter(
            state_dict[f"layers.{i}.attention.wv.weight"]
        )
        layer.attention.wo.weight = nn.Parameter(
            state_dict[f"layers.{i}.attention.wo.weight"]
        )
        layer.ffn_norm.weight = nn.Parameter(state_dict[f"layers.{i}.ffn_norm.weight"])
        layer.feed_forward.w1.weight = nn.Parameter(
            state_dict[f"layers.{i}.feed_forward.w1.weight"]
        )
        layer.feed_forward.w2.weight = nn.Parameter(
            state_dict[f"layers.{i}.feed_forward.w2.weight"]
        )
        layer.feed_forward.w3.weight = nn.Parameter(
            state_dict[f"layers.{i}.feed_forward.w3.weight"]
        )

    # final classifier
    model.output.weight = nn.Parameter(state_dict.get("output.weight", state_dict["tok_embeddings.weight"]))
    model.eval()
    return model


def load_hf_model(model_path):

    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError:
        print("Error: transformers package is required to load huggingface models")
        print("Please run `pip install transformers` to install it")
        return None

    if not Path(model_path).is_dir():
        raise ValueError("HF conversion requires a local snapshot directory")
    hc = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if getattr(hc, "quantization_config", None):
        raise ValueError("external quantization formats cannot be imported; provide original FP32/FP16/BF16 weights")
    check_hf_architecture(hc)
    hf_model = AutoModelForCausalLM.from_pretrained(model_path, config=hc, torch_dtype=torch.float32,
        local_files_only=True, attn_implementation="eager", trust_remote_code=False)
    return model_from_hf(hc, hf_model.state_dict(), model_path)


def check_hf_architecture(hc):
    if hc.model_type != "llama" or hc.hidden_act != "silu" or getattr(hc, "attention_bias", False) or getattr(hc, "mlp_bias", False):
        raise ValueError("only bias-free text-only Llama with SwiGLU is supported")
    if (getattr(hc, "head_dim", None) or hc.hidden_size // hc.num_attention_heads) != hc.hidden_size // hc.num_attention_heads:
        raise ValueError("independent head_dim is not supported")
    if getattr(hc, "partial_rotary_factor", 1.0) != 1.0:
        raise ValueError("partial rotary embeddings are not supported")


def load_hf_w8a8(model_path):
    """Imports a compressed-tensors W8A8 checkpoint (llm-compressor `int-quantized`: int8 weights with one scale per
    output channel, dynamic per-token symmetric int8 activations, e.g. RedHatAI's GPTQ/SmoothQuant exports) for a
    per-channel INT8 (version 4) export. The quantized linears keep their int8 values and scales exactly (the scales
    widened to FP32; an int8 -128, outside the engine's [-127, 127], becomes -127 and is counted); the tensors it leaves unquantized (embedding, norms, an ignored lm_head) load as FP32, and the
    export quantizes the embedding and classifier per channel like an RTN export. The engine quantizes activations per
    token at run time, which is the checkpoint's own activation scheme."""
    from transformers import AutoConfig
    from safetensors import safe_open

    if not Path(model_path).is_dir():
        raise ValueError("W8A8 import requires a local snapshot directory")
    hc = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    qc = getattr(hc, "quantization_config", None)
    qc = qc if isinstance(qc, dict) else (qc.to_dict() if qc is not None else None)
    if not qc or qc.get("quant_method") != "compressed-tensors" or qc.get("format") != "int-quantized":
        raise ValueError("--hf-w8a8 needs a compressed-tensors int-quantized checkpoint")
    groups = list(qc.get("config_groups", {}).values())
    want_w = dict(num_bits=8, type="int", symmetric=True, strategy="channel", dynamic=False)
    want_a = dict(num_bits=8, type="int", symmetric=True, strategy="token", dynamic=True)
    if len(groups) != 1 or groups[0].get("targets") != ["Linear"] or \
            any(groups[0]["weights"].get(k) != v for k, v in want_w.items()) or groups[0]["weights"].get("group_size") or \
            any((groups[0].get("input_activations") or {}).get(k) != v for k, v in want_a.items()) or \
            groups[0].get("output_activations") or qc.get("kv_cache_scheme"):
        raise ValueError("only int8 per-channel symmetric weights with dynamic per-token symmetric int8 activations "
                         "(and no KV cache or output quantization) can be imported")
    if set(qc.get("ignore") or []) - {"lm_head"}:
        raise ValueError("only lm_head may be left unquantized")
    check_hf_architecture(hc)
    tensors = {}
    for shard in sorted(Path(model_path).glob("*.safetensors")):
        with safe_open(str(shard), "pt") as f:
            for name in f.keys():
                tensors[name] = f.get_tensor(name)
    hf_dict, clamped = {}, [0, 0]  # int8 values of -128 set to -127, rows holding one
    for name, t in tensors.items():
        if name.endswith(".weight_scale"):
            continue
        scale = tensors.get(name[: -len(".weight")] + ".weight_scale") if name.endswith(".weight") else None
        if scale is None:
            if t.dtype == torch.int8:
                raise ValueError(f"int8 tensor {name} has no weight_scale")
            hf_dict[name] = t.float()
            continue
        if t.dtype != torch.int8 or tuple(scale.shape) != (t.shape[0], 1):
            raise ValueError(f"{name}: expected int8 values with one scale per row")
        # The engine's int8 range is [-127, 127] (its VNNI kernels negate weights); GPTQ exports may use -128
        # (llm-compressor's symmetric int8 range). Those values become -127: one quantum, counted and reported.
        low = t == -128
        if low.any():
            clamped[0] += int(low.sum())
            clamped[1] += int(low.any(1).sum())
            t = t.clamp(min=-127)
        s = scale.float().view(-1)
        w = t.float() * s[:, None]
        w.q8_import = (t, s)
        hf_dict[name] = w
    if clamped[0]:
        print(f"W8A8 import: {clamped[0]} int8 values of -128 in {clamped[1]} rows set to -127 (the engine's range)")
    return model_from_hf(hc, hf_dict, model_path)


def model_from_hf(hc, hf_dict, model_path):
    # convert LlamaConfig to ModelArgs
    config = ModelArgs()
    config.dim = hc.hidden_size
    config.n_layers = hc.num_hidden_layers
    config.n_heads = hc.num_attention_heads
    config.n_kv_heads = hc.num_key_value_heads
    config.vocab_size = hc.vocab_size
    config.hidden_dim = hc.intermediate_size
    config.norm_eps = hc.rms_norm_eps
    config.max_seq_len = hc.max_position_embeddings

    config.rope_theta = hc.rope_theta
    config.rope_scaling = hc.rope_scaling
    config.tie_word_embeddings = hc.tie_word_embeddings
    config.bos_token_id = hc.bos_token_id
    eos = hc.eos_token_id
    config.eos_token_id = eos[0] if isinstance(eos, list) else eos
    tokenizer_path = Path(model_path) / "tokenizer.json"
    specials = {}
    if tokenizer_path.exists():
        tokenizer_data = json.loads(tokenizer_path.read_text())
        specials = {t["content"]: t["id"] for t in tokenizer_data["added_tokens"] if t["special"]}
    elif hc.vocab_size >= 128000:
        raise ValueError("real Llama conversion requires tokenizer.json for special-token metadata")
    config.bos_token_id = specials.get("<|begin_of_text|>", config.bos_token_id)
    config.eos_token_id = specials.get("<|end_of_text|>", config.eos_token_id)
    config.eot_token_id = specials.get("<|eot_id|>", -1)
    config.eom_token_id = specials.get("<|eom_id|>", -1)
    source = Path(str(model_path))
    cached_repo = source.parent.parent.name
    config.model_name = cached_repo[len("models--"):].replace("--", "/") if cached_repo.startswith("models--") else source.name
    # Allocate shape-only modules; imported tensors supply all actual storage.
    with torch.device("meta"):
        model = Transformer(config)

    model.tok_embeddings.weight = nn.Parameter(hf_dict["model.embed_tokens.weight"])
    model.norm.weight = nn.Parameter(hf_dict["model.norm.weight"])

    # huggingface permutes WQ and WK, this function reverses it (rows, so an imported matrix's int8 rows and per-row
    # scales move with them)
    def permute_rows(w, n_heads, dim1, dim2):
        return w.view(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(1, 2).reshape(dim1, dim2)

    def permute_reverse(w, n_heads=config.n_heads, dim1=config.dim, dim2=config.dim):
        out = permute_rows(w, n_heads, dim1, dim2)
        imported = getattr(w, "q8_import", None)
        if imported is not None:
            out.q8_import = (permute_rows(imported[0], n_heads, dim1, dim2),
                             permute_rows(imported[1].view(-1, 1), n_heads, dim1, 1).reshape(-1))
        return out

    real_parameter = nn.Parameter

    def keep_import(t):  # nn.Parameter does not carry attributes of the tensor it wraps
        p = real_parameter(t)
        if getattr(t, "q8_import", None) is not None:
            p.q8_import = t.q8_import
        return p

    for layer in model.layers:
        i = layer.layer_id
        layer.attention_norm.weight = keep_import(
            hf_dict[f"model.layers.{i}.input_layernorm.weight"]
        )
        layer.attention.wq.weight = keep_import(
            permute_reverse(hf_dict[f"model.layers.{i}.self_attn.q_proj.weight"])
        )
        layer.attention.wk.weight = keep_import(
            permute_reverse(hf_dict[f"model.layers.{i}.self_attn.k_proj.weight"], config.n_kv_heads, config.dim // config.n_heads * config.n_kv_heads)
        )
        layer.attention.wv.weight = keep_import(
            hf_dict[f"model.layers.{i}.self_attn.v_proj.weight"]
        )
        layer.attention.wo.weight = keep_import(
            hf_dict[f"model.layers.{i}.self_attn.o_proj.weight"]
        )
        layer.ffn_norm.weight = keep_import(
            hf_dict[f"model.layers.{i}.post_attention_layernorm.weight"]
        )
        layer.feed_forward.w1.weight = keep_import(
            hf_dict[f"model.layers.{i}.mlp.gate_proj.weight"]
        )
        layer.feed_forward.w2.weight = keep_import(
            hf_dict[f"model.layers.{i}.mlp.down_proj.weight"]
        )
        layer.feed_forward.w3.weight = keep_import(
            hf_dict[f"model.layers.{i}.mlp.up_proj.weight"]
        )

    # final classifier
    model.output.weight = nn.Parameter(hf_dict["lm_head.weight"])
    model.eval()
    return model


# -----------------------------------------------------------------------------
# API entrypoint


def model_export(model, filepath, version):
    """
    Versions docs:
    v0: legacy float32 format, DEPRECATED
    v2: int8 quantized Q8_0 export, similar to llama.cpp, in groups
    v3: float32 export with the 256-byte metadata header
    """
    validate_model(model)
    if version in (0, 2) and (model.params.rope_scaling or model.params.rope_theta != 500000.0 or model.params.norm_eps != 1e-5):
        raise ValueError("legacy formats cannot represent model metadata; use --version 3")
    if version == 3:
        version3_header(model, 0, 0)  # validate all metadata before opening output
        legacy_export(model, filepath, version=3)
    elif version == 0:
        legacy_export(model, filepath)
    elif version == 2:
        version2_export(model, filepath)
    else:
        raise ValueError(f"unknown version {version}")


# -----------------------------------------------------------------------------
# CLI entrypoint

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("filepath", type=str, help="the output filepath")
    parser.add_argument(
        "--version", default=3, type=int, help="the version to export with"
    )
    parser.add_argument(
        "--dtype", type=str, help="dtype of the model: fp32 (the only dtype; kept for compatibility)", default="fp32"
    )
    parser.add_argument("--int8", action="store_true", help="Q8_0 payload for version 3")
    parser.add_argument("--per-channel", action="store_true",
                        help="with --int8: one scale per output channel instead of groups of 64 (writes version 4)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=str, help="model checkpoint, .pt file")
    group.add_argument("--meta-llama", type=str, help="meta llama model path")
    group.add_argument("--hf", type=str, help="huggingface model path")
    group.add_argument("--hf-w8a8", type=str,
                       help="compressed-tensors W8A8 snapshot (per-channel int8 weights, per-token int8 activations): "
                            "imported exactly as per-channel INT8 (needs --int8 --per-channel)")
    args = parser.parse_args()

    if args.checkpoint:
        model = load_checkpoint(args.checkpoint)
    elif args.meta_llama:
        model = load_meta_model(args.meta_llama)
    elif args.hf:
        model = load_hf_model(args.hf)
    elif args.hf_w8a8:
        if not (args.int8 and args.per_channel):
            parser.error("--hf-w8a8 requires --int8 --per-channel")
        model = load_hf_w8a8(args.hf_w8a8)

    if model is None:
        parser.error("Can't load input model!")

    # export
    if args.per_channel and not args.int8:
        parser.error("--per-channel requires --int8")
    if args.int8:
        if args.version != 3:
            parser.error("--int8 requires --version 3 (--per-channel writes version 4 itself)")
        validate_model(model)
        version = 4 if args.per_channel else 3
        version3_header(model, 1, 0 if args.per_channel else 64, version)
        version2_export(model, args.filepath, version=version)
    else:
        if args.dtype != "fp32":
            parser.error("C checkpoints require --dtype fp32 (or --int8)")
        model_export(model, args.filepath, args.version)
