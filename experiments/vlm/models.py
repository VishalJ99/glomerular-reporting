"""PER-676 checkpoint registry and shared client/server configuration."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Model:
    repo: str
    parser: str
    params_b: int
    context: int = 262144
    preset: str | None = None
    quantization: str = "bitsandbytes"
    gated: bool = False
    gguf_fallback: str | None = None


MODELS = {
    "medgemma2-26b-a4b": Model(
        "google/medgemma-2-26B-A4B-it", "gemma4", 26, quantization="fp8", gated=True,
        gguf_fallback="unsloth/medgemma-2-26B-A4B-it-GGUF",
    ),
    "gemma4-26b-a4b": Model(
        "google/gemma-4-26B-A4B-it", "gemma4", 26,
        preset="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit", quantization="compressed-tensors",
    ),
    "qwen35-35b-a3b": Model(
        "Qwen/Qwen3.5-35B-A3B", "qwen3", 35,
        preset="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", quantization="moe_wna16",
    ),
    "qwen35-27b": Model("Qwen/Qwen3.5-27B", "qwen3", 27),
}
BUDGETS = {"off": None, "low": 1024, "medium": 3072, "high": 6144}
QUANTIZATIONS = (
    "auto", "awq", "awq_marlin", "gptq", "gptq_marlin", "moe_wna16",
    "compressed-tensors", "bitsandbytes", "fp8", "fp8_per_tensor",
)
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
REVISION = re.compile(r"[0-9a-f]{40}")
REASONING_BOUNDARIES = {
    "gemma4": {"reasoning_start_str": "<|channel>thought\n", "reasoning_end_str": "<channel|>"},
    "qwen3": {"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"},
}


def add_model_args(parser):
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-id-override")
    parser.add_argument("--model-revision", help="Exact staged HF commit, required for gate/eval")
    parser.add_argument("--quantization", choices=QUANTIZATIONS)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-images", type=int, default=500)
    parser.add_argument("--max-batched-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=4)


def resolve_checkpoint(alias, override=None, quantization=None):
    model = MODELS[alias]
    dynamic = quantization in ("bitsandbytes", "fp8", "fp8_per_tensor")
    repo = override or (model.repo if dynamic else model.preset or model.repo)
    if not REPO_ID.fullmatch(repo):
        raise ValueError("invalid_hf_repository")
    if quantization is None:
        if repo == model.preset:
            quantization = model.quantization
        elif repo == model.repo:
            quantization = "bitsandbytes" if model.preset else model.quantization
        else:
            quantization = "auto"
    if (repo == model.preset and dynamic) or (repo == model.repo and quantization == "auto"):
        raise ValueError("invalid_checkpoint_quantization_pair")
    return repo, quantization


def engine_config(args, engine_version=None):
    repo, quantization = resolve_checkpoint(args.model, args.model_id_override, args.quantization)
    model = MODELS[args.model]
    if args.model_revision is not None and not REVISION.fullmatch(args.model_revision):
        raise ValueError("model_revision_must_be_hf_commit")
    if not (0 < args.gpu_memory_utilization <= 1 and
            1 <= args.max_model_len <= model.context and args.max_images > 0 and
            args.max_batched_tokens > 0 and args.concurrency > 0):
        raise ValueError("invalid_single_a40_engine_limits")
    if engine_version is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.+_-]{0,95}", engine_version):
        raise ValueError("invalid_vllm_version")
    environment_lock = os.environ.get("GLOM_ENV_LOCK")
    environment_hash = hashlib.sha256(Path(environment_lock).read_bytes()).hexdigest() if environment_lock else None
    return {
        "model_alias": args.model, "model": repo, "model_revision": args.model_revision,
        "quantization": quantization, "kv_cache_dtype": args.kv_cache_dtype,
        "dtype": args.dtype, "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len, "max_images": args.max_images,
        "max_batched_tokens": args.max_batched_tokens, "concurrency": args.concurrency,
        "reasoning_parser": model.parser, "reasoning_config": REASONING_BOUNDARIES[model.parser],
        "vllm_version": engine_version, "environment_lock_sha256": environment_hash,
        "tensor_parallel_size": 1, "prefix_caching": True,
    }


def thinking_params(effort):
    params = {"chat_template_kwargs": {"enable_thinking": effort != "off"}}
    if BUDGETS[effort] is not None:
        params["thinking_token_budget"] = BUDGETS[effort]
    return params


def server_args(config, snapshot, port, served_name):
    opts = [
        "serve", str(snapshot), "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", served_name,
        "--enable-prefix-caching", "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
        "--kv-cache-dtype", config["kv_cache_dtype"], "--dtype", config["dtype"],
        "--max-model-len", str(config["max_model_len"]),
        "--max-num-seqs", str(config["concurrency"]),
        "--max-num-batched-tokens", str(config["max_batched_tokens"]),
        "--enable-chunked-prefill", "--enforce-eager",
        "--limit-mm-per-prompt", json.dumps({"image": config["max_images"], "video": 0, "audio": 0}),
        "--reasoning-parser", config["reasoning_parser"],
        "--reasoning-config", json.dumps(config["reasoning_config"]),
        "--generation-config", "vllm", "--enable-prompt-tokens-details",
        "--disable-log-requests", "--disable-uvicorn-access-log", "--interleave-mm-strings",
    ]
    if config["quantization"] != "auto":
        opts += ["--quantization", config["quantization"]]
    if config.get("reasoning_parser") == "qwen3":
        opts += ["--prefix-cache-retention-interval", "1088"]
    return opts
