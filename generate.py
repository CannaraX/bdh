#!/usr/bin/env python3
# infer_bdh.py
import os
import json
import argparse
import torch
import torch.nn.functional as F

# Import the full LM wrapper (not the bare BDH block)
from train import Model  # expects class Model(n_layer, n_embd, n_head, block_size, vocab_size)

# -------------------------
# Helpers
# -------------------------
def device_auto():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def load_config(config_path):
    """
    Try to load a JSON dict with keys:
      n_layer, n_embd, n_head, block_size, vocab_size
    Fallback to reasonable demo defaults (must match your training!).
    """
    defaults = {
        "n_layer": 6,
        "n_embd": 512,
        "n_head": 8,
        "block_size": 512,
        "vocab_size": 256,  # byte-level
    }
    if config_path and os.path.isfile(config_path):
        with open(config_path, "r") as f:
            data = json.load(f)
        defaults.update(data)
    return defaults

def clean_state_dict(sd):
    """Strip DistributedDataParallel 'module.' prefixes if present."""
    if not any(k.startswith("module.") for k in sd.keys()):
        return sd
    return {k.replace("module.", "", 1): v for k, v in sd.items()}

def encode_bytes(s: str) -> torch.Tensor:
    # Returns shape [1, T] of torch.long
    return torch.tensor(list(s.encode("utf-8")), dtype=torch.long)[None, :]

def decode_bytes(toks: torch.Tensor) -> str:
    return bytes(toks.tolist()).decode("utf-8", errors="ignore")

@torch.no_grad()
def generate(
    model,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    device: str = "cpu",
):
    model.eval()
    x = encode_bytes(prompt).to(device)  # [1, T]
    out = x.clone()

    # We assume Model.forward(x) -> logits over vocab (and optionally accepts targets in training)
    block_size = getattr(model, "block_size", None)
    if block_size is None:
        # try common attribute names, or fall back to config
        block_size = getattr(model, "config", {}).get("block_size", 512)

    for _ in range(max_new_tokens):
        x_cond = out[:, -block_size:] if block_size else out
        logits = model(x_cond)  # [1, T, vocab]
        logits = logits[:, -1, :]  # last timestep

        if temperature is not None and temperature > 0:
            logits = logits / max(1e-6, float(temperature))

        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")

        if top_p is not None and 0 < top_p < 1.0:
            # nucleus sampling
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            # mask tokens beyond nucleus
            mask = cumprobs > top_p
            # shift mask right to always keep at least one token
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            sorted_logits[mask] = -float("inf")
            # unsort back
            logits = torch.full_like(logits, -float("inf"))
            logits.scatter_(1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)  # [1, 1]
        out = torch.cat([out, next_tok], dim=1)

    gen = out[0, x.shape[1]:].to("cpu")
    return decode_bytes(gen)

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="BDH inference (byte-level).")
    parser.add_argument("--ckpt", type=str, default="bdh_ckpt.pt", help="Path to model state_dict checkpoint")
    parser.add_argument("--config", type=str, default="bdh_config.json", help="Path to JSON with model hparams")
    parser.add_argument("--prompt", type=str, default="ROMEO: ", help="Prompt text")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0, help="0 disables top-k")
    parser.add_argument("--top_p", type=float, default=0.0, help="0 disables top-p")
    parser.add_argument("--device", type=str, default=device_auto(), choices=["cpu", "cuda", "mps"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    args = parser.parse_args()

    # Load config (must match training)
    cfg = load_config(args.config)

    # Select dtype
    if args.dtype == "auto":
        # default to bfloat16 on modern GPUs, else float32
        if args.device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
    else:
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]

    # Construct model and load weights
    torch.set_default_dtype(dtype)
    model = Model(**cfg)
    model.to(args.device)
    model.eval()

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = clean_state_dict(sd)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"[warn] Missing keys when loading: {len(missing)} e.g. {missing[:5]}")
    if unexpected:
        print(f"[warn] Unexpected keys when loading: {len(unexpected)} e.g. {unexpected[:5]}")

    # AMP autocast for speed if dtype is float16/bfloat16 on supported devices
    autocast = (
        torch.cuda.amp.autocast if (args.device == "cuda" and dtype in (torch.float16, torch.bfloat16))
        else (torch.autocast if hasattr(torch, "autocast") and args.device == "cpu" and dtype == torch.bfloat16
              else None)
    )

    if autocast:
        with autocast(device_type=("cuda" if args.device == "cuda" else "cpu"), dtype=dtype):
            text = generate(
                model,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=(args.top_k or None),
                top_p=(args.top_p if args.top_p > 0 else None),
                device=args.device,
            )
    else:
        text = generate(
            model,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=(args.top_k or None),
            top_p=(args.top_p if args.top_p > 0 else None),
            device=args.device,
        )

    print(text)

if __name__ == "__main__":
    main()

