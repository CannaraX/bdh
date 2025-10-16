#!/usr/bin/env python3
# infer_bdh.py

import os
import json
import argparse
import torch
import torch.nn.functional as F
import bdh  # <-- use the package directly

def device_auto():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def try_load_config_json(path):
    """
    Loads your bdh_config.json (if present) and assigns any matching attributes
    onto a BDHConfig instance. This keeps inference aligned with your training config.
    """
    cfg = bdh.BDHConfig()
    if path and os.path.isfile(path):
        with open(path, "r") as f:
            data = json.load(f)
        # Assign only attributes that exist on the config
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg

def main():
    parser = argparse.ArgumentParser(description="BDH inference (byte-level).")
    parser.add_argument("--ckpt", type=str, default="bdh_ckpt.pt", help="Path to checkpoint saved by train.py")
    parser.add_argument("--config", type=str, default="bdh_config.json", help="Optional JSON with BDHConfig fields")
    parser.add_argument("--prompt", type=str, default="To be or ", help="Prompt text")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--top_k", type=int, default=3, help="0 disables top-k")
    parser.add_argument("--device", type=str, default=device_auto(), choices=["cpu", "cuda", "mps"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    args = parser.parse_args()

    # Select dtype
    if args.dtype == "auto":
        if args.device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
    else:
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]

    torch.set_default_dtype(dtype)

    # Recreate the model the same way as in train.py
    cfg = try_load_config_json(args.config)  # will default to BDHConfig() if file missing
    model = bdh.BDH(cfg).to(args.device)  # same construction as training
    model.eval()

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    # Your train.py saved {"model_state": ..., "optimizer_state": ...}
    raw = torch.load(args.ckpt, map_location="cpu")
    state = raw.get("model_state", raw)  # your train.py saves {"model_state": ..., "optimizer_state": ...}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] Missing keys when loading: {len(missing)} e.g. {missing[:5]}")
    if unexpected:
        print(f"[warn] Unexpected keys when loading: {len(unexpected)} e.g. {unexpected[:5]}")

    # Prepare byte-level prompt (same as train.py)
    prompt_tensor = torch.tensor(bytearray(args.prompt, "utf-8"), dtype=torch.long, device=args.device).unsqueeze(0)

    # Use the built-in generator exactly like train.py does
    with (
        torch.amp.autocast("cuda", dtype=dtype) if (args.device == "cuda" and dtype in (torch.float16, torch.bfloat16))
        else torch.amp.autocast(device_type="cpu", dtype=dtype) if (args.device == "cpu" and dtype == torch.bfloat16 and hasattr(torch, "amp"))
        else torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True)  # harmless no-op on CPU/MPS
    ):
        ret = model.generate(prompt_tensor, max_new_tokens=args.max_new_tokens, top_k=(args.top_k if args.top_k > 0 else None))

    out = bytes(ret.to(torch.uint8).to("cpu").squeeze(0)).decode(errors="backslashreplace")
    print(out)

if __name__ == "__main__":
    main()

