"""Merge a LoRA adapter into its base model one tensor at a time (low RAM), for GGUF export.

    ~/venvs/triage-train/bin/python scripts/merge_lora.py ADAPTER_DIR BASE_SNAPSHOT_DIR OUT_DIR

Loading a 4B model in bf16 to call PEFT's merge_and_unload needs ~9 GB of RAM, more than this
WSL VM can spare (see the OOM note in data/README.md). This streams instead: for each base
tensor, W' = W + scale * B @ A in float32, cast back to the base dtype, written into ~1 GB
shards with a fresh index. Non-weight files (config, tokenizer, chat template, processors) are
copied unchanged, so OUT_DIR is a normal HF checkpoint for convert_hf_to_gguf.py.

Plain LoRA only (no DoRA); rsLoRA scaling is honoured. Needs torch and safetensors (the
training environment).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

SHARD_BYTES = 1 << 30
PREFIX = "base_model.model."


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("adapter", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = json.loads((args.adapter / "adapter_config.json").read_text())
    if cfg.get("use_dora"):
        raise SystemExit("DoRA adapters are not supported")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r

    lora: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(args.adapter / "adapter_model.safetensors"), "pt") as f:
        for key in f.keys():  # noqa: SIM118 - safe_open is not a dict
            name, part = key.removeprefix(PREFIX).rsplit(".lora_", 1)
            lora.setdefault(name + ".weight", {})[part.split(".")[0]] = f.get_tensor(key)

    index = json.loads((args.base / "model.safetensors.index.json").read_text())["weight_map"]
    missing = sorted(set(lora) - set(index))
    if missing:
        raise SystemExit(f"{len(missing)} adapter modules not in the base, e.g. {missing[0]}")

    args.out.mkdir(parents=True, exist_ok=True)
    written: list[tuple[Path, list[str]]] = []
    shard: dict[str, torch.Tensor] = {}
    size = merged = 0

    def flush() -> None:
        nonlocal shard, size
        if shard:
            path = args.out / f"part-{len(written) + 1:05d}.safetensors"
            save_file(shard, str(path), metadata={"format": "pt"})
            written.append((path, list(shard)))
        shard, size = {}, 0

    for file in sorted(set(index.values())):
        with safe_open(str(args.base / file), "pt") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open is not a dict
                w = f.get_tensor(key)
                if key in lora:
                    a, b = lora[key]["A"].float(), lora[key]["B"].float()
                    w = (w.float() + scale * (b @ a)).to(w.dtype)
                    merged += 1
                nbytes = w.numel() * w.element_size()
                if size and size + nbytes > SHARD_BYTES:
                    flush()
                shard[key] = w.contiguous()
                size += nbytes
    flush()
    if merged != len(lora):
        raise SystemExit(f"merged {merged} of {len(lora)} adapter modules")

    weight_map: dict[str, str] = {}
    for i, (path, keys) in enumerate(written, 1):
        name = f"model-{i:05d}-of-{len(written):05d}.safetensors"
        path.rename(args.out / name)
        weight_map.update(dict.fromkeys(keys, name))
    (args.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2) + "\n"
    )

    for src in args.base.iterdir():
        if src.suffix != ".safetensors" and src.name != "model.safetensors.index.json":
            shutil.copy(src, args.out / src.name)
    print(f"merged {merged} modules (scale {scale}) into {args.out}")


if __name__ == "__main__":
    main()
