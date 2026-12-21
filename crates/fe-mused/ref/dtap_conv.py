#!/usr/bin/env python3
# muse dflash taps (dflash/<name>.taps.safetensors, layerJ = residual after layer J) -> mused_sim.py input:
# OUT/<name>/feats.bf16 = cat(layer0,12,24,36,48) = inputs of target layers 1,13,25,37,49; meta.json; rounds seq.
import json, os, sys
import torch
from safetensors.torch import load_file, save_file
out = sys.argv[2]
for name in sys.argv[1].split(","):
    t = load_file(os.path.join(os.environ.get("MUSE_REF_DIR", "."), f"dflash/{name}.taps.safetensors"))
    f = torch.cat([t[f"layer{j}"] for j in (0, 12, 24, 36, 48)], dim=-1).to(torch.bfloat16).contiguous()
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    f.view(torch.int16).numpy().tofile(os.path.join(d, "feats.bf16"))
    T = f.shape[0]; n0 = int(t["n_prompt"][0])
    save_file({"seq": t["ids"].contiguous()}, os.path.join(d, "rounds.safetensors"))
    json.dump({"feat_rows": T, "prompt": n0, "source": "muse dflash taps"}, open(os.path.join(d, "meta.json"), "w"))
    print(name, T, n0, tuple(f.shape))
