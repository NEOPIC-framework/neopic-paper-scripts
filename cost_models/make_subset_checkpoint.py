#!/usr/bin/env python3
"""
Make a checkpoint for a smaller (or larger) NEOPIC/FNO architecture from a
trained checkpoint, for the cost study with different numbers of layers L,
channel widths d_v and Fourier modes m (kX, kY, kZ).

The target architecture is read from the `model:` section of a yaml config
(the same file you pass to eval.py). The script

  1. builds the target FNO with fresh (random) weights, exactly as training does,
  2. copies into every target tensor the overlapping block of the trained tensor:
       - layers 0 .. L-1 of the trained model (extra trained layers are dropped),
       - the first d_v channels of lifting, Fourier-layer and projection weights
         (and the first round(d_v * channel_mlp_expansion) hidden channels of Q),
       - the lowest modes of the spectral weights R. The modes are stored in FFT
         order (0, ..., k-1, -k, ..., -1; finufft modeord=1 and the Vandermonde
         transforms), so per mode axis the first k' and the last k' entries are kept,
     where the target is larger than the trained model, the fresh random values
     are kept for the rest,
  3. saves a checkpoint in the format of FourierNeuralOperator.save(), with the
     stored model config replaced by the target config.

Then point train.checkpoint in the yaml to the new file and run eval.py as usual
(eval.py with model=config["model"] and the checkpoint then agree).

For the timing study only the tensor shapes matter; the trained sub-blocks keep
the particle dynamics reasonable during the timed steps (a sub-network is not a
trained model of its own, so do not read anything into its accuracy).

Usage
  python make_subset_checkpoint.py --config electrostatic_plasma3d_pic.yaml \
      --checkpoint model_epoch300.pt --out model_L3_dv32_m16.pt
  python make_subset_checkpoint.py ... --set n_layers=2 dv=16 kX=8 kY=8 kZ=8
  python make_subset_checkpoint.py ... --random     # fresh weights only (dummy)

Needs torch and the operator_learning package (same environment as eval.py).
Place it next to eval.py (<repo>/scripts/pic_eval/); like eval.py it then adds
Path(__file__).parents[2] (the repository root) to sys.path. From elsewhere,
pass the repository root with --repo.
"""

import argparse
import copy

import numpy as np

MODEL_KEYS_SET = ("n_layers", "dv", "kX", "kY", "kZ", "channel_mlp_expansion")


# -----------------------------------------------------------------------------
# Index helpers (work on numpy arrays and torch tensors alike)
# -----------------------------------------------------------------------------
def overlap_index(n_src, n_tgt, mode_axis):
    """Indices into the source and target along one axis for the copied block."""
    n = min(n_src, n_tgt)
    if not mode_axis:
        return np.arange(n), np.arange(n)
    # FFT order: first half = 0..k-1, second half = -k..-1 (length 2k on both sides)
    assert n_src % 2 == 0 and n_tgt % 2 == 0, "mode axes must have even length 2k"
    h = n // 2
    src = np.concatenate([np.arange(h), np.arange(n_src - h, n_src)])
    tgt = np.concatenate([np.arange(h), np.arange(n_tgt - h, n_tgt)])
    return src, tgt


def copy_block(src, tgt, mode_axes=()):
    """Copy the overlapping block of src into tgt (in place); returns tgt."""
    assert src.ndim == tgt.ndim, (src.shape, tgt.shape)
    s_idx, t_idx = [], []
    for ax, (ns, nt) in enumerate(zip(src.shape, tgt.shape)):
        a, b = overlap_index(ns, nt, ax in mode_axes)
        s_idx.append(a)
        t_idx.append(b)
    ti, si = np.ix_(*t_idx), np.ix_(*s_idx)
    if hasattr(tgt, "index_put_"):                    # torch tensors
        import torch
        ti = tuple(torch.as_tensor(i, dtype=torch.long) for i in ti)
        si = tuple(torch.as_tensor(i, dtype=torch.long) for i in si)
    tgt[ti] = src[si]
    return tgt


def mode_axes_for(key, ndim_param, n_dims):
    """Spectral weights R[dv_in, dv_out, 2kX, (2kY, 2kZ), (re/im)]: mode axes 2 .. 2+n_dims-1."""
    if key.endswith(".conv.R") or key.endswith("conv.R"):
        return tuple(range(2, 2 + n_dims))
    return ()


def layer_index(key):
    parts = key.split(".")
    if parts and parts[0] == "module":
        parts = parts[1:]
    if len(parts) > 1 and parts[0] == "layers" and parts[1].isdigit():
        return int(parts[1])
    return None


def subset_state_dict(src_sd, tgt_sd, n_dims, verbose=True):
    """Return a new state dict with tgt_sd's keys/shapes filled from src_sd."""
    out = {}
    src_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in src_sd.items()}
    for k, t in tgt_sd.items():
        t = t.clone() if hasattr(t, "clone") else t.copy()
        if k not in src_sd:
            if verbose:
                print(f"  {k}: not in checkpoint, random init {tuple(t.shape)}")
            out[k] = t
            continue
        s = src_sd[k]
        if hasattr(s, "is_complex") and s.is_complex():        # stored complex -> real view
            import torch
            s = torch.view_as_real(s)
        s = s.to(t.dtype) if hasattr(s, "to") else s.astype(t.dtype)
        axes = mode_axes_for(k, t.ndim, n_dims)
        copy_block(s, t, axes)
        if verbose and tuple(s.shape) != tuple(t.shape):
            print(f"  {k}: {tuple(s.shape)} -> {tuple(t.shape)}" + ("  (modes)" if axes else ""))
        out[k] = t
    dropped = sorted({layer_index(k) for k in src_sd if k not in tgt_sd and layer_index(k) is not None})
    if verbose and dropped:
        print(f"  dropped trained layers {dropped}")
    other = [k for k in src_sd if k not in tgt_sd and layer_index(k) is None]
    if verbose and other:
        print(f"  WARNING: checkpoint tensors without a target: {other}")
    return out


# -----------------------------------------------------------------------------
def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        if k not in MODEL_KEYS_SET:
            raise SystemExit(f"--set: unknown key {k} (allowed: {MODEL_KEYS_SET})")
        out[k] = float(v) if k == "channel_mlp_expansion" else int(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="yaml with the target model: section")
    ap.add_argument("--checkpoint", required=True, help="trained checkpoint (.pt)")
    ap.add_argument("--out", required=True, help="output checkpoint (.pt)")
    ap.add_argument("--set", nargs="*", default=None,
                    help="override target model keys, e.g. n_layers=2 dv=16 kX=8 kY=8 kZ=8")
    ap.add_argument("--random", action="store_true",
                    help="keep the fresh random weights (dummy model), copy nothing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo", default=None,
                    help="root of the operator_learning repository (the directory that contains "
                         "operator_learning/ and training/), if the package is not installed")
    a = ap.parse_args()

    import os
    import sys
    from pathlib import Path
    if a.repo is not None:
        sys.path.insert(0, os.path.abspath(a.repo))
    else:
        # as in eval.py: this script in <repo>/scripts/pic_eval/ -> repository root two levels up
        sys.path.append(str(Path(__file__).resolve().parents[2]))

    import torch
    from operator_learning.utils.misc import readConfig
    from operator_learning.model.fno import FNO

    torch.manual_seed(a.seed)
    cfg = readConfig(a.config)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)

    # target config: checkpoint config, overwritten by the yaml model section and --set
    # (FourierNeuralOperator.load() does the same with the yaml section)
    target = dict(copy.deepcopy(ck["model"]))
    target.update(dict(cfg["model"]))
    target.update(parse_set(a.set))
    src = ck["model"]
    print("trained :", {k: src.get(k) for k in MODEL_KEYS_SET})
    print("target  :", {k: target.get(k) for k in MODEL_KEYS_SET})

    model = FNO(**target, dataset=None, dataClass="pic", device="cpu")
    tgt_sd = model.state_dict()
    if a.random:
        new_sd = {k: v.clone() for k, v in tgt_sd.items()}
        print("  random weights (dummy model)")
    else:
        new_sd = subset_state_dict(ck["model_state_dict"], tgt_sd, int(target["n_dims"]))
    model.load_state_dict(new_sd, strict=True)          # shape/key check
    n_src = sum(v.numel() for v in ck["model_state_dict"].values())
    n_tgt = sum(v.numel() for v in new_sd.values())
    print(f"parameters: {n_src} (trained) -> {n_tgt} (target)")

    out = {
        "model": target,
        "model_state_dict": new_sd,
        "outType": ck["outType"],
        "outScaling": ck["outScaling"],
        "epochs": ck.get("epochs"),
        "losses": ck.get("losses"),
        "subset_of": str(a.checkpoint),
        "subset_random": bool(a.random),
    }
    for k in ("optim", "lr_scheduler"):          # kept for format compatibility; no optimizer state
        if k in ck:
            out[k] = ck[k]
    torch.save(out, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
