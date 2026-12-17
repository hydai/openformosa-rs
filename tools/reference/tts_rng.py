"""Check native BlueMagpie RNG fixtures against both pinned PyTorch MPS builds.

Run from the repository root. Only --speech needs the demo weights.
"""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .compare_demos import ROOT, python_command
else:
    from compare_demos import ROOT, python_command

FIXTURE = ROOT / "references/bluemagpie-mps.json"


def draws(model):
    import torch

    def normal(seed, shape, repeats=1, scale=False):
        g = torch.Generator(device="mps").manual_seed(seed)
        h = hashlib.sha256()
        for _ in range(repeats):
            x = torch.randn(shape, generator=g, device="mps", dtype=torch.float32)
            if scale:
                x = x * 0.6
            h.update(x.cpu().numpy().astype("<f4", copy=False).tobytes())
        return dict(seed=seed, count=repeats * x.numel(), sha256=h.hexdigest())

    result = dict(torch=torch.__version__, revision=torch.version.git_version)
    if model == "v1":
        result["patches"] = [normal(s, (1, 64, 4), n) for s, n in
                             [(314159, 24), (0, 160), (42, 18), (2**32 - 1, 256)]]
    elif model == "v2":
        seeds = [17, 0, 42, 2**31 - 1]
        result["speaker"] = [normal(s, (1, 192)) for s in seeds]
        result["scaled"] = [normal(s, (1, 192), scale=True) for s in seeds]
        # Include the natural lengths, a negative seed, full-width keys,
        # and a second chunk with a two-frame prefix across a 32-bit carry.
        result["flow"] = [normal(s, (1, n, 32)) for s, n in [
            (17, 129), (0, 174), (42, 138), (42, 139), (-1, 1),
            (2**32 + 17, 129), (2**32 - 1 + 7919, 52), (2**63 - 1, 1024),
        ]]
    else:
        raise ValueError(model)
    return result


def check_speech(model, pin):
    """Observe an unmodified natural utterance outside the timed comparison."""
    import torch
    import readme_torch

    torch.set_num_threads(4)
    torch.manual_seed(0)
    original = torch.randn
    observed = []

    def record(*args, **kwargs):
        value = original(*args, **kwargs)
        generator = kwargs.get("generator")
        if generator is not None:
            observed.append((generator.initial_seed(), value))
        return value

    with torch.no_grad():
        run = getattr(readme_torch, model)("mps", check_natural=True)
        with patch.object(torch, "randn", record):
            result = run()
    if model == "v1":
        cases = [("patches", (1, 64, 4), 24)]
    else:
        cases = [("speaker", (1, 192), 1), ("flow", (1, 129, 32), 1)]
    for stage, shape, repeats in cases:
        row = pin[stage][0]
        subset = [x for seed, x in observed if seed == row["seed"] and tuple(x.shape) == shape]
        if len(subset) != repeats or any(x.dtype != torch.float32 or x.device.type != "mps"
                                        for x in subset):
            raise ValueError(f"unexpected {stage} calls: {[(s, tuple(x.shape)) for s, x in observed]}")
        raw = torch.cat(subset).cpu().numpy().astype("<f4", copy=False).tobytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"{stage} inputs differ from pinned MPS draws")
    print(model, result, "natural speech inputs verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", action="store_true", help="also observe the two demo utterances")
    parser.add_argument("--worker", choices=("v1", "v2"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        model = args.worker
        pin = json.loads(FIXTURE.read_text())[model]
        actual = draws(model)
        if actual != pin:
            raise ValueError(f"{model} MPS reference changed: {actual}")
        print(model, actual["torch"], "FP32 draws verified")
        if args.speech:
            check_speech(model, pin)
        return
    for model in ("v1", "v2"):
        cmd = [*python_command(model), str(Path(__file__).resolve()), "--worker", model]
        if args.speech:
            cmd.append("--speech")
        subprocess.run(cmd, cwd=ROOT, check=True,
                       env=dict(os.environ, HF_HUB_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="0"))


if __name__ == "__main__":
    main()
