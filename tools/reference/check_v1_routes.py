"""Check V1 automatic dispatch, stop decisions and WAV bytes against ordinary Metal."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .readme_torch import LINE
else:
    from readme_torch import LINE


CASES = [
    ("demo", LINE, 160, 80, 10, [18]),
    ("cap", LINE, 2, 80, 10, [2]),
    ("short", "早安，臺灣。", 160, 80, 2, [18]),
    ("long", "沿著河邊的小路往前走，經過一座紅色的小橋之後，右手邊的第一棟白色建築就是我們今天要去的圖書館。", 160, 80, 10, [57]),
    ("multi", "列車即將進站，請往月臺內側移動。等車門完全打開之後，再依序上車。", 160, 16, 10, [19, 25]),
    ("max", LINE, 3, 80, 32, [3]),
]


def check(result, path, case, auto):
    name, _, _, _, steps, patches = case
    chunks = result["chunks"]
    capped = name in ("cap", "max")
    if not (result["capped"] == capped and result["steps"] == steps
            and result["seed"] == 314159 and result["cfg"] == 2
            and result["sample_rate"] == 48000 and result["clipped"] == 0
            and [c["patches"] for c in chunks] == patches
            and result["wav_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            and result["tensor_ops"] == auto and not result["fallback"]):
        raise ValueError(f"unexpected V1 output for {name}")
    for c in chunks:
        count = c["patches"] * (steps - 1) * 12 * 7 if auto else 0
        if not (c["flow"]["tensor_dispatches"] == c.get("flow_small_dispatches", 0) == count
                and c["reason"] == ("max_len" if capped else "stop_hysteresis")):
            raise ValueError(f"wrong V1 dispatch or stop for {name}")
    return (result["wav_sha256"], result["samples"], result["peak"],
            [(c["stop_probabilities"], c["pause_samples"]) for c in chunks])


def run(binary, baseline, tiled):
    paths = [("metal", baseline, ["--device", "metal"]), ("auto", binary, [])]
    if tiled:
        paths.insert(1, ("tiled", tiled, ["--device", "metal", "--tensor-ops", "--flow-tile", "16x32"]))
    env = dict(os.environ, RAYON_NUM_THREADS="4", OMP_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="4")
    with tempfile.TemporaryDirectory(dir=".local") as out:
        for i, case in enumerate(CASES):
            name, text, limit, chars, steps, _ = case
            results = []
            for label, exe, flags in paths if i % 2 == 0 else reversed(paths):
                path = Path(out) / f"{name}-{label}.wav"
                cmd = [exe, "tts", "--model", ".local/magpie-fp32", "--text", text,
                       "--output", str(path), "--max-patches", str(limit), "--max-chars",
                       str(chars), "--steps", str(steps), *flags]
                result = json.loads(subprocess.check_output(cmd, env=env))
                results.append(check(result, path, case, label != "metal"))
                print(json.dumps(dict(case=name, route=label, result=result)), flush=True)
            if any(r != results[0] for r in results):
                raise ValueError(f"Waveform or stop probabilities changed for {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/openformosa-rs")
    parser.add_argument("--baseline", help="optional earlier ordinary Metal executable")
    parser.add_argument("--tiled", help="optional tiled executable before the AudioVAE change")
    args = parser.parse_args()
    run(args.binary, args.baseline or args.binary, args.tiled)
