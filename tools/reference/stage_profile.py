"""Isolate resident OCR and speech costs. Synchronized MPS stages are diagnostic only."""

import argparse
from contextlib import ExitStack
from functools import wraps
import json
import math
from statistics import median
import time

if __package__:
    from . import compare_demos as demo
else:
    import compare_demos as demo


DEVICES = {"sikadeer": "cpu", "v1-capped": "mps", "v2-fixed": "mps"}
PARTS = {
    "sikadeer": ("vision", "prefill", "decode"),
    "v1-capped": ("flow", "vae"),
    "v2-fixed": ("plan", "flow", "decode", "seal"),
}


class Observer:
    """Install per-process checkpoints after validating the pinned upstream code."""

    def __init__(self, synchronize):
        self.sync = synchronize
        self.reset()

    def reset(self):
        self.points = {}
        self.prefix = None

    def mark(self, key):
        self.sync()
        self.points.setdefault(key, []).append(time.perf_counter_ns())

    def watch(self, obj, method, before=None, after=None):
        original = getattr(obj, method)

        @wraps(original)
        def timed(*args, **kwargs):
            if before:
                self.mark(before)
            value = original(*args, **kwargs)
            if after:
                self.mark(after)
            return value

        setattr(obj, method, timed)

    def ocr(self, model):
        self.watch(model, "image_tokens", "image", "projected")
        forward = model.llm.model.forward

        @wraps(forward)
        def body(*args, **kwargs):
            if "inputs_embeds" in kwargs:
                self.prefix = kwargs["inputs_embeds"].shape[1]
                self.mark("input")
            return forward(*args, **kwargs)

        model.llm.model.forward = body
        # Both implementations end prefill after the first vocabulary projection.
        head = model.llm.lm_head.forward

        @wraps(head)
        def logits(*args, **kwargs):
            value = head(*args, **kwargs)
            if "first" not in self.points:
                self.mark("first")
            return value

        model.llm.lm_head.forward = logits

    def v1(self, model):
        if next(model.audio_vae.parameters()).device.type != "mps":
            raise ValueError("expected V1 AudioVAE on MPS")
        self.watch(model.feat_decoder, "forward", "flow", "denoised")
        self.watch(model.audio_vae, "decode", "vae", "decoded")

    def v2(self, model, watermark):
        if model.wm_device != "mps":
            raise ValueError("expected V2 watermark on MPS")
        self.watch(model, "sample_voice", "voice", "sampled")
        self.watch(model, "_prepare", after="prepared")
        self.watch(model, "decode", before="decode")
        self.watch(watermark, "apply", before="seal")

    def report(self, name, start, end):
        def point(key, count=1):
            values = self.points.get(key, [])
            if (len(values) != count or values != sorted(values)
                    or not all(start <= x <= end for x in values)):
                raise ValueError(f"unexpected {key} checkpoints")
            return values[-1]

        if name == "sikadeer":
            if not point("image") < point("projected") <= point("input") < point("first"):
                raise ValueError("unexpected OCR checkpoint order")
            return dict(vision_ms=(point("projected") - point("image")) / 1e6,
                        prefill_ms=(point("first") - point("input")) / 1e6,
                        decode_ms=(end - point("first")) / 1e6, prefix_tokens=self.prefix)
        if name == "v1-capped":
            point("flow", 18)
            point("denoised", 18)
            spans = list(zip(self.points["flow"], self.points["denoised"]))
            limits = self.points["flow"][1:] + [point("vae")]
            if not all(a < b <= c for (a, b), c in zip(spans, limits)):
                raise ValueError("invalid V1 patch timings")
            return dict(flow_ms=sum(b - a for a, b in spans) / 1e6,
                        vae_ms=(point("decoded") - point("vae")) / 1e6)
        # The fixed-duration path plans once for natural ticks, then again to fit.
        ready = point("prepared", 2)
        if not point("voice") < point("sampled") <= ready < point("decode") < point("seal"):
            raise ValueError("unexpected V2 checkpoint order")
        return dict(plan_ms=(ready - start) / 1e6, voice_ms=(point("sampled") - point("voice")) / 1e6,
                    flow_ms=(point("decode") - ready) / 1e6,
                    decode_ms=(point("seal") - point("decode")) / 1e6,
                    seal_ms=(end - point("seal")) / 1e6)


def split(model, sample):
    """Keep nested GPU times and the voice prior out of the additive stage totals."""
    profile = sample["profile"]
    parts = {key: profile[key + "_ms"] for key in PARTS[model]}
    extra = sample["ms"] - sum(parts.values())
    if not all(math.isfinite(t) and t > 0 for t in (sample["ms"], *parts.values())) or extra < -1e-5:
        raise ValueError("invalid or overlapping stage times")
    parts["remaining"] = max(0., extra)
    return parts | {"total": sample["ms"]}


def check(model, pair, reference, tensor=False):
    a, b = pair["torch"], pair["rust"]
    if a["result"] != reference or b["result"] != reference:
        raise ValueError("changed OCR result or speech workload")
    if model == "sikadeer":
        n = a["profile"]["prefix_tokens"]
        if n != 509 or n != b["profile"]["prefix_tokens"] or reference[1:] != [18, "eos"]:
            raise ValueError("changed OCR token counts or stop condition")
    elif reference != {"v1-capped": [138240, 18], "v2-fixed": [42880, [134]]}[model]:
        raise ValueError("changed acoustic length")
    if model != "sikadeer":
        native = b["profile"]
        count = (native["flow"]["tensor_dispatches"] if model == "v1-capped"
                 else native["flow_tensor_dispatches"])
        if (count > 0) != tensor:
            raise ValueError("unexpected TensorOps dispatches")
    return {side: split(model, pair[side]) for side in ("torch", "rust")}


def profile(model, warmup, rounds, tensor, scalar_exp=False):
    if scalar_exp and (model != "sikadeer" or tensor):
        raise ValueError("scalar exponentials require a CPU OCR profile")
    device = DEVICES[model]
    backend = "metal" if device == "mps" else "cpu"
    mode = "stages-scalar-exp" if scalar_exp else "stages-tensor" if tensor else "stages"
    with ExitStack() as stack:
        py = stack.enter_context(demo.resident([*demo.upstream(model, device), "stages"]))
        rs = stack.enter_context(demo.resident([demo.RUST, model, backend, mode]))
        reference, rows = None, []
        for i in range(-warmup, rounds):
            order = [("torch", py), ("rust", rs)]
            pair = {name: run() for name, run in (order if i % 2 == 0 else reversed(order))}
            if reference is None:
                reference = pair["torch"]["result"]
            times = check(model, pair, reference, tensor)
            print(json.dumps(dict(model=model, mode=mode, round=i, **pair), ensure_ascii=False), flush=True)
            if i >= 0:
                rows.append(times)
        result = {}
        for k in rows[0]["torch"]:
            delta = [r["rust"][k] - r["torch"][k] for r in rows]
            result[k] = dict(torch_ms=median(r["torch"][k] for r in rows),
                             rust_ms=median(r["rust"][k] for r in rows),
                             delta_ms=median(delta), rust_slower=sum(x > 0 for x in delta))
        print(json.dumps(dict(model=model, mode=mode, rounds=rounds, summary=result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=DEVICES)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--tensor-ops", action="store_true")
    parser.add_argument("--scalar-exp", action="store_true", help="use scalar CPU vision exponentials")
    args = parser.parse_args()
    if args.scalar_exp and args.model != "sikadeer":
        parser.error("--scalar-exp requires sikadeer")
    if args.warmup < 1 or args.rounds < 2 or args.rounds % 2:
        parser.error("warm up at least once and use a positive even number of rounds")
    if args.tensor_ops and DEVICES[args.model] != "mps":
        parser.error("TensorOps requires a Metal profile")
    profile(args.model, args.warmup, args.rounds, args.tensor_ops, args.scalar_exp)
