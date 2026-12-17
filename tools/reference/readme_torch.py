"""Offline PyTorch half of the resident README benchmarks, one model per process."""

import json
import os
import subprocess
import sys
import time
import wave

if __package__:
    from .barbet_case import ROOT, require
else:
    from barbet_case import ROOT, require

LOCAL = ROOT / ".local"
LINE = "早安，今天我們一起去花蓮看海。"
PROMPT = "搭上開往花蓮的火車，窗外的"


def checkout(path, commit):
    def git(*args):
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()

    require(git("rev-parse", "HEAD") == commit, f"wrong revision of {path.name}")
    require(not git("status", "--porcelain", "-uno"), f"modified {path.name}")


def barbet(device):
    from barbet_case import MODEL, prepare

    tok, _, _ = prepare()
    from barbet import BarbetForCausalLM

    model = BarbetForCausalLM.from_pretrained(
        str(MODEL), dtype=torch.float32, local_files_only=True
    ).to(device).eval()

    def run():
        prompt = tok.encode(PROMPT, add_special_tokens=False)
        ids = torch.tensor([prompt], device=device)
        cache = None
        result = []
        for _ in range(8):
            out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            ids = out.logits[:, -1].argmax(-1, keepdim=True)
            result.append(ids.item())
            cache = out.past_key_values
        return tok.decode(result, skip_special_tokens=True), result

    return run


def asr(device, flash, stamps=None):
    import numpy as np

    with wave.open(str(ROOT / "docs/demos/bluemagpie-v2.wav")) as f:
        require(f.getparams()[:3] == (1, 2, 16000), "expected mono PCM16")
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").copy()
    # Pass exactly the same signed samples. The path-based API rescales int16.
    chunks = [pcm[i : i + 10240] for i in range(0, len(pcm), 10240)]
    if flash:
        import flash_release

        flash_release.check_source()
        flash_release.verify_model(flash_release.MODEL)
        from blackbear_flash.api import BlackBearFlash

        model = BlackBearFlash.from_pretrained(
            flash_release.MODEL, device=device, dtype="float32"
        )

        def run():
            events = model.stream(chunks=iter(chunks), language="zh")
            if stamps is None:
                return [e["text"] if e["final"] else e["new"] for e in events]
            stamps.clear()
            texts = []
            for e in events:
                texts.append(e["text"] if e["final"] else e["new"])
                stamps.append(time.perf_counter_ns())
            return texts

    else:
        from capture_blackbear import load_model

        model, _, _ = load_model(LOCAL / "blackbear-full-fb9e3fb")
        torch.set_num_threads(4)  # load_model sets one thread for fixture capture.
        model.core.to(device)
        model.device = torch.device(device)

        def run():
            events = model.stream(None, language="zh", chunks=iter(chunks), incremental=True)
            return [(e["committed"], e["partial"], e["final"]) for e in events]

    return run


def sikadeer(device, observer=None):
    from bluemagpie_v1 import digest, verify_file

    source, folder = LOCAL / "sikadeer-ocr", LOCAL / "sikadeer-e6c04dc"
    pin = json.loads((ROOT / "references/sikadeer-ocr.json").read_bytes())
    checkout(source, pin["commit"])
    for name, expected in pin["source_sha256"].items():
        require(digest(source / name) == expected, name)
    for name, entry in (pin["files"] | pin["reference_only"]).items():
        verify_file(folder / name, entry)
    require(not (folder / "barbet/__init__.py").exists(), "unexpected initializer")
    os.environ["SIKADEER_OFF"] = ""
    sys.path[:0] = [str(source), str(folder)]
    import cv2
    from barbet.configuration_barbet import BarbetConfig
    from barbet.modeling_barbet import BarbetForCausalLM
    from safetensors.torch import load_model
    from sikadeer_ocr import infer, preprocess
    from sikadeer_ocr.model import SikaDeerOCR, load_tokenizer

    charset = json.loads((folder / "charset.json").read_bytes())
    llm = BarbetForCausalLM(BarbetConfig.from_json_file(str(folder / "barbet/config.json")))
    model = SikaDeerOCR(llm, load_tokenizer(folder / "barbet"), ctc_vocab=len(charset) + 1)
    load_model(model, str(folder / "model.safetensors"), strict=True)
    model.float().to(device).eval()
    if observer:
        observer.ocr(model)
    rgb = cv2.cvtColor(cv2.imread(str(ROOT / "docs/demos/hualien.png")), cv2.COLOR_BGR2RGB)

    def run():
        image = preprocess.fit(rgb)
        batch = preprocess.collate([dict(image=image, target="", task="text")])
        texts, details = model.generate(
            batch["images"].to(device), batch["sizes"].to(device), ["text"],
            max_new_tokens=96, caps=[min(96, infer.token_budget("text", *image.shape[:2]))],
            return_info=True,
        )
        return texts[0], len(details[0]["tokens"]), details[0]["stop"]

    return run


def v1(device, capped=False, observer=None, check_natural=False):
    import torch
    from bluemagpie_v1 import MODEL, PIN, digest, verify

    verify(MODEL, speaker=False)
    for folder, commit, files in [
        (LOCAL / "BlueMagpie-TTS", PIN["commit"], PIN["source_sha256"]),
        (LOCAL / "Barbet", PIN["barbet"], PIN["barbet_sha256"]),
    ]:
        checkout(folder, commit)
        for name, expected in files.items():
            require(digest(folder / name) == expected, name)
        sys.path.insert(0, str(folder / "src"))
    from bluemagpie.model import AudioVAEV2, BlueMagpieConfig, BlueMagpieModel
    from transformers import PreTrainedTokenizerFast

    def load(name):
        return torch.load(MODEL / name, weights_only=True, map_location="cpu", mmap=True)

    # Select FP32 before allocating KV state, including on CPU.
    config = BlueMagpieConfig.model_validate_json((MODEL / "config.json").read_bytes())
    config.dtype = "float32"
    tok = PreTrainedTokenizerFast(tokenizer_file=str(MODEL / "tokenizer.json"))
    vae = AudioVAEV2(config=config.audio_vae_config)
    vae.load_state_dict(load("audiovae.pth"), strict=True)
    model = BlueMagpieModel(config, tok, vae, device=device)
    missing, extra = model.load_state_dict(load("pytorch_model.bin"), strict=False)
    absent = {k for k in missing if not k.startswith("audio_vae.")}
    expected = {"stop_progress_scale", "stop_progress_bias", "spk_res_gate",
                "spk_to_res.bias", "spk_to_res.weight"}
    expected.update(f"remaining_head.{i}.{p}" for i in (0, 2) for p in ("bias", "weight"))
    require(absent == expected and not extra, "unexpected V1 weights")
    model.to(device).eval()
    require(model._runtime_dtype() == torch.float32 and config.dtype == "float32", "V1 dtype")
    if observer:
        observer.v1(model)

    def run(seed=314159, *, trace=False):
        audio, info = model.generate(
            target_text=LINE, speaker_centroid=None, generation_seed=seed, cfg_value=2.0,
            inference_timesteps=10, max_len=18 if capped else 160,
            collect_stop_probs=True, return_info=True,
        )
        if trace:
            return audio.cpu().reshape(-1).numpy(), info
        if check_natural:
            require(info["retry_count"] == 0 and info["stop_reason"] == "stop_hysteresis",
                    "V1 failed to stop naturally")
        return audio.cpu().numel(), info["generated_steps"]

    return run


def v2(device, fixed=False, observer=None, check_natural=False):
    import torch
    import magpie_engine

    magpie_engine.prepare()
    import engine

    model = engine.Engine(device=device, flow_dtype=torch.float32)
    if observer:
        observer.v2(model, engine._watermark)

    def run(seed=17, *, trace=False):
        audio, info = model.synth(
            LINE, no_reference="prior", seed=seed, steps=8, cfg=2.5, max_chars=60,
            duration=2.68 if fixed else None, fit="fill" if fixed else "auto", continuity=False,
        )
        require(
            info["voice_source"] == "prior"
            and info["watermark"]["note"] == "AI-generated speech",
            "missing voice prior or watermark",
        )
        if trace:
            return audio, info
        if check_natural:
            chunk, = info["chunks"]
            require(info["overflow_seconds"] == 0 and chunk["ticks"] % 2 == 0
                    and len(audio) == chunk["ticks"] * 160, "V2 natural workload changed")
        if fixed:
            require(info["overflow_seconds"] == 0, "utterance did not fit")
            ticks = [c["ticks"] for c in info["chunks"]]
            require(ticks == [268] and len(audio) == 42880, "changed acoustic workload")
            return len(audio), [ticks[0] // 2]
        return len(audio)

    return run


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="0")
    import torch

    name, device, *mode = sys.argv[1:]
    observer = None
    check_natural = mode == ["tts-auto-mps"]
    if check_natural:
        require(name in ("v1", "v2") and device == "mps", "invalid MPS noise comparison")
        pin = json.loads((ROOT / "references/bluemagpie-mps.json").read_text())[name]
        require(torch.version.git_version == pin["revision"], "MPS RNG reference revision changed")
    elif mode:
        from stage_profile import Observer, DEVICES
        require(mode == ["stages"] and DEVICES.get(name) == device, "invalid stage profile")
        observer = Observer(torch.mps.synchronize if device == "mps" else lambda: None)
    require(device in ("cpu", "mps"), "unknown backend")
    if device == "mps":
        require(torch.backends.mps.is_available(), "MPS unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    stamps = []
    loaders = {
        "barbet": barbet,
        "flash": lambda d: asr(d, True),
        "flash-profile": lambda d: asr(d, True, stamps),
        "blackbear": lambda d: asr(d, False),
        "sikadeer": lambda d: sikadeer(d, observer),
        "v1": lambda d: v1(d, check_natural=check_natural),
        "v2": lambda d: v2(d, check_natural=check_natural),
        "v1-capped": lambda d: v1(d, capped=True, observer=observer),
        "v2-fixed": lambda d: v2(d, fixed=True, observer=observer),
    }
    with torch.no_grad():
        run = loaders[name](device)
        require(torch.get_num_threads() == 4, "check CPU thread count")
        print("ready", flush=True)
        for line in sys.stdin:
            if observer:
                observer.reset()
            if device == "mps":
                torch.mps.synchronize()
            start = time.perf_counter_ns()
            result = run()
            if device == "mps":
                torch.mps.synchronize()
            end = time.perf_counter_ns()
            ms = (end - start) / 1e6
            row = {"ms": ms, "result": result}
            if observer:
                row["profile"] = observer.report(name, start, end)
            if name == "flash-profile":
                row["at_ms"] = [(t - start) / 1e6 for t in stamps]
            print(json.dumps(row, ensure_ascii=False), flush=True)
