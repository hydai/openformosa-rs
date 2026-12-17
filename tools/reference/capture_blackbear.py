"""Generate deterministic, local-only BlackBear integration fixtures with the public ICE code.

Synthetic acoustic weights and Structured SFT exercise the full shapes but cannot recognize speech.
A release run instead needs an authorized, verified snapshot. No Hub code is executed.
"""

import argparse
import json
import subprocess
import sys
from hashlib import file_digest, sha1, sha256
from pathlib import Path

from barbet_case import MODEL, ROOT, prepare, require, save_json, token_hash, versions

PIN = json.loads((ROOT / "references/blackbear-asr.json").read_bytes())
SOURCE = ROOT / ".local/blackbear-asr"
SEED = 64039
STEP = 10240


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check_source():
    def git(*args):
        return subprocess.check_output(["git", "-C", SOURCE, *args], text=True).strip()

    require(
        git("rev-parse", "HEAD") == PIN["commit"]
        and not git("status", "--porcelain", "--untracked-files=no"),
        "check pinned BlackBear code",
    )
    for name, digest in PIN["source_sha256"].items():
        require(fingerprint(SOURCE / name) == digest, name)
    for name in (
        "configuration_barbet.py",
        "modeling_barbet.py",
        "megatron_long_context.py",
    ):
        data = (ROOT / ".local/Barbet/src/barbet" / name).read_bytes()
        pin = PIN["files"]["barbet/" + name]
        require(
            len(data) == pin["bytes"]
            and sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            == pin["git_blob"],
            name,
        )
    sys.path.insert(0, str(SOURCE / "src"))


def verify_release(folder):
    manifest = (folder / "SHA256SUMS").read_bytes()
    pin = PIN["files"]["SHA256SUMS"]
    require(
        len(manifest) == pin["bytes"]
        and sha256(manifest).hexdigest() == pin["sha256"]
        and sha1(f"blob {len(manifest)}\0".encode() + manifest).hexdigest()
        == pin["git_blob"],
        "wrong SHA256SUMS",
    )
    sums = {}
    for line in manifest.decode().splitlines():
        value, name = line.split("  ", 1)
        require(name not in sums and len(value) == 64, "invalid checksum manifest")
        sums[name] = value
    for name in (
        "config.json",
        "encoder_config.yaml",
        "acoustic.safetensors",
        "barbet/model.safetensors",
        "barbet/config.json",
        "barbet/tokenizer.json",
    ):
        path = folder / name
        desc = PIN["files"][name]
        require(
            path.stat().st_size == desc["bytes"]
            and fingerprint(path) == sums[name]
            and desc["sha256"] == sums[name],
            name,
        )
    return sums


def load_model(release):
    check_source()
    import torch
    from blackbear_ice.api import BlackBearASR
    from blackbear_ice.config import ICEConfig
    from blackbear_ice.model import BlackBearICE
    from blackbear_ice.training.twtrain import Core
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    tok, _, barbet = prepare()
    from barbet import BarbetForCausalLM

    sums = verify_release(release) if release else None
    if release:
        print("Verified BlackBear-ASR", PIN["revision"], flush=True)
    # Use the pinned local Barbet implementation, never Python files from the weight directory.
    lm = BarbetForCausalLM.from_pretrained(
        str(MODEL), dtype=torch.float32, local_files_only=True
    ).eval()
    if release:
        state = load_file(str(release / "barbet/model.safetensors"))
        state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
        lm.load_state_dict(state, strict=True, assign=True)
        lm.lm_head.weight = lm.model.embed_tokens.weight
        del state
    torch.manual_seed(SEED)
    ice = BlackBearICE(ICEConfig.load(SOURCE / "configs/encoder.yaml"), lm, tok)
    if release:
        ice.load_acoustic_state_dict(load_file(str(release / "acoustic.safetensors")))
    else:
        # ICE starts with zero modulation. Exercise queries, gates and all three receptive fields.
        for stage in ice.encoder.stages:
            for block in stage:
                for layer in (block.gamma, block.beta, block.gate):
                    layer.reset_parameters()
        ice.bridge.scale.fill_(0.125)
    loss = json.loads((release / "config.json").read_bytes())["loss"] if release else {}
    core = (
        Core(ice, "s3", loss, lm="full", lm_checkpoint=False)
        .requires_grad_(False)
        .eval()
    )
    return BlackBearASR(core, "cpu"), sums, barbet


def capture(out, release):
    import torch
    from safetensors.torch import save_file

    model, sums, barbet = load_model(release)
    from blackbear_ice.api import (
        LANGUAGE_TASK,
        STREAM,
        _extend_committed,
        _forced_start,
        _IncrementalEncoder,
        _mostly_latin,
        load_audio,
        split_at_pauses,
    )
    from blackbear_ice.training.text import TASKS
    from capture_flash import signal, tensor

    core = model.core
    ice = core.ice
    tok, lm = ice.tokenizer, ice.barbet
    out.mkdir(parents=True, exist_ok=False)
    if not release:
        save_file(ice.acoustic_state_dict(), out / "synthetic.safetensors")
    state = sha256()
    for key, values in sorted(ice.acoustic_state_dict().items()):
        state.update(key.encode() + b"\0")
        state.update(values.contiguous().numpy().astype("<f4", copy=False).tobytes())
    card = {
        "kind": "release" if release else "synthetic-ice-sft",
        "source": PIN["commit"],
        "versions": versions(),
        "seed": None if release else SEED,
        "state_sha256": state.hexdigest(),
        "barbet_sha256": sums["barbet/model.safetensors"]
        if sums
        else barbet["weights_sha256"],
        "shapes": {
            n: list(v.shape) for n, v in sorted(ice.acoustic_state_dict().items())
        },
        "cases": [],
    }

    def layer(name, values):
        require(torch.isfinite(values).all(), name)
        return tensor(out, name, values[0].float())

    cases = [
        ("silence", "zh", torch.zeros(1, dtype=torch.int16).numpy(), [], None),
        ("exact", "nan", signal(2 * STEP), [], None),
        ("hotwords", "zh", signal(5 * STEP + 961), ["臺灣", "Metal"], None),
        ("mixed", "auto", signal(STEP + 1), [], "請保留原文中的英文。"),
    ]
    if release:
        speech = ROOT / ".local/flash-real/official"
        import numpy as np

        card.update(
            revision=PIN["revision"], acoustic_sha256=sums["acoustic.safetensors"]
        )
        rows = json.loads((speech / "reference.json").read_bytes())["cases"]
        inputs = {row["name"]: row for row in rows}
        clips = {}
        for tag in ("zh", "nan", "mixed"):
            raw = (speech / f"{tag}-00.s16le").read_bytes()
            require(
                sha256(raw).hexdigest() == inputs[f"{tag}-00"]["pcm_sha256"],
                f"wrong speech-{tag}",
            )
            clips[tag] = np.frombuffer(raw, dtype="<i2").copy()
            cases.append(
                (f"speech-{tag}", "nan" if tag == "nan" else "zh", clips[tag], [], None)
            )
        cases.extend(
            [
                ("speech-hint", "zh", clips["zh"], ["未定"], None),
                ("quiet", "zh", np.zeros(2 * STEP, dtype="<i2"), [], None),
            ]
        )
    for name, lang, pcm, words, instruction in cases:
        task, text = model._instruction(lang, words, None, True, False, instruction)
        require(task == LANGUAGE_TASK[lang], "task")
        prompt = core.conditioner(*TASKS[task]).acoustic_tokens
        wave = torch.from_numpy(pcm)[None]
        length = torch.tensor([len(pcm)])
        mel, plan = core.frontend(wave.float() / 32768, length, 16000)
        enc = core.encode(wave, length, 16000, [task])
        audio = core.bridge.layers(enc["h12"]) * core.bridge.scale
        inc = _IncrementalEncoder(core, task, "cpu")
        sizes = []
        partials = {"Incremental": [], "Replay": []}
        limit = 96 if release else 6
        left = len(pcm) // STEP * STEP
        for i in range(0, left, STEP):
            current = inc.push(pcm[i : i + STEP])
            sizes.append(current.shape[1])
            for mode, events in partials.items():
                committed, previous = events[-1] if events else ("", "")
                is_inc = mode == "Incremental"
                values = (
                    current
                    if is_inc
                    else model._audio_embeddings(pcm[: i + STEP], task)
                )
                part = model._decode(
                    values,
                    STREAM,
                    min(limit, 160),
                    answer=_forced_start(committed) if is_inc else "",
                )
                if lang in ("zh", "nan", "hak") and _mostly_latin(part):
                    part = ""
                events.append((_extend_committed(committed, previous, part), part))
        last = inc.push(pcm[left:], final=True)
        sizes.append(last.shape[1])
        require(audio.shape == last.shape, "incremental length")
        raw = pcm.astype("<i2", copy=False).tobytes()
        (out / f"{name}.s16le").write_bytes(raw)
        case = {
            "name": name,
            "language": lang,
            "words": words,
            "instruction": instruction,
            "samples": len(pcm),
            "pcm_sha256": sha256(raw).hexdigest(),
            "sizes": sizes,
            "mel": layer(name + ".mel", mel),
            "prompt": layer(name + ".prompt", prompt),
            "bridge": layer(name + ".bridge", audio),
            "incremental": layer(name + ".incremental", last),
            "prefix": core.prefix(text),
            "suffix": core.suffix,
            "stream": core.prefix(STREAM),
        }
        for stage, key in enumerate(("h50", "h25", "h12")):
            case[key] = layer(name + "." + key, enc[key])
            _, ends, chunks = plan.stage(2 << stage)
            case[key]["ends"] = ends[0].tolist()
            case[key]["chunks"] = chunks[0].tolist()
        # Observe the actual official greedy decoder including the tied output head.
        logits, ids = [], []

        def observe(_, args, result, ids=ids, logits=logits, name=name):
            values = result[0, : len(tok)].float()
            ids.append(int(values.argmax()))
            if len(ids) == 1:
                logits.append(layer(name + ".first", values[None]))

        handle = lm.lm_head.register_forward_hook(observe)
        case["partials"] = {
            mode: [
                {
                    "committed": sha256(c.encode()).hexdigest(),
                    "partial": sha256(p.encode()).hexdigest(),
                }
                for c, p in events
            ]
            for mode, events in partials.items()
        }
        answer = model._decode(audio, text, limit)
        handle.remove()
        case.update(
            first=logits[0],
            steps=len(ids),
            limit=limit,
            ids=token_hash(ids),
            text=sha256(answer.encode()).hexdigest(),
        )
        card["cases"].append(case)
        print(name, sizes, len(ids), float((last - audio).abs().max()), flush=True)
    if release:
        # Exercise the public multi-window API with an input longer than one session.
        # transcribe() calls load_audio() even for int16 input. Join original WAV
        # samples here, and feed the converted samples to Rust exactly once.
        import wave as wav

        original = {}
        for tag in ("zh", "mixed"):
            path = speech / f"{tag}-00.wav"
            require(
                fingerprint(path) == inputs[f"{tag}-00"]["wav_sha256"], "source WAV"
            )
            with wav.open(str(path), "rb") as f:
                original[tag] = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
            require(
                np.array_equal(load_audio(original[tag], 16000), clips[tag]),
                "PCM conversion",
            )
        gap = np.zeros(16000, dtype="<i2")
        source = np.concatenate(
            [
                original["zh"],
                gap,
                original["mixed"],
                gap,
                original["zh"],
                gap,
                original["mixed"],
            ]
        )
        longer = load_audio(source, 16000)
        require(len(longer) > 30 * 16000, "long audio case")
        (out / "long.s16le").write_bytes(longer.tobytes())
        text = model.transcribe(source, sample_rate=16000, language="zh")
        card["long"] = {
            "samples": len(longer),
            "pcm_sha256": sha256(longer.tobytes()).hexdigest(),
            "spans": split_at_pauses(longer),
            "text": sha256(text.encode()).hexdigest(),
        }
        print("long", card["long"]["spans"], flush=True)
    captions = []
    for parts in [
        ["臺灣，ＡＩ", "臺灣 AI！", "臺灣 AI 人工", "台灣 AI 人工"],
        ["你好", "你好，世界", "你好，世界。", "你好，世界。明天"],
        ["はい", "はい！", "はい！好"],
        ["ＡＢ。測", "ab.測", "ＡＢ，測試"],
        ["1.2", "1．2。"],
    ]:
        previous = committed = ""
        for partial in parts:
            updated = _extend_committed(committed, previous, partial)
            captions.append(
                [committed, previous, partial, updated, _forced_start(updated)]
            )
            previous, committed = partial, updated
    card["captions"] = captions
    long_pcm = signal(65 * 16000 + 17)
    card["pauses"] = {"samples": len(long_pcm), "spans": split_at_pauses(long_pcm)}
    # Save shapes once for the 18 blocks that share a schema.
    shapes = card.pop("shapes")
    layout = {k: v for k, v in shapes.items() if not k.startswith("encoder.stages.")}
    prefix = "encoder.stages.0.0."
    layout["block"] = {
        k[len(prefix) :]: v for k, v in shapes.items() if k.startswith(prefix)
    }
    for i, count in enumerate((4, 6, 8)):
        for j in range(count):
            prefix = f"encoder.stages.{i}.{j}."
            require(
                layout["block"]
                == {
                    k[len(prefix) :]: v
                    for k, v in shapes.items()
                    if k.startswith(prefix)
                },
                prefix,
            )
    require(
        layout == json.loads((ROOT / "references/blackbear-layout.json").read_bytes()),
        "wrong ICE layout",
    )
    save_json(out / "reference.json", card)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--release",
        type=Path,
        help="authorized local FP32 snapshot, omit for synthetic",
    )
    args = parser.parse_args()
    import torch

    with torch.no_grad():
        capture(args.out, args.release)
