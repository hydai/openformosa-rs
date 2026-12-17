"""Prepare pinned public speech and local PyTorch results for the authorized FP32 snapshot."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import wave
from pathlib import Path

import numpy as np
import torch
from capture_flash import PIN, ROOT, check_source, digest, tensor

CORPORA = json.loads((ROOT / "references/flash-speech.json").read_bytes())
FIXED = 40960
MODEL = ROOT / ".local/blackbear-flash-fp32"


def verify_model(directory):
    for name, item in PIN["files"].items():
        path = directory / name
        with path.open("rb") as f:
            if (
                path.stat().st_size != item["bytes"]
                or hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]
            ):
                raise ValueError(f"wrong FP32 file: {name}")
    manifest = json.loads((directory / "manifest.json").read_bytes())["files"]
    if manifest != {
        k: v["sha256"] for k, v in PIN["files"].items() if k != "manifest.json"
    }:
        raise ValueError("release manifest disagrees with pinned snapshot")


def sources(folder, fetch):
    folder.mkdir(exist_ok=True, parents=True)
    for tag, repo in CORPORA.items():
        for name, info in repo["files"].items():
            path = folder / (name if tag == "mixed" else f"{tag}.tar")
            if fetch and not path.exists():
                url = f"https://huggingface.co/datasets/{repo['repo']}/resolve/{repo['revision']}/{name}"
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--max-time",
                        "120",
                        "-o",
                        str(path),
                        url,
                    ],
                    check=True,
                )
            data = path.read_bytes()
            if len(data) != info["bytes"] or digest(data) != info["sha256"]:
                raise ValueError(f"wrong corpus file: {path}")
        if tag == "mixed":
            human = {
                r["file_name"]: r["text"]
                for r in map(
                    json.loads, (folder / "metadata.jsonl").read_text().splitlines()
                )
                if r["source"] == "human"
            }
            for i in range(10):
                name = f"{i + 1:03}.mp3"
                yield tag, i, (folder / name).read_bytes(), human[name]
        else:
            # Read just the chosen audio/transcript pairs in memory. Never unpack a tar.
            with tarfile.open(folder / f"{tag}.tar") as tar:
                stems = sorted(n[:-4] for n in tar.getnames() if n.endswith(".mp3"))
                for i, stem in enumerate(stems[:10]):
                    text = tar.extractfile(stem + ".txt").read().decode("utf-8").strip()
                    if tag == "nan":
                        text = text.partition("（")[0].strip()
                    yield tag, i, tar.extractfile(stem + ".mp3").read(), text


def audio(mp3, path):
    pcm = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=mp3,
        capture_output=True,
        check=True,
    ).stdout
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)


def predict(asr, samples, lang, out, name):
    logits, lengths, chunks = asr._logits([samples], lang, return_chunks=True)
    n = lengths.item()
    logits = logits[0, :n]
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite official logits")
    frames = logits.argmax(-1).tolist()
    ids, _ = asr._collapse(frames)
    x = torch.from_numpy(samples).float()[None] / 32768
    mel, _ = asr.model.frontend(x, torch.tensor([len(samples)]), 16000)
    raw = samples.astype("<i2", copy=False).tobytes()
    (out / f"{name}.s16le").write_bytes(raw)
    return {
        "name": name,
        "language": lang,
        "samples": len(samples),
        "pcm_sha256": digest(raw),
        "mel": tensor(out, f"{name}.mel", mel[0]),
        "logits": tensor(out, f"{name}.logits", logits),
        "frames": frames,
        "ids": ids,
        "chunks": chunks[0, :n].tolist(),
        "text_sha256": digest(asr._decode(ids).encode()),
    }


def capture(args):
    verify_model(args.model)
    check_source()
    from blackbear_flash.api import BlackBearFlash, load_audio
    from blackbear_flash.scoring import collapse, edit_distance, units

    torch.set_num_threads(1)
    asr = BlackBearFlash.from_pretrained(args.model, device="cpu", dtype="float32")
    if {k: v.shape[0] for k, v in asr.model.prompts.items()} != PIN["prompt_rows"]:
        raise ValueError("unexpected prompt lengths")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    meta = {
        "kind": "official-fp32",
        "model_sha256": PIN["files"]["model.safetensors"]["sha256"],
        "source": PIN["commit"],
        "ffmpeg": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cases": [],
        "fixed": [],
    }
    for group, i, mp3, text in sources(args.data, args.fetch):
        lang = "nan" if group == "nan" else "zh"
        name = f"{group}-{i:02}"
        wav = out / f"{name}.wav"
        audio(mp3, wav)
        samples = load_audio(wav)
        row = predict(asr, samples, lang, out, name)
        hypothesis = asr.transcribe(wav, language=lang)
        events = list(asr.stream(wav, language=lang))
        if not events[-1]["final"] or digest(hypothesis.encode()) != row["text_sha256"]:
            raise ValueError(f"{name} reference mismatch")
        ref = units(text)
        row.update(
            group=group,
            units=len(ref),
            edits=edit_distance(ref, collapse(units(hypothesis))),
            wav_sha256=digest(wav.read_bytes()),
            stream_sha256=digest(events[-1]["text"].encode()),
        )
        meta["cases"].append(row)
        # Independent fixed-shape experiment. Crop or zero-pad the waveform before
        # computing the reference on both backends; do not compare to full-clip IDs.
        fixed = np.zeros(FIXED, dtype=np.int16)
        fixed[: min(len(samples), FIXED)] = samples[:FIXED]
        meta["fixed"].append(predict(asr, fixed, lang, out, "fixed-" + name))
        print(
            name,
            len(samples),
            len(row["frames"]),
            len(row["ids"]),
            row["stream_sha256"] == row["text_sha256"],
            flush=True,
        )
    (out / "reference.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--data", type=Path, default=ROOT / ".local/flash-real/data")
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download only the pinned public evaluation clips",
    )
    with torch.inference_mode():
        capture(parser.parse_args())
