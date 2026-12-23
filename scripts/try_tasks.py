"""Try the loader's tasks with real Hugging Face models.

The unit tests (tests/) use fake models. This script downloads one small
real model per task and runs a prediction through the same code a
deployment uses: the Hub check, the download, the library backend and
hfloader.predict(). Use it after changing tasks or backends, and before a
release.

    python scripts/try_tasks.py --list           # the tasks and models
    python scripts/try_tasks.py depth-estimation image-text-to-text
    python scripts/try_tasks.py                  # every task (slow)

Sample inputs are downloaded once into ~/.cache/hfloader-samples. Give
your own files with --image, --audio, --document or --video.

With --save DIR, each answer is also written to DIR: <case>.json, plus the
files it holds as playable or viewable files (the WAV of text-to-audio, the
depth map, the masks), so you can listen to and look at the results.

The models were chosen to pass the loader's rules (licence, safetensors,
no custom code). Each one is a few hundred MB; the video model is 1.5 GB.
"""

import argparse
import gc
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hfloader  # noqa: E402
from hfloader import config, hub  # noqa: E402

SAMPLES = {
    "image": "http://images.cocodataset.org/val2017/000000039769.jpg",
    "audio": (
        "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/"
        "mlk.flac"
    ),
    "document": (
        "https://huggingface.co/spaces/impira/docquery/resolve/"
        "2359223c1837a7587402bda0f2643382a6eefeab/invoice.png"
    ),
    "video": (
        "https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/"
        "val/archery/-Qz25rXdMjE_000014_000024.mp4"
    ),
}
CACHE = Path.home() / ".cache" / "hfloader-samples"

TABLE = (
    "City,Country,Population\n"
    "Lisbon,Portugal,545000\n"
    "Porto,Portugal,232000\n"
)


def _top(result, n=3):
    return ", ".join(
        f"{r.get('label')} {float(r.get('score', 0)):.2f}" for r in result[:n]
    )


# name, model, task override, input kind, options, summary of the result,
# note. The summary raises (or returns a text starting with "!") when the
# result does not look right.
CASES = [
    # --- the tasks added from transformers ---------------------------------
    (
        "zero-shot-image-classification",
        "google/siglip-base-patch16-224",
        None,
        "image",
        {"candidate_labels": "two cats, a dog, a car"},
        lambda r: _top(r),
        "",
    ),
    (
        "zero-shot-object-detection",
        "google/owlvit-base-patch32",
        None,
        "image",
        {"candidate_labels": "cat, remote control", "threshold": 0.1},
        lambda r: f"{len(r)} boxes: "
        + ", ".join(sorted({b["label"] for b in r})),
        "",
    ),
    (
        "zero-shot-audio-classification",
        "laion/clap-htsat-fused",
        "zero-shot-audio-classification",
        "audio",
        {"candidate_labels": "a man speaking, music, a dog barking"},
        lambda r: _top(r),
        "The Hub tags CLAP models 'audio-classification', so the task is "
        "forced here (HF_TASK); no Hub model has this task as its tag.",
    ),
    (
        "depth-estimation",
        "depth-anything/Depth-Anything-V2-Small-hf",
        None,
        "image",
        {},
        lambda r: "depth map {}x{}, depth {:.2f}..{:.2f}".format(
            r["depth_image"]["width"],
            r["depth_image"]["height"],
            r["predicted_depth"]["min"],
            r["predicted_depth"]["max"],
        ),
        "",
    ),
    (
        "image-feature-extraction",
        "facebook/dinov2-small",
        None,
        "image",
        {"pooling": "mean"},
        lambda r: f"embedding of shape {r['shape']}",
        "",
    ),
    (
        "table-question-answering",
        "google/tapas-large-finetuned-wtq",
        None,
        "text:Which city has the largest population?",
        {"table": TABLE},
        lambda r: f"answer: {r[0]['answer']}",
        "",
    ),
    (
        "document-question-answering",
        "impira/layoutlm-document-qa",
        None,
        "document",
        {"question": "What is the invoice number?"},
        lambda r: f"answer: {r[0].get('answer')} "
        f"(score {float(r[0].get('score', 0)):.2f})",
        "Needs Tesseract OCR: brew install tesseract (Mac) / "
        "apt install tesseract-ocr.",
    ),
    (
        "image-text-to-text",
        "HuggingFaceTB/SmolVLM-256M-Instruct",
        None,
        "image",
        {
            "prompt": "Describe this image in one sentence.",
            "max_new_tokens": 40,
        },
        lambda r: f"text: {r['generated_text'].strip()[:120]}",
        "",
    ),
    (
        "mask-generation",
        "facebook/sam-vit-base",
        None,
        "image",
        {"top_k": 3, "points_per_batch": 32},
        lambda r: f"{r['total_masks']} masks, best scores "
        + ", ".join(f"{m['score']:.2f}" for m in r["masks"]),
        "Slow on CPU (a few minutes).",
    ),
    (
        "text-to-audio",
        "kakao-enterprise/vits-ljs",
        None,
        "text:Hello from the AI4EOSC platform.",
        {},
        lambda r: f"{r['duration_s']} s of audio at {r['sampling_rate']} Hz",
        "Tagged 'text-to-speech' on the Hub. VITS models need phonemizer "
        "and espeak-ng (in the Docker image; on a Mac: brew install "
        "espeak-ng).",
    ),
    (
        "video-classification",
        "facebook/vjepa2-vitl-fpc16-256-ssv2",
        None,
        "video",
        {"top_k": 3},
        lambda r: _top(r),
        "1.5 GB model. Labels are Something-Something-v2 actions, not "
        "sports: any plausible action is fine.",
    ),
    # --- the other libraries ------------------------------------------------
    (
        "timm",
        "timm/resnet50.a1_in1k",
        None,
        "image",
        {"top_k": 3},
        lambda r: _top(r),
        "",
    ),
    (
        "timm-embedding",
        "timm/vit_small_patch14_dinov2.lvd142m",
        "image-feature-extraction",
        "image",
        {},
        lambda r: f"embedding of shape {r['shape']} ({r['pooling']} pooling)",
        "",
    ),
    (
        "sentence-similarity",
        "sentence-transformers/all-MiniLM-L6-v2",
        None,
        "text:A cat is sleeping on the sofa.",
        {
            "sentences": "A kitten naps on a couch.\n"
            "The stock market fell today."
        },
        lambda r: ", ".join(f"{s['score']:.2f}" for s in r)
        + ("" if r[0]["score"] > r[1]["score"] else " !similar one not first"),
        "",
    ),
]


def sample(kind, given):
    """Path of the sample file of `kind` (downloaded once)."""
    if given:
        return Path(given)
    url = SAMPLES[kind]
    path = CACHE / f"{kind}{Path(url).suffix}"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"  downloading the sample {kind}: {url}")
        try:
            import httpx

            response = httpx.get(url, follow_redirects=True, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
        except ImportError:
            from urllib.request import urlopen

            with urlopen(url, timeout=60) as response:  # nosec B310
                path.write_bytes(response.read())
    return path


def save(name, answer, folder):
    """Write the answer as JSON, and its base64 files as real files."""
    import base64
    import json

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []

    def extract(value, where):
        if isinstance(value, dict):
            if value.get("encoding") == "base64" and "data" in value:
                path = folder / f"{name}{where}.{value.get('format', 'bin')}"
                path.write_bytes(base64.b64decode(value["data"]))
                written.append(path)
                return {**value, "data": f"saved as {path.name}"}
            return {k: extract(v, f"{where}-{k}") for k, v in value.items()}
        if isinstance(value, list):
            return [extract(v, f"{where}-{i}") for i, v in enumerate(value)]
        return value

    answer = extract(answer, "")
    path = folder / f"{name}.json"
    path.write_text(json.dumps(answer, indent=2, default=str))
    written.insert(0, path)
    for path in written:
        print(f"  saved {path}")


def use_model(model, task):
    """Point the loader at another model, as a new deployment would."""
    config.MODEL_NAME = model
    config.MODEL_REVISION = None
    config.TASK_OVERRIDE = task
    hub.get_model_spec.cache_clear()
    hfloader._PIPELINE = None  # pylint: disable=protected-access
    gc.collect()


def run(case, files, folder=None):
    name, model, task, kind, options, summary, note = case
    print(f"\n=== {name}: {model}")
    if note:
        print(f"  note: {note}")
    start = time.time()
    try:
        use_model(model, task)
        request = dict(options)
        if kind.startswith("text:"):
            request["text"] = kind[5:]
        else:
            request["input_file"] = str(sample(kind, files.get(kind)))
        answer = hfloader.predict(**request)
        text = summary(answer["predictions"])
        if folder:
            save(name, answer, folder)
        ok = not text.startswith("!") and " !" not in text
        print(f"  revision {answer['revision'][:10]}  task {answer['task']}")
        print(f"  {'OK  ' if ok else 'ODD '} {text}")
    except Exception as err:  # pylint: disable=broad-except
        ok = False
        print(f"  FAIL {type(err).__name__}: {err}")
        if os.getenv("HFLOADER_TRACE"):
            traceback.print_exc()
    print(f"  ({time.time() - start:.0f} s)")
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cases", nargs="*", help="cases to run (default: all)")
    parser.add_argument("--list", action="store_true", help="list the cases")
    parser.add_argument(
        "--save", metavar="DIR", help="also write each answer and its files"
    )
    for kind in SAMPLES:
        parser.add_argument(f"--{kind}", help=f"your own {kind} file")
    args = parser.parse_args(argv)

    if args.list:
        for name, model, *_ in CASES:
            print(f"{name:32} {model}")
        return 0
    names = {case[0] for case in CASES}
    unknown = set(args.cases) - names
    if unknown:
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
    chosen = [c for c in CASES if not args.cases or c[0] in args.cases]
    files = {kind: getattr(args, kind) for kind in SAMPLES}

    results = {case[0]: run(case, files, args.save) for case in chosen}
    print("\nSummary:")
    for name, ok in results.items():
        print(f"  {'OK  ' if ok else 'FAIL'} {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
