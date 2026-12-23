"""Write the metadata the loader gives for a Hugging Face model, as JSON.

By default the file is the FAIR4ML record for the model registry, which
holds all of it once. With --full it is everything a deployment returns
("describe"): the Hub's facts, what the model card and config.json say,
the eligibility result and the FAIR4ML record (the same facts in three
views). Only the card and config are downloaded, not the weights.

    python scripts/model_metadata.py dslim/bert-base-NER
    python scripts/model_metadata.py google/vit-base-patch16-224 --out vit.json
    python scripts/model_metadata.py dslim/bert-base-NER --full
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hfloader  # noqa: E402
from hfloader import config, hub  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="owner/name of the model")
    parser.add_argument("--revision", help="branch, tag or commit")
    parser.add_argument("--task", help="force the task (like HF_TASK)")
    parser.add_argument(
        "--out", help="file to write (default: <name>.metadata.json)"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="write everything a deployment returns, not only FAIR4ML",
    )
    args = parser.parse_args(argv)

    config.MODEL_NAME = args.model
    config.MODEL_REVISION = args.revision
    config.TASK_OVERRIDE = args.task
    hub.get_model_spec.cache_clear()

    info = hfloader.describe()
    data = info if args.full else info["fair4ml"]
    suffix = "metadata" if args.full else "fair4ml"
    out = Path(args.out or f"{args.model.split('/')[-1]}.{suffix}.json")
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    print(f"wrote {out}")
    if info.get("not_eligible_because"):
        print("not eligible:", "; ".join(info["not_eligible_because"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
