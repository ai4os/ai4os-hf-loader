"""Build the catalogue of Hugging Face models supported on AI4EOSC.

Two ways to choose the candidates:

* **Curated** (``--collection``): the models of one or more Hugging Face
  collections, e.g. the models the FLUID-AI use cases nominated. Only
  those models are checked, and a model whose commit has not changed
  since the last catalogue is not checked again. The collection item's
  note (e.g. which use case asked for it) is kept in the catalogue.
* **Most downloaded** (default): for every supported task, the models of
  the Hub are read from the most downloaded one downwards and checked
  against the eligibility rules of ``hfloader.hub``, until enough eligible
  models are found.

Either way the models are written to ``models/filtered_models.json``,
keyed by repository id. This is the
list the dashboard can offer in its model dropdown, and the counterpart of
``filtered_models.json`` in the ai4life loader.

Usage::

    # the 100 most downloaded eligible models of every task
    python -m hfloader.filter_models

    # every eligible model of one task (slow: scans the whole task)
    python -m hfloader.filter_models --tasks image-classification \\
        --per-task 0 --rejected rejected.json

    # the models of a curated collection
    python -m hfloader.filter_models --collection fluid-ai/<slug> \\
        --rejected rejected.json
"""

import argparse
import collections
import dataclasses
import itertools
import json
import logging
import re
import sys
import time

from hfloader import backends, compat, config, hub, tasks

logger = logging.getLogger(__name__)

# Candidates examined per task when --per-task sets a target.
DEFAULT_MAX_CANDIDATES = 1500
# How often to report progress, in examined models.
PROGRESS_EVERY = 500
# Waiting for the Hub rate limit: number of retries and default pause.
RATE_LIMIT_RETRIES = 5
RATE_LIMIT_PAUSE_S = 60

_sleep = time.sleep  # replaced in the tests


def _list_models(api, task, limit):
    """Return an iterator over the models of a task, most downloaded first.

    The listing is lazy: the Hub is asked for the next page only when the
    caller needs more models. `limit` None lists every model of the task.

    The Hub cannot restrict the listing to one library reliably (its
    filters match tags, and e.g. every timm model is also tagged
    "transformers"), so the library is checked on each result instead.
    """
    return itertools.chain.from_iterable(
        _list_hub_task(api, name, limit) for name in tasks.hub_task_names(task)
    )


def _list_hub_task(api, name, limit):
    """The models the Hub lists under one task name (pipeline_tag)."""
    kwargs = {"pipeline_tag": name, "sort": "downloads", "limit": limit}
    try:
        # Older huggingface_hub versions sort ascending without this.
        return iter(api.list_models(direction=-1, **kwargs))
    except TypeError:  # newer versions always sort descending
        return iter(api.list_models(**kwargs))


def _default_library(task):
    """An allowed library that can serve `task`, for models that name none."""
    for library in backends.libraries_for_task(task):
        if library in config.ALLOWED_LIBRARIES:
            return library
    return None


def _precheck(candidate, task):
    """Return the reasons to reject a model that its listing entry shows.

    A listing entry has no file list and may lack other fields. Everything
    it does not say is assumed to be fine here and is checked afterwards
    on the full metadata. This only saves a request to the Hub for models
    that are certainly not eligible.
    """
    spec = hub.spec_from_info(candidate)
    spec = dataclasses.replace(
        spec,
        task=task,
        library=spec.library or _default_library(task),
        license=spec.license or next(iter(config.ALLOWED_LICENSES), None),
        has_safetensors=True,
        size_bytes=None,
    )
    return hub.check_eligibility(spec)


def _is_rate_limit(err):
    """Tell if an error of the Hub client is "429 Too Many Requests"."""
    response = getattr(err, "response", None)
    return getattr(response, "status_code", None) == 429


def _model_info(api, model_id, full=True):
    """Read the metadata of a model, waiting if the Hub says to.

    `full` adds the file sizes and the security scan status; without it
    only the basic metadata (e.g. the current commit) is read.
    """
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            if not full:
                return api.model_info(model_id)
            # The listing has no file sizes, so read the full metadata.
            return hub.model_info_with_scans(api, model_id)
        except Exception as err:
            if not _is_rate_limit(err) or attempt == RATE_LIMIT_RETRIES:
                raise
            headers = getattr(err.response, "headers", None) or {}
            try:
                pause = float(headers.get("Retry-After"))
            except (TypeError, ValueError):
                pause = RATE_LIMIT_PAUSE_S
            logger.info("  rate limit reached, waiting %.0f s", pause)
            _sleep(pause)
    return None  # not reached


def filter_task(api, task, per_task, max_candidates=None):
    """Return (eligible, rejected) models of one task.

    Models are examined from the most downloaded one downwards.

    Arguments:
        per_task -- Stop after this many eligible models. 0 keeps every
            eligible model of the task.
        max_candidates -- Examine at most this many models. 0 means no
            limit. None means DEFAULT_MAX_CANDIDATES, or no limit when
            `per_task` is 0.

    Returns:
        `eligible`, a list of ModelSpec, and `rejected`, which maps a
        repository id to the reasons why it was left out.
    """
    if max_candidates is None:
        max_candidates = DEFAULT_MAX_CANDIDATES if per_task > 0 else 0
    limit = max_candidates if max_candidates > 0 else None

    eligible, rejected = [], {}
    examined = 0
    for candidate in _list_models(api, task, limit):
        if 0 < per_task <= len(eligible):
            break
        examined += 1
        if examined % PROGRESS_EVERY == 0:
            logger.info(
                "  %s: %d examined, %d eligible",
                task,
                examined,
                len(eligible),
            )
        model_id = getattr(candidate, "id", None) or candidate.modelId
        reasons = _precheck(candidate, task)
        if reasons:
            rejected[model_id] = reasons
            continue
        try:
            info = _model_info(api, model_id)
        except Exception as err:  # deleted, renamed, network hiccup...
            rejected[model_id] = [f"metadata could not be read: {err}"]
            continue
        spec = hub.spec_from_info(info)
        reasons = hub.check_eligibility(spec)
        if spec.task != task:
            reasons.append(f"listed under '{task}' but tagged '{spec.task}'")
        if reasons:
            rejected[model_id] = reasons
        else:
            eligible.append(spec)
    return eligible, rejected


def collection_models(api, slugs):
    """Yield (model id, note) for the models of the given collections."""
    seen = set()
    for slug in slugs:
        for item in api.get_collection(slug).items:
            if getattr(item, "item_type", "model") != "model":
                continue  # datasets, spaces and papers can be in a collection
            if item.item_id in seen:
                continue
            seen.add(item.item_id)
            yield item.item_id, (getattr(item, "note", None) or "")


def filter_collection(api, slugs, previous=None):
    """Return (catalogue, rejected) for the models of curated collections.

    A model whose current commit equals the one in `previous` (the last
    catalogue) is kept without checking it again, which costs one small
    request instead of a full metadata read. Models no longer in the
    collections drop out of the catalogue.
    """
    previous = previous or {}
    catalogue, rejected = {}, {}
    reused = 0
    for model_id, note in collection_models(api, slugs):
        try:
            sha = getattr(_model_info(api, model_id, full=False), "sha", None)
            old = previous.get(model_id)
            if old and sha and old.get("sha") == sha:
                catalogue[model_id] = {**old, "note": note}
                reused += 1
                continue
            spec = hub.spec_from_info(_model_info(api, model_id))
        except Exception as err:  # deleted, renamed, gated, network...
            rejected[model_id] = [f"metadata could not be read: {err}"]
            continue
        reasons = hub.check_eligibility(spec)
        if reasons:
            rejected[model_id] = reasons
        else:
            catalogue[spec.model_id] = {**spec.to_dict(), "note": note}
    logger.info(
        "collections: %d eligible (%d unchanged), %d rejected",
        len(catalogue),
        reused,
        len(rejected),
    )
    for reason, count in summarise(rejected):
        logger.info("  %4d x %s", count, reason)
    return catalogue, rejected


def summarise(rejected):
    """Count the rejection reasons, most frequent first.

    Sizes are replaced by "N GB" so that equal reasons group together.
    """
    counter = collections.Counter(
        re.sub(r"[\d.]+ GB", "N GB", reason)
        for reasons in rejected.values()
        for reason in reasons
    )
    return counter.most_common()


def build_catalogue(
    api, task_names, per_task, max_candidates=None, checkpoint=None
):
    """Return (catalogue, rejected) for the given tasks.

    `checkpoint(catalogue, rejected)` is called after every task, so a
    long run can save what it has so far.
    """
    catalogue, rejected = {}, {}
    for task in task_names:
        eligible, task_rejected = filter_task(
            api, task, per_task, max_candidates
        )
        logger.info(
            "%s: %d eligible, %d rejected",
            task,
            len(eligible),
            len(task_rejected),
        )
        for reason, count in summarise(task_rejected):
            logger.info("  %4d x %s", count, reason)
        if per_task > 0 and len(eligible) < per_task:
            logger.info(
                "  fewer than %d: all %d candidates were examined "
                "(see --max-candidates)",
                per_task,
                len(eligible) + len(task_rejected),
            )
        for spec in eligible:
            catalogue[spec.model_id] = spec.to_dict()
        rejected.update(task_rejected)
        if checkpoint is not None:
            checkpoint(catalogue, rejected)
    return catalogue, rejected


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(tasks.SUPPORTED_TASKS),
        choices=tasks.SUPPORTED_TASKS,
        metavar="TASK",
        help="Tasks to include (default: all supported tasks).",
    )
    parser.add_argument(
        "--per-task",
        type=int,
        default=100,
        help="Eligible models to keep per task (default: 100). "
        "0 keeps every eligible model, which scans the whole task.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Most models to examine per task. 0 means no limit. "
        f"Default: {DEFAULT_MAX_CANDIDATES}, or no limit with "
        "--per-task 0.",
    )
    parser.add_argument(
        "--collection",
        action="append",
        default=[],
        metavar="SLUG",
        help="Check only the models of this Hugging Face collection "
        "(e.g. fluid-ai/use-case-models-0123abcd). Can be repeated. "
        "--tasks, --per-task and --max-candidates are then ignored.",
    )
    parser.add_argument(
        "--output",
        default=str(config.FILTERED_MODELS_FILE),
        help="Where to write the catalogue.",
    )
    parser.add_argument(
        "--rejected",
        default=None,
        help="Optional file for the rejected models and the reasons.",
    )
    parser.add_argument(
        "--supported",
        default=None,
        help="Optional file for the model types and timm architectures the "
        "installed libraries support (models/supported_model_types.json), "
        "read by the platform API to check custom models.",
    )
    args = parser.parse_args(argv)
    if args.per_task < 0 or (args.max_candidates or 0) < 0:
        parser.error("--per-task and --max-candidates cannot be negative")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from huggingface_hub import HfApi

    # The Hub client logs every request ("HTTP Request: GET ..."). Drop
    # those lines at the output, whatever level the client sets itself.
    def not_http_noise(record):
        return not record.name.startswith(("httpx", "httpcore"))

    for handler in logging.getLogger().handlers:
        handler.addFilter(not_http_noise)

    def save(catalogue, rejected):
        _write_json(args.output, catalogue)
        if args.rejected:
            _write_json(args.rejected, rejected)

    if args.supported:
        compat.write_supported_table(args.supported)

    api = HfApi(token=config.HF_TOKEN)
    if args.collection:
        try:
            with open(args.output, "r", encoding="utf-8") as file:
                previous = json.load(file)
        except (OSError, ValueError):
            previous = {}
        catalogue, rejected = filter_collection(api, args.collection, previous)
        save(catalogue, rejected)
        logger.info("Wrote %d models to %s", len(catalogue), args.output)
        # an empty catalogue would leave the dashboard dropdown empty
        return 0 if catalogue else 1

    catalogue, _ = build_catalogue(
        api, args.tasks, args.per_task, args.max_candidates, checkpoint=save
    )
    logger.info("Wrote %d models to %s", len(catalogue), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
