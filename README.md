# ai4os-hf-loader

Serve models of the [Hugging Face Hub](https://huggingface.co/models) on the
AI4EOSC platform.

One generic container serves the model chosen at deployment time, in the
same way as [ai4os-ai4life-loader](https://github.com/ai4os/ai4os-ai4life-loader)
does for the BioImage Model Zoo. The model is loaded with
`transformers.pipeline()` and exposed through the DEEPaaS API. The
prediction form adapts to the task of the model: an image model gets a file
upload, a text model a text box, and each task its own options.

## Run it

```bash
pip install -e .
export MODEL_NAME="google/vit-base-patch16-224"   # any eligible model
deepaas-run --listen-ip 0.0.0.0
```

Open http://0.0.0.0:5000/ui. The *metadata* method shows the model, its
exact revision, licence, the options of its task and a FAIR4ML record; the
*predict* method runs it.

In the container, a web UI (Gradio) also runs on port 80, like the one of
the ai4life loader. It is a client of the API and builds its form from the
model metadata. To run it outside Docker:

```bash
pip install -r requirements-ui.txt
HFLOADER_UI_PORT=8080 python -m hfloader.ui    # after deepaas-run has started
```

With Docker:

```bash
docker build -t ai4os-hf-loader .
docker run -ti -p 5000:5000 -p 8080:80 -e MODEL_NAME="facebook/detr-resnet-50" ai4os-hf-loader
```

## Configuration

Everything is set with environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Hub repository id of the model to serve |
| `MODEL_REVISION` | latest | Branch, tag or commit to serve |
| `HF_TASK` | the model's `pipeline_tag` | Force a task |
| `HF_TOKEN` | none | Access token, only for gated models |
| `HF_HOME` | `/srv/hf-cache` (Docker) | Download folder; put it on mounted storage to download only once |
| `HFLOADER_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:1`... |
| `HFLOADER_ALLOWED_LIBRARIES` | `transformers` | Comma separated Hub library names (`transformers,timm` is untested) |
| `HFLOADER_ALLOWED_LICENSES` | permissive licences | Comma separated Hub licence ids, `*` for any |
| `HFLOADER_MAX_MODEL_SIZE_GB` | `5` | Largest weights accepted |
| `HFLOADER_ENFORCE_ELIGIBILITY` | `true` | Refuse models that break the rules below |
| `HFLOADER_UI` | `true` | Start the web UI on port 80 (if gradio is installed) |
| `HFLOADER_UI_PORT` | `80` | Port of the web UI |
| `HFLOADER_API_URL` | `http://127.0.0.1:5000/v2/models/hfloader` | API the web UI calls |

## Supported tasks

| Task | Input | Options |
|---|---|---|
| image-classification | image file | `top_k` |
| object-detection | image file | `threshold` |
| image-segmentation | image file | `threshold` (masks are returned as base64 PNG) |
| text-classification | text | `top_k` |
| token-classification | text | `aggregation_strategy` |
| fill-mask | text | `top_k` |
| zero-shot-classification | text | `candidate_labels`, `multi_label` |
| feature-extraction | text | `pooling` |
| automatic-speech-recognition | audio file | `return_timestamps`, `chunk_length_s` |
| audio-classification | audio file | `top_k` |

Every prediction has the same envelope:

```json
{
  "model": "facebook/detr-resnet-50",
  "revision": "<commit sha>",
  "task": "object-detection",
  "predictions": [{"label": "bird", "score": 0.99, "box": {"xmin": 69, "ymin": 171, "xmax": 396, "ymax": 507}}]
}
```

To add a task, write one adapter function and one `TaskSpec` entry in
`hfloader/tasks.py`. Text generation is left out on purpose: the platform
already has a dedicated LLM deployment.

## Which models are eligible

The Hub has no common model specification, so the loader decides from the
repository metadata (`hfloader/hub.py`). A model is served only if

- its task is in the table above and its library is `transformers`,
- it is public and not disabled (gated models need `HF_TOKEN`),
- it needs no code from its repository: `trust_remote_code` is always off,
- it ships `safetensors` weights (no pickle files),
- its licence is on the allow-list,
- its weights are below the size limit, and
- the Hub's security scans (malware, pickle) flagged none of its files.

The rules are checked before a model is loaded, and the commit they were
checked on is the one that is loaded. Only the safetensors weights are
loaded (`use_safetensors=True`), even if the repository also has pickle
files.

## Catalogue for the dashboard

Two ways to choose which models to check:

```bash
# curated: the models of one or more Hugging Face collections
python -m hfloader.filter_models --collection fluid-ai/<slug> --rejected rejected.json

# the 25 most downloaded eligible models of every task
python -m hfloader.filter_models --rejected rejected.json

# every eligible model of one task
python -m hfloader.filter_models --tasks image-classification --per-task 0
```

writes `models/filtered_models.json` (id, task, licence, revision, size,
downloads of each model). It is the counterpart of `filtered_models.json`
in the ai4life loader, and the GitHub workflow `filter_models.yml`
refreshes it every week. The file in the repository is empty until the
script has run once.

**Curated collections** (`--collection`, can be repeated) are the way the
FLUID-AI plan proposes: the use cases nominate models, someone adds them to
a collection of the FLUID-AI organisation (the item note says which use
case asked), and only those models are checked. The note is kept in the
catalogue. A model whose commit has not changed since the last catalogue
is kept without being checked again, and models removed from the
collection drop out. To use it in the weekly workflow, replace the
`--per-task 25` of `.github/workflows/filter_models.yml` with
`--collection <slug> --rejected models/rejected.json`.

In the default mode, models are examined from the most downloaded one
downwards.

| Option | Default | Meaning |
|---|---|---|
| `--tasks` | all | Tasks to include |
| `--per-task` | `25` | Eligible models to keep per task; `0` keeps all of them |
| `--max-candidates` | `500`, no limit with `--per-task 0` | Most models to examine per task; `0` means no limit |
| `--output` | `models/filtered_models.json` | Catalogue file |
| `--rejected` | none | File for the rejected models and the reasons |

`--per-task 0` scans every model of a task. Models that the listing already
shows to be ineligible (library, licence, gated, custom code) cost no extra
request; every other model costs one. The script waits when the Hub
answers "too many requests" (set `HF_TOKEN` for a higher limit), reports
progress every 500 models and saves the files after every task.

## FAIR4ML record

`hfloader/metadata.py` describes the served model as a FAIR4ML /
schema.org JSON-LD record (model, commit, licence, task, base model,
datasets, eligibility result), returned in the metadata as `fair4ml`. It is
meant for the FLUID-AI model registry (T11.3); the mapping is a first draft
to agree with T11.1 (MLDCAT-AP, FAIR4ML).

## Platform integration

`papi/` holds the changes `ai4os/ai4-papi` needs to offer the loader in the
dashboard, mirroring the AI4Life loader: the tool's `user.yaml` (model
dropdown plus a *Custom model id* field), the environment block of its
`nomad.hcl`, and the Python fragments for the catalogue hook and for
checking a custom model id with `hfloader.hub` before deployment.

## Layout

```
hfloader/            model package
  config.py          settings from environment variables
  hub.py             model metadata and eligibility rules
  tasks.py           one adapter per task
  filter_models.py   builds models/filtered_models.json
  metadata.py        FAIR4ML record of the model
  ui.py              web UI (Gradio), a client of the API
  __init__.py        warm(), predict(), describe()
api/                 DEEPaaS interface (installed as hfloader.api)
papi/                changes for ai4os/ai4-papi (dashboard integration)
tests/               run without network, torch, transformers or gradio
```

## Tests

```bash
pip install -e . -r requirements-test.txt
pytest tests
```

The Hub metadata and the pipelines are replaced by fakes, so the tests are
fast and need no download. They do not replace a real run: before a
release, deploy at least one model per task.
