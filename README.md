# ai4os-hf-loader

Deploy models from the [Hugging Face Hub](https://huggingface.co/models) on the
[AI4OS / AI4EOSC](https://dashboard.cloud.ai4eosc.eu) platform with one click,
without writing a module for each model.

## What a user does

1. In the dashboard's **Tools** catalogue, the user opens *Hugging Face model loader*
   and clicks deploy.
2. In the form, they either pick a model from the **Hugging Face model** dropdown,
   or type any other public model in **Custom Hugging Face model (advanced)**,
   as `owner/name` (`dslim/bert-base-NER`) or as the link to its page
   (`https://huggingface.co/dslim/bert-base-NER`).
3. The platform checks a custom model before deploying it. If it is not
   suitable, the form says why (for example: *its task 'text-generation' is not
   supported; it has no safetensors weights*).
4. The deployment opens a **web UI** (port 80) with the right input for the
   model: an image upload, a text box or an audio upload, plus the task's options.
   The same model is available through the **DEEPaaS API** (port 5000).

Every answer names the exact model version that produced it:

```json
{
  "model": "dslim/bert-base-NER",
  "revision": "<40-character commit SHA>",
  "task": "token-classification",
  "predictions": [
    {"entity_group": "PER", "score": 0.99, "word": "Fahimeh Alibabaei", "start": 0, "end": 17},
    {"entity_group": "ORG", "score": 0.99, "word": "Karlsruhe Institute of Technology", "start": 31, "end": 64}
  ]
}
```

## How it works

```
 Use cases (WP9) nominate models
            │
            ▼
 Hugging Face collection ──weekly──► hfloader.filter_models ──► models/filtered_models.json
 (FLUID-AI organisation)              checks every model,          (id, commit SHA, task,
                                      pins its commit               licence, size; plus
                                                                    models/rejected.json)
                                                │
                                                ▼  read by the platform API (ai4-papi)
 Dashboard form: dropdown (catalogue) or custom model id ──► custom ids checked now
                                                │
                                                ▼  Nomad job with MODEL_NAME,
                                                   MODEL_REVISION (commit), HF_TASK
 Container: checks the model again ─► downloads safetensors at that commit ─► pipeline()
            └─► DEEPaaS API :5000  +  Gradio web UI :80
```

The model is checked three times with the same rules: when the catalogue is
built, when a user types a custom model, and when the container starts. The
commit that was checked is the one that is loaded, so a deployment never
changes behind the user's back when the model's owner uploads a new version.

## Which models can be served

A model is served only if **all** of these hold (`hfloader/hub.py`):

| Rule | Why |
|---|---|
| Its task is one of the ten below | Each task needs an input form and an adapter (`hfloader/tasks.py`) |
| Its library is `transformers` | `pipeline()` can load it with no extra code |
| It is public and not disabled | Gated models need a token (`HF_TOKEN`), not supported on the platform yet |
| It needs no code from its repository | `trust_remote_code` is never enabled: that code would run unreviewed |
| It has `safetensors` weights | Pickle weights (`.bin`, `.pt`) can run code when loaded; only safetensors are loaded |
| Its licence is on the allow-list | Permissive licences only (Apache-2.0, MIT, BSD, CC-BY-4.0, ...) |
| Its weights are at most 5 GB | Fits the platform's CPU/GPU nodes |
| The Hub's security scans found nothing unsafe in its files | Malware and pickle scans (`unsafe` or `caution` on a loadable file) |

| Task | Input | Options | Example model |
|---|---|---|---|
| image-classification | image | `top_k` | `google/vit-base-patch16-224` |
| object-detection | image | `threshold` | `facebook/detr-resnet-50` |
| image-segmentation | image | `threshold` (masks as base64 PNG) | `facebook/detr-resnet-50-panoptic` |
| text-classification | text | `top_k` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` |
| token-classification | text | `aggregation_strategy` | `dslim/bert-base-NER` |
| fill-mask | text | `top_k` | `google-bert/bert-base-uncased` |
| zero-shot-classification | text | `candidate_labels`, `multi_label` | `facebook/bart-large-mnli` |
| feature-extraction | text | `pooling` | `sentence-transformers/all-MiniLM-L6-v2` |
| automatic-speech-recognition | audio | `return_timestamps`, `chunk_length_s` | `openai/whisper-tiny` |
| audio-classification | audio | `top_k` | `superb/wav2vec2-base-superb-ks` |

The example models illustrate each task; check them against the rules before
relying on them. Chat models (text generation) are left out on purpose: the
platform serves them with vLLM in its separate LLM tool.

## The catalogue (`models/filtered_models.json`)

The dropdown shows the models in `models/filtered_models.json`, which the
platform API reads from this repository's `main` branch. The workflow
`.github/workflows/filter_models.yml` rebuilds it every week.

```bash
# curated (the T15.2 plan): only the models of FLUID-AI's collection(s)
python -m hfloader.filter_models --collection <owner>/<collection-slug> \
    --rejected models/rejected.json

# fallback: the 25 most downloaded eligible models of every task
python -m hfloader.filter_models --per-task 25 --rejected models/rejected.json
```

In curated mode, the note of each collection item (for example, which use case
asked for the model) is kept in the catalogue, a model whose commit has not
changed since the last run is not checked again, and models removed from the
collection drop out. `models/rejected.json` lists every model that was left
out, with the reasons, so the use cases can see why.

| Option | Default | Meaning |
|---|---|---|
| `--collection SLUG` | none | Check only this collection's models (can be repeated) |
| `--tasks` | all | Tasks to include (default mode) |
| `--per-task` | `25` | Eligible models to keep per task; `0` keeps all |
| `--max-candidates` | `500` | Most models to examine per task; `0` means no limit |
| `--output` | `models/filtered_models.json` | Catalogue file |
| `--rejected` | none | File for the rejected models and the reasons |

Set `HF_TOKEN` (a read-only token) for higher Hub rate limits; the script also
waits and retries when the Hub answers "too many requests".

## Platform integration

The loader becomes a dashboard tool through two other repositories:

| Repository | What it holds |
|---|---|
| [`ai4os/ai4-papi`](https://github.com/ai4os/ai4-papi) | `etc/tools/ai4os-hf-loader/` (form `user.yaml`, Nomad job `nomad.hcl`); in `ai4papi/utils.py`, `hf_catalog()` reads the catalogue and `check_hf_model()` checks a custom model; the deployment branch in `ai4papi/routers/v1/deployments/tools.py` |
| [`ai4os/tools-catalog`](https://github.com/ai4os/tools-catalog) | this repository as a submodule, which lists the tool in the dashboard; the card's text comes from `ai4-metadata.yml` here |

The platform API's check of a custom model is lighter than the container's: it
checks public, task, `transformers`, safetensors and no custom code, but not the
licence, size or security scans. Those are checked when the container starts, and a
model that fails them stops with the reason in its log.

## Run it yourself

Locally, with Python 3.10 or later:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . -r requirements-test.txt
export MODEL_NAME=google/vit-base-patch16-224
deepaas-run --listen-ip 0.0.0.0 --listen-port 5000
```

Open http://localhost:5000/ui: *metadata* shows the model, its commit, licence,
task options and a FAIR4ML record; *predict* runs it. For the web UI:

```bash
pip install -r requirements-ui.txt
HFLOADER_UI_PORT=8080 python -m hfloader.ui        # once deepaas-run is up
```

With Docker (the image is built from your checkout, so it works with a private
repository):

```bash
docker build --platform linux/amd64 -t ai4os-hf-loader:local .
docker run --rm -p 5000:5000 -p 8080:80 -e MODEL_NAME=dslim/bert-base-NER \
    -v ~/hf_cache:/srv/hf-cache ai4os-hf-loader:local
```

To run a model exactly as the platform would, also set `MODEL_REVISION` (the
commit SHA) and `HF_TASK`.

**On a Mac**, port 5000 is often taken by AirPlay Receiver: use
`--listen-port 5001` and `HFLOADER_API_URL=http://127.0.0.1:5001/v2/models/hfloader`
for the UI. The Docker image is a Linux/CUDA image and runs slowly under emulation
on Apple Silicon.

## Configuration

All settings are environment variables (`hfloader/config.py`).

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Model to serve (`owner/name`) |
| `MODEL_REVISION` | latest | Branch, tag or commit; the platform passes the checked commit |
| `HF_TASK` | the model's `pipeline_tag` | Force a task |
| `HF_TOKEN` | none | Access token, for gated models and higher rate limits |
| `HF_HOME` | `/srv/hf-cache` (Docker) | Download folder; on shared storage, each model downloads once |
| `HFLOADER_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:1`, ... |
| `HFLOADER_ALLOWED_LIBRARIES` | `transformers` | Comma-separated Hub library names |
| `HFLOADER_ALLOWED_LICENSES` | permissive licences | Comma-separated Hub licence ids, `*` for any |
| `HFLOADER_MAX_MODEL_SIZE_GB` | `5` | Largest weights accepted |
| `HFLOADER_ENFORCE_ELIGIBILITY` | `true` | Refuse models that break the rules |
| `HFLOADER_UI` | `true` | Start the web UI on port 80 (if gradio is installed) |
| `HFLOADER_UI_PORT` | `80` | Port of the web UI |
| `HFLOADER_API_URL` | `http://127.0.0.1:5000/v2/models/hfloader` | API the web UI calls |

## FAIR4ML record

The metadata of a deployment includes a `fair4ml` entry (`hfloader/metadata.py`):
a FAIR4ML / schema.org JSON-LD description of the model with its commit, licence
(SPDX), task, base model, training datasets and eligibility result. It is meant
for the FLUID-AI model registry (T11.3). The mapping is a first draft to agree
with T11.1 (MLDCAT-AP, FAIR4ML).

## Development

```
hfloader/            the loader
  config.py          settings from environment variables
  hub.py             model metadata and eligibility rules
  tasks.py           one adapter per task (to add a task: one function + one TaskSpec)
  filter_models.py   builds models/filtered_models.json
  metadata.py        FAIR4ML record
  ui.py              Gradio web UI, a client of the API
  __init__.py        warm(), predict(), describe()
api/                 DEEPaaS interface (installed as hfloader.api)
tests/               offline tests: no network, torch, transformers or gradio
.sqa/                CI test configuration (Jenkins)
```

```bash
pytest tests          # or: tox
```

The tests use fake Hub data and fake pipelines, so they check the logic, not
real models: before a release, deploy at least one model per input type
(image, text, audio).

**CI/CD.** `Jenkinsfile` (shared with the AI4Life loader) runs the checks in
`.sqa/config.yml` (flake8, pytest with coverage, bandit) in a test container
built from the checkout, then, for `main`, `dev`, `release/*` and tags, builds
`Dockerfile` and pushes the image named after this repository (`latest` from
`main`). `JenkinsConstants.groovy` sets the base image for the upstream
AI4OS-Hub pipeline.

## Status and next steps

- Before the first release: make this repository public (the dashboard reads
  `ai4-metadata.yml` and the catalogue from GitHub), have it registered in the
  platform's Jenkins, and rebuild `models/filtered_models.json` with the current
  rules.
- Open the pull requests to `ai4os/ai4-papi` (`dev`) and `ai4os/tools-catalog`,
  then test on [dashboard.dev.ai4eosc.eu](https://dashboard.dev.ai4eosc.eu).
- Later: choosing a version of a custom model (TODO in `ai4-papi`), checking a
  model's package requirements before deployment, a shared download cache,
  gated models with a token.
