"""Changes needed in ai4os/ai4-papi for the Hugging Face loader (DRAFT).

Three additions, each mirroring what exists for the AI4Life loader:

1. ai4papi/utils.py          -> hf_catalog(): read models/filtered_models.json
2. routers/v1/catalog/tools.py, ToolsCatalog.get_config()
                             -> fill the model dropdown
3. routers/v1/deployments/tools.py, create_deployment()
                             -> choose the model (dropdown or custom id),
                                check it, pass it to the Nomad job

Plus the tool folder etc/tools/ai4os-hf-loader/: user.yaml (in this folder)
and nomad.hcl (a copy of the AI4Life one with the env block of
nomad_env.hcl).

For the check of a custom model id, the platform API needs hfloader's rules
but not its heavy dependencies:

    pip install huggingface_hub
    pip install --no-deps "hfloader @ git+https://github.com/ai4os/ai4os-hf-loader"

The fragments below are written to drop into the existing functions; local
names (conf, item_name, user_conf, nomad_template, ...) follow them.
"""

# ---------------------------------------------------------------------------
# 1. ai4papi/utils.py, next to ai4life_catalog()
# ---------------------------------------------------------------------------
from cachetools import TTLCache, cached

HF_CATALOG_URL = (
    "https://raw.githubusercontent.com/ai4os/ai4os-hf-loader/main/"
    "models/filtered_models.json"
)


@cached(cache=TTLCache(maxsize=1024, ttl=6 * 60 * 60))
def hf_catalog():
    """Eligible Hugging Face models: {model_id: {"model_id", "sha", "task", ...}}."""
    r = session.get(HF_CATALOG_URL, timeout=30)  # noqa: F821 (utils.session)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------------------
# 2. ToolsCatalog.get_config(), next to the AI4Life block
# ---------------------------------------------------------------------------
def _fill_hf_dropdown(conf, item_name):
    if item_name == "ai4os-hf-loader":
        models = sorted(utils.hf_catalog())  # noqa: F821
        conf["general"]["model_id"]["options"] = models
        # unlike the AI4Life block, do not fail on an empty catalogue
        conf["general"]["model_id"]["value"] = models[0] if models else ""


# ---------------------------------------------------------------------------
# 3. create_deployment(): a new `elif tool_name == "ai4os-hf-loader":` branch
# ---------------------------------------------------------------------------
from fastapi import HTTPException


def resolve_hf_model(general):
    """Return {"id", "sha", "task"} for the chosen model, or raise HTTP 400.

    Dropdown models come from the catalogue: already checked and pinned.
    A custom id is checked now, with the loader's own rules, so the user
    gets a form error instead of a deployment that fails when it starts.
    """
    from hfloader import hub

    custom = (general.get("custom_model_id") or "").strip()
    if not custom:
        model = utils.hf_catalog().get(general.get("model_id"))  # noqa: F821
        if not model:
            raise HTTPException(
                400, "Choose a model from the list or set a custom model id."
            )
        return {"id": model["model_id"], "sha": model["sha"], "task": model["task"]}

    try:
        spec = hub.spec_from_info(hub.fetch_model_info(custom))
    except Exception as err:  # unknown id, gated, Hub not reachable...
        raise HTTPException(400, f"Cannot read '{custom}' from Hugging Face: {err}")
    reasons = hub.check_eligibility(spec)
    if reasons:
        raise HTTPException(
            400,
            f"'{custom}' cannot be deployed with this tool: " + "; ".join(reasons),
        )
    return {"id": spec.model_id, "sha": spec.sha, "task": spec.task}


def _hf_branch(user_conf, nomad_template):
    # inside create_deployment(), same structure as the AI4Life branch
    model = resolve_hf_model(user_conf["general"])
    return nomad_template.safe_substitute(
        {
            # the same keys as the AI4Life branch (JOB_UUID, NAMESPACE,
            # PRIORITY, OWNER, TITLE, DESCRIPTION, BASE_DOMAIN, HOSTNAME,
            # DOCKER_IMAGE, DOCKER_TAG, CPU_NUM, RAM, DISK, SHARED_MEMORY,
            # GPU_NUM, GPU_MODELNAME), plus:
            "HF_MODEL": model["id"],
            "HF_REVISION": model["sha"],
            "HF_TASK": model["task"],
        }
    )
    # then load_job_conf, GPU handling and submission exactly as for AI4Life.
    # Later (T11.3): send hfloader's FAIR4ML record to the model registry.
