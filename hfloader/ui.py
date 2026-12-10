"""Gradio web UI of the loader, like the one of the ai4life loader.

The UI is a thin client of the DEEPaaS API running in the same container:
it never loads the model itself, so the model is in memory only once. Its
form is built from the model metadata (``hfloader.describe()``, served by
the API), so it follows ``hfloader.tasks`` without a list of its own: an
image model gets an image upload, a text model a text box, and each task
its own options.

Run it after the API has started (``entrypoint.sh`` does this)::

    python -m hfloader.ui            # port 80, or HFLOADER_UI_PORT
"""

import logging
import os

import requests

logger = logging.getLogger(__name__)

API_URL = os.getenv(
    "HFLOADER_API_URL", "http://127.0.0.1:5000/v2/models/hfloader"
)
UI_PORT = int(os.getenv("HFLOADER_UI_PORT", "80"))
TIMEOUT_S = 600  # long audio or big images can take a while on CPU


# --- talking to the API (no gradio needed, tested on their own) -------------
def model_info_from(metadata):
    """Find the `model_info` of `hfloader.describe()` in the API metadata.

    Depending on the DEEPaaS version, the model metadata comes on its own
    or inside a list of models.
    """
    if not isinstance(metadata, dict):
        return None
    if "model_info" in metadata:
        return metadata["model_info"]
    for model in metadata.get("models", []):
        if isinstance(model, dict) and "model_info" in model:
            return model["model_info"]
    return None


def fetch_model_info(api_url=API_URL, session=requests):
    """Ask the API which model it serves and how to call it."""
    response = session.get(f"{api_url}/", timeout=60)
    response.raise_for_status()
    info = model_info_from(response.json())
    if info is None:
        raise RuntimeError("The API metadata has no 'model_info'.")
    return info


def call_predict(info, data, options, api_url=API_URL, session=requests):
    """Send one input to the API and return its JSON answer.

    `data` is the text, or the path of the uploaded image or audio file.
    Options left empty fall back to the defaults of the task.
    """
    params = {k: v for k, v in options.items() if v not in (None, "")}
    headers = {"accept": "application/json"}
    if info["input"] == "text":
        if not data or not str(data).strip():
            return {"error": "Please enter a text."}
        params["text"] = data
        response = session.post(
            f"{api_url}/predict/", params=params, headers=headers,
            timeout=TIMEOUT_S,
        )
    else:
        if not data:
            return {"error": f"Please provide an {info['input_kind']} file."}
        with open(data, "rb") as file:
            response = session.post(
                f"{api_url}/predict/", params=params, headers=headers,
                files={"input_file": file}, timeout=TIMEOUT_S,
            )
    try:
        return response.json()
    except ValueError:
        return {"error": response.text, "status": response.status_code}


def audio_file(result):
    """Save the WAV of a text-to-audio answer to a temporary file.

    Returns its path (for the audio player), or None if there is no audio.
    """
    import base64
    import tempfile

    audio = (result or {}).get("predictions")
    if not isinstance(audio, dict) or audio.get("format") != "wav":
        return None
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as file:
        file.write(base64.b64decode(audio["data"]))
    return file.name


def header_markdown(info):
    """Model, task, licence and exact revision, for the top of the page."""
    sha = info.get("sha") or ""
    return (
        f"### [{info['model_id']}]({info.get('source')})\n"
        f"{info.get('task_description', '')}\n\n"
        f"Task `{info['task']}` · licence `{info.get('license')}` · "
        f"revision [`{sha[:8]}`]({info.get('source')}/tree/{sha})"
    )


# --- the page ---------------------------------------------------------------
def _option_component(gr, name, option):
    label = name.replace("_", " ")
    info = option.get("description")
    default = option.get("default")
    if option.get("choices"):
        return gr.Dropdown(
            option["choices"], value=default, label=label, info=info
        )
    if option["type"] == "bool":
        return gr.Checkbox(value=bool(default), label=label, info=info)
    if option["type"] in ("int", "float"):
        low, high = option.get("minimum"), option.get("maximum")
        if low is not None and high is not None and option["type"] == "float":
            return gr.Slider(low, high, value=default, label=label, info=info)
        return gr.Number(
            value=default, label=label, info=info,
            precision=0 if option["type"] == "int" else None,
        )
    return gr.Textbox(value=default or "", label=label, info=info)


def build_app(info):
    """Build the Gradio page for the model described by `info`."""
    import gradio as gr  # only needed in the container

    names = list(info.get("options", {}))

    speaks = info.get("task") == "text-to-audio"

    def run(data, *values):
        result = call_predict(info, data, dict(zip(names, values)))
        return (result, audio_file(result)) if speaks else result

    with gr.Blocks(title=info["model_id"]) as app:
        gr.Markdown(header_markdown(info))
        with gr.Row():
            with gr.Column():
                if info["input_kind"] == "image":
                    data = gr.Image(type="filepath", label="Image")
                elif info["input_kind"] == "audio":
                    data = gr.Audio(type="filepath", label="Audio")
                elif info["input_kind"] == "video":
                    data = gr.Video(label="Video")
                else:
                    hint = ""
                    if info.get("mask_token"):
                        hint = f"Use {info['mask_token']} for the masked word."
                    data = gr.Textbox(lines=6, label="Text", placeholder=hint)
                options = [
                    _option_component(gr, name, info["options"][name])
                    for name in names
                ]
                button = gr.Button("Run", variant="primary")
            with gr.Column():
                outputs = [gr.JSON(label="Result")]
                if speaks:
                    outputs.append(gr.Audio(label="Audio", type="filepath"))
        button.click(run, inputs=[data, *options], outputs=outputs)
    return app


def main():
    logging.basicConfig(level=logging.INFO)
    info = fetch_model_info()
    build_app(info).launch(server_name="0.0.0.0", server_port=UI_PORT)


if __name__ == "__main__":
    main()
