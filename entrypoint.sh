#!/bin/bash
# Start DEEPaaS (port 5000) with the model given in MODEL_NAME and, if
# gradio is installed and HFLOADER_UI is not "false", the web UI (port 80)
# once the API answers.
# The model is downloaded on first start; point HF_HOME to a persistent
# volume (e.g. /storage/hf-cache) to download it only once.
set -e
echo "Serving Hugging Face model: ${MODEL_NAME}"

if [ "${HFLOADER_UI:-true}" = "false" ] || ! python3 -c "import gradio" 2>/dev/null; then
    exec deepaas-run --listen-ip 0.0.0.0 --listen-port 5000
fi

deepaas-run --listen-ip 0.0.0.0 --listen-port 5000 &
API_PID=$!

# Loading a large model can take minutes: wait for the API, not a fixed time.
until curl -sf http://127.0.0.1:5000/v2/models/hfloader/ > /dev/null; do
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "DEEPaaS stopped before it was ready" >&2
        exit 1
    fi
    sleep 5
done

python3 -m hfloader.ui &
UI_PID=$!
# stop the container if either process stops
wait -n "$API_PID" "$UI_PID"
