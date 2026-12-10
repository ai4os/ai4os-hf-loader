# Dockerfile may have following Arguments:
# tag - tag for the Base image
# branch - user repository branch to clone, i.e. test (default: main)
#
# To build the image:
# $ docker build -t <dockerhub_user>/<dockerhub_repo> --build-arg arg=value .
# or using default args:
# $ docker build -t <dockerhub_user>/<dockerhub_repo> .
#
# Be Aware! For the Jenkins CI/CD pipeline,
# input args are defined inside the JenkinsConstants.groovy, not here!

ARG tag=2.14.1-cuda12.6-cudnn9-runtime

FROM pytorch/pytorch:${tag}

LABEL maintainer='Fahimeh Alibabaei'
LABEL version='0.0.1'
# Support for inference of Hugging Face models on the marketplace.

# What user branch to clone [!]
ARG branch=main

# Install Ubuntu packages
# - gcc is needed in Pytorch images because deepaas installation might break otherwise (see docs)
# - ffmpeg decodes the audio files of the audio tasks
# - tesseract-ocr reads the words of documents for document question
#   answering with LayoutLM-like models
# - espeak-ng turns text into phonemes for text-to-audio with VITS models
#   (through the phonemizer Python package)
RUN DEBIAN_FRONTEND=noninteractive apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    git \
    curl \
    ffmpeg \
    tesseract-ocr \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# The PyTorch image (Ubuntu 24.04) installs torch into the system Python, which
# is marked "externally managed" (PEP 668). Install our packages there too, so
# they use that torch instead of bringing a second one.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_NO_CACHE=1

# uv installs the Python packages: it resolves all of them together (two
# separate pip installs downgraded huggingface-hub below what transformers
# needs) and is much faster than pip
RUN python3 --version && \
    pip3 install --no-cache-dir uv

# torchcodec (video decoding) must match the image's torch and CUDA: the
# default PyPI wheel is built for CUDA 13, so take it from PyTorch's CUDA 12.6
# index, like torch itself. Change cu126 together with the base image tag.
RUN uv pip install --index-url https://download.pytorch.org/whl/cu126 torchcodec

# Set LANG environment
ENV LANG=C.UTF-8

# Set the working directory
WORKDIR /srv

# Disable FLAAT authentication by default
ENV DISABLE_AUTHENTICATION_AND_ASSUME_AUTHENTICATED_USER=yes

# Initialization scripts
# deep-start can install JupyterLab or VSCode if requested
RUN git clone https://github.com/ai4os/deep-start /srv/.deep-start && \
    ln -s /srv/.deep-start/deep-start.sh /usr/local/bin/deep-start

# Necessary for the Jupyter Lab terminal
ENV SHELL=/bin/bash

# Model to serve: any eligible Hugging Face repository id.
# The platform overrides it at deployment time.
ENV MODEL_NAME="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
# Where the models are downloaded to. Set it to a folder of the mounted
# storage to keep the download between deployments.
ENV HF_HOME=/srv/hf-cache
# Never send usage telemetry to the Hub
ENV HF_HUB_DISABLE_TELEMETRY=1

# Install user app from GitHub (the Jenkinsfile passes the branch being built)
RUN git clone -b $branch --depth 1 https://github.com/ai4os/ai4os-hf-loader.git && \
    cd ai4os-hf-loader && \
    uv pip install -e . -r requirements-ui.txt && \
    chmod +x entrypoint.sh

# Fail the build if the libraries do not fit together (e.g. a torchcodec
# built for another torch version, or FFmpeg libraries it cannot load)
RUN python3 -c "import torch, torchvision, torchcodec, transformers, timm, sentence_transformers; \
import huggingface_hub; \
print('torch', torch.__version__, '| torchcodec', torchcodec.__version__, \
'| transformers', transformers.__version__, '| hub', huggingface_hub.__version__)" && \
    python3 -c "import phonemizer; print('phonemizer', phonemizer.__version__)" && \
    tesseract --version | head -1 && ffmpeg -version | head -1 && \
    espeak-ng --version

# Open ports: web UI (80), DEEPaaS (5000), Monitoring (6006), Jupyter (8888)
EXPOSE 80 5000 6006 8888

# Launch deepaas. ENTRYPOINT (not CMD) because the platform overrides CMD.
ENTRYPOINT ["/srv/ai4os-hf-loader/entrypoint.sh"]
