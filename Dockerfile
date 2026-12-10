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

ARG tag=2.7.1-cuda12.6-cudnn9-runtime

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
RUN DEBIAN_FRONTEND=noninteractive apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    git \
    curl \
    ffmpeg \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Update python packages
RUN python3 --version && \
    pip3 install --no-cache-dir --upgrade pip setuptools wheel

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
    pip3 install --no-cache-dir -e . && \
    pip3 install --no-cache-dir -r requirements-ui.txt && \
    chmod +x entrypoint.sh

# Open ports: web UI (80), DEEPaaS (5000), Monitoring (6006), Jupyter (8888)
EXPOSE 80 5000 6006 8888

# Launch deepaas. ENTRYPOINT (not CMD) because the platform overrides CMD.
ENTRYPOINT ["/srv/ai4os-hf-loader/entrypoint.sh"]
