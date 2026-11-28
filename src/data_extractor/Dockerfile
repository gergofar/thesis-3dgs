# Pinned by DIGEST, not by tag: `python:3.10-slim` is a moving target that Docker Hub
# repoints on every rebuild, so two `make setup-env` runs months apart silently built
# on different bases. The digest names the multi-arch index as of 2026-07-15;
# --platform selects its linux/amd64 entry. (The dataset extracted before this pin
# predates identity recording — its base can no longer be named. From here on, the
# manifest's `extractor_identity` records what built it.)
FROM --platform=linux/amd64 python:3.10-slim@sha256:123f8aa87ae9112f0fccc9b9cc342c79e2f8f1e2b2e10395cd6b2453d1b42bd1

# The producing implementation's identity, baked in at build time (Makefile passes
# them) and written into every manifest the extractor produces.
ARG GIT_COMMIT=unknown
ARG GIT_DIRTY=unknown
ARG BASE_IMAGE=unknown
ENV EXTRACTOR_GIT_COMMIT=$GIT_COMMIT \
    EXTRACTOR_GIT_DIRTY=$GIT_DIRTY \
    EXTRACTOR_BASE_IMAGE=$BASE_IMAGE

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip

# The version is pinned, not floating. `pip install tensorflow waymo-open-dataset-...`
# used to take whatever was newest of each, so the image that produced the dataset could
# not be rebuilt and a rebuild could silently change the extraction. The dataset is an
# input to every reported number; its producer has to be reproducible.
#
# 1.6.5 is the LAST release that actually targets TensorFlow 2.12 — from 1.6.6 on, the
# package still calls itself `-tf-2.12.0` but pins `tensorflow==2.13`. Do not "upgrade"
# to a newer patch without checking that, or pip will quietly install a different
# TensorFlow than the name promises.
#
# Its own dependencies are exact (`tensorflow==2.12`, `numpy==1.23`, …), so they are
# deliberately NOT repeated here: a second pin next to theirs can only ever conflict.
RUN pip install --no-cache-dir waymo-open-dataset-tf-2.12.0==1.6.5

RUN pip install --no-cache-dir \
    opencv-python-headless==4.8.1.78 \
    plyfile==1.0.3 \
    protobuf==3.20.3

# The dataset contract — layout, file formats, camera model, box geometry — shared with
# the training code, so the writer and the reader cannot drift apart. It has no torch
# dependency precisely so it can be installed here without dragging one in.
#
# This is why the build context is the REPOSITORY ROOT, not src/data_extractor:
#   docker build -f src/data_extractor/Dockerfile .
COPY libs/waymo_scene /app/waymo_scene
RUN pip install --no-cache-dir --no-deps /app/waymo_scene

COPY src/data_extractor/extract_waymo_dataset.py /app/extract_waymo_dataset.py

# ENTRYPOINT, not CMD, so `docker run <image> --cameras all` reaches the extractor's CLI
# instead of replacing the command.
ENTRYPOINT ["python", "/app/extract_waymo_dataset.py"]
