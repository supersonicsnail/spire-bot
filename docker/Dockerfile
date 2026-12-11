# Build + run environment for the Spire Bot simulator and training code.
# Python 3.12 so the compiled sts_env module and PyTorch share one interpreter.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git ninja-build \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy gymnasium setuptools  # setuptools: distutils shim for the old pybind11 submodule

WORKDIR /work

# PyTorch with CUDA (the host driver 580 supports CUDA 13; cu128 wheels run on it).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
