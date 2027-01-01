# seventy as a container image: the release wheel on Ubuntu 24.04. PyTorch brings its own CUDA 12.9 libraries; the
# NVIDIA Container Toolkit brings the driver. PyTorch is a layer of its own, so a new seventy release changes only the
# small last layers.
#   docker build --build-arg SEVENTY_VERSION=2.1.2 -t cr.hf.co/ruleryak/seventy:2.1.2 .
#   docker run --gpus all --ipc host -p 8270:8270 -p 127.0.0.1:8000:8000 \
#     -v ~/.cache/huggingface:/root/.cache/huggingface -v seventy-state:/state cr.hf.co/ruleryak/seventy:2.1.2
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive UV_PYTHON_INSTALL_DIR=/opt/python UV_NO_CACHE=1
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ARG TORCH_VERSION=2.10.0
RUN uv venv --python 3.12 /opt/seventy && \
    uv pip install --python /opt/seventy --torch-backend=cu129 "torch==${TORCH_VERSION}"
ARG SEVENTY_VERSION=2.1.2
RUN uv pip install --python /opt/seventy --torch-backend=cu129 \
    "seventy @ https://github.com/Ruleryak/seventy/releases/download/v${SEVENTY_VERSION}/seventy-${SEVENTY_VERSION}-py3-none-manylinux_2_28_x86_64.whl"
LABEL org.opencontainers.image.title="seventy" \
      org.opencontainers.image.description="LLM inference engine for NVIDIA V100 GPUs, with its control panel" \
      org.opencontainers.image.source="https://github.com/Ruleryak/seventy" \
      org.opencontainers.image.version="${SEVENTY_VERSION}" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV PATH=/opt/seventy/bin:$PATH SEVENTY_HOME=/state
VOLUME ["/state"]
EXPOSE 8270 8000
ENTRYPOINT ["seventy"]
CMD ["panel", "--host", "0.0.0.0"]
