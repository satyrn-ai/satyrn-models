ARG BASE_IMAGE=satyrn-pi-harness:3.15
FROM ${BASE_IMAGE}

RUN pip install --no-cache-dir uv \
    && useradd --create-home --shell /bin/bash agent \
    && uv venv --python /usr/local/bin/python /opt/venv

WORKDIR /workspace/repo
COPY repo/ .
ARG INSTALL_CMD
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH} \
    PYTHONDONTWRITEBYTECODE=1
RUN --mount=type=cache,target=/root/.cache/uv bash -ec "$INSTALL_CMD"
COPY prepare_pr.sh /opt/pr_sft/prepare_pr.sh
