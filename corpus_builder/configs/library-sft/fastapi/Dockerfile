FROM python:3.12.8-slim
WORKDIR /workspace
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY test_contracts.py /opt/library-sft/test_contracts.py
