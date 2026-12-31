FROM python:3.11-slim

RUN pip install --no-cache-dir numpy==2.0.2 pillow==10.4.0 matplotlib==3.9.4

WORKDIR /workspace
RUN mkdir -p /workspace/inputs /workspace/output
COPY inputs/ /workspace/inputs/
