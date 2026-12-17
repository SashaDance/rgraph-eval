ARG BASE_IMAGE=pytorch/pytorch:2.7.0-cuda12.6-cudnn9-runtime
FROM python:3.12-slim AS upstream
WORKDIR /src
COPY VERSIONS.json fetch_sources.py ./
RUN python fetch_sources.py

FROM ${BASE_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface MPLCONFIGDIR=/tmp/matplotlib OMP_NUM_THREADS=4
WORKDIR /app
RUN if ! command -v ffmpeg || ! command -v ffprobe || ! command -v gcc; then \
        apt-get update && apt-get install -y --no-install-recommends \
        build-essential ffmpeg libgl1 libglib2.0-0 fonts-dejavu-core ca-certificates \
        && rm -rf /var/lib/apt/lists/*; fi
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --index-url https://pypi.org/simple --retries 5 --timeout 120 -r requirements.txt
COPY --from=upstream /src/sam3/sam3 /opt/sam3/sam3
COPY --from=upstream /src/sam2/sam2 /opt/sam2/sam2
COPY --from=upstream /src/depth_anything_3/src /opt/da3/src
COPY --from=upstream /src/depth_anything_3/da3_streaming /opt/da3/da3_streaming
COPY --from=upstream /src/sam3/LICENSE /opt/sam3/LICENSE
COPY --from=upstream /src/sam2/LICENSE /opt/sam2/LICENSE
COPY --from=upstream /src/depth_anything_3/LICENSE /opt/da3/LICENSE
COPY da3/da3_streaming.py da3/npz_output_process.py /opt/da3/da3_streaming/
ENV PYTHONPATH=/app:/pipeline:/opt/sam3:/opt/sam2:/opt/da3/src
RUN python -c "from sam3.model_builder import build_sam3_video_model; from sam2.build_sam import build_sam2_video_predictor; from transformers import CLIPVisionModelWithProjection" \
    && cd /opt/da3/da3_streaming && python -c "from da3_streaming import DA3_Streaming, load_da3_model"
COPY pipeline/ /pipeline/
COPY config.json /pipeline/config.json
COPY da3/config.yaml da3/container_scene.py /pipeline/da3/
COPY model_download.py /app/
COPY rgraph_eval/ /app/rgraph_eval/
COPY entrypoint.sh /app/
RUN chmod -R a+rX /app /pipeline /opt/da3/da3_streaming
ENTRYPOINT ["bash", "/app/entrypoint.sh"]
CMD ["--help"]
