FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libgl1-mesa-glx libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY atlas_ink_3d /app/atlas_ink_3d
COPY atlas_topo_net /app/atlas_topo_net
COPY compliance /app/compliance
COPY configs /app/configs
COPY data /app/data
COPY open_reader_v5_mit.py /app/open_reader_v5_mit.py
COPY predict_volume.py /app/predict_volume.py
COPY tools /app/tools
COPY tests /app/tests

ENTRYPOINT ["python", "/app/predict_volume.py"]
