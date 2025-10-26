FROM hub.yiqisoft.cn/nvidia/tritonserver:23.07-py3

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir onnxruntime opencv-python==4.6.0.66 -i https://mirror.sjtu.edu.cn/pypi/web/simple