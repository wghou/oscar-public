FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute \
    PYTHON=/usr/bin/python \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# System dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    git-lfs \
    curl \
    ffmpeg \
    wget \
    vim \
    software-properties-common \
    libegl1 libgl1 libgles2 \
    openssh-server \
    python3-pip

RUN echo "Port 443" >> /etc/ssh/sshd_config

# install uv
RUN pip install --upgrade pip setuptools \
    && pip install uv

WORKDIR /workspace
RUN git clone https://github.com/wghou/oscar-public.git \
    && cd oscar-public \
    && uv venv --python 3.10 .venv \
    && uv pip install -r requirements_minimal.txt

CMD ["/bin/bash"]
