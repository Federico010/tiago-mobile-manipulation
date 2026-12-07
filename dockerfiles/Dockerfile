FROM ollama/ollama:latest AS ollama-downloader

FROM ros:humble
ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies
RUN apt-get update && apt-get install -y \
    curl \
    supervisor \
    gnupg2 \
    lsb-release \
    build-essential \
    libtinyxml2-dev \
    libtinyxml2-9 \
    libpulse0 \
    libpulse-mainloop-glib0 \
    libasound2 \
    libxcursor1 \
    libxinerama1 \
    libxi6 \
    libxfixes3 \
    libxrandr2 \
    libxss1 \
    libxxf86vm1 \
    libdrm2 \
    libgbm1 \
    libwayland-egl1 \
    libwayland-client0 \
    libwayland-cursor0 \
    libxkbcommon0 \
    libdecor-0-0 \
    ament-cmake \
    ros-humble-ros-gz-sim \
    ros-humble-laser-filters \
    pulseaudio \
    less \
    lshw \
    && rm -rf /var/lib/apt/lists/*


# Add custom bashrc
COPY configs/bashrc /root/.bashrc_addendum
RUN echo ". ~/.bashrc_addendum" >> ~/.bashrc

RUN mkdir /app
COPY entrypoint.sh /app
RUN chmod +x /app/entrypoint.sh

COPY delayed_start.sh /app
RUN chmod +x /app/delayed_start.sh

# Used to test communication, can be removed at a later date if so desired
RUN apt-get update && apt install -y iputils-ping netcat net-tools

# Base tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates unzip \
    python3-vcstool python3-rosdep python3-colcon-common-extensions \
    ros-humble-gazebo-ros-pkgs \
    ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-slam-toolbox \
    ros-humble-xacro ros-humble-robot-state-publisher ros-humble-joint-state-publisher-gui \
    ros-humble-rmw-cyclonedds-cpp ros-humble-image-view \
    ros-humble-teleop-twist-keyboard

RUN rosdep update

# Gazebo conf
RUN apt-get install -y ros-humble-ros-gz


# ── TIAGo workspace ────────────────────────────────────────────────────────────

ENV WS=/root/tiago_public_ws
RUN mkdir -p ${WS}/src
WORKDIR ${WS}

RUN vcs import --input https://raw.githubusercontent.com/pal-robotics/tiago_tutorials/humble-devel/tiago_public.repos src

RUN rosdep install --from-paths src -y --ignore-src
RUN . /opt/ros/humble/setup.sh && colcon build --symlink-install


# --- Lost-3dsg --------------------------------------------------------------------

COPY requirements.txt /tmp/requirements.txt
COPY l2_decoder.onnx /root/exchange/exchange/src/lost-3dsg/src/perception_module/utils/l2_decoder.onnx
COPY l2_encoder.onnx /root/exchange/exchange/src/lost-3dsg/src/perception_module/utils/l2_encoder.onnx

RUN apt-get install -y pip tmux

RUN apt install ros-humble-image-view -y
RUN apt install ros-humble-audio-common -y
RUN apt install ffmpeg -y
RUN apt install libportaudio2 -y
RUN apt  -y install espeak-ng
COPY --from=ollama-downloader /bin/ollama /bin/ollama
COPY --from=ollama-downloader /usr/lib/ollama /usr/lib/ollama

RUN pip install torchaudio
RUN pip install -r /tmp/requirements.txt
RUN pip install --upgrade "packaging>=24.0"
RUN pip install "kokoro>=0.9.2"
RUN pip install soundfile sounddevice pydantic duckdb
RUN pip install pandas networkx matplotlib scipy plotly

COPY model_cache/gensim-data /root/gensim-data
COPY model_cache/torch /root/.cache/torch
COPY model_cache/huggingface /root/.cache/huggingface
COPY model_cache/ollama /root/.ollama

COPY model_cache/spacy /tmp/spacy-models
RUN pip install --no-cache-dir /tmp/spacy-models/*.whl && \
    rm -rf /tmp/spacy-models


ENV OLLAMA_MODELS=/root/.ollama/models
ENV GENSIM_DATA_DIR=/root/gensim-data
ENV TORCH_HOME=/root/.cache/torch
ENV HF_HOME=/root/.cache/huggingface
ENV HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface/hub
ENV TRANSFORMERS_CACHE=/root/.cache/huggingface/hub

WORKDIR /app/exchange
CMD ["/app/entrypoint.sh"]