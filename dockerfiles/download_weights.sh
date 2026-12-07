#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CACHE_DIR="${CACHE_DIR:-./model_cache}"
EFFICIENTVIT_SAM_DIR="$CACHE_DIR/efficientvit_sam_models"
GENSIM_DIR="$CACHE_DIR/gensim-data"
TORCH_CACHE_DIR="$CACHE_DIR/torch"
HF_CACHE_DIR="$CACHE_DIR/huggingface"
OLLAMA_DIR="$CACHE_DIR/ollama"
SPACY_DIR="$CACHE_DIR/spacy"

mkdir -p \
  "$EFFICIENTVIT_SAM_DIR" \
  "$GENSIM_DIR" \
  "$TORCH_CACHE_DIR/hub" \
  "$HF_CACHE_DIR" \
  "$OLLAMA_DIR" \
  "$SPACY_DIR"

download_file() {
  local url="$1"
  local output="$2"

  if [ -s "$output" ]; then
    echo "Già presente: $output"
    return 0
  fi

  mkdir -p "$(dirname "$output")"

  echo "Scarico: $url"

  curl -fL \
    --retry 3 \
    --retry-delay 2 \
    -o "$output" \
    "$url"

  if [ ! -s "$output" ]; then
    echo "ERRORE: file mancante o vuoto: $output" >&2
    exit 1
  fi
}


echo
echo "=== EfficientViT-SAM L2 ==="

download_file \
  "https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/l2_encoder.onnx" \
  "$EFFICIENTVIT_SAM_DIR/l2_encoder.onnx"

download_file \
  "https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/l2_decoder.onnx" \
  "$EFFICIENTVIT_SAM_DIR/l2_decoder.onnx"

cp -f \
  "$EFFICIENTVIT_SAM_DIR/l2_encoder.onnx" \
  ./l2_encoder.onnx

cp -f \
  "$EFFICIENTVIT_SAM_DIR/l2_decoder.onnx" \
  ./l2_decoder.onnx

chmod 644 \
  ./l2_encoder.onnx \
  ./l2_decoder.onnx

echo "Modelli EfficientViT-SAM L2 ufficiali installati:"
ls -lh \
  ./l2_encoder.onnx \
  ./l2_decoder.onnx


echo
echo "=== Word2Vec tramite Gensim ==="

docker run --rm \
  -v "$(pwd)/$GENSIM_DIR:/root/gensim-data" \
  -e GENSIM_DATA_DIR=/root/gensim-data \
  python:3.11-slim \
  bash -lc '
    pip install --no-cache-dir "numpy<2" scipy gensim &&
    python - <<'"'"'PY'"'"'
import gensim.downloader as api

print("Scarico word2vec-google-news-300...")
path = api.load(
    "word2vec-google-news-300",
    return_path=True
)
print("Modello salvato in:", path)
PY
  '


echo
echo "=== Silero VAD ==="

SILERO_ZIP="$TORCH_CACHE_DIR/hub/silero-vad-master.zip"
SILERO_DIR="$TORCH_CACHE_DIR/hub/snakers4_silero-vad_master"

download_file \
  "https://github.com/snakers4/silero-vad/archive/refs/heads/master.zip" \
  "$SILERO_ZIP"

if [ ! -f "$SILERO_DIR/hubconf.py" ]; then
  rm -rf "$TORCH_CACHE_DIR/hub/silero-vad-master"

  python3 -m zipfile -e \
    "$SILERO_ZIP" \
    "$TORCH_CACHE_DIR/hub"

  cp -a \
    "$TORCH_CACHE_DIR/hub/silero-vad-master" \
    "$SILERO_DIR"
fi


echo
echo "=== Kokoro ==="

docker run --rm \
  -v "$(pwd)/$HF_CACHE_DIR:/root/.cache/huggingface" \
  -e HF_HOME=/root/.cache/huggingface \
  -e HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface/hub \
  python:3.11-slim \
  bash -lc '
    pip install --no-cache-dir huggingface_hub &&
    python - <<'"'"'PY'"'"'
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="hexgrad/Kokoro-82M",
    cache_dir="/root/.cache/huggingface/hub"
)

print("Kokoro salvato in:", path)
PY
  '


echo
echo "=== spaCy en_core_web_sm ==="

SPACY_MODEL_FILE="$SPACY_DIR/en_core_web_sm-3.8.0-py3-none-any.whl"

download_file \
  "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
  "$SPACY_MODEL_FILE"

echo "Modello spaCy scaricato:"
ls -lh "$SPACY_MODEL_FILE"


echo
echo "=== Ollama ==="

docker run --rm \
  --entrypoint /bin/sh \
  -v "$(pwd)/$OLLAMA_DIR:/root/.ollama" \
  ollama/ollama:latest \
  -lc '
    ollama serve >/tmp/ollama.log 2>&1 &
    sleep 5
    ollama pull qwen2.5vl:7b
    ollama pull qwen2.5-coder:3b
  '


echo
echo "=== Controllo finale ==="

echo "Word2Vec:"
find "$GENSIM_DIR" -maxdepth 3 -type f | head

echo
echo "Kokoro:"
find "$HF_CACHE_DIR" \
  \( -name "kokoro-v1_0.pth" \
  -o -name "config.json" \
  -o -name "af_heart.pt" \) \
  -print

echo
echo "spaCy:"
find "$SPACY_DIR" -maxdepth 1 -type f -name "*.whl" -print

echo
echo "Download completato."