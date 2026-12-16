# Athan ASR service: llama.cpp server running the Raj-1.7B GGUF on CPU.
# Reaches the Athan server over Railway's private network; no public domain
# needed. The Athan server proxies POST /transcribe here.
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake build-essential curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Pinned llama.cpp revision that the Raj GGUF was released for (from
# model/Raj-1.7B/gguf/release.json). It includes Qwen3-ASR audio support
# (mtmd "qwen3a") and the OpenAI-compatible /v1/audio/transcriptions route.
ARG LLAMA_CPP_REV=fb34fc262c1b43f1832c7472429fb2247d650493
WORKDIR /app
RUN git init -q llama.cpp \
    && cd llama.cpp \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch -q --depth 1 origin ${LLAMA_CPP_REV} \
    && git checkout -q FETCH_HEAD \
    # We serve our own UI; skip the bundled web-UI asset check.
    && sed -i 's/message(FATAL_ERROR/message(STATUS/' scripts/ui-assets.cmake \
    && cmake -B build -DGGML_METAL=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
             -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --target llama-server -j"$(nproc)"

# Raj weights (~2.2 GB) baked in so cold starts don't re-download them.
RUN curl -fsSL -o /app/Raj-1.7B-Q8_0.gguf \
        https://huggingface.co/aungzaythant/Raj-1.7B/resolve/main/gguf/Raj-1.7B-Q8_0.gguf \
    && curl -fsSL -o /app/mmproj-Raj-1.7B-Q8_0.gguf \
        https://huggingface.co/aungzaythant/Raj-1.7B/resolve/main/gguf/mmproj-Raj-1.7B-Q8_0.gguf

ENV HOST=0.0.0.0
EXPOSE 8080
# PORT is provided by Railway. -t caps CPU threads (Railway gives a few vCPUs).
CMD ["sh", "-c", "exec /app/llama.cpp/build/bin/llama-server -m /app/Raj-1.7B-Q8_0.gguf --mmproj /app/mmproj-Raj-1.7B-Q8_0.gguf --host 0.0.0.0 --port ${PORT:-8080} -c 4096 -t ${ASR_THREADS:-4}"]
