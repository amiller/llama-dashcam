FROM ubuntu:22.04 AS builder
RUN apt-get update && apt-get install -y build-essential cmake git libcurl4-openssl-dev && rm -rf /var/lib/apt/lists/*

COPY . /src
WORKDIR /src

# CPU deterministic build — matches GPU output bitwise
RUN cmake -B build \
  -DGGML_CUDA=OFF -DGGML_DETERMINISTIC=OFF \
  -DGGML_CPU_REPACK=OFF -DGGML_LLAMAFILE=OFF \
  -DGGML_NATIVE=OFF -DGGML_AVX2=OFF -DGGML_AVX=OFF \
  -DGGML_FMA=OFF -DGGML_F16C=OFF \
  -DCMAKE_C_FLAGS="-mfma" -DCMAKE_CXX_FLAGS="-mfma" \
  && cmake --build build --target llama-det-diag -j$(nproc)

FROM ubuntu:22.04
RUN apt-get update && apt-get install -y libgomp1 libcurl4 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/build/bin/llama-det-diag /usr/local/bin/
COPY --from=builder /src/build/bin/*.so* /usr/local/lib/
ENV LD_LIBRARY_PATH=/usr/local/lib
ENTRYPOINT ["llama-det-diag"]
