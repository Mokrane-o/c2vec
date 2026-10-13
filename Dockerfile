# Use Ubuntu 22.04 as the base image
FROM ubuntu:22.04

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install build essentials and runtime dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        libprotobuf-dev \
        protobuf-compiler \
        libprotobuf23 \
        libgomp1 \
        ca-certificates \
        && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /workspace

# OPTION A: Clone fresh from repository (replace with your repo URL)
# Uncomment this if you want to test with a fresh clone:
# RUN git clone --recursive https://github.com/kraiskil/onnx2c.git . && \
#     git submodule update --init --recursive

# OPTION B: Copy local files (current method)
COPY . .

# Ensure submodules are fully initialized
RUN echo "Initializing submodules..." && \
    git submodule sync --recursive && \
    git submodule update --init --recursive && \
    echo "Submodule status:" && \
    git submodule status && \
    echo "Checking for submodule content..." && \
    find . -path "*/.git" -type f | head -10 || echo "No submodule git files found"

# Build the project in a clean build directory
RUN mkdir -p build && \
    cd build && \
    cmake -DCMAKE_BUILD_TYPE=Release .. && \
    make -j$(nproc) onnx2c && \
    # Verify the binary was built successfully
    test -f onnx2c && \
    chmod +x onnx2c && \
    echo "Build successful! Binary info:" && \
    ls -lh onnx2c && \
    echo "Checking shared library dependencies:" && \
    ldd onnx2c || echo "Warning: ldd check failed"

# Add the built binary to PATH for convenience
ENV PATH="/workspace/build:${PATH}"

# Set default command to open an interactive shell
CMD ["/bin/bash"]