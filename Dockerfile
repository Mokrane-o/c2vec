# Start from a clean Ubuntu 22.04 base
FROM ubuntu:22.04

# Prevent interactive prompts during apt installation
ENV DEBIAN_FRONTEND=noninteractive

# Set the installation prefix and add it to PATH inside the container
ENV RISCV=/opt/riscv
ENV PATH=$RISCV/bin:$PATH

# onnx2c dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libprotobuf-dev \
    protobuf-compiler && \
    rm -rf /var/lib/apt/lists/*

# c2rvv dependencies & LLVM repository setup
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    pkg-config \
    wget \
    gnupg \
    lsb-release \
    ca-certificates && \
    wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor > /usr/share/keyrings/llvm.gpg && \
    echo "deb [signed-by=/usr/share/keyrings/llvm.gpg] http://apt.llvm.org/$(lsb_release -cs)/ llvm-toolchain-$(lsb_release -cs)-14 main" > /etc/apt/sources.list.d/llvm-14.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
    clang-14 \
    libclang-14-dev \
    llvm-14-dev && \
    rm -rf /var/lib/apt/lists/*

# 1. Install all required build prerequisites (Toolchain + Spike + PK dependencies)
RUN apt-get update && apt-get install -y \
    autoconf automake autotools-dev curl python3 python3-pip python3-tomli \
    libmpc-dev libmpfr-dev libgmp-dev gawk build-essential bison flex texinfo \
    gperf libtool patchutils bc zlib1g-dev libexpat-dev meson ninja-build git cmake \
    libglib2.0-dev expect device-tree-compiler libslirp-dev libzstd-dev libncurses-dev \
    libboost-all-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp

# 2. Clone and build the riscv-gnu-toolchain (multilib)
RUN git clone https://github.com/riscv/riscv-gnu-toolchain.git && \
    cd riscv-gnu-toolchain && \
    ./configure --prefix=/opt/riscv --enable-multilib && \
    make -j$(nproc) && \
    rm -rf /tmp/riscv-gnu-toolchain

# 3. Clone and build Spike (RISC-V ISA Simulator)
RUN apt-get update && apt-get install -y --no-install-recommends \
    device-tree-compiler \
    libboost-regex-dev \
    libboost-system-dev && \
    git clone https://github.com/riscv-software-src/riscv-isa-sim.git && \
    cd riscv-isa-sim && \
    git submodule update --init --recursive && \
    mkdir build && cd build && \
    ../configure --prefix=/opt/riscv && \
    make -j$(nproc) && \
    make install && \
    rm -rf /tmp/riscv-isa-sim

# 4. Clone and build the RISC-V Proxy Kernel (PK)
RUN git clone https://github.com/riscv-software-src/riscv-pk.git && \
    cd riscv-pk && \
    mkdir build && cd build && \
    ../configure --prefix=/opt/riscv --host=riscv64-unknown-elf && \
    make -j$(nproc) && \
    make install && \
    rm -rf /tmp/riscv-pk

# Set the default working directory for when you enter the container
WORKDIR /workspace