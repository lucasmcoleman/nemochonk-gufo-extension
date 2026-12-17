#!/usr/bin/env bash
# Builds tests/oracle without gufo's build system, for quick engine work. Usage: build_oracle.sh OUT
set -e; cd "$(dirname "$0")/.."; . ../env.sh; mkdir -p "$(dirname "$1")"; C="/opt/rocm-7.2.2/lib/llvm/bin/clang++ -O3 -march=native -std=c++23 -I../gufo/include -I../gufo --rocm-path=/opt/rocm-7.2.2"
$C -x hip --offload-arch=gfx1151 -Wall -Wno-unused-function -c src/engine.hip -o "$1.engine.o" & a=$!
$C -Wall -c tests/oracle.cpp -o "$1.oracle.o" & b=$!; wait $a; wait $b
$C --hip-link "$1.engine.o" "$1.oracle.o" ../build/libgufo_safetensors.a ../build/libgufo_json.a ../build/src/platform/ffi/rust_bundle/cargo/release/libgufo_rust.a -L/opt/rocm-7.2.2/lib -lamdhip64 -Wl,-rpath,/opt/rocm-7.2.2/lib -lpthread -o "$1"
