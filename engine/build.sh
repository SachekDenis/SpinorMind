#!/usr/bin/env bash
# Build the CPU engine, physical emulator, and optionally the CUDA engine on Linux.
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
bin_dir="$repo_root/bin"
cxx=${CXX:-g++}
nvcc=${NVCC:-nvcc}
cpu_only=false
cpu_flags=(-mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni)
cuda_arch=sm_89

usage() {
    printf 'Usage: %s [--cpu-only] [--avx2] [--cuda-arch sm_NN]\n' "${0##*/}"
}

while (($#)); do
    case "$1" in
        --cpu-only) cpu_only=true ;;
        --avx2) cpu_flags=(-mavx2 -mfma -mf16c) ;;
        --cuda-arch)
            if [[ ! ${2:-} =~ ^sm_[0-9]+[af]?$ ]]; then
                usage >&2
                exit 2
            fi
            cuda_arch=$2
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if ! command -v "$cxx" >/dev/null; then
    printf 'C++ compiler not found: %s. Set CXX to a compiler with OpenMP support.\n' "$cxx" >&2
    exit 1
fi
if ! "$cpu_only" && ! command -v "$nvcc" >/dev/null; then
    printf 'CUDA compiler not found: %s. Set NVCC or use --cpu-only.\n' "$nvcc" >&2
    exit 1
fi

mkdir -p -- "$bin_dir"
common_flags=(-std=c++20 -O3 -fopenmp)

printf 'Building SpinorQwen4 CPU engine...\n'
"$cxx" "${common_flags[@]}" "${cpu_flags[@]}" -ffast-math \
    "$repo_root/engine/spinor_qwen4_infer.cpp" -o "$bin_dir/spinor_qwen4_infer"

printf 'Building SpinorMind V5 physical emulator...\n'
"$cxx" "${common_flags[@]}" -mavx2 -mfma -mf16c \
    "$repo_root/emulator/spinor_infer_v5.cpp" -o "$bin_dir/spinor_infer_v5"

if ! "$cpu_only"; then
    printf 'Building SpinorQwen4 CUDA engine (%s)...\n' "$cuda_arch"
    "$nvcc" -ccbin "$cxx" -O3 -arch="$cuda_arch" -std=c++20 \
        -Xcompiler=-O2,-mavx2,-mfma,-mf16c,-fopenmp \
        "$repo_root/engine/spinor_qwen4_gpu.cu" -o "$bin_dir/spinor_qwen4_gpu" -lcublas
fi

printf 'Build succeeded. Binaries are in %s\n' "$bin_dir"
