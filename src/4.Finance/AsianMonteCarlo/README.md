# Asian option Monte Carlo benchmark

This example prices an arithmetic-average Asian call on a 512-step risk-neutral binomial model. It compares a multithreaded C# CPU implementation with SIMD, the C# kernel compiled by the free edition of Hybridizer, and a handwritten CUDA C++ kernel. All three use the same deterministic paths, FP32 path arithmetic, and FP64 accumulation. The RNG is for reproducible benchmarking, not validated for production pricing.

## Run on Linux

You need an NVIDIA GPU and driver, CUDA 12.6, .NET 8, a C++ compiler, Make, and Python 3 for the summaries. CUPTI is needed only for kernel profiling.

~~~sh
dotnet tool install --global Hybridizer --version 7.6.3
export PATH="$HOME/.dotnet/tools:/usr/local/cuda/bin:$PATH"

bash demo.sh          # quick comparison: 33,554,432 paths
bash demo.sh long     # demo: one measured call at 1.1 billion paths
bash demo.sh measure  # repeat the reference run and profile the GPU kernels
~~~

`SIZES`, `BLOCKS`, `THREADS`, and `CUDA_ARCH` control workload and launch geometry. The default GPU architecture is `sm_86` and both GPU variants use 304 blocks of 256 threads. SIMD falls back to scalar on unsupported hosts; set `MC_CPU_SCALAR=1` to explicitly use the scalar implementation. Only the handwritten CUDA reference is checked into this repository.

## Standalone C++/CUDA executable

This variant links the handwritten CUDA kernel directly into a C++ executable. It does not need .NET, Hybridizer, or the shared library. It is an optional additional baseline; the three-way comparison above still uses the same C# host for both GPU implementations.

~~~sh
make -C native standalone CUDA_ARCH=sm_86
./native/mc-native 33554432 304 256 5 3
~~~

Arguments are paths, blocks, threads per block, measured calls, and warmup calls. The executable emits CSV with a cpp-native mode. It uses the same CUDA allocations, copies, grid, and final reduction order as the P/Invoke variant, but times from the C++ host. The call_ms field measures launch and copy-back; end_to_end_ms adds the final reduction and discount. Both exclude one-time setup and warmups. The existing three-way CSV summarizer expects exactly its original three modes; keep the standalone CSV separate.

## Reference run

Linux, Ryzen 7 5800X (8 cores, 16 hardware threads, AVX2), RTX 3060 Ti, CUDA 12.6, Hybridizer 7.6.3, CUDAImports 3.7.1. Results are medians, for this system and workload only:

| Variant | End-to-end | GPU kernel |
| --- | ---: | ---: |
| C# CPU, multithreaded AVX2 | 10.010 s | — |
| Hybridizer CUDA | 0.853 s | 0.907 s |
| Handwritten CUDA | 0.887 s | 0.871 s |

End-to-end timing uses five measured calls after two warmup calls. It includes the necessary copies, synchronization and host reduction, but excludes compilation, process startup, and initialization. CUPTI kernel timing uses a separate run (eleven measured launches after three warmups) and should not be subtracted from the wall times. The wall and kernel timings do not support claiming an advantage over handwritten CUDA. The native implementation reuses its GPU buffers; Hybridizer uses standard output-array marshalling.

The summary checks that price and standard error agree across variants. A separate FP64 recurrence on identical draws validates the FP32 arithmetic on 262,144 paths (absolute price difference: 0.00031344 in the reference run).

~~~sh
dotnet managed/bin/Release/net8.0/MonteCarlo.dll verify   # after building
python3 summary.py results/host.csv
python3 summary-kernels.py results                      # after profiling
~~~

The scripts write local files under `results/`, which are ignored by Git.
