NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= native

.PHONY: all standalone clean
all: libmcnative.so

libmcnative.so: mc.cu mc_math.h mc_native.h
	$(NVCC) -std=c++17 -O3 --fmad=false -lineinfo -arch=$(CUDA_ARCH) -Xcompiler=-fPIC -shared -o $@ mc.cu

standalone: mc-native

mc-native: mc_main.cpp mc.cu mc_math.h mc_native.h
	$(NVCC) -std=c++17 -O3 --fmad=false -lineinfo -arch=$(CUDA_ARCH) -Xcompiler=-ffp-contract=off -o $@ mc_main.cpp mc.cu

clean:
	rm -f libmcnative.so mc-native
