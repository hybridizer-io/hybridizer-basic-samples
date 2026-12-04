NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= native

.PHONY: all clean
all: libmcnative.so

libmcnative.so: mc.cu mc_math.h
	$(NVCC) -std=c++17 -O3 --fmad=false -lineinfo -arch=$(CUDA_ARCH) -Xcompiler=-fPIC -shared -o $@ mc.cu

clean:
	rm -f libmcnative.so
