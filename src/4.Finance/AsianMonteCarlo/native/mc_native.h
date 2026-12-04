#pragma once

extern "C" int mc_create(int blocks, int threads, void** state);
extern "C" int mc_run(void* state, int paths, double* sum, double* sum_sq, float* kernel_ms);
extern "C" int mc_destroy(void* state);
