NVCC ?= nvcc
ARCH ?=
ARCH_FLAGS := $(if $(ARCH),-arch=$(ARCH),-gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86)
NVCC_FLAGS = -O3 -use_fast_math $(ARCH_FLAGS) -std=c++17

CLANGXX ?= clang++
MACOS_FLAGS = -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation

.PHONY: all dense qwen4 spark hy41 hy41_spark macos test_progressive clean

all: vortexq vortexq_qwen4

dense: vortexq
qwen4: vortexq_qwen4
hy41: vortexq_hy41

spark:
	$(NVCC) -O3 -use_fast_math -gencode arch=compute_121,code=sm_121 -std=c++17 vortexq_qwen4.cu -o vortexq_qwen4_spark -lcuda -lnvidia-ml

hy41_spark: vortexq_hy41.cu vortexq_hy41_dfly.cuh vortexq_progressive.cuh qwen_pretok.h
	$(NVCC) -O3 -use_fast_math -gencode arch=compute_121,code=sm_121 -std=c++17 vortexq_hy41.cu -o vortexq_hy41_spark

vortexq_hy41: vortexq_hy41.cu vortexq_hy41_dfly.cuh vortexq_progressive.cuh qwen_pretok.h
	$(NVCC) $(NVCC_FLAGS) vortexq_hy41.cu -o $@

vortexq: vortexq.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

vortexq_qwen4: vortexq_qwen4.cu vortexq_vision.cuh vortexq_prefill.cuh vortexq_dflash2.cuh vortexq_expcache.cuh vortexq_progressive.cuh
	$(NVCC) $(NVCC_FLAGS) $< -o $@ -lcuda -lnvidia-ml

test_progressive: test_progressive_cpp.cpp vortexq_progressive.cuh
	g++ -O3 -std=c++17 -Wall -Wextra -Werror test_progressive_cpp.cpp -o test_progressive_cpp
	python3 test_progressive.py
	./test_progressive_cpp

macos: vortexq_qwen4_metal vortexq_qwen4.metallib

vortexq_qwen4_metal: vortexq_qwen4_metal.mm
	$(CLANGXX) $(MACOS_FLAGS) $< -o $@

vortexq_qwen4.metallib: vortexq_qwen4.metal
	xcrun -sdk macosx metal -O3 -ffast-math -c $< -o vortexq_qwen4.air
	xcrun -sdk macosx metallib vortexq_qwen4.air -o $@
	rm -f vortexq_qwen4.air

clean:
	rm -f vortexq vortexq_qwen4 vortexq_qwen4_spark vortexq_hy41 vortexq_hy41_spark vortexq_qwen4_metal vortexq_qwen4.metallib vortexq_qwen4.air test_progressive_cpp
