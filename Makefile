NVCC ?= nvcc
ARCH ?=
ARCH_FLAGS := $(if $(ARCH),-arch=$(ARCH),-gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86)
NVCC_FLAGS = -O3 -use_fast_math $(ARCH_FLAGS) -std=c++17

CLANGXX ?= clang++
MACOS_FLAGS = -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation

.PHONY: all dense qwen4 macos clean

all: vortexq vortexq_qwen4

dense: vortexq
qwen4: vortexq_qwen4

vortexq: vortexq.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

vortexq_qwen4: vortexq_qwen4.cu vortexq_vision.cuh vortexq_prefill.cuh vortexq_dflash2.cuh vortexq_expcache.cuh
	$(NVCC) $(NVCC_FLAGS) $< -o $@

macos: vortexq_qwen4_metal vortexq_qwen4.metallib

vortexq_qwen4_metal: vortexq_qwen4_metal.mm
	$(CLANGXX) $(MACOS_FLAGS) $< -o $@

vortexq_qwen4.metallib: vortexq_qwen4.metal
	xcrun -sdk macosx metal -O3 -ffast-math -c $< -o vortexq_qwen4.air
	xcrun -sdk macosx metallib vortexq_qwen4.air -o $@
	rm -f vortexq_qwen4.air

clean:
	rm -f vortexq vortexq_qwen4 vortexq_qwen4_metal vortexq_qwen4.metallib vortexq_qwen4.air
