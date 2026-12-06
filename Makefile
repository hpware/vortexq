NVCC ?= nvcc
ARCH ?= sm_86
NVCC_FLAGS = -O3 -use_fast_math -arch=$(ARCH) -std=c++17

.PHONY: all dense qwen4 clean

all: vortexq vortexq_qwen4

dense: vortexq
qwen4: vortexq_qwen4

vortexq: vortexq.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

vortexq_qwen4: vortexq_qwen4.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

clean:
	rm -f vortexq vortexq_qwen4
