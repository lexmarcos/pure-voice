# pure-voice: build for this machine only (Ryzen 5 5600X / Zen 3 + RTX 3080 / sm_86).
CUDA    ?= /usr/local/cuda
NVCC    := $(CUDA)/bin/nvcc
CC      := gcc
# no -ffast-math: post-processing and the duration estimator are bit-exact with Python (src/post.c refuses it)
CFLAGS  := -O3 -march=znver3 -std=c11 -Wall -Wextra -Wno-unused-parameter -I$(CUDA)/include
NVFLAGS := -O3 -arch=sm_86 -std=c++17 -Xcompiler -Wall
LDLIBS  := -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcublasLt -lcublas -lcudart -lstdc++ -lm
UV      := uv run --project bench
export HF_HUB_OFFLINE := 1
PY      := $(UV) python -I

B := build
OBJ := $(B)/engine.o $(B)/gemm.o $(B)/kernels.o $(B)/text.o $(B)/post.o $(B)/pvf.o

all: $(B)/purevoice $(B)/purevoice-tune $(B)/libpurevoice.a

$(B):
	mkdir -p $(B)

$(B)/%.o: src/%.cu src/*.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(B)/%.o: src/%.c src/*.h include/purevoice.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@

$(B)/libpurevoice.a: $(OBJ)
	ar rcs $@ $^

$(B)/purevoice: tools/purevoice-cli.c $(B)/libpurevoice.a
	$(CC) $(CFLAGS) $< $(B)/libpurevoice.a $(LDLIBS) -o $@

$(B)/purevoice-tune: tools/purevoice-tune.c $(B)/gemm.o
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

# --- models (weights from the HF cache: k2-fsa/OmniVoice) and reference voice
models: models/omnivoice-f16.pvf models/omnivoice-f32.pvf
models/omnivoice-%.pvf: tools/convert.py tools/tok_tensors.py tools/pvf.py
	timeout 1800 $(PY) tools/convert.py --dtype $* -o $@
# the GEMM table measured on this GPU (rerun after changing driver/CUDA)
tune: $(B)/purevoice-tune
	timeout 3600 $(B)/purevoice-tune -o models/omnivoice-f16.pvf.tune

# --- fidelity
# Against bench/ref_omnivoice.py (f32, which matches OmniVoice.generate() in f32: make check-ref), cases in tests/ref:
#   f32: probe at step 16 and the 32 steps from the reference states with no difference other than a numerical
#        tie (margin < 1e-3); decoder error <= 1e-4 of peak.
#   f16: up to 1% unexplained differences (HF fp16, which estudio runs, misses the argmax at ~5.6% of the probe
#        positions; this engine at ~0.5%), |dlp| <= 0.05, decoder (f32) <= 1e-4.
#   tests/ref with 32 steps (the estudio default) and tests/ref16 with 16. Process VRAM limits (weights, arenas for
#   the 21 s case, workspaces and CUDA context): f32 2700 MiB, f16 1800 MiB.
F16CHK := --gap 2e-2 --sel 1e-2 --max-diff 0.01 --max-lp 0.05 --max-err 1e-4 --max-vram-mib 1800
check: all
	for r in tests/ref tests/ref16; do \
	  timeout 1800 $(B)/purevoice -m models/omnivoice-f32.pvf --check $$r --max-vram-mib 2700 || exit 1; \
	  timeout 1800 $(B)/purevoice -m models/omnivoice-f16.pvf --check $$r $(F16CHK) || exit 1; \
	done
	timeout 900 $(PY) tests/text_check.py
	timeout 900 $(PY) tests/post_check.py --quick

# the reference against HF's OmniVoice.generate() (f32, injected noise) and regeneration of the cases
check-ref:
	timeout 1800 $(PY) bench/ref_omnivoice.py --hf-check
ref:
	timeout 1800 $(PY) bench/ref_omnivoice.py --dump tests/ref
	timeout 1800 $(PY) bench/ref_omnivoice.py --dump tests/ref16 --steps 16

bench: all
	timeout 900 $(B)/purevoice -m models/omnivoice-f16.pvf --bench tests/ref -n 7

clean:
	rm -rf $(B)

.PHONY: all models tune check check-ref ref bench clean
