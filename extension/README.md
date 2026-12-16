# Frozen Qwen3 readout

This supplementary check uses the [Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B) served one local text question at a time. A correct five-step answer requires composing five model predictions. The backbone is fixed. A shared trainable residual matrix changes the digit readout. See the [separate exploratory plan](protocol.md).

## Recreate the local response table

The response table consists of floating-point model outputs for all possible local questions, including a few unreachable combinations. It contains no model weight file. The pinned model is the [Ollama Qwen3 0.6B Q4_K_M distribution](https://ollama.com/library/qwen3:0.6b), published under Apache-2.0. The lower-level dependency is [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98) under its own MIT license. Keep the model and build products outside tracked directories.

These commands use an installed C++17 compiler and CMake. Run from the repository root with the Python environment active.

```sh
mkdir -p work
curl --fail --location --output work/qwen.gguf \
  https://registry.ollama.ai/v2/library/qwen3/blobs/sha256:7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa
git clone https://github.com/ggml-org/llama.cpp.git work/llama
git -C work/llama checkout aa16847d7c49c1094d076dc8e1cdd2413b485a98
cmake -S work/llama -B work/qbuild -DBUILD_SHARED_LIBS=ON \
  -DGGML_METAL=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build work/qbuild --config Release --target llama -j 2
LIB="$PWD/work/qbuild/bin"
c++ -std=c++17 -O2 -Iwork/llama/include -Iwork/llama/ggml/include \
  -L"$LIB" -Wl,-rpath,"$LIB" extension/probe.cpp -lllama -lggml -lggml-base -o work/probe
python -m extension.extract --model work/qwen.gguf --lib "$LIB" \
  --probe work/probe --out work/forward.npz
```

The extractor checks the model's SHA-256 before opening it with the runtime. A sequence starts with empty key and value memory. It verifies that each digit has a single token and that a duplicate first prompt has the same outputs within numerical tolerance. The reference build uses arm64 CPU and two inference threads. Different kernels may change logits and affect decisions near a sampling boundary. Use the recorded `features.npz` for downstream numerical replay.

## Fit the readout

```sh
python -m extension.readout
python -m extension.study gate --root work/qwen
python -m extension.study run --root work/qwen
python -m extension.study report --root work/qwen
```

The development gate evaluates clean learning before allowing a verifier fault. It retains failed warm starts. A nonpassing task has a gate record and no downstream comparison. If a task passes, its units store offsets from the frozen output layer, optimizer moments, archives and generated traces in the same non-executable array formats as the main study. The response table plus the original local context index fully determine the frozen forward pass used by a unit. Testing efficiency in this finite alphabet says little about the cost of unrestricted decoding.

To verify the study's saved response table and completed units, run `python -m extension.verify --root results/qwen --retrain-first`. This verifies the original digit distribution at zero correction, gate selection, panel scores, proposal and replay decisions, state fingerprints, terminal predictions and one complete independent refit for each eligible task. The model inputs and raw output logits stay separate from the primary study.
