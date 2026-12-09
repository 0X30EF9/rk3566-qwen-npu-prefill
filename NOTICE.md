# Project scope and third-party dependencies

This is an independent RK3566 experiment. It uses RKNN Toolkit2's matrix multiplication API under an experimental `llama.cpp` graph hook. It does not contain or enable Rockchip's RKLLM runtime or `.rkllm` model format.

- **llama.cpp b6051:** [upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b6051) and [MIT license at this tag](https://github.com/ggml-org/llama.cpp/blob/b6051/LICENSE). Build it separately. This source package does not vendor the checkout, its headers, or its compiled libraries.
- **RKNN Toolkit2 v2.3.2:** [upstream release](https://github.com/airockchip/rknn-toolkit2/releases/tag/v2.3.2) and [SDK terms at this tag](https://github.com/airockchip/rknn-toolkit2/blob/v2.3.2/LICENSE). Obtain the headers and a compatible AArch64 runtime through Rockchip or the board vendor. No SDK material, runtime `.so`, or kernel driver is included here.
- **Qwen2.5‑Instruct GGUF.** The official repositories list Apache 2.0 for the 0.5B and 1.5B weights. The benchmarks use Q4_K_M for both sizes and Q4_0 for the 1.5B resident CPU service. [0.5B GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) · [1.5B GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)

The project source in this repository is licensed under the MIT License; see [LICENSE](LICENSE). The third-party terms above apply to the respective dependencies.
