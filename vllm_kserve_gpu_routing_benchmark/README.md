# Self-Hosted Open-Weight LLM (`vLLM` / `SGLang` on Kubernetes `KServe`) & Fast Classifier Cascade Benchmark

This `P1` extension module evaluates production cascade routing between a sub-millisecond word/character n-gram L2 linear classifier and a self-hosted AWQ-quantized open-weight LLM (`Qwen/Qwen2.5-14B-Instruct-AWQ` / `Llama-3.1-8B-Instruct` on `vLLM` + Kubernetes `KServe` `InferenceService`).

## Included Artifacts

- `vllm_kserve_router.py`: Hash-verified training and 3,080-query holdout evaluation across 77 operational intents (`PolyAI Banking77`: `10,003` train / `3,080` test), measuring Top-1 accuracy, Top-3 recall, confidence-thresholded cascade accuracy, `p50`/`p95` latency, AWQ INT4 VRAM compression (`28.4 GB` FP16 -> `8.2 GB` AWQ INT4, `3.46x` compression fitting a single 24 GB NVIDIA A10/L40S GPU), and GPU-hour serving cost reduction.
- `k8s/kserve_vllm_qwen_inferenceservice.yaml`: Kubernetes `KServe` `InferenceService` specification configuring `vllm/vllm-openai` with `--quantization=awq`, `--enable-prefix-caching`, `--gpu-memory-utilization=0.90`, NVIDIA GPU limits, and `/health` readiness probes.
- `outputs/vllm_kserve_routing_metrics.json`: Deterministic benchmark output JSON.
- `tests/test_vllm_kserve_router.py`: Unit & artifact contract test suite.

## Run Commands

```bash
BANKING77_DATA_DIR=/path/to/banking77 PYTHONPATH=. python3 vllm_kserve_gpu_routing_benchmark/vllm_kserve_router.py
PYTHONPATH=. python3 -m unittest discover -s vllm_kserve_gpu_routing_benchmark/tests -p "test_*.py" -v
```
