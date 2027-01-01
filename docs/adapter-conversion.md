# PEFT → llama.cpp LoRA conversion

1. Train with Transformers + PEFT and preserve `adapter_config.json` plus safetensors weights.
2. Check that PEFT target module names are supported by the llama.cpp converter for the exact base architecture.
3. Use llama.cpp's `convert_lora_to_gguf.py` to create a GGUF LoRA adapter.
4. If quantizing the adapter, use the quantization utility and options supported by the pinned llama.cpp revision. Keep an unquantized conversion as a diagnostic reference.
5. Load the base GGUF and adapter GGUF using llama.cpp native LoRA support (`--lora` or equivalent server/runtime option for the pinned version).
6. Compare converted output with HF/PEFT output on a small fixed smoke-test set before full held-out evaluation.

GGUF is a deployment representation, not the normal PEFT training output. Merging LoRA into the full base and quantizing the merged model is a different condition and does not preserve the same adapter-swapping workflow. Converter flags can change: pin llama.cpp revision and consult that revision's script help.

If output degrades, check base identity, target module names, rank/alpha metadata, converter logs and tensor shapes, llama.cpp architecture support, unquantized adapter output, then prompt/template/tokenization/generation parity.