# Atlantic Lite 4B 1.0: release files

Everything for Atlantic Lite 4B 1.0 except the weights: checksums, receipts, gate results, adapter configs, the native
tokenizer, chat template and configs, and the frozen Krummholz tool list. Atlantic Lite 4B 1.0 is Lite 1.0 plus a small
safety LoRA (2026-12-04), chosen as the 1.0 by Hayven Jackson on 2026-12-06; `previous/lite-1.0-gated-20261204/` keeps
the earlier gated build's files. The weights (GGUF files, native and adapter safetensors) are on Hugging Face at
`krummholz-ai/Atlantic-Lite-4B-1.0`; `WEIGHTS_ON_HF.txt` lists each one with its size, `SHA256SUMS` has their checksums and
`HF_REVISION.txt` names the exact Hugging Face revision these files mirror. `HF_README.md` is the Hugging Face model card,
including how to run the model with search and tools.
