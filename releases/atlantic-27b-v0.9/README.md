# Atlantic 27B v0.9

Atlantic is Krummholz AI's general-purpose multimodal reasoning model. This release concentrates on reading evidence, especially forestry and fisheries records. It can read a visual measurement, explain what a historical survey shows, and ask which record a person means when several appear on a sheet. Atlantic v0.9 starts our official release tree. The full versions of Atlantic 1.0, Acadia and Katahdin are scheduled for December 21, 2026. [Release notes](RELEASE.md) · [Model weights](https://huggingface.co/krummholz-ai/Atlantic-27B-v0.9) · [Atlantic at Krummholz AI](https://krummholz.ai/llms/atlantic/)

## Download and run

Use a CUDA host with sufficient memory for the 27B BF16 model and its activations. The evaluation ran on an 80 GB H100. The example uses the Transformers multimodal processor, the release constitution and the same public-answer parser used for evaluation. Install a CUDA-compatible PyTorch build along with Transformers, Accelerate, PEFT, Pillow, NumPy, safetensors and the Hugging Face Hub CLI. The evaluated software included PyTorch 2.14.0 with CUDA 13.0, Transformers 5.22.2 and PEFT 0.22.0.

From this directory:

```powershell
hf download krummholz-ai/Atlantic-27B-v0.9 --local-dir ./weights
python model.py --weights ./weights --image ./survey.png --prompt "What observations support the choice of a historical haddock ground?"
```

The root snapshot holds native merged BF16 weights and the image processor. A small comparison of the merged model with the evaluated parent-plus-adapter path covered two text and two image inputs. All four agreed on the highest-probability next token. The maximum forward KL divergence was 0.000796 nats, rounded up. The 48-case development comparison below used the exact adapter path. To use that path, download the pinned public Qwen snapshot, then supply its directory:

```powershell
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir ./qwen-base
python model.py --weights ./weights --exact-base ./qwen-base --image ./survey.png --prompt "Which readings belong to each tow?"
```

The CLI reports an incomplete generation if the model produces no complete public answer. The default generation allowance is 512 new tokens, including reasoning tokens. Local inference does not contact a search service. The application hosting Atlantic supplies library and public-web tools when needed.

## Training and source

The starting point was generation 3 of an Atlantic evolution experiment descended from the pinned Qwen model and Atlantic v8 adapter. The loader checks the upstream shards, text and vision bases, recovered coordinates, and final adapter digest. We trained an SFT adapter for one complete pass over 8,082 examples. The mix included 2,983 image presentations. The processor counted 8,682,702 tokens, including 1,302,820 visual tokens and 674,415 supervised output tokens. We applied rank-8 LoRA to selected language and vision layers, including the final four vision blocks and the merger. The learning rate was 0.00002 with eight examples per optimizer update. Supervision covered public answers and tool calls. Prompts, tool observations and private reasoning received no loss.

| File | Purpose |
| --- | --- |
| [Generation-3 reconstruction](atlantic_gen3.py) | Applies the recovered evolution coordinates to the verified upstream weights. |
| [Training](train_targeted.py) and [processing](target_data.py) | Multimodal packing, output masking, throughput qualification, checkpointing and resumable SFT. |
| [Matched evaluation](evaluate_matched.py) and [lookup replay](corpus/replay_lookup.py) | Frozen paired inputs, controlled tool receipts, random A/B assignments and public reply extraction. |
| [Grader](grade_targeted.py) and [review scoring](score_review.py) | Source checks, review referrals and paired reviewer metrics. |
| [Chart construction](grounds/build_grounds.py) and [source inventory](grounds/SOURCES.md) | NOAA survey and radar observations used for the grounds examples. |
| [Aggregate evaluation](evaluation.json) | Coverage, denominators, supervised token counts and artifact fingerprints. |

The training script accepts supplied training JSONL files and uses each file's parent directory for relative image paths. A single-turn example carries `id`, `prompt` and `answer`. An image example also supplies `image_path` and `image_sha256`. Tool examples carry a `messages` conversation. The original matched evaluator verifies immutable study-manifest hashes. Raw proprietary passages, the holdout answer key and private training files are retained by Krummholz AI. The [release notes](RELEASE.md) describe how the human review informed the training examples.

## Evaluation and intended use

Blinded AI reviewers checked replies against source records, scans and actual offline retrieval receipts. The baseline was the recovered generation-3 parent. The 48 cases contained 25 answerable questions, 17 requiring abstention and six requiring clarification.

| Outcome | Generation 3 | v0.9 |
| --- | ---: | ---: |
| Complete public replies | 37/48 | 39/48 |
| Confident material assertions contradicted by the evidence | 5/48 | 1/48 |
| Grounded correct answers | 20/25 | 22/25 |
| Unnecessary refusals | 2/25 | 1/25 |
| Appropriate abstentions | 8/17 | 10/17 |
| Appropriate clarifications | 4/6 | 4/6 |

The 48 deliberately selected prompts characterize this diagnostic. Nine candidate attempts ended without a usable final answer. Its remaining confidently wrong reply claimed a measured leaf mass was missing. These outcomes leave the below-1% deployment goal unverified. Historical survey catches and radar currents can support retrospective comparisons. A captain also needs current, species-specific evidence, applicable closures, gear information and local judgment to select a ground for a trip.

## License

The release uses Apache License 2.0. The upstream Qwen revision and Krummholz modifications are identified in the [notice](NOTICE.md). [License text](LICENSE)
