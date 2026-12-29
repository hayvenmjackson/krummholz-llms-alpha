# Apache 2.0 versus the NVIDIA Nemotron Open Model License

**Date:** December 29, 2026  
**Scope:** practical license comparison for choosing a base model. This is not legal advice.

## Short answer

Both are permissive, commercial-friendly licenses with no revenue cap and no field-of-use restriction. Apache 2.0 is the standard OSI-approved open-source license; the NVIDIA Nemotron Open Model License is a custom NVIDIA license that is permissive for models but is not Apache 2.0 and not OSI-approved. For Krummholz, Apache 2.0 is simpler and more portable. The NVIDIA license is not a research-only or non-commercial license: it permits commercial use, derivatives and redistribution, with NVIDIA-specific attribution, indemnity, feedback, venue and trade-compliance terms.

## Comparison

| Topic | Apache 2.0 | NVIDIA Nemotron Open Model License (last modified December 15, 2025) |
| --- | --- | --- |
| Status | OSI-approved open-source license; SPDX `Apache-2.0` | Custom NVIDIA license; not OSI-approved; not Apache 2.0 |
| Commercial use | Yes | Yes; "Works are commercially usable" |
| Derivatives | Yes | Yes; "free to create and distribute Derivative Works" |
| Redistribution | Yes, with license and notices | Yes, with license, copyright/patent/trademark/attribution notices and a NOTICE file |
| Patent grant | Express patent license in section 3 | Express patent and copyright license in section 2 |
| Patent litigation termination | Yes | Yes, and also on copyright litigation |
| Revenue or user cap | None | None |
| Field-of-use restriction | None | None |
| Output ownership | Apache does not separately address model outputs | NVIDIA says it does not claim ownership of outputs from the works |
| Attribution / NOTICE | Preserve copyright, patent, trademark and attribution notices; mark changed files; include NOTICE if present | Preserve notices; include a NOTICE file with "Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License" if the work has a NOTICE |
| Trademark | No trademark license beyond customary use | No trademark license except customary origin description and NOTICE |
| Governing law / venue | Not specified | Delaware law; Santa Clara County, California courts |
| Feedback | No separate feedback license | NVIDIA may use feedback without restriction or compensation |
| Indemnity | No NVIDIA-style indemnity clause | User indemnifies NVIDIA for third-party claims arising from use/distribution |
| Trade compliance | No separate clause; law still applies | Express export, import, trade and sanctions compliance clause |
| Standardization | Widely recognized by procurement, legal and open-source tools | Custom; legal review and downstream explanation needed |
| SPDX metadata | `Apache-2.0` | Not a standard SPDX open-source identifier; model card says `other` / `nvidia-nemotron-open-model-license` |

## Practical differences for Krummholz

1. **Open-source status.** Apache 2.0 is OSI-approved and understood by procurement and downstream users as open source. The NVIDIA license is open-weight and permissive but custom. If a customer's policy says "OSI-approved open-source license only", NVIDIA's license may fail that test even though commercial use is allowed.
2. **Paperwork.** Apache 2.0 requires the license and notices and changed-file marks. The NVIDIA license adds a specific NOTICE wording and an indemnity. Both are manageable, but NVIDIA's custom text needs a legal read.
3. **Venue and feedback.** The NVIDIA license chooses Delaware law and Santa Clara courts and includes a feedback clause. Apache has no such terms.
4. **No revenue cap.** Neither license has an LFM-style $10M revenue threshold. This is different from LFM Open License v1.0 and is not the reason to prefer Apache.
5. **Outputs and model derivatives.** NVIDIA explicitly disclaims ownership of outputs; Apache does not address outputs separately. In both cases Krummholz should still document training data, base lineage and output terms.

## Recommendation

- If the model is otherwise equal, prefer **Apache 2.0** for standardization, OSI recognition and simpler downstream diligence.
- The NVIDIA Nemotron Open Model License is usable for commercial work if counsel accepts the custom terms. It is not a blocker by itself, but it is not "Apache 2.0" and should not be described that way.
- For the Allagash comparison, Ministral 3 3B is Apache 2.0 and avoids this question.

## Sources

- Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
- NVIDIA Nemotron Open Model License: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/
- License copy in a Hugging Face repository: https://huggingface.co/open-athena/Nemotron-3-Nano-30B-A3B-Chat-Aligned-Base-2026.10.30/blame/c15932b8fafa60d862eb2936a94cc54f2a2f3f9d/LICENSE.NVIDIA-Nemotron-Open-Model-License
- NVIDIA's note on permissive model licenses: https://perspectives.nvidia.com/nvidia-open-models/faq/what-is-the-difference-between-a-permissive-license-and-a-research-only-license-for-an-open-model-f2579e/
