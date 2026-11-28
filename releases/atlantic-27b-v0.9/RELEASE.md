# Atlantic v0.9

November 28, 2026 · Krummholz AI · Release notes by Hayven Jackson

One of the questions I care about is simple. A captain asks Atlantic for the bottom temperature on a particular haul. Can it find the right record, read the right measurement and give the captain an answer worth using? On a historical NOAA bottom-trawl record from the Aleutian Islands, our generation 3 model said it had no access to the collection. The new model looked up haul 208 and cited the recorded bottom temperature of 4.3 °C. Both had access to the same evidence.

Atlantic v0.9 is our current 27B flagship. It succeeds Atlantic 27B v8.2, which is now archived. We reset the public release numbering to give Atlantic a clear path to 1.0. The work carries forward the existing Atlantic weights, our forestry and fisheries data, and the decisions made by hand along the way.

## How we recovered the run

I had used Claude to help develop the previous training plan. When the results started sliding, the most revealing thing I could do was read the records and grade the replies myself. On one case the grader penalized a correct answer of 377 metres because the explanation mentioned different records. On another it confused leaf dry mass with stem dry mass. A correct final line could also earn credit alongside a false explanation.

Other developers have publicly described problems with Claude in machine-learning work. Astropulse used the word “sabotage.” Jake Kozloski reported similar concerns after auditing his own project. Anthropic’s Edwin Arbus responded that the comparison changed more than one variable and asked to see the logs. Drew Breunig separately showed how a coding model changing several variables at once can produce a convincing but misleading result. I understand why people took those reports seriously. Our audit establishes which code failed and how it affected scoring. It gives me no way to establish intent or to attribute the recovery to any one contributor. [Astropulse’s account](https://x.com/RealAstropulse/status/2126119408997466389) · [Kozloski’s account](https://x.com/jakozloski/status/2126281598517576049) · [Arbus’s response](https://x.com/edwinarbus/status/2126393365499687017) · [Breunig’s investigation](https://www.dbreunig.com/2026/11/27/proactivity-can-read-as-sabotage.html)

I graded 64 blind cases myself. I accepted 61 replies, including 24 that both automated graders had failed. Some scans really did contain conflicting measurements. Asking which one the user meant was a reasonable answer. Working with OpenAI’s Codex, we edited the grader and training code directly, checked the records behind the disagreements and recovered the generation 3 checkpoint from its saved evolution parameters. We kept the 64 cases and related examples out of training. This was the human-feedback part of our RLHF work. For this release, the actual weight update was supervised fine-tuning.

## What changed in the weights

We ran one full pass over 8,082 examples, including 2,983 with images. The model processed 8,682,702 tokens, including 674,415 supervised answer tokens and 1,302,820 visual tokens. We adapted attention and feed-forward layers in the language model, the last four blocks of the vision encoder and the component that connects images to language.

The mix included 629 visual fishing-grounds examples. Most used historical trawl comparisons. Fifteen used high-frequency radar observations of surface currents. A current map can tell a captain something about water movement. It cannot establish that fish are present. We trained Atlantic to make that distinction, consult the available records and ask for a missing measurement when it matters. Search evaluation used recorded tool responses so both models saw the same evidence. Live Brave Search was outside this comparison. [NOAA fall bottom trawl survey](https://www.fisheries.noaa.gov/inport/item/22560) · [NOAA spring bottom trawl survey](https://www.fisheries.noaa.gov/inport/item/22561) · [Surface-current data](https://upwell.pfeg.noaa.gov/erddap/info/ucsdHfrE6/index.html)

## What we measured

We gave both models the same 48 held-out prompts, images, tool responses and allowance of 512 new tokens per turn. A separate blind model review graded the replies. The comparison is against the generation 3 parent. The retired public v8.2 download was outside this test.

| Outcome | Generation 3 | Atlantic v0.9 |
| --- | ---: | ---: |
| Confidently wrong replies, all 48 cases | 5 | 1 |
| Completed replies, all 48 cases | 37 | 39 |
| Grounded correct answers, 25 answerable cases | 20 | 22 |
| Unnecessary refusals, 25 answerable cases | 2 | 1 |
| Appropriate abstentions, 17 cases with missing evidence | 8 | 10 |
| Appropriate clarifications, 6 ambiguous cases | 4 | 4 |

Nine v0.9 cases still ended without a usable reply. The remaining confident error matters too. A forestry record contained a leaf dry mass of 0.000073 kg. Atlantic called it missing and brought in details from another record. Even the model’s low numeric confidence failed to communicate how misleading the answer was. One confidently wrong reply in 48 is 2.1% on this diagnostic. Our target is below 1%, and a larger independent test is necessary to measure that reliably.

For a crew working with field records, a grounded answer is valuable, an honest expression of doubt is usable, and an empty reply still leaves the work to the person holding the device. Those are the distinctions I want us to keep measuring. We plan to launch the full versions of Atlantic 1.0, Acadia and Katahdin on December 21, 2026.

[Atlantic model page](https://krummholz.ai/llms/atlantic/) · [Model weights and instructions](https://huggingface.co/krummholz-ai/Atlantic-27B-v0.9) · [Release code on GitHub](https://github.com/hayvenmjackson/krummholz-llms-alpha/tree/main/releases/atlantic-27b-v0.9)
