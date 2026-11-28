# Attribution

Krummholz AI LLC, 2026. Atlantic v0.9 modifies the weights of Qwen/Qwen3.8-27B, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The Qwen weights and tokenizer originate with the Qwen Team. The upstream snapshot and this release carry Apache License 2.0. [Pinned upstream snapshot](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) · [License](LICENSE)

Krummholz adapted the upstream model through its Atlantic v8 training, a text and vision evolution experiment and a targeted multimodal SFT pass. The implementation draws on the published evolution strategies research by Xin Qiu, Yulu Gan, Conor F. Hayes, Qiyao Liang, Yinggan Xu, Roberto Dailey, Elliot Meyerson, Babak Hodjat and Risto Miikkulainen. [Evolution Strategies at Scale](https://proceedings.mlr.press/v306/qiu26f.html)

The release contains Krummholz training and evaluation code. The controlled study used public and private source records, including NOAA data and Wikidata. Each external data source retains its own terms. [NOAA survey and radar sources](grounds/SOURCES.md) · [Wikidata licensing](https://www.wikidata.org/wiki/Wikidata:Licensing)
