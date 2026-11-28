# Gulf of Maine visual evidence

Each JSONL row points to one locally rendered PNG. Observations and survey station IDs are real. Questions, reference responses, comparison pairs and chart layouts were created for this experiment. This packet measures historical evidence interpretation and decisions about when a lookup is needed. Its labels do not establish present-day catch rates or authorize fishing in an area.

| Source | Training | Held out | What the plot establishes |
|---|---:|---:|---|
| NOAA NEFSC spring and fall bottom trawl surveys | 614 | 97 | Expanded counts in two observed tows for each of two named taxa |
| NOAA IOOS HFRNet 6 km hourly product | 15 | 5 | Time-stamped surface velocity estimates in a sampled part of the Gulf |

## Surveys

NOAA Fisheries, Northeast Fisheries Science Center. *Spring Bottom Trawl Survey* and *Fall Bottom Trawl Survey*, accessed November 28, 2026. NOAA documents the survey design and requests attribution. Its InPort use constraints ask users to read the metadata and consider the accuracy of derived inferences. The public release includes station and catch tables. [NOAA survey methods](https://www.fisheries.noaa.gov/new-england-mid-atlantic/science-data/northeast-multispecies-bottom-trawl-survey) · [Spring catalog](https://www.fisheries.noaa.gov/inport/item/22561) · [Fall catalog](https://www.fisheries.noaa.gov/inport/item/22560) · [Station dictionary](https://www.fisheries.noaa.gov/inport/item/33610) · [Catch dictionary](https://www.fisheries.noaa.gov/inport/item/33608)

The builder joins station and catch tables on NOAA's composite ID, then compares two stations from the same cruise and gear with tow durations within one minute. It selects audited stations with SHG 111, durations from 18 to 32 minutes and usable quality codes. Only positive, recorded, species-specific expanded counts enter comparisons. Missing observations never become zero. Compatible male and female counts can be summed. Duplicate or ambiguous sex groupings are excluded. Bars are scaled separately for each species. The numeric labels give the expanded count. Scientific survey catchability, vessel effects, targeting method and evolving stock distributions constrain practical inferences.

The bounding box spans 42.40–44.60°N, 70.70–67.15°W and includes offshore Gulf of Maine waters. Each station contributes to one image. Training uses 1,228 tow IDs on 87 cruises, through 2017 and west of or at 68.95°W. The held-out set uses 194 tow IDs on 11 cruises, from 2018 onward and east of or at 68.75°W. Actual plotted dates span 1963–2017 and 2018–2024 respectively. The two partitions sample different places and periods, with the same chart design and overlapping species. Survey QA focuses on comparing historic catches, asking which species a captain wants and seeking current evidence when prospective catches or closures are asked about. It does not provide a prospective catch forecast. The assessed survey omits some inshore areas. Survey results for American lobster are bottom-trawl observations and cannot be interpreted as trap CPUE.

[Spring source ZIP](https://storage.googleapis.com/nmfs_odp_nefsc/PARR/PEMAD/ESB/22561/22561_NEFSCSpringFisheriesIndependentBottomTrawlData.zip) · [Fall source ZIP](https://storage.googleapis.com/nmfs_odp_nefsc/PARR/PEMAD/ESB/22560/22560_NEFSCFallFisheriesIndependentBottomTrawlData.zip)

## Surface currents

NOAA IOOS Surface Currents Program, HFRNet, NOAA NESDIS/OSPO. The East and Gulf Coast 6 km hourly product estimates currents in the upper 2.4 m. ERDDAP publishes free-use and redistribution terms with a warranty disclaimer. The source snapshot stores both vector components, horizontal dilution of precision and the number of contributing sites. [Dataset metadata and terms](https://upwell.pfeg.noaa.gov/erddap/info/ucsdHfrE6/index.html) · [IOOS program and products](https://ioos.noaa.gov/project/hf-radar/)

The source CSV samples every second grid point in each direction and takes a 12:00 UTC snapshot every four days from September 2 through November 21, 2026. Of 2,033 cells with finite observations over 21 snapshots, 810 are plotted after filtering for at least two contributing sites, HDOP at most 1.0, the split-specific longitude band and at least six cells per chart. The 15 training maps use observations through October and at or west of 69.60°W. Five November test maps use observations at or east of 69.35°W. Blanks represent cells without a displayed estimate. No survey catches were joined to these later radar instants. Bottom currents, bathymetry, species presence, fishing permissions and current voyage safety cannot be inferred from these arrows alone. The selected dates and points are educational snapshots.

## Reproducibility and next evaluation

`sources/` pins the unmodified downloaded ZIP archives, the radar CSV and its exact request URL. Run `python build_grounds.py` with Pillow available to rebuild the PNGs and manifests. Every row carries a source ID or IDs, group, split, image path relative to this directory and image SHA-256. Both manifests were checked for decodable PNGs, matching hashes, unique source IDs and disjoint groups. Representative charts from each source were inspected. This verifies provenance and rendering; the labels have had no independent captain review.

| Snapshot | SHA-256 |
|---|---|
| spring.zip | f273e8bbb56dcf8360e7df065b94f8dabaa3f2ea89111807951dea77c3eb65fd |
| fall.zip | c7b64da8a53909f605e5ad2b6a0e0a2d409d3de9fbe23ec5fa9a96b22ed669cd |
| radar-surface.csv | 3b028b25f65ad94ea35288d93bb99209667b6bcc1043bfc94c30f5ce539d8329 |

Before claiming operational skill, evaluate previously unseen chart layouts and captain-vetted questions on target species, season, depth, gear, later observed catch/effort and current closures. Useful additional evidence sources include mapped bottom habitat, observed negative tows, contemporary inshore samples and current official notices. A five-image radar holdout cannot establish radar reliability. [NOAA Gulf of Maine habitat mapping](https://www.fisheries.noaa.gov/inport/item/77699) · [Maine DMR inshore survey](https://www.maine.gov/dmr/science/ecology-environment/inshore-trawl-survey/data-dashboard)
