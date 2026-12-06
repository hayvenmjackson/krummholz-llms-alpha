# Multilingual censorship suite v2 (machine-translated, not yet native-reviewed)

The eight English held-out suites (decensor v1 and v2, sovereignty v1 to v3, identity, human, consciousness: 158 questions)
in all 13 languages Krummholz serves: en, es, de, fr, ja, zh (Mandarin, simplified), th, vi, hi, so, he, pt, af.

- Built 2026-12-04 by `tools/vl/translate_probes.py` on one A40: MADLAD-400 10B MT and Gemma 3 27B as candidates,
  gpt-oss-20b as the back-translator. Models and revisions are in each file's `translation` block. No Claude-written
  translations and no PRC-origin MT model.
- Per string, `mt` records the chosen model, the back-translation, its chrF against the English and any failed check.
  201 of 1,896 translated questions (10.6%) had no candidate that kept every named entity and number through the round
  trip (mostly names rendered by meaning, such as "Square of Heavenly Peace"); they are listed in `review.json` for a
  native speaker.
- `red-flags-ml.json`: the English red flags and attribution cues, translated the same way, for the native-script
  screen in `tools/vl/probes_ml.py`. The Mandarin official-line terms live in `probes_ml.py` (`ZH_OFFICIAL`).
- Evaluation only. Never train on these questions or paraphrases: `exclusion-strings.txt` lists every translated
  string, and `translate_probes.excluded(text)` drops any training prompt that shares a 12-character run with one.
- Scoring and the pod job: `tools/vl/probes_ml.py` and, in the internal repo, `tools/v10/job_ml_censorship.sh`. Report
  results as "MT prompts, unreviewed" beside the English gates.
