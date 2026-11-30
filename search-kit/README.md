# Krummholz Search Kit update

This update applies to the original November 30, 2026 search kit (second published revision), distributed with Atlantic v0.9, Atlantic 27B v8, and Atlantic Lite v8/v8.1 on Hugging Face. It does not change model weights, templates, prompts, the calculator, or indexed source data.

Download the kit and [the updater](apply_search_kit_update.py). Before running the chat command, run:

```sh
python apply_search_kit_update.py krummholz/search
```

The updater needs no packages or network access; it checks the existing files and refuses unknown versions. Review [the source changes](privacy-fallback.patch) before applying them if you prefer. This update turns off external search and public page fetching by default, but keeps the local library and calculator available. If you add `--allow-web-search` to the chat command, a web lookup can send your exact question to Wikipedia and fetch public sources. Do not turn it on for sensitive questions. If Wikipedia fails or times out, web discovery still returns hits from the bundled index if available. A result snippet is not evidence; fetch and verify the source before relying on it.

After applying the update, run `python -m unittest discover -s tests` inside the kit with Jinja2 installed to run the offline suite.
