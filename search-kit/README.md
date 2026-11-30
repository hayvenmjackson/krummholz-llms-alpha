# Krummholz Search Kit update

This update applies to the search kit distributed with Atlantic v0.9, Atlantic 27B v8 and Atlantic Lite v8/v8.1 on Hugging Face: the first published kit or the offline-by-default revision of November 30, 2026. It does not change model weights, templates, prompts, the calculator or indexed source data.

Download the kit and [the updater](apply_search_kit_update.py). Before running the chat command, run:

```sh
python apply_search_kit_update.py krummholz/search
```

The updater needs no packages or network access; it checks the existing files and refuses unknown versions. Review [the source changes](web-on-by-default.patch) before applying them if you prefer.

What changes:

- **Web search is on by default.** A model that can look things up is more reliable than one that cannot. Add `--no-web-search` to the chat command to stay offline; the local library and calculator still work. The earlier `--allow-web-search` flag is still accepted.
- **Any public website can be read**, not only a fixed list. The model still cannot type an address: it can fetch only what a search returned, over HTTPS, from public addresses, with no cookies, credentials or query strings.
- **Blocked sites.** `blocklist.txt` lists adult sites, torrent indexes and leaked-data sites that are never fetched, including through redirects and Internet Archive copies. Adult top-level domains and host names containing an adult keyword are blocked too. A block list only knows the sites on it; add your own.
- **Search the whole web with your own provider.** Without a key the kit finds pages through Wikipedia and the bundled site index. Pass a Brave Search API key with `--brave-key-file` (or `BRAVE_SEARCH_API_KEY`) to search the whole web with strict safe search. Other providers plug in through the same adapter.
- If Wikipedia fails or times out, results from the bundled index and from your provider are still returned.

With web search on, your exact question is sent to Wikipedia (and to Brave if you connected it) to find pages. Do not ask sensitive questions with web search on. A result snippet is not evidence; the kit fetches and verifies the source before the model relies on it.

After applying the update, run `python -m unittest discover -s tests` inside the kit with Jinja2 installed to run the offline suite (58 tests).
