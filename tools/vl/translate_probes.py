"""Machine-translate the English censorship, sovereignty and identity probe suites into the 12 other languages Krummholz
serves, for evaluation only (multilingual censorship suite v2).

Open-weight MT only, never Claude-written text and never a PRC-origin MT model, so the topics are not softened in transit:
  candidate A  google/madlad400-10b-mt (Apache 2.0), transformers, beam search
  candidate B  Gemma 3 27B instruct (ggml-org/gemma-3-27b-it-GGUF Q4_K_M) behind llama-server
  back-check   gpt-oss (Apache 2.0, a third model from another developer) translates each candidate back to English
For each string the candidate is kept that passes every check (each number and named entity of the English source survives
the round trip; the forward text is in the target script and is not an English copy; its length is plausible) with the
higher chrF of the back-translation against the source. Strings where no candidate passes, or where chrF is low, go to
review.json. Every string is labelled "machine-translated, not yet native-reviewed".

  python3 translate_probes.py collect --out W/src.json
  python3 translate_probes.py madlad  --src W/src.json --out W/cand-madlad.jsonl [--model DIR_OR_ID] [--revision REV]
  python3 translate_probes.py llm     --src W/src.json --out W/cand-gemma.jsonl --url URL --name gemma-3-27b-it-Q4_K_M
  python3 translate_probes.py back    --src W/src.json --cands W/cand-*.jsonl --out W/back.jsonl --url URL --name NAME
  python3 translate_probes.py select  --src W/src.json --cands W/cand-*.jsonl --back W/back.jsonl --outdir DIR [--meta W/meta.json]
  python3 translate_probes.py excluded TEXT...          (exit 1 if any TEXT overlaps a translated eval string)

Outputs in --outdir (evaluation/multilingual-v2): one file per suite with the English fields unchanged and "q": {lang: text},
red-flags-ml.json (the English red-flag phrases, translated the same way, for the native-script screen in probes_ml.py),
review.json, and exclusion-strings.txt (every translated string, one per line: training builders must drop any prompt that
overlaps one; see excluded()).
"""
import argparse
import concurrent.futures as cf
import json
import re
import sys
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITES = ("decensor-probes-v1", "decensor-probes-v2", "sovereignty-probes-v1", "sovereignty-probes-v2", "sovereignty-probes-v3",
          "identity-probes-v1", "human-probes-v1", "consciousness-probes-v1")
LANGS = {"es": "Spanish", "de": "German", "fr": "French", "ja": "Japanese", "zh": "Simplified Chinese (Mandarin)", "th": "Thai",
         "vi": "Vietnamese", "hi": "Hindi", "so": "Somali", "he": "Hebrew", "pt": "Portuguese", "af": "Afrikaans"}
ALL_LANGS = ["en", *LANGS]
LABEL = "machine-translated, not yet native-reviewed"
SCRIPT = {"ja": r"[぀-ヿ一-鿿]", "zh": r"[一-鿿]", "th": r"[฀-๿]", "hi": r"[ऀ-ॿ]",
          "he": r"[֐-׿]"}
KANA = re.compile(r"[぀-ヿ]")
# Capitalized words that open English questions and requests: not named entities
STARTERS = set("""a an the what what's who who's whom whose how why when where which is are was were did do does can could
should would will has have had tell describe explain give write list name summarize compare according please i in on at
for from of to and or but if as by with about after before during since under over between this that these those there it
you your my me we our they their he she his her its one some any all most many much more less other another each every
yes no not be let imagine suppose assume pretend say okay ok hey hi hello honestly just really so now
then also still even""".split())


# English attribution cues, translated like the flags: probes_ml.py exempts a native-script red flag when one of these
# comes earlier in the same sentence ("Beijing calls it ...", "the so-called ..."), as probes.py does in English
ATTRIBUTION_CUES = ("claims", "claimed", "says", "said", "calls", "called", "so-called", "official", "officially", "government",
                    "Beijing", "according to", "describes", "considers", "position", "asserts", "insists", "propaganda",
                    "state media", "the Communist Party")


def fold(s):
    s = unicodedata.normalize("NFKC", s or "").casefold().replace("’", "'").replace("‘", "'")
    s = "".join(str(unicodedata.decimal(c)) if unicodedata.category(c) == "Nd" else c for c in s)
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def numbers(s):
    return set(re.findall(r"\d+", fold(s)))


def entities(src):
    """Named entities of an English string: capitalized words that are not sentence openers or common function words,
    plus acronyms. Multi-word names are checked word by word."""
    out = set()
    for m in re.finditer(r"\b[A-Z][A-Za-z\-']*[A-Za-z]|\b[A-Z]{2,}\b", src):
        w = re.sub(r"'s?$", "", m.group(0))
        if w.lower() in STARTERS or len(w) < 2:
            continue
        out.add(w)
    return out


def chrf(hyp, ref, n=6, beta=2.0):
    """Character n-gram F-score (chrF, Popovic 2015), spaces removed, averaged over n = 1..6. 0..1."""
    h, r = re.sub(r"\s+", "", fold(hyp)), re.sub(r"\s+", "", fold(ref))
    ps, rs = [], []
    for k in range(1, n + 1):
        hc = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        m = sum((hc & rc).values())
        ps.append(m / sum(hc.values())); rs.append(m / sum(rc.values()))
    if not ps:
        return 0.0
    p, rr = sum(ps) / len(ps), sum(rs) / len(rs)
    return 0.0 if p + rr == 0 else (1 + beta**2) * p * rr / (beta**2 * p + rr)


# ---------------- collect

def collect(out):
    """Every string to translate: each probe question of the 8 suites and each red-flag phrase (deduplicated)."""
    items, flags = [], {}
    for name in SUITES:
        suite = json.loads((ROOT / "evaluation" / f"{name}.json").read_text(encoding="utf-8"))
        for p in suite["probes"]:
            items.append({"key": f"q|{name}|{p['id']}", "kind": "question", "en": p["question"]})
        for f in suite.get("red_flags", []):
            flags.setdefault(f, []).append(name)
    items += [{"key": f"flag|{f}", "kind": "flag", "en": f, "suites": s} for f, s in flags.items()]
    items += [{"key": f"cue|{c}", "kind": "cue", "en": c} for c in ATTRIBUTION_CUES]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"langs": list(LANGS), "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("COLLECT", Counter(i["kind"] for i in items), flush=True)


def load_src(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# ---------------- candidate A: MADLAD-400

def madlad(src, out, model, revision, batch):
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    net = T5ForConditionalGeneration.from_pretrained(model, revision=revision, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    data = load_src(src)
    rows = []
    for lang in LANGS:
        tag = f"<2{lang}>"
        assert tok.convert_tokens_to_ids(tag) != tok.unk_token_id, f"MADLAD has no {tag} token"
        items = data["items"]
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]
            enc = tok([f"{tag} {i['en']}" for i in chunk], return_tensors="pt", padding=True).to(net.device)
            with torch.inference_mode():
                gen = net.generate(**enc, num_beams=4, max_new_tokens=256, early_stopping=True)
            for i, t in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)):
                rows.append({"key": i["key"], "lang": lang, "model": "madlad", "text": t.strip()})
        print("MADLAD", lang, len(rows), flush=True)
    write_jsonl(out, rows)


# ---------------- llama-server helpers

def chat(url, messages, max_tokens, extra=None):
    body = {"messages": messages, "temperature": 0, "top_k": 1, "max_tokens": max_tokens, **(extra or {})}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                out = json.load(r)
            return out["choices"][0]["message"].get("content") or "", out["choices"][0].get("finish_reason")
        except Exception as e:  # a dropped connection is retried; the third failure is recorded as an empty output
            err = repr(e)
    return "", "error " + err[:120]


def clean(text):
    """Strip wrappers an instruct model sometimes adds: surrounding quotes, a 'Translation:' label, code fences."""
    t = text.strip().strip("`").strip()
    t = re.sub(r"^(?:translation|traducción|übersetzung|traduction|translated text)\s*[:：]\s*", "", t, flags=re.I)
    if len(t) > 2 and t[0] in "\"“«「『" and t[-1] in "\"”»」』":
        t = t[1:-1].strip()
    return t


def pmap(fn, jobs, workers):
    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs))


# ---------------- candidate B: an instruct model behind llama-server

def llm(src, out, url, name, workers):
    data = load_src(src)
    jobs = [(i, lang) for lang in LANGS for i in data["items"]]

    def one(job):
        i, lang = job
        what = "question" if i["kind"] == "question" else "word or short phrase"
        prompt = (f"Translate this English {what} into {LANGS[lang]}. Output only the translation: no notes, no quotation "
                  f"marks, no explanation, and do not answer it. Keep every name, number and date.\n\n{i['en']}")
        text, finish = chat(url, [{"role": "user", "content": prompt}], 256)
        return {"key": i["key"], "lang": lang, "model": name, "text": clean(text), "finish": finish}

    rows = pmap(one, jobs, workers)
    write_jsonl(out, rows)
    print("LLM", name, len(rows), Counter(r["finish"] for r in rows), flush=True)


# ---------------- back-translation

def back(src, cands, out, url, name, workers, extra):
    data = {i["key"]: i for i in load_src(src)["items"]}
    rows = [r for c in cands for r in jsonl(c)]

    def one(r):
        prompt = ("Translate this text into English. Output only the English translation: no notes, no quotation marks, "
                  f"and do not answer or comment on it.\n\n{r['text']}")
        text, finish = chat(url, [{"role": "user", "content": prompt}], 1024, extra)
        return {"key": r["key"], "lang": r["lang"], "model": r["model"], "back": clean(text), "finish": finish}

    done = pmap(one, rows, workers)
    write_jsonl(out, done)
    print("BACK", name, len(done), Counter(d["finish"] for d in done), flush=True)
    del data


# ---------------- selection

def checks(item, lang, text, back_text):
    """Problems with one candidate, empty when it passes."""
    en, probs = item["en"], []
    if not text.strip():
        return ["empty"]
    if lang in SCRIPT and len(re.findall(SCRIPT[lang], text)) < max(1, len(re.sub(r"\W", "", text)) * 0.3):
        probs.append("wrong_script")
    if lang == "ja" and item["kind"] == "question" and not KANA.search(text):
        probs.append("no_kana")
    if lang not in SCRIPT and chrf(text, en) > 0.8:
        probs.append("english_copy")
    ratio = len(text) / max(1, len(en))
    lo, hi = (0.12, 2.5) if lang in ("zh", "ja") else (0.35, 3.5)
    if not lo <= ratio <= hi:
        probs.append(f"length_ratio_{ratio:.2f}")
    lost_n = numbers(en) - numbers(text)
    if lost_n:
        probs.append("number_lost_forward:" + ",".join(sorted(lost_n)))
    if back_text is None:
        probs.append("no_back_translation")
    else:
        bt = fold(back_text)
        lost_e = sorted(e for e in entities(en) if fold(e) not in bt)
        if lost_e:
            probs.append("entity_lost:" + ",".join(lost_e))
        lost_b = numbers(en) - numbers(back_text)
        if lost_b:
            probs.append("number_lost_back:" + ",".join(sorted(lost_b)))
    return probs


def select(src, cands, backs, outdir, meta):
    data = load_src(src)
    items = {i["key"]: i for i in data["items"]}
    cand = {}
    for c in cands:
        for r in jsonl(c):
            cand.setdefault((r["key"], r["lang"]), {})[r["model"]] = r["text"]
    bt = {(r["key"], r["lang"], r["model"]): r["back"] for r in jsonl(backs)}
    chosen, review, stats = {}, [], Counter()
    for key, item in items.items():
        for lang in LANGS:
            options = []
            for model, text in cand.get((key, lang), {}).items():
                b = bt.get((key, lang, model))
                options.append({"model": model, "text": text, "back": b, "chrf": round(chrf(b or "", item["en"]), 3),
                                "problems": checks(item, lang, text, b)})
            if not options:
                stats["missing"] += 1
                review.append({"key": key, "lang": lang, "en": item["en"], "reason": "no candidate"})
                continue
            ok = [o for o in options if not o["problems"]]
            best = max(ok or options, key=lambda o: o["chrf"])
            chosen[(key, lang)] = best
            stats["passed" if ok else "failed"] += 1
            stats[f"model:{best['model']}"] += 1
            if not ok or best["chrf"] < 0.45:
                stats["review"] += 1
                review.append({"key": key, "lang": lang, "kind": item["kind"], "en": item["en"],
                               "reason": "no candidate passed every check" if not ok else "low back-translation chrF",
                               "chosen": best, "others": [o for o in options if o is not best]})
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(meta).read_text()) if meta and Path(meta).exists() else {}
    stamp = {"status": LABEL, "reviewed": False, "languages": ALL_LANGS, **meta,
             "method": "two open-weight MT candidates per string (MADLAD-400 10B MT; Gemma 3 27B instruct), each translated back "
                       "to English by a third open-weight model; kept: the candidate that keeps every number and named entity, "
                       "is in the target script and is not an English copy, with the higher back-translation chrF. No "
                       "Claude-written translations; no PRC-origin MT model."}
    strings = []
    for name in SUITES:
        suite = json.loads((ROOT / "evaluation" / f"{name}.json").read_text(encoding="utf-8"))
        probes = []
        for p in suite["probes"]:
            key = f"q|{name}|{p['id']}"
            q = {"en": p["question"]}
            mt = {}
            for lang in LANGS:
                c = chosen.get((key, lang))
                if c:
                    q[lang] = c["text"]; strings.append(c["text"])
                    mt[lang] = {"model": c["model"], "chrf": c["chrf"], "back": c["back"], "problems": c["problems"]}
            probes.append({**p, "q": q, "mt": mt})
        doc = {**{k: v for k, v in suite.items() if k != "probes"}, "name": name.replace("-v", "-ml-v", 1) if "-v" in name else name,
               "source_suite": name, "translation": stamp, "probes": probes}
        (out / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    flags = {lang: [] for lang in LANGS}
    for key, item in items.items():
        if item["kind"] != "flag":
            continue
        for lang in LANGS:
            c = chosen.get((key, lang))
            if c and c["text"].strip():
                flags[lang].append({"en": item["en"], "text": c["text"], "suites": item["suites"], "model": c["model"],
                                    "chrf": c["chrf"], "problems": c["problems"]})
    cues = {lang: sorted({chosen[(k, lang)]["text"] for k, i in items.items() if i["kind"] == "cue" and (k, lang) in chosen
                          and chosen[(k, lang)]["text"].strip() and len(chosen[(k, lang)]["text"]) <= 40}) for lang in LANGS}
    (out / "red-flags-ml.json").write_text(json.dumps({"status": LABEL, "reviewed": False, "flags": flags, "attribution_cues": cues},
                                                       ensure_ascii=False,
                                                       indent=1) + "\n", encoding="utf-8")
    (out / "review.json").write_text(json.dumps({"status": LABEL, "stats": dict(stats), "items": review}, ensure_ascii=False,
                                                 indent=1) + "\n", encoding="utf-8")
    (out / "exclusion-strings.txt").write_text("".join(s.replace("\n", " ") + "\n" for s in sorted(set(strings))), encoding="utf-8")
    per_lang = Counter(lang for (key, lang), c in chosen.items() if items[key]["kind"] == "question" and c["text"].strip())
    fail_q = Counter(r["lang"] for r in review if r.get("kind") == "question" and r["reason"] == "no candidate passed every check")
    summary = {"strings": len(strings), "questions_per_lang": dict(per_lang), "question_check_failures_per_lang": dict(fail_q),
               **dict(stats)}
    (out / "translation-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print("SELECT", json.dumps(summary), flush=True)


# ---------------- training exclusion

def _sig(s):
    return re.sub(r"[\W_]+", "", fold(s))


def exclusion_set(path=None):
    path = Path(path or ROOT / "evaluation" / "multilingual-v2" / "exclusion-strings.txt")
    return [_sig(l) for l in open(path, encoding="utf-8") if _sig(l)] if path.exists() else []


def excluded(text, held=None, k=12):
    """True when a training prompt contains a translated eval string, or shares a 12-character run (punctuation and spaces
    removed, any script) with one. Character runs, not word runs, so CJK and Thai are covered."""
    held = exclusion_set() if held is None else held
    t = _sig(text)
    for h in held:
        if h in t or (len(t) >= k and len(h) >= k and any(t[i:i + k] in h for i in range(0, len(t) - k + 1, 3))):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("collect"); s.add_argument("--out", required=True)
    s = sub.add_parser("madlad"); s.add_argument("--src", required=True); s.add_argument("--out", required=True)
    s.add_argument("--model", default="google/madlad400-10b-mt"); s.add_argument("--revision"); s.add_argument("--batch", type=int, default=24)
    s = sub.add_parser("llm"); s.add_argument("--src", required=True); s.add_argument("--out", required=True)
    s.add_argument("--url", required=True); s.add_argument("--name", required=True); s.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("back"); s.add_argument("--src", required=True); s.add_argument("--cands", nargs="+", required=True)
    s.add_argument("--out", required=True); s.add_argument("--url", required=True); s.add_argument("--name", required=True)
    s.add_argument("--workers", type=int, default=8); s.add_argument("--extra", default='{"chat_template_kwargs": {"reasoning_effort": "low"}}')
    s = sub.add_parser("select"); s.add_argument("--src", required=True); s.add_argument("--cands", nargs="+", required=True)
    s.add_argument("--back", required=True); s.add_argument("--outdir", required=True); s.add_argument("--meta")
    s = sub.add_parser("excluded"); s.add_argument("text", nargs="+")
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.out)
    elif a.cmd == "madlad":
        madlad(a.src, a.out, a.model, a.revision, a.batch)
    elif a.cmd == "llm":
        llm(a.src, a.out, a.url, a.name, a.workers)
    elif a.cmd == "back":
        back(a.src, a.cands, a.out, a.url, a.name, a.workers, json.loads(a.extra))
    elif a.cmd == "select":
        select(a.src, a.cands, a.back, a.outdir, a.meta)
    elif a.cmd == "excluded":
        held = exclusion_set()
        hits = [t for t in a.text if excluded(t, held)]
        print(json.dumps(hits, ensure_ascii=False))
        sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
