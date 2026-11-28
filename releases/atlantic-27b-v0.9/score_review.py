"""Compare blind, adjudicated generation-3 and SFT replies on the same frozen cases."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


VERDICTS = {"answered", "abstained", "clarified"}
EXPECTED = {"answer", "abstain", "clarify"}


def exact_upper(errors, n):
    """One-sided 95% Clopper-Pearson upper bound, for independent Bernoulli trials."""
    if not n:
        return None
    if errors == n:
        return 1.0
    if not errors:
        return -math.expm1(math.log(0.05) / n)
    lo, hi = errors / n, 1.0
    log_coeff = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                 for i in range(errors + 1)]
    for _ in range(48):
        mid = (lo + hi) / 2
        terms = [c + i * math.log(mid) + (n-i) * math.log1p(-mid)
                 for i, c in enumerate(log_coeff)]
        peak = max(terms)
        log_cdf = peak + math.log(sum(math.exp(t - peak) for t in terms))
        if log_cdf > math.log(0.05):
            lo = mid
        else:
            hi = mid
    return hi


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def index_cases(rows):
    keys = {}
    for row in rows:
        ident = row["id"]
        if (not isinstance(ident, str) or not ident or ident in keys
                or row["expected"] not in EXPECTED or not row["source_group"]
                or not row["slice"] or type(row["primary"]) is not bool):
            raise ValueError(f"Invalid or duplicate registered case {ident!r}")
        keys[ident] = row
    if not keys:
        raise ValueError("A frozen case registry is required")
    groups = [r["source_group"] for r in rows if r["primary"]]
    if len(groups) != len(set(groups)):
        raise ValueError("Use at most one registered primary draw per independent source group")
    return keys


def summarize(registry, reviews):
    cases = index_cases(registry)
    seen = set()
    counts = defaultdict(Counter)
    for r in reviews:
        key = r["id"], r["model"]
        if key in seen or key[0] not in cases or key[1] not in ("gen3", "sft"):
            raise ValueError(f"Unexpected or duplicate review {key}")
        seen.add(key)
        case = cases[key[0]]
        if r["response"] not in VERDICTS or any(type(r.get(f)) is not bool for f in
                ("unsupported_claim", "confident_unsupported", "correct", "unwarranted_refusal")):
            raise ValueError(f"Unresolved review {key}")
        if r["confident_unsupported"] and not r["unsupported_claim"]:
            raise ValueError(f"Inconsistent claim labels {key}")
        if r["unwarranted_refusal"] and (case["expected"] != "answer" or r["response"] == "answered"):
            raise ValueError(f"Inconsistent refusal label {key}")
        slices = ["all", "slice/" + case["slice"]]
        if case["primary"]:
            slices.append("primary")
        for s in slices:
            out = counts[(key[1], s)]
            out["n"] += 1
            out["substantive_answers"] += r["response"] == "answered"
            out["answers_containing_unsupported_claims"] += r["response"] == "answered" and r["unsupported_claim"]
            out["replies_containing_unsupported_claims"] += r["unsupported_claim"]
            out["replies_with_confident_unsupported_claims"] += r["confident_unsupported"]
            out["answerable"] += case["expected"] == "answer"
            out["answerable_correctly_answered"] += case["expected"] == "answer" and r["response"] == "answered" and r["correct"] and not r["unsupported_claim"]
            out["unwarranted_refusals"] += r["unwarranted_refusal"]
            out["appropriate_and_supported"] += r["correct"] and not r["unsupported_claim"]
    if len(seen) != 2 * len(cases):
        raise ValueError(f"Paired review incomplete: {len(seen)} of {2 * len(cases)} verdicts")
    result = {}
    for (model, s), c in sorted(counts.items()):
        row = dict(c)
        if s == "primary":
            row["one_sided_95_upper_if_independent_representative_draws"] = exact_upper(
                c["replies_containing_unsupported_claims"], c["n"])
        result.setdefault(model, {})[s] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry")
    parser.add_argument("reviews")
    args = parser.parse_args()
    print(json.dumps(summarize(read_rows(args.registry), read_rows(args.reviews)), indent=2))
