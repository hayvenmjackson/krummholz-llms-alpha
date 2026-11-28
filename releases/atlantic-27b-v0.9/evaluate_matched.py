"""Generate and blind the frozen 48 paired replies; no live network or provider calls."""
import argparse
import hashlib
import json
import os
import secrets
import signal
import time
from collections import Counter
from pathlib import Path

from atlantic_gen3 import configure, digest, verified_system
from corpus.replay_lookup import run_case
from inference_targeted import generate_next, load_inference

HERE = Path(__file__).resolve().parent
PINS = {"inputs": "ccb8f3b457553413dd14d6a47666cebbf224126f7cbdad85d911f8d3aae7624f",
        "registry": "f41fa92ab976b83a91e5df08d28c27668b3a926d7d58b7eb051c4b60f627d089",
        "cases": "47cd59f401e4fe1de54c722a301cde0d53dd309b302a0ebc5aaab371006ee34c"}
VARIANTS = ("gen3", "targeted_sft")


def atomic(path, text):
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def load_inputs(data_root):
    sets = {}
    for key, expected in PINS.items():
        path = data_root / f"corpus/evaluation/matched-dev-{key}.jsonl"
        if digest(path) != expected:
            raise ValueError(f"Frozen {key} digest mismatch")
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        vals = {r["id"]: r for r in rows}
        if len(rows) != 48 or len(vals) != 48:
            raise ValueError("Expected 48 distinct cases")
        sets[key] = vals
    inputs = sets["inputs"]
    if not all(set(x) == set(inputs) for x in sets.values()):
        raise ValueError("Frozen cohort ID mismatch")
    modes = Counter(r["evaluation_mode"] for r in inputs.values())
    if modes != {"vision": 32, "tool_loop_replay": 10, "text": 6}:
        raise ValueError(f"Unrecognized cohort: {modes}")
    fixtures = {}
    for ident, item in inputs.items():
        if set(item) - {"id","prompt","evaluation_mode","image_path","image_sha256"}:
            raise ValueError("Unexpected or privileged input field")
        if item["evaluation_mode"] == "vision":
            image = (data_root / item["image_path"]).resolve()
            if not image.is_relative_to(data_root.resolve()) or digest(image) != item["image_sha256"]:
                raise ValueError(f"Frozen image mismatch at {ident}")
        if item["evaluation_mode"] == "tool_loop_replay":
            case = sets["cases"][ident]
            if case["messages"][0] != {"role":"user","content":item["prompt"]}:
                raise ValueError("Fixture query does not match public question")
            # Only the broker receives this fixture. No reference final is needed to replay a lookup.
            fixtures[ident] = {"id":ident, "behavior":case["behavior"], "messages":case["messages"][:-1]}
    return inputs, fixtures


class ClockExpired(Exception):
    pass


class LimitedModel:
    def __init__(self, model, deadline):
        self.model = model
        self.device = model.device
        self.deadline = deadline

    def generate(self, **kwargs):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise ClockExpired
        result = self.model.generate(max_time=left, **kwargs)
        if time.monotonic() >= self.deadline:
            raise ClockExpired
        return result


def one(model, processor, row, system, data_root, fixture, limit):
    turns = []
    def respond(history):
        if history[:1] != [{"role": "user", "content": row["prompt"]}]:
            raise ValueError("Broker changed original user request")
        response = generate_next(model, processor, row, system, data_root, observed_history=history[1:],
                                 max_new_tokens=limit)
        turns.append(dict(public=response["public"], complete=response["complete"], generated_tokens=response["generated_tokens"]))
        return response
    response = run_case(fixture, respond) if fixture else respond([{"role":"user","content":row["prompt"]}])
    return {**response, "public_turns":turns}


def create_or_read_run(private, fingerprint, ids):
    state = private / "run.json"
    if state.exists():
        prior = json.loads(state.read_bytes())
        if prior["fingerprint"] != fingerprint:
            raise ValueError("Evaluation configuration changed; use a new result directory")
        return prior["blind_key"]
    pairs = {}
    for ident in ids:
        pair = VARIANTS if secrets.randbits(1) else VARIANTS[::-1]
        pairs[ident] = dict(zip(("A","B"),pair))
    atomic(state, dump({"fingerprint":fingerprint, "blind_key":pairs}))
    return pairs


def record_path(private, ident, variant):
    return private / (hashlib.sha256(ident.encode()).hexdigest() + "-" + variant + ".json")


def export_pairs(out, private, inputs, key):
    rows = []
    for ident, item in inputs.items():
        if not all(record_path(private, ident, name).is_file() for name in VARIANTS):
            continue
        for slot in ("A","B"):
            answer = json.loads(record_path(private, ident, key[ident][slot]).read_bytes())
            # The blind file intentionally omits provider grading flags, correctness, model identity and order of execution.
            rows.append({**item,"slot":slot,"public":answer["public"],"complete":answer["complete"],
                         "public_turns":answer["public_turns"],
                         "observed_evidence":answer.get("observed_evidence",[])})
    atomic(out / "blind-replies.jsonl", "".join(dump(r)+"\n" for r in rows))
    return len(rows)//2


def run(args):
    import fcntl
    from peft import PeftModel
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    private = args.out / "private"
    private.mkdir(mode=0o700, exist_ok=True)
    lock = (private / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inputs, fixtures = load_inputs(args.data_root)
    system = verified_system(args.system)
    adapter = args.checkpoint / "adapter_model.safetensors"
    state = json.loads((args.checkpoint / "state.json").read_bytes())
    complete = json.loads((args.checkpoint.parent / "complete.json").read_bytes())
    if (state["adapter_sha256"] != digest(adapter) or state["cursor"] != complete["rows"]
            or complete["inventory_sha256"] != state["identity"]["inventory"]):
        raise ValueError("Expected the checksum-verified full-epoch private candidate")
    code = {p:digest(HERE/p) for p in ("evaluate_matched.py","inference_targeted.py","target_data.py","corpus/replay_lookup.py")}
    fingerprint = dict(adapter=state["adapter_sha256"], parent=state["identity"]["parent"], pins=PINS,
                       max_new_tokens=args.max_new_tokens, max_pixels=args.max_pixels, code=code)
    key = create_or_read_run(private, fingerprint, inputs)
    if export_pairs(args.out, private, inputs, key) == 48:
        print("All 48 pairs already complete", flush=True)
        return
    model, processor, receipt = load_inference(args, max_pixels=args.max_pixels)
    if state["identity"]["parent"] != receipt:
        raise ValueError("SFT adapter does not match reconstructed generation-3 parent")
    for variant in VARIANTS:
        needed = [item for i,item in inputs.items() if not record_path(private,i,variant).is_file()]
        if not needed:
            continue
        if variant == "targeted_sft":
            model = PeftModel.from_pretrained(model, args.checkpoint, is_trainable=False).eval()
        with_clock = LimitedModel(model, args.deadline)
        for item in needed:
            result = one(with_clock, processor, item, system, args.data_root, fixtures.get(item["id"]), args.max_new_tokens)
            atomic(record_path(private,item["id"],variant), dump(result))
            pairs = export_pairs(args.out, private, inputs, key)
            print(dump({"completed_pairs":pairs,"total_pairs":48,"private_replies":len(list(private.glob("*-*.json")))}),flush=True)
    if export_pairs(args.out, private, inputs, key) != 48:
        raise RuntimeError("Incomplete paired outputs")
    print("Complete: 48 blind pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    configure(parser)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--max-new-tokens",type=int,default=512)
    parser.add_argument("--max-pixels",type=int,default=1048576)
    parser.add_argument("--max-seconds",type=float,required=True)
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.max_seconds <= 0:
        parser.error("Positive generation and time limits are required")
    args.deadline = time.monotonic()+args.max_seconds
    def expire(*_):
        raise ClockExpired
    signal.signal(signal.SIGALRM,expire)
    signal.setitimer(signal.ITIMER_REAL,args.max_seconds)
    try:
        run(args)
    except ClockExpired:
        raise SystemExit("Evaluation wall-time reached. Resume with the same configuration and output directory.")
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__ == "__main__":
    main()
