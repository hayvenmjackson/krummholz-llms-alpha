"""Recreate the Montréal generation-3 model directly in a Transformers instance."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "12e5f367ac55ac28f119aa8fe11cf7fcfa5fd6b49859955e9bbe2448accd7b40"
STATE = "e30da6cf95160ccaeec11e3917beb28e09403b2ce7a2c9c770afe525dd6cb091"
THETA = "1237bac34af2d02933a1f37cd49f911022305a5fa4907d96a5f051a7b2216b49"
CONSTITUTION = "1c7164e284a9c69734d932f63462f6a0b30a488052e0596cd5e62105728227ca"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure(parser):
    parser.add_argument("--base", type=Path, required=True, help="Pinned native upstream snapshot directory")
    parser.add_argument("--weights", type=Path, required=True, help="Downloaded Atlantic v0.9 release directory")
    parser.add_argument("--system", type=Path, default=HERE / "system.txt")


def verified_system(path):
    if digest(path) != CONSTITUTION:
        raise ValueError("Atlantic constitutional prompt hash differs from the Montréal run")
    return path.read_text(encoding="utf8").strip()


def load_gen3(args):
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForImageTextToText, AutoProcessor

    exact = args.weights / "exact"
    state = exact / "reconstructed-gen3-state.safetensors"
    svd = exact / "atlantic-v8-svd.safetensors"
    pins = json.loads((HERE / "gen3-upstream.json").read_bytes())
    if digest(state) != STATE or digest(HERE / "basis/es_math.py") != "adee7fd6df23efdaf20281eee137480aec115b144ed73fab86dba4c316574fb9":
        raise ValueError("Incorrect generation-3 state or merge implementation")
    verified_system(args.system)
    if digest(HERE / "basis/vision.py") != "b8d716ffbed73fff19dc8ff6fb097a5f03f492af18c0e3a9ca71bb86e3448e54":
        raise ValueError("The vision basis implementation differs from the frozen run")
    for name, expected in pins["shards"].items():
        if digest(args.base / name) != expected:
            raise ValueError(f"Upstream model shard hash differs: {name}")
    for name, expected in pins["metadata"].items():
        raw = (args.base / name).read_bytes()
        blob = (hashlib.sha256(raw).hexdigest() if len(expected) == 64 else
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest())
        if blob != expected:
            raise ValueError(f"Upstream model metadata differs: {name}")
    from basis.vision import VisionSpace, canonical_name, tensor_sha256
    from basis.es_math import candidate_into

    vision = VisionSpace.load(exact / "vision-basis")
    svd_hash = digest(svd)
    space = hashlib.sha256((svd_hash + vision.fingerprint()).encode()).hexdigest()
    if hashlib.sha256(f"{space}/9984".encode()).hexdigest() != PIN:
        raise ValueError("The text and vision bases do not match the frozen joint-space fingerprint")
    with safe_open(state, framework="pt") as f:
        theta = f.get_tensor("theta")
    if theta.shape != (9984,) or theta.dtype != torch.float32 or hashlib.sha256(theta.numpy().astype("<f4").tobytes()).hexdigest() != THETA:
        raise ValueError("Incorrect generation-3 coordinates")

    model = AutoModelForImageTextToText.from_pretrained(args.base, local_files_only=True, dtype=torch.bfloat16,
                                                        device_map={"": "cuda"}, attn_implementation="sdpa")
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    params = dict(model.named_parameters())
    changed_text = changed_vision = 0
    with torch.no_grad(), safe_open(svd, framework="pt") as f:
        meta = f.metadata()
        names = json.loads(meta["modules"])
        if len(set(names)) != 496 or len(names) != 496 or int(meta["r"]) != 16:
            raise ValueError("Unexpected Atlantic text basis dimensions")
        for i, name in enumerate(names):
            dest = params[name + ".weight"]
            if dest.dtype != torch.bfloat16:
                raise ValueError(f"Wrong dtype for {name}")
            b, a, u, v = (f.get_tensor(name + "." + key).to(dest.device) for key in ("lora_B", "lora_A", "U", "V"))
            # JointSpace.physical multiplies in float64. es_apply then casts to float32.
            ds = (theta[16*i:16*i+16].double() * f.get_tensor(name + ".S").double()).float().to(dest.device)
            candidate_into(dest, dest, b, a, float(meta["scale"]), u, v, ds)
            changed_text += 1
        for name, dest in params.items():
            canonical = canonical_name(name)
            if canonical not in vision.by_name:
                continue
            if tensor_sha256(dest) != vision.by_name[canonical].base_sha256:
                raise ValueError(f"Upstream vision weight differs at {name}")
            dest.copy_(vision.evolved(canonical, dest, theta[7936:]))
            changed_vision += 1
    if (changed_text, changed_vision) != (496, 42):
        raise ValueError("Incomplete generation-3 materialization")
    torch.cuda.empty_cache()
    receipt = dict(parent="Atlantic v9 generation 3", upstream=pins["revision"], text_basis=svd_hash,
                   vision_basis=vision.fingerprint(), joint_fingerprint=PIN, state_sha256=STATE,
                   coordinates_sha256=THETA, text_targets=changed_text, vision_targets=changed_vision)
    return model, processor, receipt
