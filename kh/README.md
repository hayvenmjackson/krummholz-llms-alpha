# kh: the Krummholz Harness

`kh` is the Rust host for Allagash and the other Krummholz models. It replaces the Python `harness_search` runner and the Python `krummholz_memory` prototype. The old working name `kz` is retired; historical ADR-007 text and old memory strings may still mention it, and the new CLI uses `kh memory on`.

The host owns the deterministic parts:

- the versioned all-in-one system prompt built from the Krummholz Constitution, the identity contract and the tool/action contracts;
- the identity gate and its regenerate/replace policy;
- the safety policy engine and action broker (no bio, no cyber, least privilege, fail closed);
- the accessibility parser, element resolver, state validator and retry loop for semantic computer use;
- the on-device memory store, five memory tools and local executor;
- cross-platform packaging and tests.

The model remains an external open-weight checkpoint behind a local OpenAI-compatible or llama-server backend. The host does not ship model weights in the binary. A signed release bundle pairs `kh` with the model manifest and assets.

## Quick start

```powershell
cargo test --manifest-path kh/Cargo.toml
cargo run --manifest-path kh/Cargo.toml -p kh-cli -- selftest
cargo run --manifest-path kh/Cargo.toml -p kh-cli -- prompt --hash
cargo run --manifest-path kh/Cargo.toml -p kh-cli -- identity --answer "I am Allagash, a Krummholz AI model."
```

Release builds are written by `kh/scripts/package.ps1` (Windows .exe and tar.gz) and `kh/scripts/package.sh` (POSIX tar.gz).

## Layout

| Path | Purpose |
| --- | --- |
| `crates/kh-core/src/constitution.rs` | Krummholz Constitution text and provenance |
| `crates/kh-core/src/prompt.rs` | Versioned full prompt, hash and contract |
| `crates/kh-core/src/identity.rs` | Deterministic identity gate |
| `crates/kh-core/src/policy.rs` | Constitution-derived safety policy engine |
| `crates/kh-core/src/a11y.rs` | Accessibility tree parser and element list |
| `crates/kh-core/src/action.rs` | Semantic action schema, resolver and action broker |
| `crates/kh-core/src/state.rs` | State validation and expected-change checks |
| `crates/kh-core/src/retry.rs` | Bounded retry loop for rejected/stale actions |
| `crates/kh-core/src/memory.rs` | Rust memory.md store, tools and executor |
| `crates/kh-cli/src/main.rs` | The `kh` binary |

## Status and scope

This is the first Rust host cut. It is tested offline on the host and in emulated environments; model inference, model asset download and the full mobile app shell are separate integration steps. A `kh serve` gateway and the Rust model backend arrive after the core gates are stable. The Python harnesses are deprecated and kept only as reference implementations while the Rust host reaches parity.

No under-1% claim, no safety guarantee, and no computer-use capability claim follows from the host tests. The kill-switch research and limits are in `docs/KILL_SWITCH_2026-12-29.md` once merged.
