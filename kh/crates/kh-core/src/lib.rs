//! kh-core: the Krummholz Harness core.
//!
//! The harness is named `kh` (Krummholz Harness). The old working name `kz` is
//! retired; historical documents may still mention it.
//!
//! Modules are owned by separate workstreams and must stay free of network and
//! model-inference dependencies. The CLI and cross-platform tests drive them.

pub mod a11y;
pub mod action;
pub mod constitution;
pub mod identity;
pub mod memory;
pub mod policy;
pub mod prompt;
pub mod retry;
pub mod state;

pub const KH_VERSION: &str = env!("CARGO_PKG_VERSION");
