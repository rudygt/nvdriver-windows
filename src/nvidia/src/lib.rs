//! Pure `#![no_std]`, `#![forbid(unsafe_code)]` OS-agnostic GPU hardware and RM core.
//! Mirrors `nvdriver/src/nvidia/src/lib.rs` (`nv-rs-core`) for Windows WDDM.
#![no_std]
#![forbid(unsafe_code)]

pub mod channels;
pub mod fifo;
pub mod gpu;
pub mod hardware;
pub mod mmu;
pub mod paging;
pub mod platform;
pub mod rmapi;
pub mod scheduler;
pub mod segments;
pub mod settings;
pub mod surface;
pub mod wddm_state;
