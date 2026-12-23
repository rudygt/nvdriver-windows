//! GP10x (Pascal, GTX 1080 Ti `GP102`) pre-GSP bring-up core, ported from the Linux driver.
//!
//! Source: nvdriver (Linux) production commit c47cf337, `src/nvidia/kernel/gp107_firmware.rs`.
//! There the GP102 signed-runtime path (`try_gp107_signed_runtime`) brought a GTX 1080 Ti up
//! on bare metal with NVIDIA R580 firmware (`[H]` on Linux, recorded in that repository). Those
//! functions only need BAR0 register I/O, a clock and PRAMIN, so they move here behind
//! [`crate::gpu::MmioAccess`] and [`crate::platform`] with the same register sequences.
//!
//! The ACR step ([`acr`], [`acr_image`], [`wpr`], [`vpr_scrub`], [`flush_page`]) comes from the
//! later commit aaeb3499, which also ran a GTX 1080 (`GP104`) on Linux.
//! The graphics engine modules ([`context`], [`channel`], [`gr`], [`gr_topology`], [`sm_order`],
//! [`sec2_queue`]) come from the later Linux commit aaeb3499, which ran on a GTX 1080 (`GP104`);
//! start with [`context`] for the order of use.
//!
//! Nothing in this module is wired into `DxgkDdiStartDevice` yet: a GP102 StartDevice still
//! fails closed with `STATUS_NOT_SUPPORTED`. No claim about stock `nvlddmkm.sys` (582.78)
//! behavior is made here; the reference is the Linux implementation (`[A]` static reading of
//! our own tree) and the offline replay tests (`[V]`).
//!
//! Errors keep the Linux errno meaning ([`Error::errno`]) so the replay vectors compare 1:1.
#![forbid(unsafe_code)]

use crate::gpu::MmioAccess;

pub mod acr;
pub mod acr_image;
pub mod channel;
pub mod context;
pub mod falcon;
pub mod flush_page;
pub mod instance;
pub mod pramin;
pub mod vpr_scrub;
pub mod wpr;
pub mod gr;
pub mod gr_buffers;
pub mod gr_topology;
pub mod instance;
pub mod pramin;
pub mod sec2_queue;
pub mod sm_order;

#[cfg(test)]
mod acr_fixture;
#[cfg(test)]
mod acr_image_tests;
#[cfg(test)]
#[rustfmt::skip]
mod acr_image_vectors;
#[cfg(test)]
mod acr_tests;
#[cfg(test)]
#[rustfmt::skip]
#[allow(clippy::type_complexity)]
mod acr_vectors;
#[cfg(test)]
mod falcon_tests;
#[cfg(test)]
#[rustfmt::skip]
#[allow(clippy::type_complexity)]
mod falcon_vectors;
#[cfg(test)]
mod gr_model;
#[cfg(test)]
mod gr_tests;
#[cfg(test)]
#[rustfmt::skip]
mod gr_vectors;
#[cfg(test)]
mod instance_tests;
#[cfg(test)]
#[rustfmt::skip]
#[allow(clippy::type_complexity)]
mod instance_vectors;
#[cfg(test)]
mod pramin_tests;
#[cfg(test)]
#[rustfmt::skip]
#[allow(clippy::type_complexity)]
mod pramin_vectors;
#[cfg(test)]
pub(crate) mod replay;
#[cfg(test)]
mod vpr_scrub_tests;
#[cfg(test)]
#[rustfmt::skip]
#[allow(clippy::type_complexity)]
mod vpr_scrub_vectors;
#[cfg(test)]
#[rustfmt::skip]
mod wpr_vectors;
mod sm_order_tests;

/// Stands in for Linux `nv_rs_os_schedule_tick` (`schedule_timeout(1)`, one jiffy) inside
/// the time-based polls. Only the wait granularity depends on it; the deadlines are absolute.
pub const YIELD_US: u32 = 1000;

/// Failure of a bring-up step, with the Linux errno it replaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// `-EIO` (-5): a PRI error read back, a readback mismatch or a firmware refusal.
    Io,
    /// `-ENOMEM` (-12): a host buffer or DMA page could not be allocated.
    NoMemory,
    /// `-EBUSY` (-16).
    Busy,
    /// `-ENODEV` (-19): an engine is missing from the device table.
    NoDevice,
    /// `-EINVAL` (-22): bad placement, size or alignment.
    Invalid,
    /// `-ETIMEDOUT` (-110).
    Timeout,
}

impl Error {
    /// The Linux errno this error replaces (negative).
    pub const fn errno(self) -> i32 {
        match self {
            Self::Io => -5,
            Self::NoMemory => -12,
            Self::Busy => -16,
            Self::NoDevice => -19,
            Self::Invalid => -22,
            Self::Timeout => -110,
        }
    }
}

/// Reads `register` and rejects the PRI-error values: all ones (no decode) and `0xbad0_0000`
/// in the top 12 bits (an unpowered or absent unit).
///
/// Linux: `gp107_firmware.rs:1244-1250` `read_pri_status`.
pub fn read_pri_status(io: &impl MmioAccess, register: u32) -> Result<u32, Error> {
    let value = io.read32(register);
    if value == u32::MAX || value & 0xfff0_0000 == 0xbad0_0000 {
        return Err(Error::Io);
    }
    Ok(value)
}
