//! OS services that the shared hardware core needs beyond BAR0 register access.
//!
//! The pre-GSP Pascal bring-up ported from the Linux driver needs register I/O
//! ([`crate::gpu::MmioAccess`]), a clock, zeroed host buffers and one device-visible page.
//! The Linux kernel crate implements these as `LinuxClock` plus `nv_rs_os_busy_us` /
//! `nv_rs_os_schedule_tick`, `ImageBuffer` and `LinuxDma` (nvdriver
//! `src/nvidia/kernel/{clock.rs,gp107_firmware.rs,dma.rs}` at c47cf337). `kernel-wddm`
//! implements them for Windows; nothing in this module calls the OS.
#![forbid(unsafe_code)]

/// Monotonic time and waiting.
///
/// The core calls [`Clock::sleep_us`] from polled bring-up loops only. On Windows those run in
/// `DxgkDdiStartDevice` at `PASSIVE_LEVEL`, so the implementation may stall for short waits
/// and must use a dispatcher wait (`KeDelayExecutionThread`) for long ones. It is never called
/// with a lock held that the implementation would need.
pub trait Clock {
    /// Monotonic time in microseconds. Only differences are meaningful.
    fn now_us(&mut self) -> u64;
    /// Waits at least `us` microseconds.
    fn sleep_us(&mut self, us: u32);
}

/// A host allocation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocError;

/// A CPU-only host buffer of a fixed size, zeroed on allocation.
///
/// Used for images composed on the host and then written to VRAM through PRAMIN (Linux
/// `ImageBuffer`). On Windows the backing is non-paged pool: these buffers can exceed the
/// 1 KiB kernel stack-frame limit by orders of magnitude and must never live on the stack.
pub trait HostBuffer: Sized {
    /// Allocates `bytes` zeroed bytes. Fails instead of panicking when memory is short.
    fn zeroed(bytes: usize) -> Result<Self, AllocError>;
    fn as_bytes(&self) -> &[u8];
    fn as_bytes_mut(&mut self) -> &mut [u8];
}

/// One page of system memory that the GPU can reach by DMA.
///
/// Pascal bring-up needs exactly one 4 KiB page below 4 GiB (the flush page; Linux `LinuxDma`).
pub trait DmaPage {
    /// Device-visible (bus) address of the first byte.
    fn phys(&self) -> u64;
    fn bytes(&self) -> &[u8];
    fn bytes_mut(&mut self) -> &mut [u8];
}
