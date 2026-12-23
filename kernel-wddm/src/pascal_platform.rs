//! Windows implementations of the OS services that the Pascal pre-GSP bring-up core needs
//! ([`nv_win_core::platform`] and [`PraminLock`]), plus word access to a BAR1 range.
//!
//! Everything here is for `DxgkDdiStartDevice` / `DxgkDdiStopDevice` at `PASSIVE_LEVEL`, in one
//! thread. Constructors check the IRQL and fail instead of calling a DDI at the wrong level.
//! Nothing is wired into `DxgkDdiStartDevice` yet: Pascal is still refused by the start gate.
//!
//! The logic without an OS call (`ticks_for`, `remaining_us`, `next_wait`, `page_in_reach`,
//! `bar1_range`, `word_at`) is separate so that `tests/miniport/pascal_platform.rs` covers it.

use crate::dma::DmaAllocation;
use crate::dxgk::rm_pool::Buffer;
use crate::nt::{
    KeDelayExecutionThread, KeGetCurrentIrql, KeQueryPerformanceCounter, KeStallExecutionProcessor,
    MmMapIoSpaceEx, MmUnmapIoSpace, APC_LEVEL, PAGE_NOCACHE, PAGE_READWRITE, PASSIVE_LEVEL,
};
use crate::sync::{DispatchGuard, DispatchMutex};
use core::marker::PhantomData;
use nv_win_abi::wddm::PciResourceBar;
use nv_win_core::gpu::pascal::pramin::PraminLock;
use nv_win_core::platform::{AllocError, Clock, DmaPage, HostBuffer};

const PAGE: usize = 0x1000;
const US_PER_SECOND: u64 = 1_000_000;

fn at_passive() -> bool {
    // SAFETY: callable at any IRQL, no arguments.
    unsafe { KeGetCurrentIrql() == PASSIVE_LEVEL }
}

// --- Clock ---------------------------------------------------------------------------------

/// Longest single `KeStallExecutionProcessor` call; the WDK limits it to 50 us.
const STALL_STEP_US: u32 = 50;
/// Waits up to this length are stalled, longer ones give up the processor. Same limit as
/// `gsp_session::sleep_us`.
const STALL_LIMIT_US: u32 = 500;

/// The next step of a wait that still has some time to go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    Done,
    /// `KeStallExecutionProcessor` for this many microseconds.
    Stall(u32),
    /// `KeDelayExecutionThread` with this relative (negative) interval in 100 ns units.
    Delay(i64),
}

/// `can_block`: the caller runs below `DISPATCH_LEVEL`.
pub(crate) fn next_wait(remaining_us: u32, can_block: bool) -> Wait {
    match remaining_us {
        0 => Wait::Done,
        us if us <= STALL_LIMIT_US || !can_block => Wait::Stall(us.min(STALL_STEP_US)),
        us => Wait::Delay(-10 * i64::from(us)),
    }
}

/// Performance-counter ticks that last at least `us` microseconds (rounded up).
pub(crate) fn ticks_for(us: u32, frequency: u64) -> u64 {
    let us = u64::from(us);
    let whole = (us / US_PER_SECOND).saturating_mul(frequency);
    let part = (us % US_PER_SECOND).saturating_mul(frequency);
    whole.saturating_add(part.div_ceil(US_PER_SECOND))
}

/// Microseconds until `ticks` have passed, rounded up. `frequency` is not zero.
pub(crate) fn remaining_us(ticks: u64, frequency: u64) -> u32 {
    let frequency = frequency.max(1);
    let whole = (ticks / frequency).saturating_mul(US_PER_SECOND);
    let part = (ticks % frequency).saturating_mul(US_PER_SECOND);
    let us = whole.saturating_add(part.div_ceil(frequency));
    u32::try_from(us).unwrap_or(u32::MAX)
}

/// Microseconds since the counter started, rounded down, without overflow of the product.
pub(crate) fn counter_us(ticks: u64, frequency: u64) -> u64 {
    let frequency = frequency.max(1);
    let whole = (ticks / frequency).wrapping_mul(US_PER_SECOND);
    let part = (ticks % frequency).saturating_mul(US_PER_SECOND);
    whole.wrapping_add(part / frequency)
}

/// [`Clock`] on the performance counter.
///
/// `KeQueryUnbiasedInterruptTime`, which the GSP path uses, only advances at timer ticks (up to
/// 15.6 ms apart). The bring-up times 10 us steps, so this needs the counter.
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowsClock;

impl WindowsClock {
    /// Counter value and frequency in Hz. Any IRQL.
    fn counter() -> (u64, u64) {
        let mut frequency = 0i64;
        // SAFETY: the pointer is to a live local; the counter can be read at any IRQL.
        let ticks = unsafe { KeQueryPerformanceCounter(&mut frequency) };
        (ticks as u64, u64::try_from(frequency).unwrap_or(0).max(1))
    }
}

impl Clock for WindowsClock {
    fn now_us(&mut self) -> u64 {
        let (ticks, frequency) = Self::counter();
        counter_us(ticks, frequency)
    }

    /// Never returns early. A delayed wait can overshoot by one timer tick (up to 15.6 ms), so
    /// deadlines belong on [`Clock::now_us`], not on a count of waits.
    ///
    /// A relative `KeDelayExecutionThread` counts from the last timer tick and may expire up to
    /// one tick early; the loop measures and waits for the rest. At `DISPATCH_LEVEL` and above
    /// the whole time is stalled, which no bring-up caller should need.
    fn sleep_us(&mut self, us: u32) {
        let (start, frequency) = Self::counter();
        let total = ticks_for(us, frequency);
        loop {
            let elapsed = Self::counter().0.wrapping_sub(start);
            let left = remaining_us(total.saturating_sub(elapsed), frequency);
            // SAFETY: callable at any IRQL, no arguments.
            let can_block = unsafe { KeGetCurrentIrql() <= APC_LEVEL };
            match next_wait(left, can_block) {
                Wait::Done => return,
                // SAFETY: callable at any IRQL; at most STALL_STEP_US.
                Wait::Stall(us) => unsafe { KeStallExecutionProcessor(us) },
                Wait::Delay(interval) => {
                    // SAFETY: at or below APC_LEVEL. KernelMode, not alertable, live interval.
                    unsafe { KeDelayExecutionThread(0, 0, &interval) };
                }
            }
        }
    }
}

// --- Host buffer ---------------------------------------------------------------------------

/// [`HostBuffer`] in non-paged pool, zeroed by `ExAllocatePool2` and freed on drop.
///
/// Allocation fails with [`AllocError`] for zero bytes, when pool is short, and above
/// `DISPATCH_LEVEL`. Drop at or below `DISPATCH_LEVEL`.
pub struct PoolBuffer(Buffer);

impl HostBuffer for PoolBuffer {
    fn zeroed(bytes: usize) -> Result<Self, AllocError> {
        Buffer::nonpaged(bytes).map(Self).ok_or(AllocError)
    }

    fn as_bytes(&self) -> &[u8] {
        self.0.as_ref()
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.0.as_mut()
    }
}

// --- DMA page ------------------------------------------------------------------------------

/// Highest physical address the page may use; [`DmaPage`] asks for a page below 4 GiB.
const DMA_LIMIT: u64 = 0xffff_ffff;

/// Whether a whole 4 KiB page at `phys` is aligned and ends at or below [`DMA_LIMIT`].
pub(crate) fn page_in_reach(phys: u64) -> bool {
    phys != 0
        && phys.is_multiple_of(PAGE as u64)
        && phys
            .checked_add(PAGE as u64 - 1)
            .is_some_and(|last| last <= DMA_LIMIT)
}

/// [`DmaPage`]: one zeroed, cached, physically contiguous 4 KiB page below 4 GiB, freed on drop.
///
/// The address is the CPU physical address, as for every other DMA buffer of this driver. It is
/// only a bus address while no DMA remapping domain is active for the GPU.
///
/// The owner must stop the GPU from using the page before dropping it, and must not hold
/// [`DmaPage::bytes`] across a GPU write to it.
pub struct WindowsDmaPage(DmaAllocation);

impl WindowsDmaPage {
    /// `PASSIVE_LEVEL`. `None` when no such page is free.
    pub fn allocate() -> Option<Self> {
        if !at_passive() {
            return None;
        }
        // SAFETY: at PASSIVE_LEVEL, which is below the APC_LEVEL limit.
        let page = unsafe { DmaAllocation::alloc_coherent(PAGE, DMA_LIMIT) }?;
        page_in_reach(page.phys_addr()).then_some(Self(page))
    }
}

impl DmaPage for WindowsDmaPage {
    fn phys(&self) -> u64 {
        self.0.phys_addr()
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the allocation is live and initialized. Callers do not read while the GPU
        // writes (type documentation).
        unsafe { self.0.as_bytes() }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` excludes every other CPU user.
        unsafe { self.0.as_bytes_mut() }
    }
}

// --- PRAMIN lock ---------------------------------------------------------------------------

/// The per-adapter lock of the PRAMIN window selector `0x1700`.
///
/// No other code of this driver names `0x1700` or the `0x700000` window today: the GSP path
/// reaches VRAM through BAR1 and GSP-RM. (The GSP sequencer writes whatever registers GSP-RM
/// asks for, but only on GSP chips.) So this is the only lock for it, and every later user has
/// to take it.
///
/// It is a `KMUTEX` and not a spin lock because the bring-up keeps an exclusive aperture open
/// across [`Clock::sleep_us`]. Owning it also holds off normal kernel APCs.
///
/// Order, outermost first:
/// 1. `dispatch_mutex`
/// 2. `paging_mutex`
/// 3. this lock
/// 4. the spin locks (`state_lock`, `KLOG_LOCK`), only for short sections without a wait
///
/// So never take it at `DISPATCH_LEVEL`, under `state_lock` or under `gsp_lock` (whose waiters
/// spin), and never take one of the two mutexes while holding it. A DPC or ISR that needs VRAM
/// cannot use PRAMIN.
pub struct PraminMutex(DispatchMutex);

impl PraminMutex {
    pub const fn uninit() -> Self {
        Self(DispatchMutex::uninit())
    }

    /// # Safety
    /// Once, before the first [`PraminMutex::lock`], at the final address in non-paged memory
    /// (the adapter context). The object stays there until the last handle is gone.
    pub unsafe fn init(&self) {
        // SAFETY: forwarded to the caller.
        unsafe { self.0.init() };
    }

    /// A [`PraminLock`] for this thread; does not take the lock yet. `None` above
    /// `PASSIVE_LEVEL`.
    ///
    /// # Safety
    /// `mutex` was initialized and stays resident at this address for `'a`. The caller keeps
    /// `PASSIVE_LEVEL` while it uses the handle and has at most one handle per thread: a
    /// `KMUTEX` lets its owner in again, so a second handle would not be excluded.
    pub unsafe fn lock<'a>(mutex: *const Self) -> Option<WindowsPraminLock<'a>> {
        (!mutex.is_null() && at_passive()).then_some(WindowsPraminLock {
            mutex,
            held: None,
            refused: false,
            adapter: PhantomData,
        })
    }
}

/// [`PraminLock`] over a [`PraminMutex`]. Not `Send`: a `KMUTEX` belongs to a thread.
pub struct WindowsPraminLock<'a> {
    mutex: *const PraminMutex,
    held: Option<DispatchGuard<'a>>,
    refused: bool,
    adapter: PhantomData<&'a PraminMutex>,
}

impl WindowsPraminLock<'_> {
    /// Whether a [`PraminLock::acquire`] ever returned without the lock. The trait cannot
    /// report that. It needs a caller that raised the IRQL after [`PraminMutex::lock`]; the
    /// bring-up must treat it as a failed start.
    pub fn refused(&self) -> bool {
        self.refused
    }
}

impl PraminLock for WindowsPraminLock<'_> {
    fn acquire(&mut self) {
        if self.held.is_some() {
            return;
        }
        // An abandoned mutex is released and refused once by `acquire_resident`; the window
        // selector is saved and restored by each owner, so the next owner can go on.
        for _ in 0..2 {
            // SAFETY: `PraminMutex::lock` was promised a resident, initialized mutex, and
            // `acquire_resident` checks the IRQL itself.
            self.held = unsafe { DispatchMutex::acquire_resident(&raw const (*self.mutex).0) };
            if self.held.is_some() {
                return;
            }
        }
        self.refused = true;
    }

    fn release(&mut self) {
        self.held = None;
    }
}

// --- BAR1 ----------------------------------------------------------------------------------

/// Why BAR1 access failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar1Error {
    /// Not page aligned (mapping) or not word aligned (access).
    Alignment,
    /// Outside BAR1 (mapping) or outside the mapped range (access).
    Range,
    /// Not at `PASSIVE_LEVEL`, or the system has no address space for the mapping.
    Map,
}

/// Physical address and length of the BAR1 pages `[offset, offset + bytes)`.
pub(crate) fn bar1_range(
    bar: PciResourceBar,
    offset: u64,
    bytes: u64,
) -> Result<(u64, usize), Bar1Error> {
    if !(offset | bytes).is_multiple_of(PAGE as u64) {
        return Err(Bar1Error::Alignment);
    }
    let end = offset.checked_add(bytes).ok_or(Bar1Error::Range)?;
    if bytes == 0 || bar.physical_address == 0 || end > bar.size {
        return Err(Bar1Error::Range);
    }
    bar.physical_address
        .checked_add(end)
        .ok_or(Bar1Error::Range)?;
    let length = isize::try_from(bytes).map_err(|_| Bar1Error::Range)?;
    // Below the sum checked above.
    Ok((bar.physical_address.wrapping_add(offset), length as usize))
}

/// Byte index of the word at BAR1 offset `at` in a mapping of `length` bytes from `start`.
pub(crate) fn word_at(start: u64, length: usize, at: u64) -> Result<usize, Bar1Error> {
    if !at.is_multiple_of(4) {
        return Err(Bar1Error::Alignment);
    }
    let index = at
        .checked_sub(start)
        .and_then(|index| usize::try_from(index).ok())
        .ok_or(Bar1Error::Range)?;
    match index.checked_add(4) {
        Some(end) if end <= length => Ok(index),
        _ => Err(Bar1Error::Range),
    }
}

/// An uncached mapping of whole BAR1 pages, unmapped on drop.
///
/// Offsets are BAR1 offsets, not offsets into the mapping, as in the Linux
/// `nv_rs_pci_bar1_{map,read32,write32,unmap}`, which is uncached too. What an offset shows
/// depends on the BAR1 page tables: the caller sets up `0x1704` first.
///
/// `hw_exec` maps BAR1 pages cached. Windows does not support two cache types for one page, so
/// the same pages must not be mapped by both.
pub struct Bar1Window {
    base: *mut u8,
    length: usize,
    start: u64,
}

impl Bar1Window {
    /// Maps `[offset, offset + bytes)`; both multiples of 4 KiB. `PASSIVE_LEVEL`.
    ///
    /// # Safety
    /// `bar` is the translated BAR1 resource of a started device, and the window is dropped
    /// before that resource is released (`DxgkDdiStopDevice`).
    pub unsafe fn map(bar: PciResourceBar, offset: u64, bytes: u64) -> Result<Self, Bar1Error> {
        let (physical, length) = bar1_range(bar, offset, bytes)?;
        if !at_passive() {
            return Err(Bar1Error::Map);
        }
        // SAFETY: the range lies in the BAR the caller owns; PASSIVE_LEVEL was checked.
        let base = unsafe { MmMapIoSpaceEx(physical, length, PAGE_READWRITE | PAGE_NOCACHE) };
        if base.is_null() {
            return Err(Bar1Error::Map);
        }
        Ok(Self {
            base: base.cast(),
            length,
            start: offset,
        })
    }

    pub fn read32(&self, offset: u64) -> Result<u32, Bar1Error> {
        let index = word_at(self.start, self.length, offset)?;
        // SAFETY: `word_at` keeps the aligned word inside the live mapping.
        Ok(unsafe { self.base.add(index).cast::<u32>().read_volatile() })
    }

    pub fn write32(&mut self, offset: u64, value: u32) -> Result<(), Bar1Error> {
        let index = word_at(self.start, self.length, offset)?;
        // SAFETY: as in `read32`; `&mut self` makes this the only CPU access.
        unsafe { self.base.add(index).cast::<u32>().write_volatile(value) };
        Ok(())
    }

    /// Unmaps now instead of at the end of the scope. `PASSIVE_LEVEL` like every drop of it.
    pub fn unmap(self) {}
}

impl Drop for Bar1Window {
    fn drop(&mut self) {
        // SAFETY: `map` created this mapping with this length, and it is unmapped only here.
        unsafe { MmUnmapIoSpace(self.base.cast(), self.length) };
    }
}

#[cfg(test)]
#[path = "../../tests/miniport/pascal_platform.rs"]
mod tests;
