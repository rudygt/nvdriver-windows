//! The scratch channel of the GR bring-up: one unused hardware channel with its own address
//! space, GPFIFO, runlist, USERD pool and MMU fault buffers, all inside one VRAM reservation.
//!
//! Linux: `ScratchChannel`, `gr_runlists` and their constants in
//! `src/nvidia/kernel/gp107_firmware.rs`, `gp107_userd.rs` `bar1_address` and the Pascal runlist
//! encoders of `legacy_hal.rs`, all at aaeb3499 (nvdriver, MIT). Register order and values are
//! unchanged, including the reads Linux made only to log them; `gr_vectors.rs` holds the traces
//! (`[V]`).
//!
//! VRAM layout from `scratch` ([`SCRATCH_BYTES`] in all, page aligned):
//!
//! ```text
//!   instance block + page tables          GRAPHICS_INSTANCE_BYTES
//!   data, mapped at GRAPHICS_VA           SCRATCH_MAPPED_BYTES
//!     +0x20000 second instance block, +0x40000 push buffer, +0x41000 probe output
//!     +CONTEXT_PREFIX golden context image, then its clone
//!     +GOLDEN_BUFFER_OFFSET - GPFIFO_BYTES GPFIFO
//!     +GOLDEN_BUFFER_OFFSET global context buffers
//!   runlist                               one page
//!   BAR1 instance block + page tables     USERD_INSTANCE_BYTES
//!   MMU write and read buffers            2 * MMU_BUFFER_BYTES
//!   USERD pool                            USERD_POOL_BYTES
//! ```
//!
//! Difference from Linux: [`ScratchChannel::stage`] works in a caller-supplied buffer of
//! [`STAGING_BYTES`] and writes the 15 MiB of zeroes from it, instead of allocating them. The
//! register sequence is the same.
#![forbid(unsafe_code)]

use super::falcon::{masked_write, PMC_ENABLE, PTOP_DEVICE_INFO};
use super::gr_buffers::{instance_bytes, GOLDEN_BUFFER_BYTES};
use super::instance::{
    activate_bar1, instance_image, invalidate_context_table, wait_register, BAR1_BLOCK,
    BAR_BIND_STATUS, GRAPHICS_LEAVES, GRAPHICS_VA, MMU_CTRL, PAGE,
};
use super::pramin::{check_image, write_image, Aperture, PraminLock};
use super::Error;
use crate::gpu::MmioAccess;
use crate::platform::Clock;

/// Word access to BAR1 through one short-lived mapping, supplied by the OS side.
///
/// Linux: `nv_rs_pci_bar1_{bytes,map,read32,write32,unmap}` (`pci_adapter.c`). What a Windows
/// implementation must provide, all at `PASSIVE_LEVEL`:
/// - [`Bar1::aperture_bytes`]: the length of the translated BAR1 memory resource, as assigned to
///   the device (a power of two; with Resizable BAR the current size, not the largest one).
/// - [`Bar1::map`]: maps `bytes` at `offset`, both multiples of 4 KiB, uncached
///   (`MmMapIoSpaceEx` with `PAGE_READWRITE | PAGE_NOCACHE`), after a bounds check. One mapping
///   exists at a time; the core never maps a second one before [`Bar1::unmap`]. A permanent
///   uncached mapping that covers `offset` also does. Write-combining does not: the core relies
///   on a write reaching the device before its next register read.
/// - [`Bar1::read32`] / [`Bar1::write32`]: one 32-bit access (`READ_REGISTER_ULONG` /
///   `WRITE_REGISTER_ULONG`) at `offset` bytes from the start of the mapping, bounds checked.
/// - [`Bar1::unmap`]: ends the mapping.
///
/// While the core owns BAR1 it moves the BAR1 instance block, so nothing else in the driver (and
/// no other mapping of BAR1, such as a boot framebuffer) may access BAR1 between
/// [`ScratchChannel::bind_userd_bar`] and [`ScratchChannel::stop`].
pub trait Bar1 {
    fn aperture_bytes(&mut self) -> Result<u64, Error>;
    fn map(&mut self, offset: u64, bytes: u64) -> Result<(), Error>;
    fn read32(&mut self, offset: u64) -> Result<u32, Error>;
    fn write32(&mut self, offset: u64, value: u32) -> Result<(), Error>;
    fn unmap(&mut self);
}

/// Context image offset in the mapped data.
pub const CONTEXT_PREFIX: usize = 0x8_0000;
/// Room for the golden context image and its clone.
pub const CONTEXT_LIMIT: usize = 0x2c_0000;
pub const GPFIFO_BYTES: usize = 2 * PAGE as usize;
/// Global context buffers' offset in the mapped data.
pub const GOLDEN_BUFFER_OFFSET: usize = CONTEXT_PREFIX + CONTEXT_LIMIT + GPFIFO_BYTES;
pub const SCRATCH_MAPPED_BYTES: usize = GOLDEN_BUFFER_OFFSET + GOLDEN_BUFFER_BYTES;
pub const GRAPHICS_INSTANCE_BYTES: usize = instance_bytes(SCRATCH_MAPPED_BYTES, GRAPHICS_VA);
/// `instance_image` accepts exactly the leaf count this layout needs.
const _: () = assert!(GRAPHICS_LEAVES == (GRAPHICS_INSTANCE_BYTES / PAGE as usize - 5) as u64);
pub const MMU_BUFFER_BYTES: usize = 0x2_0000;
pub const USERD_CHANNELS: u32 = 4096;
pub const USERD_STRIDE: u64 = 0x200;
pub const USERD_POOL_BYTES: usize = USERD_CHANNELS as usize * USERD_STRIDE as usize;
/// The USERD pool may straddle a 2 MiB boundary of BAR1, so it has two PTE tables.
pub const USERD_INSTANCE_BYTES: usize = 7 * PAGE as usize;
/// VRAM the bring-up needs at `scratch`.
pub const SCRATCH_BYTES: usize = GRAPHICS_INSTANCE_BYTES
    + SCRATCH_MAPPED_BYTES
    + PAGE as usize
    + USERD_INSTANCE_BYTES
    + 2 * MMU_BUFFER_BYTES
    + USERD_POOL_BYTES;
/// Host buffer [`ScratchChannel::stage`] works in.
pub const STAGING_BYTES: usize = MMU_BUFFER_BYTES;
const _: () = assert!(STAGING_BYTES >= GRAPHICS_INSTANCE_BYTES);
const _: () = assert!(STAGING_BYTES >= USERD_INSTANCE_BYTES);
const _: () = assert!(SCRATCH_MAPPED_BYTES.is_multiple_of(4) && STAGING_BYTES.is_multiple_of(4));

/// `NV_PFIFO` USERD BAR1 base, enable bit 28.
const FIFO_USERD_BAR: u32 = 0x2254;
const RUNLIST_BASE: u32 = 0x2270;
const RUNLIST_SUBMIT: u32 = 0x2274;
const RUNLIST_BLOCK: u32 = 0x2630;
const RUNLIST_PREEMPT: u32 = 0x2634;
const MMU_BUFFER_SIZE: u32 = 0x10_0cc4;
const MMU_WRITE_BUFFER: u32 = 0x10_0cc8;
const MMU_READ_BUFFER: u32 = 0x10_0ccc;
const RUNLIST_PENDING: u32 = 0x0010_0000;
const RUNLIST_BUSY: u32 = 0x0010_ffff;

fn runlist_info(runlist: u32) -> u32 {
    0x2284 + runlist * 8
}

/// `NV_PCCSR` / FECS instance word of a VRAM instance block: valid, target VRAM.
pub const fn instance_word(instance: u64) -> u32 {
    0x8000_0000 | ((instance >> 12) as u32 & 0x0fff_ffff)
}

/// BAR1 address of the USERD pool: 64 KiB aligned, below the last page of the aperture. `None`
/// when the aperture is not a power of two between 4 MiB and 1 TiB or cannot hold the pool.
pub fn userd_bar1_address(aperture_bytes: u64, pool_bytes: u64) -> Option<u64> {
    if !aperture_bytes.is_power_of_two() || !(0x40_0000..=1 << 40).contains(&aperture_bytes) {
        return None;
    }
    Some((aperture_bytes - PAGE).checked_sub(pool_bytes)? & !0xffff)
}

/// Pascal runlist entry of a channel group with `length` channels.
fn runlist_group(id: u32, length: u32, scale: u32, timeout: u32) -> [u32; 2] {
    [
        id | (1 << 13) | (scale << 14) | (timeout << 18) | (length << 26),
        0,
    ]
}

/// The graphics runlist and the mask of every runlist in the PTOP device table, read as
/// Nouveau's gk104 TOP reader does. [`Error::NoDevice`] without a graphics runlist.
pub fn gr_runlists(io: &impl MmioAccess) -> Result<(u32, u32), Error> {
    let mut runlist = None;
    let mut engine = None;
    let mut graphics = None;
    let mut runlists = 0;
    for index in 0..64 {
        let entry = io.read32(PTOP_DEVICE_INFO + index * 4);
        match entry & 3 {
            0 => continue,
            2 if entry & 0x10 != 0 => runlist = Some((entry >> 21) & 15),
            3 => engine = Some((entry >> 2) & 0x1fff_ffff),
            _ => (),
        }
        if entry & 0x8000_0000 == 0 {
            if let Some(id) = runlist {
                runlists |= 1 << id;
                if engine == Some(0) {
                    graphics = Some(id);
                }
            }
            runlist = None;
            engine = None;
        }
    }
    Ok((graphics.ok_or(Error::NoDevice)?, runlists))
}

/// The scratch channel's placement and the register values it must put back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchChannel {
    instance: u64,
    data: u64,
    chid: u32,
    userd_bar_va: u64,
    runlist: u32,
    runlist_address: u64,
    previous_runlist_base: u32,
    previous_runlist_block: u32,
    previous_bar1: u32,
    previous_userd_bar: u32,
    previous_mmu: [u32; 4],
}

impl ScratchChannel {
    /// Chooses an unused channel and records what the bring-up will change. Writes nothing.
    ///
    /// `scratch` is [`SCRATCH_BYTES`] of page-aligned VRAM below 1 TiB. [`Error::Busy`] when
    /// BAR1 or USERD is already bound, a runlist is active or no channel is free;
    /// [`Error::Invalid`] for a bad placement or a BAR1 aperture that cannot hold the USERD
    /// pool (Linux: `-EOPNOTSUPP`).
    #[inline(never)]
    pub fn locate(io: &impl MmioAccess, bar1: &mut impl Bar1, scratch: u64) -> Result<Self, Error> {
        if scratch == 0
            || scratch & (PAGE - 1) != 0
            || scratch
                .checked_add(SCRATCH_BYTES as u64)
                .is_none_or(|end| end > 1 << 40)
        {
            return Err(Error::Invalid);
        }
        let (runlist, runlists) = gr_runlists(io)?;
        let userd_bar_va = userd_bar1_address(bar1.aperture_bytes()?, USERD_POOL_BYTES as u64)
            .ok_or(Error::Invalid)?;
        // A slot with any value set belongs to existing hardware state.
        let mut chid = None;
        for candidate in 1..128 {
            let control = 0x80_0000 + candidate * 8;
            if io.read32(control) == 0 && io.read32(control + 4) & 1 == 0 {
                chid = Some(candidate);
                break;
            }
        }
        let data = scratch + GRAPHICS_INSTANCE_BYTES as u64;
        let runlist_address = data + SCRATCH_MAPPED_BYTES as u64;
        let previous_runlist_base = io.read32(RUNLIST_BASE);
        let previous_runlist_block = io.read32(RUNLIST_BLOCK);
        let previous_bar1 = io.read32(BAR1_BLOCK);
        let previous_userd_bar = io.read32(FIFO_USERD_BAR);
        if previous_bar1 & (1 << 31) != 0 || previous_userd_bar & (1 << 28) != 0 {
            return Err(Error::Busy);
        }
        let previous_mmu = [MMU_CTRL, MMU_BUFFER_SIZE, MMU_WRITE_BUFFER, MMU_READ_BUFFER]
            .map(|register| io.read32(register));
        let _ = io.read32(0x204);
        let _ = io.read32(PMC_ENABLE);
        // The USERD BAR1 base is FIFO-wide, so every runlist must be idle.
        for id in (0..16).filter(|id| runlists & (1 << id) != 0) {
            if io.read32(runlist_info(id)) & RUNLIST_BUSY != 0 {
                return Err(Error::Busy);
            }
        }
        Ok(Self {
            instance: scratch,
            data,
            chid: chid.ok_or(Error::Busy)?,
            userd_bar_va,
            runlist,
            runlist_address,
            previous_runlist_base,
            previous_runlist_block,
            previous_bar1,
            previous_userd_bar,
            previous_mmu,
        })
    }

    /// VRAM address of the instance block (the `scratch` given to [`Self::locate`]).
    pub fn instance(&self) -> u64 {
        self.instance
    }

    /// VRAM address of the data mapped at [`GRAPHICS_VA`].
    pub fn data(&self) -> u64 {
        self.data
    }

    pub fn chid(&self) -> u32 {
        self.chid
    }

    /// The graphics runlist.
    pub fn runlist(&self) -> u32 {
        self.runlist
    }

    pub fn runlist_address(&self) -> u64 {
        self.runlist_address
    }

    pub(super) fn userd_offset(&self) -> u64 {
        u64::from(self.chid) * USERD_STRIDE
    }

    /// BAR1 address of the USERD pool.
    pub fn userd_bar_va(&self) -> u64 {
        self.userd_bar_va
    }

    fn userd_pool(&self) -> u64 {
        self.mmu_buffers().1 + MMU_BUFFER_BYTES as u64
    }

    /// MMU write and read buffers.
    fn mmu_buffers(&self) -> (u64, u64) {
        let write = self.runlist_address + PAGE + USERD_INSTANCE_BYTES as u64;
        (write, write + MMU_BUFFER_BYTES as u64)
    }

    /// Runlist entry of this channel with the instance block at `instance`.
    pub(super) fn runlist_entry(&self, instance: u64) -> Result<[u32; 2], Error> {
        if instance == 0 || instance & (PAGE - 1) != 0 || instance >> 40 != 0 {
            return Err(Error::Invalid);
        }
        Ok([self.chid, (instance >> 12) as u32])
    }

    /// Writes and reads back every structure of the reservation. `work` is a host buffer of at
    /// least [`STAGING_BYTES`]; its contents are overwritten.
    #[inline(never)]
    pub fn stage<M: MmioAccess, L: PraminLock>(
        &self,
        aperture: &mut Aperture<'_, M, L>,
        work: &mut [u8],
    ) -> Result<(), Error> {
        let work = work.get_mut(..STAGING_BYTES).ok_or(Error::Invalid)?;
        let group = runlist_group(self.chid, 1, 3, 128);
        let entry = self.runlist_entry(self.instance)?;
        let mut list = [0u8; 16];
        for (slot, value) in list
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(group.into_iter().chain(entry))
        {
            *slot = value.to_le_bytes();
        }

        // One transaction, as the single image Linux writes: the data, then the runlist page.
        work.fill(0);
        aperture.with_pramin(|ap| {
            let mut offset = 0;
            while offset < SCRATCH_MAPPED_BYTES {
                let bytes = STAGING_BYTES.min(SCRATCH_MAPPED_BYTES - offset);
                write_image(ap, self.data + offset as u64, &work[..bytes])?;
                offset += bytes;
            }
            write_image(ap, self.runlist_address, &list)?;
            write_image(
                ap,
                self.runlist_address + list.len() as u64,
                &work[..PAGE as usize - list.len()],
            )
        })?;

        let tables = &mut work[..GRAPHICS_INSTANCE_BYTES];
        instance_image(
            self.instance,
            self.data,
            GRAPHICS_VA,
            SCRATCH_MAPPED_BYTES,
            (GRAPHICS_VA + CONTEXT_PREFIX as u64) | 4,
            tables,
        )?;
        self.fill_ramfc(tables);
        write_image(aperture, self.instance, tables)?;
        check_image(aperture, self.instance, tables)?;
        check_image(aperture, self.runlist_address, &list)?;

        let bar_instance = self.runlist_address + PAGE;
        work.fill(0);
        let tables = &mut work[..USERD_INSTANCE_BYTES];
        instance_image(
            bar_instance,
            self.userd_pool(),
            self.userd_bar_va,
            USERD_POOL_BYTES,
            0,
            tables,
        )?;
        write_image(aperture, bar_instance, tables)?;
        check_image(aperture, bar_instance, tables)?;

        work.fill(0);
        let zero: &[u8] = work;
        let (write, read) = self.mmu_buffers();
        write_image(aperture, write, zero)?;
        write_image(aperture, read, zero)?;
        check_image(aperture, write, zero)?;
        check_image(aperture, read, zero)?;
        for offset in (0..USERD_POOL_BYTES).step_by(MMU_BUFFER_BYTES) {
            let address = self.userd_pool() + offset as u64;
            write_image(aperture, address, zero)?;
            check_image(aperture, address, zero)?;
        }
        Ok(())
    }

    /// The channel's RAMFC, in the first 512 bytes of the instance block.
    fn fill_ramfc(&self, instance: &mut [u8]) {
        let gpfifo_va = GRAPHICS_VA + (GOLDEN_BUFFER_OFFSET - GPFIFO_BYTES) as u64;
        let userd = self.userd_pool() + self.userd_offset();
        for (offset, value) in [
            (0x08, userd as u32),
            (0x0c, (userd >> 32) as u32),
            (0x10, 0xface),
            (0x30, 0xffff_f902),
            (0x48, gpfifo_va as u32),
            (0x4c, ((gpfifo_va >> 32) as u32) | (10 << 16)),
            (0x84, 0x2040_0000),
            (0x94, 0x3000_0001),
            (0x9c, 0x100),
            (0xac, 0x1f),
            (0xb8, 0xf800_0000),
            (0xe8, self.chid),
            (0xf8, 0x1000_3080),
            (0xfc, 0x1000_0010),
        ] {
            if let Some(slot) = instance.get_mut(offset..offset + 4) {
                slot.copy_from_slice(&u32::to_le_bytes(value));
            }
        }
    }

    /// Gives the framebuffer MMU its own write and read buffers and the per-instance big-page
    /// policy, before GR copies those registers.
    #[inline(never)]
    pub fn configure_mmu(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
    ) -> Result<(), Error> {
        let (write, read) = self.mmu_buffers();
        let (write, read) = ((write >> 8) as u32, (read >> 8) as u32);
        masked_write(io, MMU_CTRL, 0x1800, 0x1800);
        io.write32(MMU_WRITE_BUFFER, write);
        io.write32(MMU_READ_BUFFER, read);
        let size = ((MMU_BUFFER_BYTES >> 16) as u32) << 17;
        masked_write(io, MMU_BUFFER_SIZE, 0x6_0000, size);
        if io.read32(MMU_CTRL) & 0x1800 != 0x1800
            || io.read32(MMU_WRITE_BUFFER) != write
            || io.read32(MMU_READ_BUFFER) != read
            || io.read32(MMU_BUFFER_SIZE) & 0x6_0000 != size
        {
            return Err(Error::Io);
        }
        invalidate_context_table(io, clock, self.instance + PAGE, false)
    }

    /// Undoes [`Self::configure_mmu`]. Only valid while GR and FIFO are held in reset.
    #[inline(never)]
    pub fn restore_mmu(&self, io: &mut impl MmioAccess) -> Result<(), Error> {
        let [control, size, write, read] = self.previous_mmu;
        io.write32(MMU_WRITE_BUFFER, write);
        io.write32(MMU_READ_BUFFER, read);
        masked_write(io, MMU_BUFFER_SIZE, 0x6_0000, size);
        masked_write(io, MMU_CTRL, 0x1800, control);
        if io.read32(MMU_CTRL) & 0x1800 != control & 0x1800
            || io.read32(MMU_WRITE_BUFFER) != write
            || io.read32(MMU_READ_BUFFER) != read
            || io.read32(MMU_BUFFER_SIZE) & 0x6_0000 != size & 0x6_0000
        {
            return Err(Error::Io);
        }
        Ok(())
    }

    /// Proves that BAR1 `page + offset` translates to VRAM `physical`: plants a marker through
    /// PRAMIN, reads it through BAR1 and clears it.
    #[inline(never)]
    fn verify_bar1_word<M: MmioAccess, L: PraminLock>(
        aperture: &mut Aperture<'_, M, L>,
        bar1: &mut impl Bar1,
        page: u64,
        offset: u64,
        physical: u64,
    ) -> Result<(), Error> {
        const MARKER: u32 = 0x719a_53ef;
        aperture.write(physical, MARKER)?;
        if aperture.read(physical)? != MARKER {
            return Err(Error::Io);
        }
        bar1.map(page, PAGE)?;
        let observed = bar1.read32(offset);
        bar1.unmap();
        aperture.write(physical, 0)?;
        let observed = observed?;
        if aperture.read(physical)? != 0 || observed != MARKER {
            return Err(Error::Io);
        }
        Ok(())
    }

    /// Checks the graphics address space through BAR1, then binds BAR1 to the USERD pool and
    /// points the FIFO at it.
    #[inline(never)]
    pub fn bind_userd_bar<M: MmioAccess, L: PraminLock>(
        &self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
        bar1: &mut impl Bar1,
    ) -> Result<(), Error> {
        activate_bar1(aperture.io(), clock, self.instance)?;
        for offset in [CONTEXT_PREFIX as u64, SCRATCH_MAPPED_BYTES as u64 - PAGE] {
            Self::verify_bar1_word(aperture, bar1, GRAPHICS_VA + offset, 0, self.data + offset)?;
        }

        activate_bar1(aperture.io(), clock, self.runlist_address + PAGE)?;
        let userd_bar = 0x1000_0000 | (self.userd_bar_va >> 12) as u32;
        let io = aperture.io();
        io.write32(FIFO_USERD_BAR, userd_bar);
        if io.read32(FIFO_USERD_BAR) != userd_bar {
            return Err(Error::Io);
        }
        // This channel's slot, then the first and the last slot of the pool.
        for slot in [
            self.userd_offset(),
            0,
            u64::from(USERD_CHANNELS - 1) * USERD_STRIDE,
        ] {
            let marker = slot + USERD_STRIDE - 4;
            Self::verify_bar1_word(
                aperture,
                bar1,
                self.userd_bar_va + (marker & !(PAGE - 1)),
                marker % PAGE,
                self.userd_pool() + marker,
            )?;
        }
        Ok(())
    }

    /// Enables the channel with the instance block at `instance` and submits its runlist.
    #[inline(never)]
    pub fn publish(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
        instance: u64,
    ) -> Result<(), Error> {
        let control = 0x80_0000 + self.chid * 8;
        // The previous owner may have left the graphics runlist blocked.
        masked_write(io, RUNLIST_BLOCK, 1 << self.runlist, 0);
        let _ = io.read32(RUNLIST_BLOCK);
        self.read_fifo_state(io);
        io.write32(control, instance_word(instance));
        self.read_fifo_state(io);
        if io.read32(control) & 0x8000_0000 == 0 {
            return Err(Error::Io);
        }
        masked_write(io, control + 4, 0x400, 0x400);
        let submitted = self.submit(io, clock, 2);
        if submitted.is_err() {
            self.read_fifo_state(io);
            let _ = io.read32(runlist_info(self.runlist));
            let _ = io.read32(0x2100);
        }
        submitted?;
        let status = io.read32(runlist_info(self.runlist));
        if status & 0xffff != 2 || io.read32(control) & 0x8000_0000 == 0 {
            return Err(Error::Io);
        }
        Ok(())
    }

    /// The FIFO state reads Linux logs around a runlist submission, kept so the access sequence
    /// is the one that ran on hardware.
    fn read_fifo_state(&self, io: &impl MmioAccess) {
        let control = 0x80_0000 + self.chid * 8;
        for register in [
            0x2100,
            0x252c,
            control,
            control + 4,
            0x2a04,
            RUNLIST_BASE,
            0x2280 + self.runlist * 8,
            runlist_info(self.runlist),
        ] {
            let _ = io.read32(register);
        }
    }

    fn submit(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
        entries: u32,
    ) -> Result<(), Error> {
        let pending = runlist_info(self.runlist);
        let idle = |value| value & RUNLIST_PENDING == 0;
        wait_register(io, clock, pending, idle)?;
        io.write32(RUNLIST_BASE, (self.runlist_address >> 12) as u32);
        io.write32(RUNLIST_SUBMIT, (self.runlist << 20) | entries);
        wait_register(io, clock, pending, idle)
    }

    /// Removes the channel from the hardware and returns the runlist, USERD and BAR1 registers
    /// to their earlier values. After an error the hardware may still reference the reservation.
    #[inline(never)]
    pub fn stop(&self, io: &mut impl MmioAccess, clock: &mut impl Clock) -> Result<(), Error> {
        self.preempt_and_detach(io, clock)?;
        let mask = 1 << self.runlist;
        io.write32(RUNLIST_BASE, self.previous_runlist_base);
        masked_write(io, RUNLIST_BLOCK, mask, self.previous_runlist_block);
        if io.read32(RUNLIST_BASE) != self.previous_runlist_base
            || io.read32(RUNLIST_BLOCK) & mask != self.previous_runlist_block & mask
        {
            return Err(Error::Io);
        }
        io.write32(FIFO_USERD_BAR, self.previous_userd_bar);
        io.write32(BAR1_BLOCK, self.previous_bar1);
        wait_register(io, clock, BAR_BIND_STATUS, |value| value & 3 == 0)?;
        if io.read32(FIFO_USERD_BAR) != self.previous_userd_bar
            || io.read32(BAR1_BLOCK) != self.previous_bar1
        {
            return Err(Error::Io);
        }
        Ok(())
    }

    /// Preempts the channel group, submits an empty runlist and clears the channel slot. Does
    /// nothing but clear the slot when the channel is not published.
    #[inline(never)]
    pub fn preempt_and_detach(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
    ) -> Result<(), Error> {
        let control = 0x80_0000 + self.chid * 8;
        if io.read32(control) & 0x8000_0000 == 0
            && io.read32(runlist_info(self.runlist)) & RUNLIST_BUSY == 0
        {
            io.write32(control, 0);
            return if io.read32(control) == 0 {
                Ok(())
            } else {
                Err(Error::Io)
            };
        }
        masked_write(io, control + 4, 0x800, 0x800);
        io.write32(RUNLIST_PREEMPT, 0x0100_0000 | self.chid);
        let preempt = wait_register(io, clock, RUNLIST_PREEMPT, |value| {
            value & RUNLIST_PENDING == 0
        });
        self.submit(io, clock, 0)?;
        preempt?;
        io.write32(control, 0);
        let detached = io.read32(control) & 0x8000_0000 == 0;
        let empty = io.read32(runlist_info(self.runlist)) & RUNLIST_BUSY == 0;
        io.write32(RUNLIST_BASE, self.previous_runlist_base);
        if !detached || !empty {
            return Err(Error::Io);
        }
        Ok(())
    }
}
