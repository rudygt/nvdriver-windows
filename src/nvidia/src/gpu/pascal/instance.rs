//! GP10x instance blocks and page tables built by hand, the MMU TLB invalidate, the BAR1 bind
//! and the GP102 BIF quirk.
//!
//! Linux: `gp107_firmware.rs` at c47cf337 (`instance_image` :888-933, `wait_register`
//! :1252-1266, `invalidate_context_table` :1268-1282, `ScratchChannel::activate_bar1`
//! :1525-1533, GP102 BIF quirk inline in `start_graphics` :2780-2794) and
//! `src/nvidia/src/gpu/gp107_userd.rs:21` (`directory_entries`). Logic and register order are
//! unchanged; `instance_vectors.rs` holds the Linux outputs (`[V]`). The Linux functions took
//! the PRAMIN aperture or the register lease; these take the BAR0 accessor (pass
//! [`super::pramin::Aperture::io`] while an aperture is open).
//!
//! The entries these images contain are the Pascal v2 formats of [`crate::mmu::pascal_v2`]
//! (VRAM PDE, VRAM PTE with GP100 aperture 0) and the PDB word of [`crate::mmu::ramin`]; the
//! tests check that equivalence.
#![forbid(unsafe_code)]

use super::{read_pri_status, Error, YIELD_US};
use crate::gpu::MmioAccess;
use crate::platform::Clock;

/// Page size of every table and data page here.
pub const PAGE: u64 = 0x1000;
/// Virtual base of the ACR code address space.
pub const CODE_VA: u64 = 0x10000;
/// Virtual base of the GR scratch address space.
pub const GRAPHICS_VA: u64 = 0x40_0000;
/// Most 2 MiB leaf tables an image may have: Linux `GRAPHICS_LEAVES`, which it derives from
/// the GP102 GR scratch layout (`GRAPHICS_INSTANCE_BYTES / PAGE - 5`). The tests check the
/// value the Linux build evaluates.
pub const GRAPHICS_LEAVES: u64 = 8;
/// `NV_PBUS_BAR1_BLOCK`: BAR1 instance block, mode bit 31.
pub const BAR1_BLOCK: u32 = 0x1704;
/// `NV_PBUS_BIND_STATUS`: bits 1:0 are pending/outstanding.
pub const BAR_BIND_STATUS: u32 = 0x1710;
/// `NV_PFB_PRI_MMU_CTRL`.
pub const MMU_CTRL: u32 = 0x10_0c80;
/// `NV_PFB_PRI_MMU_INVALIDATE_PDB`.
pub const MMU_INVALIDATE_PDB: u32 = 0x10_0cb8;
/// `NV_PFB_PRI_MMU_INVALIDATE`.
pub const MMU_INVALIDATE: u32 = 0x10_0cbc;
/// `NV_PFB_PRI_MMU_INVALIDATE_UPPER_PDB`.
pub const MMU_INVALIDATE_UPPER_PDB: u32 = 0x10_0cec;

/// How long every time-based register poll here waits: 2 s, as on Linux.
pub const POLL_TIMEOUT_US: u64 = 2_000_000;

/// Entry of `virtual_address` in each of the three upper page directories, root first. The
/// root has four entries; the last one's cover 512 MiB each.
pub fn directory_entries(virtual_address: u64) -> [u64; 3] {
    [(47, 0x3), (38, 0x1ff), (29, 0x1ff)].map(|(shift, mask)| (virtual_address >> shift) & mask)
}

/// Builds an instance block plus its page tables for one small-page address space.
///
/// GP107 (and GP102) use the GP100 small-page layout. The instance block, the root, three
/// intermediate directories and the 4 KiB PTE tables occupy contiguous pages from `instance`:
/// page 0 the instance block (PDB at 0x200, VA limit at 0x208, engine context pointer at
/// 0x210), pages 1-3 the root and upper directories, page 4 the dual PDE0, pages 5.. one PTE
/// table per 2 MiB leaf. `bytes` of `data` are mapped at `virtual_base`. `image` must be
/// zeroed and exactly `(5 + leaves) * PAGE` bytes.
pub fn instance_image(
    instance: u64,
    data: u64,
    virtual_base: u64,
    bytes: usize,
    engine_pointer: u64,
    image: &mut [u8],
) -> Result<(), Error> {
    const REGION: u64 = 0x200000;
    let offset = virtual_base % REGION;
    let leaves = offset
        .checked_add(bytes as u64)
        .ok_or(Error::Invalid)?
        .div_ceil(REGION);
    let first_leaf = virtual_base / REGION % 256;
    if (instance | data | virtual_base) & (PAGE - 1) != 0
        || virtual_base >= 1 << 49
        || bytes == 0
        || leaves > GRAPHICS_LEAVES
        || first_leaf + leaves > 256
        || image.len() != (5 + leaves as usize) * PAGE as usize
    {
        return Err(Error::Invalid);
    }
    let store = |image: &mut [u8], offset: usize, value: u64| {
        image[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    };
    let root = instance + PAGE;
    store(image, 0x200, root | (1 << 10) | (1 << 11));
    store(image, 0x208, (1u64 << 49) - 1);
    store(image, 0x210, engine_pointer);
    let entries = directory_entries(virtual_base);
    for (page, entry) in (1..=3).zip(entries) {
        let next = instance + (page + 1) * PAGE;
        store(image, (page * PAGE + entry * 8) as usize, (next >> 4) | 2);
    }
    for leaf in 0..leaves {
        let entry = (first_leaf + leaf) * 16 + 8;
        let next = instance + (5 + leaf) * PAGE;
        store(image, (4 * PAGE + entry) as usize, (next >> 4) | 2);
    }
    for page in 0..bytes.div_ceil(PAGE as usize) {
        let address = data + page as u64 * PAGE;
        let index = (offset / PAGE) as usize + page;
        store(image, (5 * PAGE) as usize + index * 8, (address >> 4) | 1);
    }
    Ok(())
}

/// Polls `register` until `accept` holds, for [`POLL_TIMEOUT_US`]. A PRI-error read fails at
/// once with [`Error::Io`].
pub fn wait_register(
    io: &impl MmioAccess,
    clock: &mut impl Clock,
    register: u32,
    accept: impl Fn(u32) -> bool,
) -> Result<(), Error> {
    let start = clock.now_us();
    while clock.now_us().wrapping_sub(start) < POLL_TIMEOUT_US {
        if accept(read_pri_status(io, register)?) {
            return Ok(());
        }
        clock.sleep_us(YIELD_US);
    }
    Err(Error::Timeout)
}

/// Invalidates the MMU TLB for the page directory at `root` (all VAs), HUB only or HUB and
/// GPCs. Waits for request space, writes the PDB in units of 256 bytes, triggers, then waits
/// for the PRI FIFO to drain.
pub fn invalidate_context_table(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    root: u64,
    hub_only: bool,
) -> Result<(), Error> {
    wait_register(io, clock, MMU_CTRL, |value| value & 0x00ff_0000 != 0)?;
    let pdb = root >> 8;
    io.write32(MMU_INVALIDATE_PDB, pdb as u32);
    io.write32(MMU_INVALIDATE_UPPER_PDB, (pdb >> 32) as u32);
    io.write32(MMU_INVALIDATE, 0x8000_0001 | (u32::from(hub_only) << 2));
    wait_register(io, clock, MMU_CTRL, |value| value & 0x8000 != 0)
}

/// Binds the instance block at `instance` (in VRAM) as BAR1's address space: writes
/// [`BAR1_BLOCK`], waits for the bind to complete, checks the block reads back, then
/// invalidates the HUB TLB for its root (`instance + PAGE`).
pub fn activate_bar1(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    instance: u64,
) -> Result<(), Error> {
    let block = 0x8000_0000 | (instance >> 12) as u32;
    io.write32(BAR1_BLOCK, block);
    wait_register(io, clock, BAR_BIND_STATUS, |value| value & 3 == 0)?;
    if io.read32(BAR1_BLOCK) != block {
        return Err(Error::Io);
    }
    invalidate_context_table(io, clock, instance + PAGE, true)
}

/// GTX 1080 Ti BIF quirk, run before the first runlist is published.
///
/// Linux comment (c47cf337 `gp107_firmware.rs:2781-2785`): on a cold-POSTed card BIF's BAR1
/// shadow (`0x12d0`) is still at its power-on default (`0xc0000000`) and a latched BAR1/HUB MMU
/// fault (`0x259c` / `0x2100` bit 28) survives the PFIFO `PMC_ENABLE` pulse and stalls runlist
/// submission; it mirrors 580.178.04's `initialize_bif_fifo_shadow` and the W1C clears. Applies
/// only when `chip_is_gp102` and the config mirror at `0x88000` reads `0x1b0610de` (device
/// 0x1b06); otherwise it touches nothing (no register is read when `chip_is_gp102` is false).
pub fn apply_gp102_bif_quirk(io: &mut impl MmioAccess, chip_is_gp102: bool) {
    if chip_is_gp102 && io.read32(0x88000) == 0x1b0610de {
        let bar1_lo = io.read32(0x8_8014);
        let bar1_hi = io.read32(0x8_8018);
        io.write32(0x12d0, (bar1_lo >> 26) | ((bar1_hi & 0xff) << 6));
        let fault_id = io.read32(0x259c);
        if fault_id != 0 {
            io.write32(0x259c, fault_id);
        }
        io.write32(0x2100, u32::MAX);
    }
}
