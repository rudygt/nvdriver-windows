//! GP10x falcon primitives for the pre-GSP bring-up: engine reset bit lookup, falcon reset with
//! IMEM/DMEM scrub wait, SEC2/PMU instance bind, PIO staging of a bootloader into IMEM and its
//! descriptor into DMEM, run-to-halt with a mailbox check, and start.
//!
//! Linux: `gp107_firmware.rs` at c47cf337: `masked_write` :766-774, `engine_pmc_mask` :776-798,
//! `reset_falcon` :800-811, `reset_pmu_for_cold_post` :813-820, `bind_falcon_instance`
//! :822-832, `wait_bind` :834-849, `stage_falcon_bootloader` :851-886, `bind_pmu_instance`
//! :1017-1030, `run_falcon_bootloader` :1032-1055, `start_falcon` :1099-1108. The Linux
//! comments cite Nouveau v6.8 `nvkm/falcon/{gm200,gp102}.c`, `nvkm/subdev/pmu/{gm200,gp102}.c`
//! and `nvkm/subdev/top/gk104.c` for these sequences. Register order is unchanged;
//! `falcon_vectors.rs` holds the Linux traces (`[V]`).
//!
//! Changes from Linux, none of which alters a register access for valid inputs:
//! - `udelay(10)` and `schedule_timeout(1)` become [`Clock::sleep_us`] of 10 us and
//!   [`YIELD_US`]; the two 2 s deadlines stay time-based, the scrub and bind polls stay
//!   1000 iterations of 10 us.
//! - [`stage_falcon_bootloader`] takes the bootloader, its IMEM tag and the DMEM descriptor
//!   bytes instead of the Linux `AcrFirmware` (which composes the descriptor; that is PR-3
//!   work). A descriptor over 0x54 bytes is refused before any write; Linux would have
//!   panicked on its fixed 0x54-byte buffer. A descriptor that is not whole 32-bit words is
//!   refused too (Linux always stages 0x54 bytes), since DMEM PIO moves only whole words.
//!
//! These run polled at `PASSIVE_LEVEL` in StartDevice; nothing here waits on an interrupt.
#![forbid(unsafe_code)]

use super::{read_pri_status, Error, YIELD_US};
use crate::gpu::MmioAccess;
use crate::platform::Clock;

/// PMU falcon base.
pub const PMU: u32 = 0x10_a000;
/// SEC2 falcon base (GP10x).
pub const SEC2: u32 = 0x8_7000;
/// FECS falcon base.
pub const FECS: u32 = 0x40_9000;
/// GPCCS falcon base.
pub const GPCCS: u32 = 0x41_a000;
/// `NV_PMC_ENABLE`.
pub const PMC_ENABLE: u32 = 0x200;
/// PTOP device-info table, 64 entries.
pub const PTOP_DEVICE_INFO: u32 = 0x2_2700;
/// Largest DMEM boot descriptor the bootloader stage accepts (Linux buffer size).
pub const MAX_DESCRIPTOR_BYTES: usize = 0x54;
/// `run_falcon_bootloader` halt deadline.
pub const RUN_TIMEOUT_US: u64 = 2_000_000;

/// Read-modify-write of the `mask` bits of `reg`.
pub fn masked_write(io: &mut impl MmioAccess, reg: u32, mask: u32, value: u32) {
    let previous = io.read32(reg);
    io.write32(reg, (previous & !mask) | (value & mask));
}

/// `PMC_ENABLE` bit of `engine` (device-info type) from the PTOP device table: the reset index
/// of the enum entry chained with the matching type entry. [`Error::NoDevice`] when the engine
/// or its reset index is missing.
pub fn engine_pmc_mask(io: &impl MmioAccess, engine: u32) -> Result<u32, Error> {
    let mut reset = None;
    let mut kind = None;
    for index in 0..64 {
        let entry = io.read32(PTOP_DEVICE_INFO + index * 4);
        match entry & 3 {
            0 => continue,
            2 if entry & 4 != 0 => reset = Some((entry >> 9) & 31),
            3 => kind = Some((entry & 0x7fff_fffc) >> 2),
            _ => {}
        }
        if entry & (1 << 31) == 0 {
            if kind == Some(engine) {
                return reset.map(|bit| 1 << bit).ok_or(Error::NoDevice);
            }
            reset = None;
            kind = None;
        }
    }
    Err(Error::NoDevice)
}

/// Pulses the falcon engine reset (`base + 0x3c0` bit 0) and waits for the IMEM/DMEM scrub to
/// finish (`base + 0x10c` bits 2:1 clear), polling 1000 times at 10 us.
pub fn reset_falcon(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    base: u32,
) -> Result<(), Error> {
    masked_write(io, base + 0x3c0, 1, 1);
    clock.sleep_us(10);
    masked_write(io, base + 0x3c0, 1, 0);
    for _ in 0..1000 {
        if read_pri_status(io, base + 0x10c)? & 6 == 0 {
            return Ok(());
        }
        clock.sleep_us(10);
    }
    Err(Error::Timeout)
}

/// Resets the GP102 PMU falcon (`0x10a3c0`) after clearing its interrupts (`0x10a014`).
pub fn reset_pmu_for_cold_post(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
) -> Result<(), Error> {
    io.write32(PMU + 0x014, u32::MAX);
    reset_falcon(io, clock, PMU)
}

/// Binds the instance block at `instance` (VRAM, 4 KiB aligned) to the SEC2 falcon's context
/// DMA, waits for the bind interrupt and state, acknowledges, and waits for idle.
pub fn bind_falcon_instance(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    instance: u64,
) -> Result<(), Error> {
    masked_write(io, SEC2 + 0x048, 1, 1);
    masked_write(io, SEC2 + 0x604, 7, 0);
    io.write32(SEC2 + 0x054, (1 << 30) | (instance >> 12) as u32);
    masked_write(io, SEC2 + 0x090, 1 << 16, 1 << 16);
    masked_write(io, SEC2 + 0x0a4, 8, 8);
    wait_bind(io, clock, SEC2, 5, true)?;
    io.write32(SEC2 + 0x004, 8);
    masked_write(io, SEC2 + 0x058, 2, 2);
    wait_bind(io, clock, SEC2, 0, false)
}

/// Waits (1000 x 10 us) until the bind state `base + 0xdc` bits 14:12 equal `state` and, if
/// `interrupt`, `base + 0x8` bit 3 is set.
pub fn wait_bind(
    io: &impl MmioAccess,
    clock: &mut impl Clock,
    base: u32,
    state: u32,
    interrupt: bool,
) -> Result<(), Error> {
    for _ in 0..1000 {
        if (!interrupt || read_pri_status(io, base + 0x008)? & 8 != 0)
            && (read_pri_status(io, base + 0x0dc)? >> 12) & 7 == state
        {
            return Ok(());
        }
        clock.sleep_us(10);
    }
    Err(Error::Timeout)
}

/// Binds the instance block at `instance` to the PMU falcon (PMU-specific context trigger,
/// no interrupt gate).
pub fn bind_pmu_instance(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    instance: u64,
) -> Result<(), Error> {
    masked_write(io, PMU + 0x048, 1, 1);
    for (offset, value) in [(0xe00, 4), (0xe04, 0), (0xe08, 4), (0xe0c, 5), (0xe10, 6)] {
        io.write32(PMU + offset, value);
    }
    masked_write(io, PMU + 0x090, 1 << 16, 1 << 16);
    io.write32(PMU + 0x480, (1 << 30) | (instance >> 12) as u32);
    wait_bind(io, clock, PMU, 5, false)?;
    io.write32(PMU + 0x004, 8);
    masked_write(io, PMU + 0x058, 2, 2);
    wait_bind(io, clock, PMU, 0, false)
}

/// Falcon v1 PIO staging: copies `bootloader` (whole 256-byte blocks) to the top of IMEM,
/// tagging block `i` as `(boot_address >> 8) + i`, then `descriptor` to DMEM offset 0 with
/// auto-increment, and reads the descriptor back. The descriptor must be whole 32-bit words
/// and at most [`MAX_DESCRIPTOR_BYTES`]; anything else is refused before any write.
pub fn stage_falcon_bootloader(
    io: &mut impl MmioAccess,
    base: u32,
    bootloader: &[u8],
    boot_address: u32,
    descriptor: &[u8],
) -> Result<(), Error> {
    let code_capacity = (io.read32(base + 0x108) & 0x1ff) << 8;
    let boot_len = u32::try_from(bootloader.len()).map_err(|_| Error::Invalid)?;
    if boot_len == 0 || boot_len & 0xff != 0 {
        return Err(Error::Invalid);
    }
    let boot_offset = code_capacity.checked_sub(boot_len).ok_or(Error::Invalid)?;
    if descriptor.len() > MAX_DESCRIPTOR_BYTES || !descriptor.len().is_multiple_of(4) {
        return Err(Error::Invalid);
    }
    io.write32(base + 0x180, (1 << 24) | boot_offset);
    for (index, block) in bootloader.as_chunks::<0x100>().0.iter().enumerate() {
        io.write32(base + 0x188, (boot_address >> 8) + index as u32);
        for word in block.as_chunks::<4>().0 {
            io.write32(base + 0x184, u32::from_le_bytes(*word));
        }
    }

    io.write32(base + 0x1c0, 1 << 24);
    for word in descriptor.as_chunks::<4>().0 {
        io.write32(base + 0x1c4, u32::from_le_bytes(*word));
    }
    io.write32(base + 0x1c0, 1 << 25);
    for word in descriptor.as_chunks::<4>().0 {
        if io.read32(base + 0x1c4) != u32::from_le_bytes(*word) {
            return Err(Error::Io);
        }
    }
    Ok(())
}

/// Starts the staged bootloader at `boot` with mailbox 0 preset to `0xcafebeef`, waits up to
/// 2 s for the halt (`CPUCTL` bit 4), clears the halt interrupt and requires mailbox 0 to equal
/// `expected` (0 for the ACR on SEC2, 0x1d for the ACR unload on the PMU).
pub fn run_falcon_bootloader(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    base: u32,
    boot: u32,
    expected: u32,
) -> Result<(), Error> {
    io.write32(base + 0x040, 0xcafe_beef);
    io.write32(base + 0x104, boot);
    io.write32(base + 0x100, 2);
    let start = clock.now_us();
    while clock.now_us().wrapping_sub(start) < RUN_TIMEOUT_US {
        if io.read32(base + 0x100) & 0x10 != 0 {
            let mailbox = io.read32(base + 0x040);
            io.write32(base + 0x004, 0x10);
            return if mailbox == expected {
                Ok(())
            } else {
                Err(Error::Io)
            };
        }
        clock.sleep_us(YIELD_US);
    }
    Err(Error::Timeout)
}

/// Starts a falcon. A secure falcon that advertises the alias doorbell (`CPUCTL` bit 6) is
/// started through `CPUCTL_ALIAS` (`base + 0x130`), others through `CPUCTL`.
pub fn start_falcon(io: &mut impl MmioAccess, base: u32) {
    let doorbell = if io.read32(base + 0x100) & 0x40 != 0 {
        0x130
    } else {
        0x100
    };
    io.write32(base + doorbell, 2);
}
