//! Release of the video protected region (VPR) that a Pascal VBIOS can leave locked at POST.
//!
//! While VPR covers the framebuffer the ACR step cannot run. The signed scrubber
//! (`nvidia/<chip>/nvdec/scrubber.bin`) runs on the NVDEC falcon and releases it. On Linux a
//! GTX 1080 Ti came out of POST in this state.
//!
//! Linux: nvdriver `src/nvidia/src/gpu/gp10x_vpr_scrub.rs` and `scrub_protected_video` in
//! `src/nvidia/kernel/gp107_firmware.rs`, both at aaeb3499. The Linux file cites Nouveau v6.8
//! `subdev/fb/{base,gp102}.c`, `falcon/{fw,gm200,base}.c`, `engine/nvdec/gm107.c`,
//! `subdev/top/gk104.c` and `subdev/mc/nv04.c`. `vpr_scrub_vectors.rs` holds the Linux register
//! traces (`[V]`).
//!
//! Difference between the two Linux commits: c47cf337 also disables NVDEC when the scrubber
//! does not halt. The sequence here is that of aaeb3499, which leaves NVDEC as it is. Two image
//! checks are taken from c47cf337, because without them a bad file panics or writes a wrong
//! IMEM address: the secure code offset must be word aligned, and both code segments must end
//! within 64 KiB of falcon address space. They run before any register access.
#![forbid(unsafe_code)]

use super::falcon::{masked_write, PMC_ENABLE, PTOP_DEVICE_INFO};
use super::Error;
use crate::gpu::MmioAccess;
use crate::platform::Clock;

/// `NV_PFB_PRI_MMU_VPR_INFO`: index in bits 1:0; index 2 reports the lock in bit 4.
pub const VPR_INFO: u32 = 0x10_0cd0;
/// NVDEC in the type field of the PTOP device table.
pub const TOP_NVDEC: u32 = 0x10;
const BLOCK: usize = 0x100;
const IMEM_LIMIT: u32 = 0x1_0000;

/// Why the scrub failed. [`ScrubError::error`] gives the errno-like class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrubError {
    /// The region is locked and the scrubber file could not be loaded.
    Firmware(Error),
    /// The file is not a heavy-secure image this loader can write through PIO.
    Image,
    /// The device table has no NVDEC with an address and a reset bit.
    NoEngine,
    /// A falcon wait expired.
    Timeout,
    /// The scrubber halted with this value in mailbox 0 instead of 0.
    Mailbox(u32),
    /// The scrubber reported success but the region is still locked.
    StillLocked,
}

impl ScrubError {
    /// The error Linux `scrub_protected_video` returns for this failure.
    pub const fn error(self) -> Error {
        match self {
            Self::Firmware(error) => error,
            Self::Image => Error::Invalid,
            Self::NoEngine => Error::NoDevice,
            Self::Timeout => Error::Timeout,
            Self::Mailbox(_) | Self::StillLocked => Error::Io,
        }
    }
}

impl From<ScrubError> for Error {
    fn from(error: ScrubError) -> Self {
        error.error()
    }
}

/// Whether the VBIOS left the region locked.
pub fn scrub_required(io: &mut impl MmioAccess) -> bool {
    io.write32(VPR_INFO, 2);
    io.read32(VPR_INFO) & 0x10 != 0
}

/// A falcon engine from the device table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Engine {
    pub base: u32,
    /// Its bit in `NV_PMC_ENABLE`.
    pub reset: u32,
}

/// Address and reset bit of the engine of type `kind` in the PTOP device table.
pub fn top_engine(io: &impl MmioAccess, kind: u32) -> Option<Engine> {
    let (mut base, mut reset, mut found) = (0, None, None);
    for index in 0..64 {
        let data = io.read32(PTOP_DEVICE_INFO + index * 4);
        match data & 3 {
            0 => continue,
            1 => base = data & 0x00ff_f000,
            2 if data & 4 != 0 => reset = Some((data >> 9) & 31),
            2 => {}
            _ => found = Some((data & 0x7fff_fffc) >> 2),
        }
        if data & 0x8000_0000 == 0 {
            if found == Some(kind) {
                return reset.filter(|_| base != 0).map(|bit| Engine {
                    base,
                    reset: 1 << bit,
                });
            }
            (base, reset, found) = (0, None, None);
        }
    }
    None
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// A heavy-secure image without a bootloader, in the `0x10de` file container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scrubber<'a> {
    image: &'a [u8],
    /// Production, then debug.
    signatures: [&'a [u8]; 2],
    patch: usize,
    plain_base: u32,
    plain_bytes: usize,
    secure_base: u32,
    secure: (usize, usize),
    data: (usize, usize),
}

impl<'a> Scrubber<'a> {
    /// `None` for anything that is not whole 256-byte code blocks and whole data words inside
    /// the file. All offsets that `word` reads are checked here.
    #[inline(never)]
    pub fn parse(blob: &'a [u8]) -> Option<Self> {
        let at = |offset: usize| blob.get(offset..offset.checked_add(4)?).map(word);
        let range = |bytes: &'a [u8], offset: u32, size: u32| {
            bytes.get(offset as usize..(offset as usize).checked_add(size as usize)?)
        };
        if at(0)? != 0x10de {
            return None;
        }
        let header = at(12)? as usize;
        let image = range(blob, at(16)?, at(20)?)?;
        let field = |index: usize| at(header.checked_add(index * 4)?);
        let (debug, debug_size, production, size) = (field(0)?, field(1)?, field(2)?, field(3)?);
        let patch = at(field(4)? as usize)?;
        let select = at(field(5)? as usize)?;
        if size == 0 || size & 3 != 0 || debug_size != size || patch & 3 != 0 {
            return None;
        }
        range(image, patch, size)?;
        let load = field(6)? as usize;
        let entry = |index: usize| at(load.checked_add(index * 4)?);
        let (plain_base, plain_size) = (entry(0)?, entry(1)?);
        let (data_base, data_size) = (entry(2)?, entry(3)?);
        let apps = entry(4)? as usize;
        if apps == 0 || apps > 8 {
            return None;
        }
        let (secure_offset, secure_size) = (entry(5)?, entry(5 + apps)?);
        let blocks = |size: u32| size != 0 && (size as usize).is_multiple_of(BLOCK);
        if !blocks(plain_size)
            || !blocks(secure_size)
            || !(plain_base as usize).is_multiple_of(BLOCK)
            || secure_offset & 3 != 0
            || data_size == 0
            || data_size & 3 != 0
            || data_base & 3 != 0
        {
            return None;
        }
        range(image, 0, plain_size)?;
        range(image, secure_offset, secure_size)?;
        range(image, data_base, data_size)?;
        let secure_base = secure_offset.checked_next_multiple_of(BLOCK as u32)?;
        if plain_base.checked_add(plain_size)? > IMEM_LIMIT
            || secure_base.checked_add(secure_size)? > IMEM_LIMIT
        {
            return None;
        }
        Some(Self {
            image,
            signatures: [
                range(blob, production.checked_add(select)?, size)?,
                range(blob, debug.checked_add(select)?, size)?,
            ],
            patch: patch as usize,
            plain_base,
            plain_bytes: plain_size as usize,
            secure_base,
            secure: (secure_offset as usize, secure_size as usize),
            data: (data_base as usize, data_size as usize),
        })
    }

    /// A word of the image with the chosen signature in place.
    fn word(&self, offset: usize, debug: bool) -> u32 {
        let signature = self.signatures[usize::from(debug)];
        match offset.checked_sub(self.patch) {
            Some(index) if index < signature.len() => word(&signature[index..]),
            _ => word(&self.image[offset..]),
        }
    }
}

/// Enables NVDEC in PMC, waits for its memory scrub and gives it the chip id.
fn enable(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    engine: Engine,
) -> Result<(), ScrubError> {
    masked_write(io, PMC_ENABLE, engine.reset, engine.reset);
    io.read32(PMC_ENABLE);
    masked_write(io, engine.base + 0x040, 0, 0);
    for _ in 0..1000 {
        if io.read32(engine.base + 0x10c) & 6 == 0 {
            let boot = io.read32(0);
            io.write32(engine.base + 0x084, boot);
            return Ok(());
        }
        clock.sleep_us(10);
    }
    Err(ScrubError::Timeout)
}

fn disable(io: &mut impl MmioAccess, engine: Engine) {
    masked_write(io, engine.base + 0x048, 3, 0);
    io.write32(engine.base + 0x014, u32::MAX);
    masked_write(io, PMC_ENABLE, engine.reset, 0);
}

fn write_code(
    io: &mut impl MmioAccess,
    engine: Engine,
    scrubber: &Scrubber<'_>,
    address: u32,
    secure: bool,
    (start, bytes): (usize, usize),
    debug: bool,
) {
    io.write32(
        engine.base + 0x180,
        (u32::from(secure) << 28) | (1 << 24) | address,
    );
    for (block, start) in (start..start + bytes).step_by(BLOCK).enumerate() {
        io.write32(engine.base + 0x188, (address >> 8) + block as u32);
        for offset in (start..start + BLOCK).step_by(4) {
            io.write32(engine.base + 0x184, scrubber.word(offset, debug));
        }
    }
}

/// Picks the signature by the falcon's debug fuse, resets NVDEC, loads the image through PIO
/// without an instance block and runs it to its halt (2 s, polled every 10 us).
#[inline(never)]
fn boot(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    scrubber: &Scrubber<'_>,
    engine: Engine,
) -> Result<(), ScrubError> {
    enable(io, clock, engine)?;
    let debug = io.read32(engine.base + 0xd00) & 0x0010_0000 != 0;
    disable(io, engine);
    enable(io, clock, engine)?;
    masked_write(io, engine.base + 0x624, 0x80, 0x80);
    io.write32(engine.base + 0x10c, 0);
    let plain = (0, scrubber.plain_bytes);
    write_code(
        io,
        engine,
        scrubber,
        scrubber.plain_base,
        false,
        plain,
        debug,
    );
    write_code(
        io,
        engine,
        scrubber,
        scrubber.secure_base,
        true,
        scrubber.secure,
        debug,
    );
    io.write32(engine.base + 0x1c0, 1 << 24);
    let (start, bytes) = scrubber.data;
    for offset in (start..start + bytes).step_by(4) {
        io.write32(engine.base + 0x1c4, scrubber.word(offset, debug));
    }
    io.write32(engine.base + 0x040, 0xcafe_beef);
    io.write32(engine.base + 0x104, scrubber.plain_base);
    io.write32(engine.base + 0x100, 2);
    let mut halted = false;
    for _ in 0..200_000 {
        if io.read32(engine.base + 0x100) & 0x10 != 0 {
            halted = true;
            break;
        }
        clock.sleep_us(10);
    }
    let mailbox = io.read32(engine.base + 0x040);
    io.read32(engine.base + 0x044);
    if !halted {
        return Err(ScrubError::Timeout);
    }
    if mailbox != 0 {
        return Err(ScrubError::Mailbox(mailbox));
    }
    Ok(())
}

/// Runs the scrubber in `blob` and checks that it released the region. The caller has seen
/// [`scrub_required`]. NVDEC is left enabled and halted, as Nouveau leaves it.
pub fn scrub(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    blob: &[u8],
) -> Result<(), ScrubError> {
    let scrubber = Scrubber::parse(blob).ok_or(ScrubError::Image)?;
    let engine = top_engine(io, TOP_NVDEC).ok_or(ScrubError::NoEngine)?;
    boot(io, clock, &scrubber, engine)?;
    if scrub_required(io) {
        return Err(ScrubError::StillLocked);
    }
    Ok(())
}

/// Releases the video protected region if the VBIOS left it locked; returns whether it was.
/// Run this before [`super::acr::AcrCycle::prepare`] reads the WPR bounds.
///
/// `load` fetches `nvdec/scrubber.bin` and is called only for a locked region. Without the
/// file a locked region is an error, unlike in Nouveau: ACR cannot run under it. Linux drops
/// its register lock during `load`; here the caller keeps `io` borrowed.
pub fn scrub_protected_video<F: AsRef<[u8]>>(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    load: impl FnOnce() -> Result<F, Error>,
) -> Result<bool, ScrubError> {
    if !scrub_required(io) {
        return Ok(false);
    }
    let blob = load().map_err(ScrubError::Firmware)?;
    scrub(io, clock, blob.as_ref())?;
    Ok(true)
}
