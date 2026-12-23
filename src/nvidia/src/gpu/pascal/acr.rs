//! The pre-GSP ACR step: put the signed images in VRAM, run ACR on SEC2 so that FECS, GPCCS and
//! SEC2 sit in a write-protected region (WPR), check the region, and undo all of it.
//!
//! Linux: nvdriver `src/nvidia/kernel/gp107_firmware.rs` at aaeb3499: `avoid_protected`,
//! `wpr_bounds`, `unload_protection`, `prepare_image` (branch without PMU), and
//! `ActiveAcrCycle::{prepare, load_acr, restore}` with `start_acr_transaction` and
//! `restore_acr_transaction`. All of them are the same in c47cf337, except for diagnostics.
//! `acr_vectors.rs` holds the Linux register traces for a modelled device (`[V]`); nothing here
//! has run on hardware from this driver.
//!
//! One access differs from Linux: [`Aperture::io`] forgets the selected PRAMIN window, so when
//! `load` fails while it checks the first 64 KiB of the shadow and `restore` runs in the same
//! aperture, the window is selected once more (one write and one read of `0x1700`).
//!
//! # Order
//!
//! 1. [`super::vpr_scrub::scrub_protected_video`].
//! 2. [`PreparedAcr::new`] with [`sec2_debug_device`]: host buffers only.
//! 3. [`super::pramin::Aperture::open`], then [`AcrCycle::prepare`]: reads registers and saves
//!    VRAM; changes only the WPR index selector and the PRAMIN window, and puts the selector
//!    back.
//! 4. [`AcrCycle::load`]: from here on [`AcrCycle::restore`] is required, also when `load`
//!    fails.
//! 5. Graphics start (other module) in the VRAM at [`AcrCycle::scratch`].
//!
//! Teardown, in this order:
//! 1. graphics: stop the scratch channel and detach BAR1 and USERD (Linux `detach_scratch`);
//! 2. graphics: hold GR and FIFO in reset, that is clear their `NV_PMC_ENABLE` bits and check;
//! 3. graphics: restore the MMU fault buffer and channel MMU registers (Linux `restore_mmu`);
//! 4. [`AcrCycle::restore`] with [`GraphicsTeardown::HeldInReset`], or `NeverReset` when step 5
//!    of the start never touched `NV_PMC_ENABLE`. GR and FIFO must still be in reset: this call
//!    restores the VRAM that holds their instance block, and re-enables them at its end;
//! 5. close the aperture, then release the cycle.
//!
//! When any teardown step fails, stop there. Do not go on to the next step, keep the cycle and
//! do not start the adapter again: the GPU may still use the staged VRAM and the flush page.
//! Linux quarantines the adapter in that case.
//!
//! Not ported: the PMU branch (1 MiB region, PMU framebuffer and session, clock baseline).
#![forbid(unsafe_code)]

use super::acr_image::{AcrBootloader, AcrFirmware, AcrUcode, ACR_CODE_BYTES, REGION_ALIGNMENT};
use super::falcon::{
    bind_falcon_instance, bind_pmu_instance, engine_pmc_mask, masked_write, reset_falcon,
    run_falcon_bootloader, stage_falcon_bootloader, PMC_ENABLE, PMU, SEC2,
};
use super::flush_page::{BusMaster, ContextFlushPage};
use super::instance::{instance_image, CODE_VA, PAGE};
use super::pramin::{check_image, read_snapshot, write_image, Aperture, PraminLock};
use super::wpr::{self, GraphicsFirmware, Sec2Firmware};
use super::{read_pri_status, Error};
use crate::gpu::MmioAccess;
use crate::platform::{Clock, DmaPage, HostBuffer};

/// Bytes of the WPR shadow, and of the protected region after it, without PMU firmware.
pub const REGION_BYTES: u32 = 0x40000;
/// Instance block, four directories and one page table for the ACR code address space.
pub const INSTANCE_BYTES: usize = 6 * PAGE as usize;
/// VRAM this module uses from the shadow address on: shadow, protected region, ACR code and
/// instance pages. The graphics scratch area follows.
pub const ACR_VRAM_BYTES: u64 =
    2 * REGION_BYTES as u64 + ACR_CODE_BYTES as u64 + INSTANCE_BYTES as u64;
/// `NV_PFB_PRI_MMU_WPR_INFO`: index in bits 3:0. Indexes 2 and 3 are the first region's low and
/// high bound, 4 and 5 the second's, in bits 31:8 in units of 64 KiB.
pub const WPR_INDEX: u32 = 0x10_0cd4;
/// SEC2 in the type field of the PTOP device table.
pub(super) const TOP_SEC2: u32 = 0x0d;
/// The high bound names the last 128 KiB unit of a region.
const WPR_UNIT: u64 = 0x20000;
const DEBUG_DEVICE: u32 = 1 << 20;
/// Mailbox 0 after the ACR unload image succeeded on the PMU.
const UNLOAD_DONE: u32 = 0x1d;

/// `(low, high)` of the two write-protected regions, `(0, 0)` for a disabled one.
pub type WprBounds = [(u64, u64); 2];

fn read_bound(io: &mut impl MmioAccess, index: u32) -> u64 {
    io.write32(WPR_INDEX, index);
    u64::from(io.read32(WPR_INDEX) & 0xffff_ff00) << 8
}

/// Reads both region bounds and restores the index selector. A region whose high bound is
/// below its low bound is disabled and reads as `(0, 0)`: the VBIOS and ACR unload leave
/// different disabled bounds.
pub fn wpr_bounds(io: &mut impl MmioAccess) -> WprBounds {
    let original = io.read32(WPR_INDEX) & 0xf;
    let mut bounds = [(0, 0); 2];
    for (selector, bound) in [2, 4].into_iter().zip(bounds.iter_mut()) {
        let lo = read_bound(io, selector);
        let hi = read_bound(io, selector + 1);
        if hi >= lo {
            *bound = (lo, hi);
        }
    }
    io.write32(WPR_INDEX, original);
    bounds
}

/// [`Error::Busy`] when `[start, end)` overlaps a write-protected region.
pub fn avoid_protected(io: &mut impl MmioAccess, start: u64, end: u64) -> Result<(), Error> {
    let selector = io.read32(WPR_INDEX) & 0xf;
    let mut result = Ok(());
    for index in [2, 4] {
        let lo = read_bound(io, index);
        let hi = read_bound(io, index + 1);
        if hi >= lo && start < hi + WPR_UNIT && lo < end {
            result = Err(Error::Busy);
            break;
        }
    }
    io.write32(WPR_INDEX, selector);
    result
}

/// Whether SEC2 has the debug fuse and needs the debug signature on the load image (Linux
/// `try_gp107_signed_runtime` in `adapter_start.rs`). Unlike Linux this refuses a PRI error: the
/// fuse bit is set in `0xbad.....`, so an unpowered SEC2 would read as a debug device.
pub fn sec2_debug_device(io: &impl MmioAccess) -> Result<bool, Error> {
    Ok(read_pri_status(io, SEC2 + 0x408)? & DEBUG_DEVICE != 0)
}

/// The firmware files of one chip (`nvidia/<chip>/...` in linux-firmware).
#[derive(Clone, Copy)]
pub struct AcrInputs<'a> {
    pub fecs: GraphicsFirmware<'a>,
    pub gpccs: GraphicsFirmware<'a>,
    pub sec2: Sec2Firmware<'a>,
    /// `acr/ucode_load.bin`, or an R580 load image.
    pub load: AcrUcode<'a>,
    /// `acr/bl.bin`
    pub load_bootloader: AcrBootloader<'a>,
    /// `acr/ucode_unload.bin`, or the R580 unload image of the same pair as `load`.
    pub unload: AcrUcode<'a>,
    /// `acr/unload_bl.bin`
    pub unload_bootloader: AcrBootloader<'a>,
}

fn buffer<B: HostBuffer>(bytes: usize) -> Result<B, Error> {
    B::zeroed(bytes).map_err(|_| Error::NoMemory)
}

/// The composed images for one shadow address. Borrows the firmware files until
/// [`AcrCycle::prepare`], which copies what it needs later.
pub struct PreparedAcr<'a, B: HostBuffer> {
    shadow_address: u64,
    shadow: B,
    load: B,
    load_firmware: AcrFirmware<'a>,
    unload_firmware: AcrFirmware<'a>,
}

impl<'a, B: HostBuffer> PreparedAcr<'a, B> {
    /// Composes the shadow and load images for a shadow at `shadow_address`; the protected
    /// region follows it. `debug_device` is [`sec2_debug_device`]. The caller has reserved
    /// that VRAM. No register access.
    #[inline(never)]
    pub fn new(
        inputs: &AcrInputs<'a>,
        shadow_address: u64,
        debug_device: bool,
    ) -> Result<Self, Error> {
        let protected = shadow_address
            .checked_add(u64::from(REGION_BYTES))
            .ok_or(Error::Invalid)?;
        let mut shadow: B = buffer(REGION_BYTES as usize)?;
        let used = wpr::compose(
            inputs.fecs,
            inputs.gpccs,
            inputs.sec2,
            protected,
            shadow.as_bytes_mut(),
        )?;
        if used != REGION_BYTES {
            return Err(Error::Invalid);
        }
        let load_firmware = AcrFirmware::parse(inputs.load, inputs.load_bootloader)?;
        load_firmware.validate_dma()?;
        let mut load: B = buffer(load_firmware.image_size())?;
        load_firmware.prepare_load(
            shadow_address,
            protected,
            REGION_BYTES,
            debug_device,
            load.as_bytes_mut(),
        )?;
        let unload_firmware = AcrFirmware::parse(inputs.unload, inputs.unload_bootloader)?;
        unload_firmware.validate_dma()?;
        Ok(Self {
            shadow_address,
            shadow,
            load,
            load_firmware,
            unload_firmware,
        })
    }

    /// The composed WPR shadow image.
    pub fn shadow_image(&self) -> &[u8] {
        self.shadow.as_bytes()
    }

    /// The prepared ACR load image.
    pub fn load_image(&self) -> &[u8] {
        self.load.as_bytes()
    }
}

/// A bootloader and its DMEM descriptor in one owned buffer.
struct StagedBoot<B: HostBuffer> {
    bytes: B,
    code_bytes: usize,
    address: u32,
}

impl<B: HostBuffer> StagedBoot<B> {
    fn new(firmware: &AcrFirmware<'_>) -> Result<Self, Error> {
        let code_bytes = firmware.bootloader.len();
        let total = code_bytes
            .checked_add(firmware.boot_descriptor_bytes())
            .ok_or(Error::Invalid)?;
        let mut bytes: B = buffer(total)?;
        let (code, descriptor) = bytes
            .as_bytes_mut()
            .split_at_mut_checked(code_bytes)
            .ok_or(Error::Invalid)?;
        code.copy_from_slice(firmware.bootloader);
        firmware.boot_descriptor(CODE_VA, descriptor)?;
        Ok(Self {
            bytes,
            code_bytes,
            address: firmware.boot_address,
        })
    }

    fn stage(&self, io: &mut impl MmioAccess, base: u32) -> Result<(), Error> {
        let (code, descriptor) = self
            .bytes
            .as_bytes()
            .split_at_checked(self.code_bytes)
            .ok_or(Error::Invalid)?;
        stage_falcon_bootloader(io, base, code, self.address, descriptor)
    }
}

/// How far the cycle got; for diagnosis after a failure. Each value names the step that was
/// running or, for the last one of a phase, had finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcrStage {
    /// [`AcrCycle::prepare`] succeeded.
    Prepared = 0,
    /// Programming the flush page.
    FlushPage = 1,
    /// Writing and reading back the images in VRAM.
    StageVram = 2,
    /// Checking on the PMU that the unload image can be bound and staged.
    CheckRecovery = 3,
    /// Resetting, binding and staging SEC2.
    StageSec2 = 4,
    /// ACR runs on SEC2. A wrong result is still in SEC2 mailbox 0 (`0x87040`).
    RunAcr = 5,
    /// Comparing the new WPR bounds with the requested ones.
    CheckBounds = 6,
    /// [`AcrCycle::load`] succeeded.
    Loaded = 7,
    /// Resetting SEC2 and the PMU.
    ResetFalcons = 8,
    /// The unload image runs on the PMU. A wrong result is in PMU mailbox 0 (`0x10a040`).
    RunUnload = 9,
    /// Comparing the WPR bounds with those before the start.
    CheckReleased = 10,
    /// Writing the saved VRAM back.
    RestoreVram = 11,
    /// Restoring the flush page register and bus mastering.
    RestoreFlushPage = 12,
    /// Restoring `NV_PMC_ENABLE`.
    RestoreEnables = 13,
    /// [`AcrCycle::restore`] succeeded.
    Restored = 14,
}

/// What the graphics part did before [`AcrCycle::restore`]; see the module documentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphicsTeardown {
    /// The graphics start never changed `NV_PMC_ENABLE`.
    NeverReset,
    /// The scratch channel is stopped, GR and FIFO are held in reset, and the channel MMU
    /// registers are restored.
    HeldInReset,
}

/// One ACR start with everything needed to undo it. Owns its host buffers and the flush page,
/// so the firmware files can be released after [`AcrCycle::prepare`].
pub struct AcrCycle<B: HostBuffer, P: DmaPage> {
    shadow_address: u64,
    code: u64,
    instance: u64,
    scratch: u64,
    shadow: B,
    load: B,
    unload: B,
    page_tables: B,
    original: B,
    load_boot: StagedBoot<B>,
    unload_boot: StagedBoot<B>,
    before: WprBounds,
    sec2_mask: u32,
    sec2_pmc: u32,
    flush: ContextFlushPage<P>,
    started: bool,
    touched_sec2: bool,
    touched_pmu: bool,
    touched_vram: bool,
    stage: AcrStage,
}

/// Addresses that follow from the shadow address.
struct Layout {
    code: u64,
    instance: u64,
    scratch: u64,
    end: u64,
}

impl Layout {
    fn new(shadow: u64, fb_bytes: u64, scratch_bytes: u64) -> Result<Self, Error> {
        let after = |start: u64, bytes: u64| start.checked_add(bytes).ok_or(Error::Invalid);
        let protected = after(shadow, u64::from(REGION_BYTES))?;
        let code = after(protected, u64::from(REGION_BYTES))?;
        let instance = after(code, ACR_CODE_BYTES as u64)?;
        let scratch = after(instance, INSTANCE_BYTES as u64)?;
        let end = after(scratch, scratch_bytes)?;
        if shadow & (REGION_ALIGNMENT - 1) != 0
            || !scratch_bytes.is_multiple_of(4)
            || end > fb_bytes
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            code,
            instance,
            scratch,
            end,
        })
    }
}

/// The unload image, signed for this device.
#[inline(never)]
fn unload_image<B: HostBuffer>(firmware: &AcrFirmware<'_>, debug_device: bool) -> Result<B, Error> {
    let mut image: B = buffer(firmware.image_size())?;
    firmware.prepare_unload(debug_device, image.as_bytes_mut())?;
    Ok(image)
}

/// Instance block and page tables that map the ACR code pages at [`CODE_VA`].
#[inline(never)]
fn code_page_tables<B: HostBuffer>(instance: u64, code: u64, bytes: usize) -> Result<B, Error> {
    let mut image: B = buffer(INSTANCE_BYTES)?;
    instance_image(instance, code, CODE_VA, bytes, 0, image.as_bytes_mut())?;
    Ok(image)
}

impl<B: HostBuffer, P: DmaPage> AcrCycle<B, P> {
    /// Checks the placement and that no region is protected yet, saves the VRAM it will
    /// overwrite, and allocates the flush page.
    ///
    /// `fb_bytes` is the usable VRAM size. `scratch_bytes` is the size of the graphics scratch
    /// area directly behind the ACR pages (at [`Self::scratch`]); it is saved and restored
    /// together with them, so all VRAM the bring-up overwrites is covered. The host buffer for
    /// this is [`ACR_VRAM_BYTES`]` + scratch_bytes` long. `allocate_page` is called last.
    ///
    /// [`Error::Busy`]: a region is already protected, or VRAM overlaps one.
    #[inline(never)]
    pub fn prepare<M: MmioAccess, L: PraminLock>(
        firmware: PreparedAcr<'_, B>,
        aperture: &mut Aperture<'_, M, L>,
        fb_bytes: u64,
        scratch_bytes: u64,
        allocate_page: impl FnOnce() -> Result<P, Error>,
    ) -> Result<Self, Error> {
        let shadow_address = firmware.shadow_address;
        let layout = Layout::new(shadow_address, fb_bytes, scratch_bytes)?;
        let load_boot = StagedBoot::new(&firmware.load_firmware)?;
        let unload_boot = StagedBoot::new(&firmware.unload_firmware)?;

        let before = wpr_bounds(aperture.io());
        if before.iter().any(|&bound| bound != (0, 0)) {
            return Err(Error::Busy);
        }
        avoid_protected(aperture.io(), shadow_address, layout.end)?;
        let sec2_mask = engine_pmc_mask(aperture.io(), TOP_SEC2)?;
        let sec2_pmc = aperture.io().read32(PMC_ENABLE);
        let pmu_debug = aperture.io().read32(PMU + 0xc08) & DEBUG_DEVICE != 0;
        let unload = unload_image(&firmware.unload_firmware, pmu_debug)?;
        let code_bytes = firmware
            .load_firmware
            .image_size()
            .max(firmware.unload_firmware.image_size());
        let page_tables = code_page_tables(layout.instance, layout.code, code_bytes)?;
        let saved = usize::try_from(layout.end - shadow_address).map_err(|_| Error::Invalid)?;
        let mut original: B = buffer(saved)?;
        read_snapshot(aperture, shadow_address, original.as_bytes_mut())?;
        let flush = ContextFlushPage::allocate(aperture.io(), allocate_page)?;
        Ok(Self {
            shadow_address,
            code: layout.code,
            instance: layout.instance,
            scratch: layout.scratch,
            shadow: firmware.shadow,
            load: firmware.load,
            unload,
            page_tables,
            original,
            load_boot,
            unload_boot,
            before,
            sec2_mask,
            sec2_pmc,
            flush,
            started: false,
            touched_sec2: false,
            touched_pmu: false,
            touched_vram: false,
            stage: AcrStage::Prepared,
        })
    }

    /// First VRAM byte the cycle uses, and thus the end of the VRAM free for other use.
    pub fn vram_limit(&self) -> u64 {
        self.shadow_address
    }

    /// Start of the graphics scratch area.
    pub fn scratch(&self) -> u64 {
        self.scratch
    }

    pub fn stage(&self) -> AcrStage {
        self.stage
    }

    /// Programs the flush page, stages the images, checks that the recovery path works, runs
    /// ACR on SEC2 and checks the protected region. Whatever the result, undo it with
    /// [`Self::restore`]. A cycle loads once; a second call is [`Error::Invalid`].
    #[inline(never)]
    pub fn load<M: MmioAccess, L: PraminLock>(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
        bus: &mut impl BusMaster,
    ) -> Result<(), Error> {
        if self.stage != AcrStage::Prepared {
            return Err(Error::Invalid);
        }
        self.stage = AcrStage::FlushPage;
        self.flush.program(aperture.io(), bus)?;

        self.stage = AcrStage::StageVram;
        self.touched_vram = true;
        for (address, image) in [
            (self.shadow_address, &self.shadow),
            (self.code, &self.load),
            (self.instance, &self.page_tables),
        ] {
            write_image(aperture, address, image.as_bytes())?;
            check_image(aperture, address, image.as_bytes())?;
        }
        self.check_recovery(aperture.io(), clock)?;
        self.run_acr(aperture.io(), clock)?;

        self.stage = AcrStage::CheckBounds;
        let [(lo, hi), _] = wpr_bounds(aperture.io());
        if lo != self.shadow_address + u64::from(REGION_BYTES) || hi + WPR_UNIT != self.code {
            return Err(Error::Io);
        }
        self.stage = AcrStage::Loaded;
        Ok(())
    }

    /// Shows that the PMU can bind the instance block and take the unload bootloader, before
    /// SEC2 may change the protection state. The PMU is left in reset state, not started.
    #[inline(never)]
    fn check_recovery(
        &mut self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
    ) -> Result<(), Error> {
        self.stage = AcrStage::CheckRecovery;
        self.touched_pmu = true;
        let staged = reset_falcon(io, clock, PMU)
            .and_then(|()| bind_pmu_instance(io, clock, self.instance))
            .and_then(|()| self.unload_boot.stage(io, PMU));
        reset_falcon(io, clock, PMU).and(staged)
    }

    #[inline(never)]
    fn run_acr(&mut self, io: &mut impl MmioAccess, clock: &mut impl Clock) -> Result<(), Error> {
        self.stage = AcrStage::StageSec2;
        self.touched_sec2 = true;
        masked_write(io, PMC_ENABLE, self.sec2_mask, self.sec2_mask);
        io.read32(PMC_ENABLE);
        reset_falcon(io, clock, SEC2)?;
        bind_falcon_instance(io, clock, self.instance)?;
        self.load_boot.stage(io, SEC2)?;
        self.stage = AcrStage::RunAcr;
        self.started = true;
        run_falcon_bootloader(io, clock, SEC2, self.load_boot.address, 0)
    }

    /// Undoes [`Self::load`]: resets SEC2 and the PMU, releases the protected region with the
    /// unload image, checks the bounds, restores VRAM, the flush page and `NV_PMC_ENABLE`. The
    /// graphics teardown comes first; see the module documentation. Works after a `load` that
    /// failed at any point and on a cycle that never loaded.
    ///
    /// On an error the remaining steps are skipped, as on Linux. Keep the cycle then; if it is
    /// dropped anyway, the flush page is leaked and not reused. After a success further calls do
    /// nothing; after a failure they return [`Error::Invalid`] without touching the device,
    /// because a partly completed teardown must not run twice.
    #[inline(never)]
    pub fn restore<M: MmioAccess, L: PraminLock>(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
        bus: &mut impl BusMaster,
        graphics: GraphicsTeardown,
    ) -> Result<(), Error> {
        if self.stage == AcrStage::Restored {
            return Ok(());
        }
        if self.stage as u32 >= AcrStage::ResetFalcons as u32 {
            return Err(Error::Invalid);
        }
        // Both falcons can reference the staging pages. SEC2 must finish resetting before those
        // pages can hold the unload image.
        self.stage = AcrStage::ResetFalcons;
        if self.touched_sec2 {
            reset_falcon(aperture.io(), clock, SEC2)?;
            masked_write(aperture.io(), PMC_ENABLE, self.sec2_mask, 0);
            if aperture.io().read32(PMC_ENABLE) & self.sec2_mask != 0 {
                return Err(Error::Io);
            }
        }
        if self.touched_pmu {
            reset_falcon(aperture.io(), clock, PMU)?;
        }
        if self.started {
            self.stage = AcrStage::RunUnload;
            self.unload_protection(aperture, clock)?;
        }

        self.stage = AcrStage::CheckReleased;
        if wpr_bounds(aperture.io()) != self.before {
            return Err(Error::Io);
        }
        if self.touched_vram {
            self.stage = AcrStage::RestoreVram;
            write_image(aperture, self.shadow_address, self.original.as_bytes())?;
            check_image(aperture, self.shadow_address, self.original.as_bytes())?;
        }

        self.stage = AcrStage::RestoreFlushPage;
        self.flush.restore(aperture.io(), bus)?;
        self.stage = AcrStage::RestoreEnables;
        if self.touched_sec2 || graphics == GraphicsTeardown::HeldInReset {
            aperture.io().write32(PMC_ENABLE, self.sec2_pmc);
            if aperture.io().read32(PMC_ENABLE) != self.sec2_pmc {
                return Err(Error::Io);
            }
        }
        self.stage = AcrStage::Restored;
        Ok(())
    }

    /// Runs the unload image on the PMU, which releases the protected region. The PMU is reset
    /// afterwards also when that failed.
    #[inline(never)]
    fn unload_protection<M: MmioAccess, L: PraminLock>(
        &self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
    ) -> Result<(), Error> {
        let image = self.unload.as_bytes();
        let status = write_image(aperture, self.code, image)
            .and_then(|()| check_image(aperture, self.code, image))
            .and_then(|()| self.run_unload(aperture.io(), clock));
        reset_falcon(aperture.io(), clock, PMU).and(status)
    }

    #[inline(never)]
    fn run_unload(&self, io: &mut impl MmioAccess, clock: &mut impl Clock) -> Result<(), Error> {
        reset_falcon(io, clock, PMU)?;
        bind_pmu_instance(io, clock, self.instance)?;
        self.unload_boot.stage(io, PMU)?;
        run_falcon_bootloader(io, clock, PMU, self.unload_boot.address, UNLOAD_DONE)
    }
}
