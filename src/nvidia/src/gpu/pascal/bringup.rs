//! The whole pre-GSP Pascal start and stop: joins the protected-video scrub ([`vpr_scrub`]), the
//! ACR step ([`super::acr`]) and the graphics start ([`super::context`]) in the order Linux
//! uses, and undoes them when a step fails.
//!
//! Linux: nvdriver at aaeb3499, `try_gp107_signed_runtime_with_pcie` and
//! `try_gp107_signed_runtime` (`src/nvidia/kernel/adapter_start.rs`), `run_runtime_inner` and
//! `ActiveAcrCycle::{start, stop, restore}` (`src/nvidia/kernel/gp107_firmware.rs`), without
//! the PMU clock path. The parts are compared with Linux register by register in their own
//! tests; `bringup_tests.rs` runs the joined sequence on a model made of both device models
//! (`[V]`). Nothing here has run on hardware from this driver.
//!
//! Differences from Linux:
//! - [`Bringup::prepare`] checks `NV_PMC_BOOT_0` against the chip the firmware is for, before
//!   it writes any register.
//! - The SEC2 debug fuse is read with SEC2 enabled ([`debug_device`]). Linux reads it as it
//!   is; with SEC2 disabled it would take the PRI error for a debug device and pick the debug
//!   signature.
//! - Linux may first retrain the PCIe link to Gen3 and restores the link after the stop. That is
//!   not ported: the link stays as the firmware left it.
//!
//! # Use
//!
//! 1. [`Bringup::prepare`]. An error leaves the adapter as it was, except that the protected
//!    video region may have been released, which also leaves NVDEC enabled, as on Linux.
//! 2. [`Bringup::start`]. When it fails it has already undone everything, unless
//!    [`Bringup::is_quarantined`].
//! 3. The runtime uses the returned [`RuntimeResources`].
//! 4. After the runtime has stopped all channels and all DMA: [`Bringup::stop`].
//!
//! A teardown that fails half way leaves the GPU able to reach the reserved VRAM and the flush
//! page. The value is then quarantined for good: keep it, do not start the adapter again and
//! give no VRAM at or above [`Bringup::vram_limit`] to anyone. Only a power cycle clears that.
#![forbid(unsafe_code)]

use super::acr::{
    sec2_debug_device, AcrCycle, AcrInputs, AcrStage, GraphicsTeardown, PreparedAcr,
    ACR_VRAM_BYTES, TOP_SEC2,
};
use super::channel::{Bar1, SCRATCH_BYTES};
use super::context::{GraphicsEngine, RuntimeResources, Sec2Loader, Stage};
use super::falcon::{engine_pmc_mask, PMC_ENABLE};
use super::flush_page::BusMaster;
use super::gr::GrInit;
use super::gr_buffers::Chip;
use super::pramin::{Aperture, PraminLock};
use super::sec2_queue::Sec2Failure;
use super::{read_pri_status, vpr_scrub, Error};
use crate::gpu::gr_netlist::GrTables;
use crate::gpu::pre_gsp::state_probe::{DEVINIT_COMPLETED, REG_BOOT_0, REG_DEVINIT_STATUS};
use crate::gpu::MmioAccess;
use crate::mmu::vram::read_vram_bytes_pascal;
use crate::platform::{Clock, DmaPage, HostBuffer};

/// Distance of the reservation from the end of VRAM. This is where Linux aaeb3499 puts it.
pub const SHADOW_FROM_TOP: u64 = 128 << 20;
/// Cards with this much VRAM or less are refused, as on Linux.
pub const MIN_VRAM_BYTES: u64 = 512 << 20;
const _: () = assert!(ACR_VRAM_BYTES + SCRATCH_BYTES as u64 <= SHADOW_FROM_TOP);

/// The adapter, as the OS side presents it. All at `PASSIVE_LEVEL`.
pub struct Hardware<'a, M, L, C, V, D> {
    pub io: &'a mut M,
    pub lock: &'a mut L,
    pub clock: &'a mut C,
    pub bar1: &'a mut V,
    pub bus: &'a mut D,
}

/// Firmware and tables for one chip.
#[derive(Clone, Copy)]
pub struct BringupInputs<'a, 't> {
    pub chip: Chip,
    /// `nvdec/scrubber.bin`; used only when the VBIOS left the protected video region locked.
    pub scrubber: &'a [u8],
    pub acr: AcrInputs<'a>,
    pub tables: &'t GrTables<'t>,
}

/// The step that failed on the way up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartStep {
    /// `NV_PMC_BOOT_0` is not the chip the firmware is for.
    Identify,
    /// The VBIOS has not initialized the card (`NV_PTOP_SCRATCH0`).
    Post,
    /// VRAM size unreadable or too small.
    Memory,
    /// Releasing the protected video region.
    ProtectedVideo,
    /// Reading the SEC2 debug fuse.
    DebugFuse,
    /// Composing the firmware images on the host.
    Compose,
    /// Opening or closing the PRAMIN aperture.
    Aperture,
    /// Checking the placement and saving VRAM.
    SaveMemory,
    /// Host memory for the graphics start.
    Allocate,
    /// `start` was called twice, or after a stop.
    State,
    /// The signed boot; see [`Bringup::acr_stage`].
    SignedBoot,
    /// The graphics engine; see [`Bringup::graphics_stage`] and [`Bringup::sec2_failure`].
    Graphics,
    /// Taking the scratch channel off the hardware.
    DetachScratch,
}

/// The step that failed on the way down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopStep {
    /// An earlier teardown failed; nothing was done.
    Quarantined,
    Aperture,
    DetachScratch,
    HoldInReset,
    /// See [`Bringup::acr_stage`].
    SignedBoot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopError {
    pub step: StopStep,
    pub error: Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartError {
    pub step: StartStep,
    pub error: Error,
    /// Set when undoing the start failed too: the adapter is quarantined.
    pub undo: Option<StopError>,
}

fn at(step: StartStep) -> impl Fn(Error) -> StartError {
    move |error| StartError {
        step,
        error,
        undo: None,
    }
}

fn down(step: StopStep) -> impl Fn(Error) -> StopError {
    move |error| StopError { step, error }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Prepared,
    Running,
    Stopped,
    Quarantined,
}

/// One start of the adapter and everything needed to undo it.
pub struct Bringup<'t, B: HostBuffer, P: DmaPage> {
    cycle: AcrCycle<B, P>,
    graphics: GraphicsEngine<'t, B>,
    sec2_failure: Option<Sec2Failure>,
    state: State,
}

/// Checks that this is the expected chip and that its VBIOS ran, and returns the VRAM size.
/// Reads only.
#[inline(never)]
fn identify(io: &impl MmioAccess, chip: Chip) -> Result<u64, StartError> {
    let boot = read_pri_status(io, REG_BOOT_0).map_err(at(StartStep::Identify))?;
    if Chip::from_chip_id(boot >> 20 & 0x1ff) != Some(chip) {
        return Err(at(StartStep::Identify)(Error::NoDevice));
    }
    let post = read_pri_status(io, REG_DEVINIT_STATUS).map_err(at(StartStep::Post))?;
    if post & DEVINIT_COMPLETED == 0 {
        return Err(at(StartStep::Post)(Error::NoDevice));
    }
    read_vram_bytes_pascal(|register| Some(io.read32(register)))
        .filter(|&bytes| bytes > MIN_VRAM_BYTES)
        .ok_or(at(StartStep::Memory)(Error::NoDevice))
}

/// [`sec2_debug_device`], with SEC2 enabled for the read when the VBIOS left it disabled.
#[inline(never)]
fn debug_device(io: &mut impl MmioAccess) -> Result<bool, Error> {
    let mask = engine_pmc_mask(io, TOP_SEC2)?;
    let enables = read_pri_status(io, PMC_ENABLE)?;
    if enables & mask != 0 {
        return sec2_debug_device(io);
    }
    io.write32(PMC_ENABLE, enables | mask);
    let _ = io.read32(PMC_ENABLE);
    let debug = sec2_debug_device(io);
    io.write32(PMC_ENABLE, enables);
    if io.read32(PMC_ENABLE) != enables {
        return Err(Error::Io);
    }
    debug
}

impl<'t, B: HostBuffer, P: DmaPage> Bringup<'t, B, P> {
    /// Checks the adapter, releases the protected video region if it is locked, composes the
    /// images and saves the VRAM the start will overwrite. `allocate_page` returns one page
    /// below 4 GiB. The firmware files are not needed afterwards; the tables are.
    #[inline(never)]
    pub fn prepare<M: MmioAccess, L: PraminLock, C: Clock, V: Bar1, D: BusMaster>(
        hardware: &mut Hardware<'_, M, L, C, V, D>,
        inputs: &BringupInputs<'_, 't>,
        allocate_page: impl FnOnce() -> Result<P, Error>,
    ) -> Result<Self, StartError> {
        let fb_bytes = identify(hardware.io, inputs.chip)?;
        let load = || Ok::<_, Error>(inputs.scrubber);
        vpr_scrub::scrub_protected_video(hardware.io, hardware.clock, load)
            .map_err(|error| at(StartStep::ProtectedVideo)(error.error()))?;
        let debug = debug_device(hardware.io).map_err(at(StartStep::DebugFuse))?;
        let shadow = fb_bytes - SHADOW_FROM_TOP;
        let firmware =
            PreparedAcr::new(&inputs.acr, shadow, debug).map_err(at(StartStep::Compose))?;
        let cycle = Self::save(hardware, firmware, fb_bytes, allocate_page)?;
        let init = GrInit::new(inputs.chip, inputs.tables);
        let graphics = GraphicsEngine::new(init, cycle.scratch())
            .map_err(|_| at(StartStep::Allocate)(Error::NoMemory))?;
        Ok(Self {
            cycle,
            graphics,
            sec2_failure: None,
            state: State::Prepared,
        })
    }

    #[inline(never)]
    fn save<M: MmioAccess, L: PraminLock, C: Clock, V: Bar1, D: BusMaster>(
        hardware: &mut Hardware<'_, M, L, C, V, D>,
        firmware: PreparedAcr<'_, B>,
        fb_bytes: u64,
        allocate_page: impl FnOnce() -> Result<P, Error>,
    ) -> Result<AcrCycle<B, P>, StartError> {
        let mut aperture =
            Aperture::open(hardware.io, hardware.lock).map_err(at(StartStep::Aperture))?;
        let bytes = SCRATCH_BYTES as u64;
        let cycle = AcrCycle::prepare(firmware, &mut aperture, fb_bytes, bytes, allocate_page);
        aperture.close().map_err(at(StartStep::Aperture))?;
        cycle.map_err(at(StartStep::SaveMemory))
    }

    /// Runs the signed boot and brings the graphics engine up to a verified golden context, with
    /// nothing left on the FIFO. Works once. After a failure everything has been undone, or the
    /// value is quarantined and [`StartError::undo`] says where the undo stopped.
    #[inline(never)]
    pub fn start<M: MmioAccess, L: PraminLock, C: Clock, V: Bar1, D: BusMaster>(
        &mut self,
        hardware: &mut Hardware<'_, M, L, C, V, D>,
    ) -> Result<RuntimeResources, StartError> {
        if self.state != State::Prepared {
            return Err(at(StartStep::State)(Error::Busy));
        }
        let mut aperture =
            Aperture::open(hardware.io, hardware.lock).map_err(at(StartStep::Aperture))?;
        let (clock, bar1, bus) = (
            &mut *hardware.clock,
            &mut *hardware.bar1,
            &mut *hardware.bus,
        );
        // Until the undo has succeeded.
        self.state = State::Quarantined;
        let started = self.start_in(&mut aperture, clock, bar1, bus);
        let undone = match started {
            Ok(_) => Ok(()),
            Err(_) => self.stop_in(&mut aperture, clock, bus),
        };
        // Linux also gives the adapter up when the PRAMIN window cannot be put back.
        let closed = aperture.close();
        let undo = undone.and(closed.map_err(down(StopStep::Aperture))).err();
        if undo.is_none() {
            self.state = match started {
                Ok(_) => State::Running,
                Err(_) => State::Stopped,
            };
        }
        match (started, undo) {
            (Err(error), undo) => Err(StartError { undo, ..error }),
            (Ok(_), Some(failure)) => Err(StartError {
                step: StartStep::Aperture,
                error: failure.error,
                undo,
            }),
            (Ok(resources), None) => Ok(resources),
        }
    }

    #[inline(never)]
    fn start_in<M: MmioAccess, L: PraminLock>(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
        bar1: &mut impl Bar1,
        bus: &mut impl BusMaster,
    ) -> Result<RuntimeResources, StartError> {
        self.cycle
            .load(aperture, clock, bus)
            .map_err(at(StartStep::SignedBoot))?;
        let mut loader = Sec2Loader::default();
        let started = self.graphics.start(aperture, clock, bar1, &mut loader);
        self.sec2_failure = loader.failure;
        started.map_err(at(StartStep::Graphics))?;
        self.graphics
            .detach_scratch(aperture.io(), clock)
            .map_err(at(StartStep::DetachScratch))?;
        self.graphics
            .resources(self.cycle.vram_limit())
            .map_err(at(StartStep::Graphics))
    }

    /// Undoes [`Self::start`]: afterwards VRAM, the flush page register, bus mastering and
    /// `NV_PMC_ENABLE` are as [`Self::prepare`] found them. The runtime must have stopped all
    /// channels and DMA before. Does nothing on a value that is not running.
    #[inline(never)]
    pub fn stop<M: MmioAccess, L: PraminLock, C: Clock, V: Bar1, D: BusMaster>(
        &mut self,
        hardware: &mut Hardware<'_, M, L, C, V, D>,
    ) -> Result<(), StopError> {
        match self.state {
            State::Running => (),
            State::Prepared | State::Stopped => {
                self.state = State::Stopped;
                return Ok(());
            }
            State::Quarantined => return Err(down(StopStep::Quarantined)(Error::Busy)),
        }
        self.state = State::Quarantined;
        let mut aperture =
            Aperture::open(hardware.io, hardware.lock).map_err(down(StopStep::Aperture))?;
        let stopped = self.stop_in(&mut aperture, hardware.clock, hardware.bus);
        let closed = aperture.close().map_err(down(StopStep::Aperture));
        stopped.and(closed)?;
        self.state = State::Stopped;
        Ok(())
    }

    /// The teardown order matters: the channel leaves the hardware first, then GR and FIFO stay
    /// in reset while the memory they used is put back.
    #[inline(never)]
    fn stop_in<M: MmioAccess, L: PraminLock>(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
        bus: &mut impl BusMaster,
    ) -> Result<(), StopError> {
        self.graphics
            .detach_scratch(aperture.io(), clock)
            .map_err(down(StopStep::DetachScratch))?;
        self.graphics
            .hold_in_reset(aperture.io())
            .map_err(down(StopStep::HoldInReset))?;
        let graphics = if self.graphics.changed_pmc_enable() {
            GraphicsTeardown::HeldInReset
        } else {
            GraphicsTeardown::NeverReset
        };
        self.cycle
            .restore(aperture, clock, bus, graphics)
            .map_err(down(StopStep::SignedBoot))
    }

    /// Whether a teardown failed; see the module documentation.
    pub fn is_quarantined(&self) -> bool {
        self.state == State::Quarantined
    }

    /// VRAM from here to the end is reserved while this value is running or quarantined.
    pub fn vram_limit(&self) -> u64 {
        self.cycle.vram_limit()
    }

    /// Host copy of the golden context image, while running.
    pub fn golden_image(&self) -> Option<&[u8]> {
        self.graphics
            .golden_image()
            .filter(|_| self.state == State::Running)
    }

    /// Where the signed boot or its undo is, or stopped.
    pub fn acr_stage(&self) -> AcrStage {
        self.cycle.stage()
    }

    /// Where the graphics start is, or stopped.
    pub fn graphics_stage(&self) -> Stage {
        self.graphics.stage()
    }

    /// Why SEC2 did not load the graphics falcons, if that failed.
    pub fn sec2_failure(&self) -> Option<Sec2Failure> {
        self.sec2_failure
    }
}
