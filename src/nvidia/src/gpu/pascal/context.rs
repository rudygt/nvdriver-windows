//! From loaded graphics falcons to a verified golden context: starts FECS and GPCCS, asks FECS
//! for the context sizes, binds the scratch context, initializes and saves it, then proves a
//! clone of the saved image by running one compute-class DMA with it. Also the graphics half of
//! the teardown.
//!
//! Linux: `src/nvidia/kernel/gp107_firmware.rs` at aaeb3499 (nvdriver, MIT):
//! `start_graphics_falcons`, `verify_context_sizes`, `context_method`, `reset_context_switch`,
//! `verify_context_transfer`, `verify_context_reuse`, `submit_context_probe`, `start_graphics`,
//! `ActiveAcrCycle::{detach_scratch,resources}`, `Gp107RuntimeResources` and the GR/FIFO steps of
//! `restore_acr_transaction` and `ActiveAcrCycle::restore`; and `gr_golden.rs`
//! `fecs_boot_intr_ack_writes`. Register order, values and delays are unchanged, including the
//! reads Linux made only to log them; `gr_vectors.rs` holds the traces (`[V]`). Linux ran this
//! sequence on a GTX 1080 (`[H]` there); this port has not run on hardware.
//!
//! aaeb3499 differs from c47cf337 on this path in one register write: the acknowledge of the
//! FECS boot interrupt ends by turning GR FIFO access back on ([`GR_FIFO`]). Linux records that
//! GP104 raises that interrupt and that golden init stalls without the write.
//!
//! # Order of use
//!
//! 1. [`GraphicsEngine::new`] allocates the host buffers; no hardware access.
//! 2. ACR: the flush page is programmed, WPR is set up and SEC2 has halted successfully.
//! 3. [`GraphicsEngine::start`] with an exclusive [`Aperture`] and a [`FalconLoader`].
//! 4. [`GraphicsEngine::detach_scratch`]: BAR1 and the FIFO are free again. The context image and
//!    global buffers stay in VRAM; [`GraphicsEngine::resources`] describes them.
//! 5. Teardown, also after a failed `start`: `detach_scratch` (does nothing if already done),
//!    PMU stop when there is one, [`GraphicsEngine::hold_in_reset`], the ACR unload and the
//!    restore of the VRAM reservation, the flush page restore, then [`restore_pmc_enable`].
//!
//! Between `hold_in_reset` and `restore_pmc_enable` GR and FIFO stay in reset, so nothing can
//! reach the reservation while its contents are put back. If a teardown step fails the GPU may
//! still reference the reservation and the flush page: keep both allocated.
#![forbid(unsafe_code)]

use super::channel::{
    instance_word, Bar1, ScratchChannel, CONTEXT_LIMIT, CONTEXT_PREFIX, GOLDEN_BUFFER_OFFSET,
    GPFIFO_BYTES, STAGING_BYTES,
};
use super::falcon::{engine_pmc_mask, masked_write, start_falcon, FECS, GPCCS, PMC_ENABLE};
use super::gr::{GrInit, GR_FIFO, GR_FIFO_ACCESS_ENABLED};
use super::gr_buffers::{Chip, BUNDLE_BYTES, PAGEPOOL_BYTES};
use super::gr_topology::{GrFloorsweeping, Topology};
use super::instance::{apply_gp102_bif_quirk, wait_register, GRAPHICS_VA, PAGE, POLL_TIMEOUT_US};
use super::pramin::{check_image, read_snapshot, write_image, Aperture, PraminLock};
use super::sec2_queue::{start_and_bootstrap, QueueError, Sec2Failure};
use super::sm_order::PesMasks;
use super::{Error, YIELD_US};
use crate::gpu::MmioAccess;
use crate::platform::{AllocError, Clock, HostBuffer};

const PMC_ENABLE_FIFO: u32 = 1 << 8;
const FECS_METHOD_DATA: u32 = FECS + 0x500;
const FECS_METHOD_PUSH: u32 = FECS + 0x504;
const FECS_MAILBOX0: u32 = FECS + 0x800;
/// `NV_PGRAPH` FECS current context.
const FECS_CURRENT_CONTEXT: u32 = FECS + 0xb00;
const FECS_HOST_INTERRUPT_ENABLE: u32 = FECS + 0xc24;
const FECS_METHOD_BIND: u32 = 0x03;
const FECS_METHOD_GOLDEN_SAVE: u32 = 0x09;
/// Flushes PRAMIN/BAR writes to VRAM (`NV_UFLUSH_FB_FLUSH`).
const FB_FLUSH: u32 = 0x7_0000;

/// Largest context image: it and its page-aligned clone share [`CONTEXT_LIMIT`].
pub const MAX_CONTEXT_BYTES: usize = CONTEXT_LIMIT / 2;
const _: () = assert!(MAX_CONTEXT_BYTES >= STAGING_BYTES);

/// How long the compute probe may take.
pub const PROBE_TIMEOUT_US: u64 = 750_000;

/// Header fields of a context image clone that keeps the golden global buffer addresses, as
/// `(byte offset, value)` (Nouveau `gf100_gr_chan_bind`).
pub const CLONED_CONTEXT_HEADER: [(usize, u32); 9] = [
    (0x10, 0),
    (0x14, 0),
    (0x18, 0),
    (0x1c, 1),
    (0x20, 0),
    (0x28, 0),
    (0x2c, 0),
    (0xf4, 0),
    (0xf8, 0),
];

/// Loads FECS and GPCCS from WPR.
///
/// This is where a PMU session goes. Without one, [`Sec2Loader`] asks the ACR firmware on SEC2.
/// With one, Linux instead starts the PMU after the ACR, before [`GraphicsEngine::start`], and
/// has it load the falcons here (`pmu::Session::start_graphics`).
pub trait FalconLoader<M: MmioAccess, L: PraminLock> {
    fn load(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
    ) -> Result<(), Error>;
}

/// [`FalconLoader`] over the SEC2 command queue, at boot clocks.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sec2Loader {
    /// Why the last [`FalconLoader::load`] failed.
    pub failure: Option<Sec2Failure>,
}

impl<M: MmioAccess, L: PraminLock> FalconLoader<M, L> for Sec2Loader {
    fn load(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
    ) -> Result<(), Error> {
        self.failure = start_and_bootstrap(aperture.io(), clock).err();
        match self.failure {
            None => Ok(()),
            Some(failure) if failure.error == QueueError::Timeout => Err(Error::Timeout),
            Some(_) => Err(Error::Io),
        }
    }
}

/// Context image sizes FECS reports, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextSizes {
    /// Main context image (FECS method `0x10`).
    pub main: u32,
    /// ZCULL image (method `0x16`).
    pub zcull: u32,
    /// Performance-monitor image (method `0x25`).
    pub pm: u32,
}

/// Starts GPCCS and FECS, waits up to 2 s for FECS to report ready, and reads the context sizes.
#[inline(never)]
pub fn start_graphics_falcons(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
) -> Result<ContextSizes, Error> {
    io.write32(FECS_MAILBOX0, 0);
    io.write32(GPCCS + 0x10c, 0);
    io.write32(FECS + 0x10c, 0);
    start_falcon(io, GPCCS);
    start_falcon(io, FECS);
    let start = clock.now_us();
    while clock.now_us().wrapping_sub(start) < POLL_TIMEOUT_US {
        if io.read32(FECS_MAILBOX0) & 1 != 0 {
            return context_sizes(io, clock);
        }
        clock.sleep_us(YIELD_US);
    }
    for register in [FECS_MAILBOX0, FECS + 0x100, GPCCS + 0x100] {
        let _ = io.read32(register);
    }
    Err(Error::Timeout)
}

/// Acknowledges the host interrupt FECS may raise while booting, sets its watchdog and asks for
/// the three context sizes.
#[inline(never)]
fn context_sizes(io: &mut impl MmioAccess, clock: &mut impl Clock) -> Result<ContextSizes, Error> {
    let pending = io.read32(FECS + 0xc18);
    if pending != 0 {
        let _ = io.read32(FECS + 0x818);
        for (register, value) in [
            (FECS + 0xc20, pending),
            (FECS + 0x858, u32::MAX),
            (0x40_0100, 0x0008_0000),
            (GR_FIFO, GR_FIFO_ACCESS_ENABLED),
        ] {
            io.write32(register, value);
        }
        let _ = io.read32(GR_FIFO);
    }
    io.write32(FECS_MAILBOX0, 0);
    io.write32(FECS_METHOD_DATA, 0x7fff_ffff);
    io.write32(FECS_METHOD_PUSH, 0x21);
    Ok(ContextSizes {
        main: context_size(io, clock, 0x10)?,
        zcull: context_size(io, clock, 0x16)?,
        pm: context_size(io, clock, 0x25)?,
    })
}

fn context_size(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    method: u32,
) -> Result<u32, Error> {
    io.write32(FECS_MAILBOX0, 0);
    io.write32(FECS_METHOD_DATA, 0);
    io.write32(FECS_METHOD_PUSH, method);
    let start = clock.now_us();
    loop {
        let reply = io.read32(FECS_MAILBOX0);
        if reply != 0 {
            return Ok(reply);
        }
        if clock.now_us().wrapping_sub(start) >= POLL_TIMEOUT_US {
            return Err(Error::Timeout);
        }
        clock.sleep_us(YIELD_US);
    }
}

/// Submits a FECS context method and waits up to 2 s for its `done` or `failed` mailbox bits.
fn context_method(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    method: u32,
    instance: u32,
    done: u32,
    failed: u32,
) -> Result<(), Error> {
    masked_write(io, FECS_MAILBOX0, done | failed, 0);
    io.write32(FECS_METHOD_DATA, instance);
    io.write32(FECS_METHOD_PUSH, method);
    let start = clock.now_us();
    loop {
        let reply = io.read32(FECS_MAILBOX0);
        if reply & failed != 0 {
            return Err(Error::Io);
        }
        if reply & done != 0 {
            return Ok(());
        }
        if clock.now_us().wrapping_sub(start) >= POLL_TIMEOUT_US {
            return Err(Error::Timeout);
        }
        clock.sleep_us(YIELD_US);
    }
}

/// Resets the FECS context-switch logic with the GR front end powered up, then returns the front
/// end to automatic power control.
#[inline(never)]
pub fn reset_context_switch(io: &mut impl MmioAccess, clock: &mut impl Clock) -> Result<(), Error> {
    const FRONT_END_POWER: u32 = 0x40_4170;
    io.write32(FRONT_END_POWER, 0x12);
    let reset = pulse_context_reset(io, clock, FRONT_END_POWER);
    io.write32(FRONT_END_POWER, 0x10);
    let automatic = wait_register(io, clock, FRONT_END_POWER, |value| value & 0x10 == 0);
    reset.and(automatic)
}

fn pulse_context_reset(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    power: u32,
) -> Result<(), Error> {
    const CONTEXT_RESET: u32 = FECS + 0x614;
    wait_register(io, clock, power, |value| value & 0x10 == 0)?;
    io.write32(CONTEXT_RESET, 0x70);
    clock.sleep_us(10);
    masked_write(io, CONTEXT_RESET, 0x700, 0x700);
    clock.sleep_us(10);
    if io.read32(CONTEXT_RESET) & 0x770 != 0x770 {
        return Err(Error::Io);
    }
    Ok(())
}

fn flush_framebuffer(io: &mut impl MmioAccess, clock: &mut impl Clock) -> Result<(), Error> {
    io.write32(FB_FLUSH, 1);
    wait_register(io, clock, FB_FLUSH, |value| value & 2 == 0)
}

/// Binds the scratch context, initializes it and has FECS save it as the golden image, which
/// must then hold at least one non-zero word.
#[inline(never)]
fn save_golden_context<M: MmioAccess, L: PraminLock>(
    aperture: &mut Aperture<'_, M, L>,
    clock: &mut impl Clock,
    channel: &ScratchChannel,
    main_bytes: usize,
    init: &GrInit<'_>,
) -> Result<(), Error> {
    if !(0x1000..=CONTEXT_LIMIT).contains(&main_bytes) || main_bytes & 3 != 0 {
        return Err(Error::Invalid);
    }
    let io = aperture.io();
    flush_framebuffer(io, clock)?;
    reset_context_switch(io, clock)?;
    io.write32(0x40_802c, 1);
    let _ = io.read32(FECS_HOST_INTERRUPT_ENABLE);
    let instance = instance_word(channel.instance());
    context_method(io, clock, FECS_METHOD_BIND, instance, 0x10, 0x20)?;
    aperture.write(channel.data() + 0x1c, 1)?;
    if aperture.read(channel.data() + 0x1c)? != 1 {
        return Err(Error::Io);
    }
    let io = aperture.io();
    init.initialize_context(io, clock, GRAPHICS_VA + GOLDEN_BUFFER_OFFSET as u64)?;
    context_method(io, clock, FECS_METHOD_GOLDEN_SAVE, instance, 1, 2)?;
    masked_write(io, FECS_CURRENT_CONTEXT, 0x8000_0000, 0);

    let image = channel.data() + CONTEXT_PREFIX as u64;
    let mut changed = false;
    for offset in (0..main_bytes).step_by(4) {
        changed |= aperture.read(image + offset as u64)? != 0;
    }
    if !changed {
        return Err(Error::Io);
    }
    Ok(())
}

/// Runs a real GR operation on a private copy of the golden image: a second instance block with
/// the same address space, a clone of the image, and one inline-to-memory line of the compute
/// class. The golden image must be unchanged afterwards; it is returned in `golden`.
#[inline(never)]
fn verify_context_reuse<M: MmioAccess, L: PraminLock>(
    aperture: &mut Aperture<'_, M, L>,
    clock: &mut impl Clock,
    bar1: &mut impl Bar1,
    channel: &ScratchChannel,
    main_bytes: usize,
    golden: &mut [u8],
    work: &mut [u8],
) -> Result<(), Error> {
    const REUSE_INSTANCE_OFFSET: u64 = 0x2_0000;
    const PUSH_OFFSET: u64 = 0x4_0000;
    const OUTPUT_OFFSET: u64 = 0x4_1000;
    const MARKER: u32 = 0x51c0_da42;
    let data = channel.data();
    let image = data + CONTEXT_PREFIX as u64;
    let clone_offset = CONTEXT_PREFIX as u64 + (main_bytes as u64).next_multiple_of(PAGE);
    let ring_offset = (GOLDEN_BUFFER_OFFSET - GPFIFO_BYTES) as u64;
    if clone_offset + main_bytes as u64 > ring_offset {
        return Err(Error::Invalid);
    }
    let golden = golden.get_mut(..main_bytes).ok_or(Error::Invalid)?;

    channel.preempt_and_detach(aperture.io(), clock)?;
    read_snapshot(aperture, image, golden)?;
    let clone = work.get_mut(..main_bytes).ok_or(Error::Invalid)?;
    read_snapshot(aperture, image, clone)?;
    for (field, value) in CLONED_CONTEXT_HEADER {
        if let Some(slot) = clone.get_mut(field..field + 4) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
    }
    write_image(aperture, data + clone_offset, clone)?;
    check_image(aperture, data + clone_offset, clone)?;

    let instance = data + REUSE_INSTANCE_OFFSET;
    let ramin = work.get_mut(..PAGE as usize).ok_or(Error::Invalid)?;
    read_snapshot(aperture, channel.instance(), ramin)?;
    let context = (GRAPHICS_VA + clone_offset) | 4;
    ramin[0x210..0x218].copy_from_slice(&context.to_le_bytes());
    write_image(aperture, instance, ramin)?;
    check_image(aperture, instance, ramin)?;
    let [id, pointer] = channel.runlist_entry(instance)?;
    let entry = channel.runlist_address() + 8;
    aperture.write(entry, id)?;
    aperture.write(entry + 4, pointer)?;
    if aperture.read(entry)? != id || aperture.read(entry + 4)? != pointer {
        return Err(Error::Io);
    }

    let output = data + OUTPUT_OFFSET;
    if aperture.read(output)? != 0 {
        return Err(Error::Io);
    }
    // Compute class C1C0 on subchannel 1: set the object, set up a one-line pitched transfer of
    // four bytes, launch it with inline data, then wait for idle.
    let push = [
        0x2001_2000,
        0xc1c0,
        0x2001_2040,
        0,
        0x2005_2060,
        4,
        1,
        0,
        (GRAPHICS_VA + OUTPUT_OFFSET) as u32,
        4,
        0x2002_206c,
        0x11,
        MARKER,
        0x2001_2044,
        0,
    ];
    for (address, word) in (data + PUSH_OFFSET..).step_by(4).zip(push) {
        aperture.write(address, word)?;
    }
    let ring = data + ring_offset;
    aperture.write(ring, (GRAPHICS_VA + PUSH_OFFSET) as u32)?;
    aperture.write(ring + 4, (push.len() as u32) << 10)?;
    flush_framebuffer(aperture.io(), clock)?;
    channel.publish(aperture.io(), clock, instance)?;

    let page = channel.userd_bar_va() + (channel.userd_offset() & !(PAGE - 1));
    bar1.map(page, PAGE)?;
    let ran = submit_context_probe(aperture, clock, bar1, channel, instance, (output, MARKER));
    bar1.unmap();
    ran?;
    check_image(aperture, image, golden)
}

/// Rings the channel through its USERD (mapped in `bar1`) and waits for `(address, marker)` in
/// VRAM and for the channel to consume the entry, with no GR, BAR1-fault or FIFO-fault interrupt.
/// FECS must then have the context of `instance` loaded.
#[inline(never)]
fn submit_context_probe<M: MmioAccess, L: PraminLock>(
    aperture: &mut Aperture<'_, M, L>,
    clock: &mut impl Clock,
    bar1: &mut impl Bar1,
    channel: &ScratchChannel,
    instance: u64,
    (output, marker): (u64, u32),
) -> Result<(), Error> {
    let get = channel.userd_offset() % PAGE + 0x88;
    let put = channel.userd_offset() % PAGE + 0x8c;
    if bar1.read32(get)? != 0 || bar1.read32(put)? != 0 {
        return Err(Error::Io);
    }
    bar1.write32(put, 1)?;
    let start = clock.now_us();
    loop {
        let io = aperture.io();
        if io.read32(0x40_0100) != 0 || io.read32(0x25a0) != 0 || io.read32(0x259c) != 0 {
            return Err(Error::Io);
        }
        if aperture.read(output)? == marker && bar1.read32(get)? == 1 {
            break;
        }
        if clock.now_us().wrapping_sub(start) >= PROBE_TIMEOUT_US {
            return Err(Error::Timeout);
        }
        clock.sleep_us(YIELD_US);
    }
    if aperture.io().read32(FECS_CURRENT_CONTEXT) != instance_word(instance) {
        return Err(Error::Io);
    }
    Ok(())
}

/// The step a [`GraphicsEngine`] is in, or failed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// Nothing done.
    New,
    /// Choosing a channel; nothing written yet.
    Locate,
    /// Pulsing the GR and FIFO resets.
    Reset,
    /// Writing the scratch reservation through PRAMIN.
    StageMemory,
    /// MMU fault buffers and TLB invalidate.
    ConfigureMmu,
    /// BAR1 binds and their marker checks.
    BindBar1,
    /// First runlist submission.
    Publish,
    /// GR non-context setup.
    Initialize,
    /// Loading FECS and GPCCS (see [`Sec2Loader::failure`]).
    LoadFalcons,
    /// FECS ready and context sizes.
    StartFalcons,
    /// Context bind, context setup and golden save.
    GoldenSave,
    /// The compute probe on a clone of the golden image.
    ContextProbe,
    /// The golden context is verified.
    Ready,
}

/// GPU allocations the running driver borrows from the bring-up reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeResources {
    /// VRAM the runtime may allocate ends here (the start of the ACR/GR reservation).
    pub vram_limit: u64,
    /// VRAM address and size of the golden context image.
    pub template: u64,
    pub template_bytes: u64,
    globals: u64,
    global_bytes: u64,
    pub graphics_runlist: u32,
    pub floorsweeping: GrFloorsweeping,
    pub pes_masks: PesMasks,
}

impl RuntimeResources {
    /// The bundle, page pool and attribute buffers as `(virtual address, VRAM address, bytes)`.
    /// Every context made from the golden image must map them at these virtual addresses.
    pub fn global_mappings(&self) -> [(u64, u64, u64); 3] {
        let va = GRAPHICS_VA + GOLDEN_BUFFER_OFFSET as u64;
        let bundle = u64::from(BUNDLE_BYTES);
        let pagepool = u64::from(PAGEPOOL_BYTES);
        [
            (va, self.globals, bundle),
            (va + bundle, self.globals + bundle, pagepool),
            (
                va + bundle + pagepool,
                self.globals + bundle + pagepool,
                self.global_bytes - bundle - pagepool,
            ),
        ]
    }
}

/// GR bring-up and teardown state. See the module documentation for the order of use.
#[cfg_attr(test, derive(Clone))]
pub struct GraphicsEngine<'t, H: HostBuffer> {
    init: GrInit<'t>,
    scratch: u64,
    golden: H,
    work: H,
    stage: Stage,
    pmc_mask: Option<u32>,
    channel: Option<ScratchChannel>,
    detached: bool,
    topology: Option<Topology>,
    sizes: ContextSizes,
}

impl<'t, H: HostBuffer> GraphicsEngine<'t, H> {
    /// Allocates two host buffers of [`MAX_CONTEXT_BYTES`]. `scratch` is the VRAM address of
    /// [`super::channel::SCRATCH_BYTES`] the bring-up owns until teardown is complete.
    pub fn new(init: GrInit<'t>, scratch: u64) -> Result<Self, AllocError> {
        Ok(Self {
            init,
            scratch,
            golden: H::zeroed(MAX_CONTEXT_BYTES)?,
            work: H::zeroed(MAX_CONTEXT_BYTES)?,
            stage: Stage::New,
            pmc_mask: None,
            channel: None,
            detached: false,
            topology: None,
            sizes: ContextSizes::default(),
        })
    }

    /// Where [`Self::start`] is, or where it failed.
    pub fn stage(&self) -> Stage {
        self.stage
    }

    /// The scratch channel, once its memory is staged.
    pub fn channel(&self) -> Option<&ScratchChannel> {
        self.channel.as_ref()
    }

    pub fn topology(&self) -> Option<&Topology> {
        self.topology.as_ref()
    }

    pub fn context_sizes(&self) -> ContextSizes {
        self.sizes
    }

    /// Resets GR and FIFO and brings GR up to a verified golden context. Runs once. After an
    /// error run the teardown.
    #[inline(never)]
    pub fn start<M: MmioAccess, L: PraminLock>(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
        bar1: &mut impl Bar1,
        loader: &mut impl FalconLoader<M, L>,
    ) -> Result<(), Error> {
        if self.stage != Stage::New {
            return Err(Error::Busy);
        }
        self.start_channel(aperture, clock, bar1)?;
        self.start_context(aperture, clock, bar1, loader)
    }

    /// The first half of [`Self::start`]: channel, engine resets and the scratch memory.
    #[inline(never)]
    pub(super) fn start_channel<M: MmioAccess, L: PraminLock>(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
        bar1: &mut impl Bar1,
    ) -> Result<(), Error> {
        self.stage = Stage::Locate;
        let channel = ScratchChannel::locate(aperture.io(), bar1, self.scratch)?;
        self.reset(aperture.io(), clock)?;
        self.stage = Stage::StageMemory;
        channel.stage(aperture, self.work.as_bytes_mut())?;
        self.channel = Some(channel);
        Ok(())
    }

    /// The second half of [`Self::start`]: from the staged channel to the verified context.
    #[inline(never)]
    pub(super) fn start_context<M: MmioAccess, L: PraminLock>(
        &mut self,
        aperture: &mut Aperture<'_, M, L>,
        clock: &mut impl Clock,
        bar1: &mut impl Bar1,
        loader: &mut impl FalconLoader<M, L>,
    ) -> Result<(), Error> {
        let channel = self.channel.ok_or(Error::Io)?;
        self.stage = Stage::ConfigureMmu;
        channel.configure_mmu(aperture.io(), clock)?;
        self.stage = Stage::BindBar1;
        channel.bind_userd_bar(aperture, clock, bar1)?;
        apply_gp102_bif_quirk(aperture.io(), self.init.chip() == Chip::Gp102);
        self.stage = Stage::Publish;
        channel.publish(aperture.io(), clock, channel.instance())?;
        self.stage = Stage::Initialize;
        self.topology = Some(self.init.initialize(aperture.io(), clock)?);

        self.stage = Stage::LoadFalcons;
        loader.load(aperture, clock)?;
        self.stage = Stage::StartFalcons;
        self.sizes = start_graphics_falcons(aperture.io(), clock)?;

        self.stage = Stage::GoldenSave;
        let main_bytes = self.sizes.main as usize;
        save_golden_context(aperture, clock, &channel, main_bytes, &self.init)?;
        self.stage = Stage::ContextProbe;
        verify_context_reuse(
            aperture,
            clock,
            bar1,
            &channel,
            main_bytes,
            self.golden.as_bytes_mut(),
            self.work.as_bytes_mut(),
        )?;
        self.stage = Stage::Ready;
        Ok(())
    }

    /// Pulses the GR and FIFO resets, then enables every engine in `PMC_ENABLE`, as NVIDIA's
    /// Pascal bring-up does before it publishes runlists.
    fn reset(&mut self, io: &mut impl MmioAccess, clock: &mut impl Clock) -> Result<(), Error> {
        let mask = engine_pmc_mask(io, 0)? | PMC_ENABLE_FIFO;
        self.stage = Stage::Reset;
        self.pmc_mask = Some(mask);
        for value in [0, mask] {
            masked_write(io, PMC_ENABLE, mask, value);
            let _ = io.read32(PMC_ENABLE);
            clock.sleep_us(2);
        }
        io.write32(PMC_ENABLE, u32::MAX);
        let _ = io.read32(PMC_ENABLE);
        Ok(())
    }

    /// Takes the scratch channel off the hardware and gives BAR1 back. GR keeps the context and
    /// the global buffers. Succeeds without hardware access when there is nothing to detach.
    pub fn detach_scratch(
        &mut self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
    ) -> Result<(), Error> {
        if let (false, Some(channel)) = (self.detached, &self.channel) {
            channel.stop(io, clock)?;
            self.detached = true;
        }
        Ok(())
    }

    /// What the runtime takes over. [`Error::Io`] before the golden context is verified and the
    /// scratch channel is detached. `vram_limit` is the start of the whole reservation.
    pub fn resources(&self, vram_limit: u64) -> Result<RuntimeResources, Error> {
        let (Stage::Ready, true, Some(channel), Some(topology)) =
            (self.stage, self.detached, &self.channel, &self.topology)
        else {
            return Err(Error::Io);
        };
        Ok(RuntimeResources {
            vram_limit,
            template: channel.data() + CONTEXT_PREFIX as u64,
            template_bytes: u64::from(self.sizes.main),
            globals: channel.data() + GOLDEN_BUFFER_OFFSET as u64,
            global_bytes: topology.global_bytes() as u64,
            graphics_runlist: channel.runlist(),
            floorsweeping: topology.floorsweeping(),
            pes_masks: topology.pes_masks(),
        })
    }

    /// Host copy of the verified golden context image.
    pub fn golden_image(&self) -> Option<&[u8]> {
        if self.stage != Stage::Ready {
            return None;
        }
        self.golden.as_bytes().get(..self.sizes.main as usize)
    }

    /// Teardown: puts GR and FIFO in reset, where they stay, and restores the MMU registers.
    /// Call it after [`Self::detach_scratch`] and before the ACR unload.
    pub fn hold_in_reset(&self, io: &mut impl MmioAccess) -> Result<(), Error> {
        if let Some(mask) = self.pmc_mask {
            masked_write(io, PMC_ENABLE, mask, 0);
            if io.read32(PMC_ENABLE) & mask != 0 {
                return Err(Error::Io);
            }
        }
        if let Some(channel) = &self.channel {
            channel.restore_mmu(io)?;
        }
        Ok(())
    }

    /// Whether [`Self::start`] changed `PMC_ENABLE`, so [`restore_pmc_enable`] is due.
    pub fn changed_pmc_enable(&self) -> bool {
        self.pmc_mask.is_some()
    }
}

/// Last teardown step, after VRAM and the flush page are restored: returns `PMC_ENABLE` to the
/// value read before the ACR and GR bring-up.
pub fn restore_pmc_enable(io: &mut impl MmioAccess, previous: u32) -> Result<(), Error> {
    io.write32(PMC_ENABLE, previous);
    if io.read32(PMC_ENABLE) != previous {
        return Err(Error::Io);
    }
    Ok(())
}
