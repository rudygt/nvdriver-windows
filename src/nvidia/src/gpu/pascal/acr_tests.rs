//! Runs [`super::acr`] and [`super::flush_page`] on the modelled device of `acr_fixture.rs` and
//! compares every register access, delay and DMA event with the Linux run in `acr_vectors.rs`.
extern crate std;

use super::acr::{
    avoid_protected, sec2_debug_device, wpr_bounds, AcrCycle, AcrInputs, AcrStage,
    GraphicsTeardown, PreparedAcr,
};
use super::acr_fixture::{
    bounds_cases, cycle_cases, digest, pair_records, shorten, Codes, Config, Device, Files,
    ReadFault, Rng, FB_BYTES, GRAPHICS_ENABLE, LOADED, NOT_RUN, PAIRS, SCRATCH_BYTES, SHADOW,
};
use super::acr_image::{AcrBootloader, AcrUcode};
use super::acr_image_tests::{acr_records, boot_records};
use super::acr_vectors as v;
use super::falcon::{masked_write, PMC_ENABLE};
use super::flush_page::{BusMaster, ContextFlushPage};
use super::pramin::{Aperture, PraminLock};
use super::wpr::{GraphicsFirmware, Sec2Firmware};
use super::Error;
use crate::gpu::MmioAccess;
use crate::platform::{AllocError, Clock, DmaPage, HostBuffer};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::vec;
use std::vec::Vec;

/// Shared handle to one modelled device; clones are its register, clock, lock and bus views.
#[derive(Clone)]
pub struct Gpu {
    device: Rc<RefCell<Device>>,
    locked: Rc<Cell<bool>>,
}

impl Gpu {
    pub fn new(config: &Config) -> Self {
        Self {
            device: Rc::new(RefCell::new(Device::new(config.clone()))),
            locked: Rc::default(),
        }
    }
    pub fn with<T>(&self, f: impl FnOnce(&mut Device) -> T) -> T {
        f(&mut self.device.borrow_mut())
    }
    /// Every use of the PRAMIN window needs the lock.
    fn check_lock(&self, offset: u32) {
        if offset == 0x1700 || (0x70_0000..0x71_0000).contains(&offset) {
            assert!(self.locked.get(), "PRAMIN used without its lock");
        }
    }
}

impl MmioAccess for Gpu {
    fn read32(&self, offset: u32) -> u32 {
        self.check_lock(offset);
        self.with(|d| d.read(offset))
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.check_lock(offset);
        self.with(|d| d.write(offset, value));
    }
}

impl Clock for Gpu {
    fn now_us(&mut self) -> u64 {
        self.with(|d| d.now_us)
    }
    fn sleep_us(&mut self, us: u32) {
        self.with(|d| d.delay(us));
    }
}

impl PraminLock for Gpu {
    fn acquire(&mut self) {
        assert!(!self.locked.replace(true));
    }
    fn release(&mut self) {
        assert!(self.locked.replace(false));
    }
}

pub(super) fn error(errno: i32) -> Error {
    [
        Error::Io,
        Error::NoMemory,
        Error::Busy,
        Error::NoDevice,
        Error::Invalid,
        Error::Timeout,
    ]
    .into_iter()
    .find(|e| e.errno() == errno)
    .unwrap()
}

impl BusMaster for Gpu {
    fn set_bus_master(&mut self, enabled: bool) -> Result<(), Error> {
        self.with(|d| d.bus_master(enabled)).map_err(error)
    }
    fn quiesce_dma(&mut self) -> Result<(), Error> {
        self.with(|d| d.quiesce()).map_err(error)
    }
}

/// The flush page; dropping it is the event `F`, as releasing it is on Linux.
pub(super) struct Page {
    gpu: Gpu,
    phys: u64,
    bytes: Vec<u8>,
}

impl Page {
    pub(super) fn allocate(gpu: &Gpu) -> Result<Self, Error> {
        let phys = gpu.with(|d| d.allocate_page()).map_err(error)?;
        Ok(Self {
            gpu: gpu.clone(),
            phys,
            bytes: vec![0xaa; 0x1000],
        })
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        self.gpu.with(|d| d.event(b'F'));
    }
}

impl DmaPage for Page {
    fn phys(&self) -> u64 {
        self.phys
    }
    fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

std::thread_local! {
    /// Host allocations until one fails.
    static ALLOCATIONS_LEFT: Cell<usize> = const { Cell::new(usize::MAX) };
}

pub(super) struct Buffer(Vec<u8>);

impl HostBuffer for Buffer {
    fn zeroed(bytes: usize) -> Result<Self, AllocError> {
        let left = ALLOCATIONS_LEFT.get();
        if left == 0 {
            return Err(AllocError);
        }
        ALLOCATIONS_LEFT.set(left - 1);
        Ok(Self(vec![0; bytes]))
    }
    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

type Cycle = AcrCycle<Buffer, Page>;

fn graphics(files: &[Vec<u8>; 4]) -> GraphicsFirmware<'_> {
    let [bootloader, instructions, data, signature] = files;
    GraphicsFirmware {
        bootloader,
        instructions,
        data,
        signature,
    }
}

pub(super) fn inputs(files: &Files) -> AcrInputs<'_> {
    let [descriptor, image, signature] = &files.sec2;
    AcrInputs {
        fecs: graphics(&files.fecs),
        gpccs: graphics(&files.gpccs),
        sec2: Sec2Firmware {
            descriptor,
            image,
            signature,
        },
        load: AcrUcode::File(&files.load),
        load_bootloader: AcrBootloader::File(&files.load_bootloader),
        unload: AcrUcode::File(&files.unload),
        unload_bootloader: AcrBootloader::File(&files.unload_bootloader),
    }
}

fn errno(result: Result<(), Error>) -> i32 {
    result.map_or_else(Error::errno, |()| 0)
}

/// Firmware composition, `prepare` and the aperture close after a failed `prepare`.
fn prepare(
    gpu: &Gpu,
    files: &Files,
    aperture: &mut Aperture<'_, Gpu, Gpu>,
) -> Result<Cycle, Error> {
    let config = gpu.with(|d| d.config.clone());
    let firmware = PreparedAcr::new(&inputs(files), config.shadow, config.debug)?;
    AcrCycle::prepare(firmware, aperture, config.fb_bytes, SCRATCH_BYTES, || {
        Page::allocate(gpu)
    })
}

/// The teardown of a started cycle in a new aperture (Linux `stop`).
fn stop(gpu: &Gpu, cycle: &mut Cycle, graphics_started: bool) -> Result<(), Error> {
    let (mut io, mut lock) = (gpu.clone(), gpu.clone());
    let mut aperture = Aperture::open(&mut io, &mut lock)?;
    let restored = stop_in(gpu, cycle, &mut aperture, graphics_started);
    aperture.close().and(restored)
}

fn stop_in(
    gpu: &Gpu,
    cycle: &mut Cycle,
    aperture: &mut Aperture<'_, Gpu, Gpu>,
    graphics_started: bool,
) -> Result<(), Error> {
    let mut graphics = GraphicsTeardown::NeverReset;
    if graphics_started {
        // Step 2 of the documented teardown.
        masked_write(aperture.io(), PMC_ENABLE, GRAPHICS_ENABLE, 0);
        if aperture.io().read32(PMC_ENABLE) & GRAPHICS_ENABLE != 0 {
            return Err(Error::Io);
        }
        graphics = GraphicsTeardown::HeldInReset;
    }
    cycle.restore(aperture, &mut gpu.clone(), &mut gpu.clone(), graphics)
}

/// The calls an integrator makes, in the order of Linux `run_runtime_inner` and `stop`. Returns
/// the stage the cycle ended in.
fn run(gpu: &Gpu, files: &Files) -> (Codes, Option<AcrStage>) {
    run_with(gpu, &inputs(files))
}

fn run_with(gpu: &Gpu, inputs: &AcrInputs<'_>) -> (Codes, Option<AcrStage>) {
    let config = gpu.with(|d| d.config.clone());
    let mut codes = Codes {
        prepare: NOT_RUN,
        load: NOT_RUN,
        restore: NOT_RUN,
    };
    // Linux composes the images before it opens the aperture.
    let firmware = match PreparedAcr::<Buffer>::new(inputs, config.shadow, config.debug) {
        Ok(firmware) => firmware,
        Err(error) => {
            codes.prepare = error.errno();
            return (codes, None);
        }
    };
    let (mut io, mut lock) = (gpu.clone(), gpu.clone());
    let (mut clock, mut bus) = (gpu.clone(), gpu.clone());
    let mut aperture = match Aperture::open(&mut io, &mut lock) {
        Ok(aperture) => aperture,
        Err(error) => {
            codes.prepare = error.errno();
            return (codes, None);
        }
    };
    let page = || Page::allocate(gpu);
    let prepared: Result<Cycle, Error> = AcrCycle::prepare(
        firmware,
        &mut aperture,
        config.fb_bytes,
        SCRATCH_BYTES,
        page,
    );
    let mut cycle = match prepared {
        Ok(cycle) => cycle,
        Err(error) => {
            codes.prepare = errno(aperture.close().and(Err(error)));
            return (codes, None);
        }
    };
    codes.prepare = 0;
    if let Err(error) = cycle.load(&mut aperture, &mut clock, &mut bus) {
        codes.load = error.errno();
        let graphics = GraphicsTeardown::NeverReset;
        let restored = cycle.restore(&mut aperture, &mut clock, &mut bus, graphics);
        codes.restore = errno(aperture.close().and(restored));
        return (codes, Some(cycle.stage()));
    }
    codes.load = errno(aperture.close());
    if codes.load != 0 {
        return (codes, Some(cycle.stage()));
    }
    codes.restore = errno(stop(gpu, &mut cycle, config.graphics));
    (codes, Some(cycle.stage()))
}

fn outcome(config: &Config, files: &Files) -> v::Outcome {
    let gpu = Gpu::new(config);
    let codes = run(&gpu, files).0;
    let (events, hash) = gpu.with(|d| digest(&d.trace));
    ((codes.prepare, codes.load, codes.restore), events, hash)
}

#[test]
fn cycle_cases_match_linux() {
    let cases = cycle_cases();
    assert_eq!(cases.len(), v::CYCLE.len());
    for ((name, config), linux) in cases.into_iter().zip(v::CYCLE) {
        assert_eq!(name, linux.0);
        let files = Files::of(config.pair);
        assert_eq!(outcome(&config, &files), linux.1, "{name}");
    }
}

#[test]
fn normal_cycle_matches_linux_event_by_event() {
    let gpu = Gpu::new(&Config::new());
    let (codes, stage) = run(&gpu, &Files::new());
    assert_eq!((codes.prepare, codes.load, codes.restore), (0, 0, 0));
    assert_eq!(stage, Some(AcrStage::Restored));
    let trace = gpu.with(|d| shorten(&d.trace));
    for (index, (actual, linux)) in trace.iter().zip(v::CYCLE_TRACE).enumerate() {
        assert_eq!(
            actual, linux,
            "line {index}: got {actual:x?}, Linux {linux:x?}"
        );
    }
    assert_eq!(trace.len(), v::CYCLE_TRACE.len());
}

/// Linux never ran its own records form for the unload image or together with this WPR image.
/// Here the whole cycle differs from the one with files, which matches Linux, only in the two
/// known ways: the read mask of the region descriptor and two zero words behind each boot
/// descriptor.
#[test]
fn r580_records_differ_from_files_only_in_the_descriptors() {
    for pair in 0..PAIRS.len() {
        let mut config = Config::new();
        config.pair = Some(pair);
        let files = Files::of(config.pair);
        let [load, unload] = pair_records(pair);
        let mut inputs = inputs(&files);
        let (by_file, by_records) = (Gpu::new(&config), Gpu::new(&config));
        let (codes, stage) = run_with(&by_file, &inputs);
        assert_eq!((codes.prepare, codes.load, codes.restore), (0, 0, 0));
        assert_eq!(stage, Some(AcrStage::Restored));
        inputs.load = AcrUcode::Records(acr_records(&load));
        inputs.load_bootloader = boot_records(&files.load_bootloader);
        inputs.unload = AcrUcode::Records(acr_records(&unload));
        inputs.unload_bootloader = boot_records(&files.unload_bootloader);
        let (codes, stage) = run_with(&by_records, &inputs);
        assert_eq!((codes.prepare, codes.load, codes.restore), (0, 0, 0));
        assert_eq!(stage, Some(AcrStage::Restored));
        assert!(by_records.with(|d| d.vram_is_original()));

        let file_events = by_file.with(|d| d.trace.clone());
        let mut expected = file_events.iter().peekable();
        let (mut masks, mut zeros) = (0, 0);
        for event in by_records.with(|d| d.trace.clone()) {
            let Some(&&file) = expected.peek() else {
                panic!("extra {event:x?}")
            };
            if event == file {
                expected.next();
            } else if (event.0, event.1, event.2, file.2) == (file.0, file.1, 0xc, 0xf) {
                masks += 1;
                expected.next();
            } else {
                // DMEM data port of SEC2 or the PMU, written or read back.
                assert_eq!(event.2, 0, "{event:x?}, file {file:x?}");
                assert!([0x8_71c4, 0x10_a1c4].contains(&event.1), "{event:x?}");
                zeros += 1;
            }
        }
        assert_eq!(expected.next(), None);
        // Everything is written and read back; staged on the PMU, on SEC2, and on the PMU again.
        assert_eq!((masks, zeros), (2, 12), "pair {pair}");
    }
}

/// One part of the read faults; the parts are separate tests so that they run in parallel.
fn read_faults(part: usize) {
    let files = Files::new();
    assert!(v::READ_FAULTS.len() > 300);
    for &(index, value, sticky, linux) in v::READ_FAULTS.iter().skip(part).step_by(4) {
        let mut config = Config::new();
        config.read_fault = Some(ReadFault {
            index,
            value,
            sticky,
        });
        assert_eq!(
            outcome(&config, &files),
            linux,
            "read {index} = {value:#x}, sticky {sticky}"
        );
    }
}

#[test]
fn changed_register_reads_match_linux_0() {
    read_faults(0);
}
#[test]
fn changed_register_reads_match_linux_1() {
    read_faults(1);
}
#[test]
fn changed_register_reads_match_linux_2() {
    read_faults(2);
}
#[test]
fn changed_register_reads_match_linux_3() {
    read_faults(3);
}

fn lost_writes(part: usize) {
    let files = Files::new();
    assert!(v::LOST_WRITES.len() > 100);
    for &(index, linux) in v::LOST_WRITES.iter().skip(part).step_by(3) {
        let mut config = Config::new();
        config.lost_write = Some(index);
        assert_eq!(outcome(&config, &files), linux, "write {index}");
    }
}

#[test]
fn lost_register_writes_match_linux_0() {
    lost_writes(0);
}
#[test]
fn lost_register_writes_match_linux_1() {
    lost_writes(1);
}
#[test]
fn lost_register_writes_match_linux_2() {
    lost_writes(2);
}

#[test]
fn bounds_match_linux() {
    let cases = bounds_cases();
    assert_eq!(cases.len(), v::BOUNDS.len());
    let busy = v::BOUNDS.iter().filter(|b| b.1 != 0).count();
    assert!(busy > 20 && busy < cases.len() - 20, "{busy}");
    for ((wpr, start, end), &linux) in cases.into_iter().zip(v::BOUNDS) {
        let mut config = Config::new();
        config.wpr = wpr;
        let mut gpu = Gpu::new(&config);
        let bounds = wpr_bounds(&mut gpu);
        let avoid = errno(avoid_protected(&mut gpu, start, end));
        let (events, hash) = gpu.with(|d| digest(&d.trace));
        assert_eq!(
            (bounds, avoid, events, hash),
            linux,
            "{wpr:x?} {start:#x} {end:#x}"
        );
    }
}

/// After start and restore the device is as before: VRAM, enables, flush address, bus
/// mastering, selector, and no protected region.
#[test]
fn restore_undoes_the_start() {
    for bus_master in [false, true] {
        let mut config = Config::new();
        config.bus_master = bus_master;
        let gpu = Gpu::new(&config);
        let saved = [PMC_ENABLE, 0x10_0c10, 0x1700, 0x10_0cd4];
        let before = gpu.with(|d| saved.map(|r| d.peek(r)));
        let files = Files::new();
        let (mut io, mut lock) = (gpu.clone(), gpu.clone());
        let (mut clock, mut bus) = (gpu.clone(), gpu.clone());
        let mut aperture = Aperture::open(&mut io, &mut lock).unwrap();
        let mut cycle = prepare(&gpu, &files, &mut aperture).unwrap();
        // The cycle owns what it needs from here on.
        drop(files);
        assert_eq!(cycle.vram_limit(), SHADOW);
        assert_eq!(cycle.scratch(), SHADOW + 0x9_6000);
        assert_eq!(cycle.stage(), AcrStage::Prepared);
        cycle.load(&mut aperture, &mut clock, &mut bus).unwrap();
        assert_eq!(cycle.stage(), AcrStage::Loaded);
        assert_eq!(gpu.with(|d| d.wpr()), LOADED);
        assert!(!gpu.with(|d| d.vram_is_original()));
        assert!(gpu.with(|d| d.bus_mastering()));
        // A second start is refused without touching the device.
        let events = gpu.with(|d| d.trace.len());
        assert_eq!(
            cycle.load(&mut aperture, &mut clock, &mut bus),
            Err(Error::Invalid)
        );
        assert_eq!(gpu.with(|d| d.trace.len()), events);
        // The graphics part scribbles over its scratch area.
        aperture.write(cycle.scratch() + 0x10, 0x1234).unwrap();

        let graphics = GraphicsTeardown::NeverReset;
        cycle
            .restore(&mut aperture, &mut clock, &mut bus, graphics)
            .unwrap();
        // A second restore does nothing.
        let events = gpu.with(|d| d.trace.len());
        cycle
            .restore(&mut aperture, &mut clock, &mut bus, graphics)
            .unwrap();
        assert_eq!(gpu.with(|d| d.trace.len()), events);
        aperture.close().unwrap();
        assert!(gpu.with(|d| d.vram_is_original()));
        assert_eq!(gpu.with(|d| saved.map(|r| d.peek(r))), before);
        assert_eq!(gpu.with(|d| d.bus_mastering()), bus_master);
        assert_eq!(wpr_bounds(&mut gpu.clone()), [(0, 0); 2]);
        drop(cycle);
        assert_eq!(freed_pages(&gpu), 1);
    }
}

fn freed_pages(gpu: &Gpu) -> usize {
    gpu.with(|d| d.trace.iter().filter(|e| e.0 == b'F').count())
}

/// A failed teardown keeps the flush page, also when the cycle is dropped, and is not repeated.
#[test]
fn failed_restore_keeps_the_flush_page() {
    let mut config = Config::new();
    config.wpr_unloaded = LOADED;
    let gpu = Gpu::new(&config);
    let (mut io, mut lock) = (gpu.clone(), gpu.clone());
    let (mut clock, mut bus) = (gpu.clone(), gpu.clone());
    let mut aperture = Aperture::open(&mut io, &mut lock).unwrap();
    let mut cycle = prepare(&gpu, &Files::new(), &mut aperture).unwrap();
    cycle.load(&mut aperture, &mut clock, &mut bus).unwrap();
    let graphics = GraphicsTeardown::NeverReset;
    assert_eq!(
        cycle.restore(&mut aperture, &mut clock, &mut bus, graphics),
        Err(Error::Io)
    );
    assert_eq!(cycle.stage(), AcrStage::CheckReleased);
    let events = gpu.with(|d| d.trace.len());
    assert_eq!(
        cycle.restore(&mut aperture, &mut clock, &mut bus, graphics),
        Err(Error::Invalid)
    );
    drop(cycle);
    assert_eq!(gpu.with(|d| d.trace.len()), events);
    assert_eq!(freed_pages(&gpu), 0);
}

/// Each host allocation fails once: `NoMemory`, nothing changed, nothing leaked.
#[test]
fn allocation_failures_change_nothing() {
    let files = Files::new();
    let mut failures = 0;
    for allowed in 0.. {
        let gpu = Gpu::new(&Config::new());
        let (mut io, mut lock) = (gpu.clone(), gpu.clone());
        let mut aperture = Aperture::open(&mut io, &mut lock).unwrap();
        ALLOCATIONS_LEFT.set(allowed);
        let result = prepare(&gpu, &files, &mut aperture);
        ALLOCATIONS_LEFT.set(usize::MAX);
        aperture.close().unwrap();
        assert!(gpu.with(|d| d.vram_is_original()));
        match result {
            Err(error) => assert_eq!(error, Error::NoMemory),
            // Dropped before it programmed the page, so the page is freed.
            Ok(cycle) => {
                drop(cycle);
                assert_eq!(freed_pages(&gpu), 1);
                break;
            }
        }
        assert_eq!(freed_pages(&gpu), 0);
        failures += 1;
    }
    assert_eq!(failures, 7);
}

#[test]
fn placement_overflow_is_refused() {
    let files = Files::new();
    for shadow in [u64::MAX - 0x3_ffff, u64::MAX - 0xf_ffff, 1 << 40] {
        assert!(
            PreparedAcr::<Buffer>::new(&inputs(&files), shadow, false).is_err(),
            "{shadow:#x}"
        );
    }
    let gpu = Gpu::new(&Config::new());
    let (mut io, mut lock) = (gpu.clone(), gpu.clone());
    let mut aperture = Aperture::open(&mut io, &mut lock).unwrap();
    for scratch in [u64::MAX, FB_BYTES, 0x3002] {
        let firmware = PreparedAcr::<Buffer>::new(&inputs(&files), SHADOW, false).unwrap();
        let result = AcrCycle::prepare(firmware, &mut aperture, FB_BYTES, scratch, || {
            Page::allocate(&gpu)
        });
        assert_eq!(result.err(), Some(Error::Invalid), "{scratch:#x}");
    }
}

/// The page is zeroed before the GPU learns its address, and a short page is refused.
#[test]
fn flush_page_is_zeroed_and_whole() {
    let gpu = Gpu::new(&Config::new());
    let flush = ContextFlushPage::allocate(&gpu, || {
        let mut page = Page::allocate(&gpu)?;
        page.bytes.truncate(0xfff);
        Ok(page)
    });
    assert_eq!(flush.err(), Some(Error::Invalid));

    struct Shared(Rc<RefCell<Vec<u8>>>, Vec<u8>);
    impl DmaPage for Shared {
        fn phys(&self) -> u64 {
            0x1000
        }
        fn bytes(&self) -> &[u8] {
            &self.1
        }
        fn bytes_mut(&mut self) -> &mut [u8] {
            &mut self.1
        }
    }
    impl Drop for Shared {
        fn drop(&mut self) {
            self.0.replace(core::mem::take(&mut self.1));
        }
    }
    let seen = Rc::new(RefCell::new(Vec::new()));
    let page = Shared(seen.clone(), Rng(9).bytes(0x1000));
    drop(ContextFlushPage::allocate(&gpu, || Ok(page)));
    assert_eq!(*seen.borrow(), vec![0u8; 0x1000]);
}

#[test]
fn debug_fuse_needs_a_powered_sec2() {
    for debug in [false, true] {
        let mut config = Config::new();
        config.debug = debug;
        let mut gpu = Gpu::new(&config);
        assert_eq!(sec2_debug_device(&gpu), Err(Error::Io));
        masked_write(&mut gpu, PMC_ENABLE, 1 << 14, 1 << 14);
        assert_eq!(sec2_debug_device(&gpu), Ok(debug));
    }
}
