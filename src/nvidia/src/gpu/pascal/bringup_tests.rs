//! Runs the joined start and stop of [`super::bringup`] on one device made of the ACR model
//! (`acr_fixture.rs`) and the GR model (`gr_model.rs`). Each part is compared with Linux in its
//! own tests; these check that the parts fit together and that every way out leaves the adapter
//! as it was, or quarantined.
extern crate std;

use super::acr::{AcrStage, ACR_VRAM_BYTES};
use super::acr_fixture::{
    Config, Files, GRAPHICS_ENABLE, NVDEC, NVDEC_ENABLE, PMU, SEC2, SEC2_ENABLE, SHADOW,
};
use super::acr_tests::{inputs as acr_inputs, Buffer, Gpu, Page};
use super::bringup::{Bringup, BringupInputs, Hardware, StartError, StartStep, StopStep};
use super::channel::Bar1;
use super::context::{RuntimeResources, Stage};
use super::flush_page::BusMaster;
use super::gr_buffers::Chip;
use super::gr_model::{full_gp104, sweep_board, Board, Fault, Model};
use super::gr_tests::with_tables;
use super::pramin::PraminLock;
use super::Error;
use crate::gpu::MmioAccess;
use crate::platform::Clock;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::vec::Vec;

const BOOT_0: u32 = 0;
const PMC_ENABLE: u32 = 0x200;
const WINDOW: u32 = 0x1700;
const PRAMIN: core::ops::Range<u32> = 0x70_0000..0x71_0000;
const POST: u32 = 0x2_240c;
const MEMORY_RANGE: u32 = 0x10_0ce0;
const FLUSH_ADDRESS: u32 = 0x10_0c10;
const TOP: u32 = 0x2_2700;
const SCRATCH: u64 = SHADOW + ACR_VRAM_BYTES;
/// `NV_PMC_ENABLE` after `prepare`: the scrub of the protected video region leaves NVDEC on, as
/// on Linux.
const ENABLES: u32 = 0x4000_3121 | NVDEC_ENABLE;
/// GR (runlist 0, reset bit 12), a copy engine, SEC2 (bit 14) and NVDEC (bit 15).
const DEVICES: [u32; 10] = [
    0x8000_0003,
    0x0000_1816,
    0x8000_004f,
    0x0020_0c16,
    0x8000_0037,
    0x8008_7001,
    0x0000_1d16,
    0x8000_0043,
    0x8008_4001,
    0x0000_1e16,
];

/// State only the joined device has.
struct Glue {
    /// Values that replace a register of both models.
    fixed: BTreeMap<u32, u32>,
    /// SEC2 runs its ACR firmware's command queue, which is the GR model's part.
    queue: bool,
    /// Writes to `NV_PMC_ENABLE` that would clear these bits do not.
    stuck_enable: u32,
    writes: u32,
    /// The scratch runlist was submitted.
    published: bool,
    /// Whether GR and FIFO were in reset at the first firmware VRAM write after that.
    restored_under_reset: Option<bool>,
}

#[derive(Clone)]
struct Card {
    acr: Gpu,
    gr: Rc<RefCell<Model>>,
    glue: Rc<RefCell<Glue>>,
    window: Rc<Cell<u32>>,
}

enum Part {
    Fixed(u32),
    Acr,
    Gr,
}

impl Card {
    fn new(config: &Config, board: &Board, fault: Fault) -> Self {
        let mut model = Model::new(board).at(SCRATCH).with_vram();
        model.restart(fault);
        let mut fixed: BTreeMap<u32, u32> = (0..64).map(|i| (TOP + i * 4, 0)).collect();
        fixed.extend((0..).map(|i| TOP + i * 4).zip(DEVICES));
        fixed.extend([(POST, 2), (MEMORY_RANGE, 0x8a)]);
        Self {
            acr: Gpu::new(config),
            gr: Rc::new(RefCell::new(model)),
            glue: Rc::new(RefCell::new(Glue {
                fixed,
                queue: false,
                stuck_enable: 0,
                writes: 0,
                published: false,
                restored_under_reset: None,
            })),
            window: Rc::new(Cell::new(0x0001_0123)),
        }
    }

    fn healthy() -> Self {
        Self::new(&Config::new(), &sweep_board(), Fault::None)
    }

    fn fix(self, register: u32, value: u32) -> Self {
        self.glue.borrow_mut().fixed.insert(register, value);
        self
    }

    /// The VRAM address behind a PRAMIN offset, when it is in the graphics scratch area. Those
    /// words go straight to the model's memory: a start and stop moves 17 MiB four times.
    fn scratch_word(&self, offset: u32) -> Option<u64> {
        if !PRAMIN.contains(&offset) {
            return None;
        }
        let window = u64::from(self.window.get()) << 16;
        Some(window + u64::from(offset & 0xffff)).filter(|&address| address >= SCRATCH)
    }

    /// Which model answers for a register, or for a PRAMIN word below the scratch area.
    fn part(&self, offset: u32) -> Part {
        if PRAMIN.contains(&offset) {
            return Part::Acr;
        }
        let glue = self.glue.borrow();
        if let Some(&value) = glue.fixed.get(&offset) {
            return Part::Fixed(value);
        }
        match offset {
            _ if (SEC2..SEC2 + 0x1000).contains(&offset) && glue.queue => Part::Gr,
            _ if [SEC2, PMU, NVDEC]
                .iter()
                .any(|b| (*b..b + 0x1000).contains(&offset)) =>
            {
                Part::Acr
            }
            BOOT_0 | PMC_ENABLE | WINDOW | FLUSH_ADDRESS | 0x8_8004 | 0x10_0cd0 | 0x10_0cd4 => {
                Part::Acr
            }
            _ => Part::Gr,
        }
    }

    fn enables(&self) -> u32 {
        self.acr.with(|d| d.peek(PMC_ENABLE))
    }

    /// Everything a stop must put back.
    fn assert_untouched(&self, name: &str) {
        self.acr.with(|d| {
            assert!(d.vram_is_original(), "{name}: firmware VRAM");
            assert_eq!(d.peek(PMC_ENABLE), ENABLES, "{name}");
            assert_eq!(d.peek(FLUSH_ADDRESS), 0x0055_aa00, "{name}");
            assert_eq!(d.peek(WINDOW), 0x0001_0123, "{name}");
            assert!(d.bus_mastering(), "{name}");
            let [low, high, ..] = d.wpr();
            assert!(high >> 8 < low >> 8, "{name}: still protected");
        });
        let gr = self.gr.borrow();
        assert!(gr.vram_is_original(), "{name}: graphics VRAM");
        assert_eq!(gr.outside(), 0, "{name}");
        assert_eq!(self.pages(), (1, 1), "{name}: flush page");
    }

    /// Flush pages allocated and freed.
    fn pages(&self) -> (usize, usize) {
        self.acr.with(|d| {
            let count = |kind| d.trace.iter().filter(|event| event.0 == kind).count();
            (count(b'A'), count(b'F'))
        })
    }

    fn register_writes(&self) -> u32 {
        self.glue.borrow().writes
    }
}

impl MmioAccess for Card {
    fn read32(&self, offset: u32) -> u32 {
        if let Some(address) = self.scratch_word(offset) {
            return self.gr.borrow_mut().vram(address);
        }
        match self.part(offset) {
            Part::Fixed(value) => value,
            Part::Acr => self.acr.read32(offset),
            Part::Gr => self.gr.borrow_mut().read(offset),
        }
    }

    fn write32(&mut self, offset: u32, mut value: u32) {
        self.glue.borrow_mut().writes += 1;
        if let Some(address) = self.scratch_word(offset) {
            return self.gr.borrow_mut().store(address, value);
        }
        // A falcon reset takes SEC2 back from the queue.
        if offset == SEC2 + 0x3c0 {
            self.glue.borrow_mut().queue = false;
        }
        // FIFO, the channel table and GR do not answer while they are held in reset.
        if matches!(offset, 0x2000..0x3000 | 0x40_0000..0x60_0000 | 0x80_0000..0x80_1000) {
            assert_eq!(
                self.enables() & GRAPHICS_ENABLE,
                GRAPHICS_ENABLE,
                "write to {offset:#x} in reset"
            );
        }
        if offset == PMC_ENABLE {
            value |= self.enables() & self.glue.borrow().stuck_enable;
        }
        match self.part(offset) {
            Part::Fixed(_) => (),
            Part::Acr => {
                if PRAMIN.contains(&offset) {
                    let held = self.enables() & GRAPHICS_ENABLE == 0;
                    let mut glue = self.glue.borrow_mut();
                    if glue.published {
                        glue.restored_under_reset.get_or_insert(held);
                    }
                }
                self.acr.write32(offset, value);
            }
            Part::Gr => self.gr.borrow_mut().write(offset, value),
        }
        match offset {
            WINDOW => {
                self.window.set(value);
                self.gr.borrow_mut().write(offset, value);
            }
            PMC_ENABLE => self.gr.borrow_mut().write(offset, value),
            0x2274 => self.glue.borrow_mut().published = true,
            // The graphics start clears the SEC2 interrupts before it starts the queue.
            _ if offset == SEC2 + 0x014 && value == u32::MAX => {
                self.glue.borrow_mut().queue = true;
            }
            _ => (),
        }
    }
}

impl Clock for Card {
    fn now_us(&mut self) -> u64 {
        self.acr.now_us()
    }
    fn sleep_us(&mut self, us: u32) {
        self.acr.sleep_us(us);
        self.gr.borrow_mut().delay(us);
    }
}

impl PraminLock for Card {
    fn acquire(&mut self) {
        self.acr.acquire();
    }
    fn release(&mut self) {
        self.acr.release();
    }
}

impl BusMaster for Card {
    fn set_bus_master(&mut self, enabled: bool) -> Result<(), Error> {
        self.acr.set_bus_master(enabled)
    }
    fn quiesce_dma(&mut self) -> Result<(), Error> {
        self.acr.quiesce_dma()
    }
}

impl Bar1 for Card {
    fn aperture_bytes(&mut self) -> Result<u64, Error> {
        Ok(self.gr.borrow().bar1_bytes())
    }
    fn map(&mut self, offset: u64, bytes: u64) -> Result<(), Error> {
        self.gr
            .borrow_mut()
            .bar1_map(offset, bytes)
            .map_err(|()| Error::Io)
    }
    fn read32(&mut self, offset: u64) -> Result<u32, Error> {
        self.gr
            .borrow_mut()
            .bar1_read(offset)
            .map_err(|()| Error::Io)
    }
    fn write32(&mut self, offset: u64, value: u32) -> Result<(), Error> {
        self.gr
            .borrow_mut()
            .bar1_write(offset, value)
            .map_err(|()| Error::Io)
    }
    fn unmap(&mut self) {
        self.gr.borrow_mut().bar1_unmap();
    }
}

type Session<'t> = Bringup<'t, Buffer, Page>;

/// Calls `f` with the card as the driver sees it.
fn on<T>(card: &Card, f: impl FnOnce(&mut Hardware<'_, Card, Card, Card, Card, Card>) -> T) -> T {
    let [mut io, mut lock, mut clock, mut bar1, mut bus] = [(); 5].map(|()| card.clone());
    f(&mut Hardware {
        io: &mut io,
        lock: &mut lock,
        clock: &mut clock,
        bar1: &mut bar1,
        bus: &mut bus,
    })
}

fn with_session<T>(
    card: &Card,
    chip: Chip,
    f: impl FnOnce(Result<Session<'_>, StartError>) -> T,
) -> T {
    let files = Files::new();
    with_tables(|tables| {
        let inputs = BringupInputs {
            chip,
            scrubber: &files.scrubber,
            acr: acr_inputs(&files),
            tables,
        };
        f(on(card, |hw| {
            Bringup::prepare(hw, &inputs, || Page::allocate(&card.acr))
        }))
    })
}

fn start(session: &mut Session<'_>, card: &Card) -> Result<RuntimeResources, StartError> {
    on(card, |hw| session.start(hw))
}

#[test]
fn starts_serves_and_stops() {
    let card = Card::new(&Config::new(), &full_gp104(), Fault::None);
    with_session(&card, Chip::Gp104, |session| {
        let mut session = session.unwrap();
        assert_eq!(session.golden_image(), None);
        let resources = start(&mut session, &card).unwrap();
        assert_eq!(session.acr_stage(), AcrStage::Loaded);
        assert_eq!(session.graphics_stage(), Stage::Ready);
        assert_eq!(resources.vram_limit, SHADOW);
        assert_eq!(resources.vram_limit, session.vram_limit());
        // All the runtime borrows lies inside the reservation.
        let end = SCRATCH + super::channel::SCRATCH_BYTES as u64;
        let mut borrowed: Vec<_> = resources.global_mappings().map(|m| (m.1, m.2)).into();
        borrowed.push((resources.template, resources.template_bytes));
        for (address, bytes) in borrowed {
            assert!(address >= SCRATCH && address + bytes <= end);
        }
        assert_eq!(
            session.golden_image().unwrap().len() as u64,
            resources.template_bytes
        );
        assert_eq!(card.pages(), (1, 0));

        // A second start changes nothing.
        let writes = card.register_writes();
        let again = start(&mut session, &card).unwrap_err();
        assert_eq!((again.step, again.error), (StartStep::State, Error::Busy));
        assert_eq!(card.register_writes(), writes);

        on(&card, |hw| session.stop(hw)).unwrap();
        assert_eq!(session.golden_image(), None);
        assert_eq!(card.glue.borrow().restored_under_reset, Some(true));
        card.assert_untouched("stop");
        // Neither does a second stop, nor a start after it.
        let writes = card.register_writes();
        on(&card, |hw| session.stop(hw)).unwrap();
        assert_eq!(
            start(&mut session, &card).unwrap_err().step,
            StartStep::State
        );
        assert_eq!(card.register_writes(), writes);
    });
}

#[test]
fn wrong_or_dead_cards_are_refused_without_a_write() {
    let cases = [
        // An RTX 4070 Ti SUPER, a GTX 1080 Ti and a card that fell off the bus.
        (BOOT_0, 0x1930_00a1, StartStep::Identify),
        (BOOT_0, 0x1320_00a1, StartStep::Identify),
        (BOOT_0, u32::MAX, StartStep::Identify),
        (POST, 0, StartStep::Post),
        (POST, u32::MAX, StartStep::Post),
        (POST, 0xbadf_1102, StartStep::Post),
        (MEMORY_RANGE, 0, StartStep::Memory),
        (MEMORY_RANGE, 0xbadf_1100, StartStep::Memory),
        // 512 MiB.
        (MEMORY_RANGE, 0x86, StartStep::Memory),
    ];
    for (register, value, step) in cases {
        let card = Card::healthy().fix(register, value);
        with_session(&card, Chip::Gp104, |session| {
            assert_eq!(session.err().map(|e| (e.step, e.undo)), Some((step, None)));
        });
        assert_eq!(card.register_writes(), 0, "{register:#x} = {value:#x}");
    }
}

#[test]
fn an_unstarted_session_leaves_the_card_alone() {
    let card = Card::healthy();
    with_session(&card, Chip::Gp104, |session| {
        let mut session = session.unwrap();
        let writes = card.register_writes();
        on(&card, |hw| session.stop(hw)).unwrap();
        assert_eq!(card.register_writes(), writes);
        assert_eq!(
            start(&mut session, &card).unwrap_err().step,
            StartStep::State
        );
    });
    card.assert_untouched("unstarted");
}

/// The ACR load image a start puts in VRAM, whose signature depends on the debug fuse.
fn staged_image(debug: bool, sec2_enabled: bool) -> Vec<u32> {
    let config = Config {
        debug,
        ..Config::new()
    };
    let mut card = Card::new(&config, &sweep_board(), Fault::None);
    let sec2 = if sec2_enabled { SEC2_ENABLE } else { 0 };
    let enables = card.enables() | sec2;
    MmioAccess::write32(&mut card, PMC_ENABLE, enables);
    // The start stops right after the signed boot.
    card.gr
        .borrow_mut()
        .restart(Fault::Register(0x1704, 0, 0x8000_0123));
    let code = SHADOW + 2 * 0x4_0000;
    with_session(&card, Chip::Gp104, |session| {
        let mut session = session.unwrap();
        assert_eq!(card.enables(), ENABLES | sec2);
        let step = start(&mut session, &card).unwrap_err().step;
        assert_eq!(step, StartStep::Graphics);
        assert_eq!(card.enables(), ENABLES | sec2);
    });
    let window = (code >> 16) as u32;
    card.acr.with(|d| {
        // The first image written to the code page; the unload image follows later.
        let mut selected = 0;
        let mut image = Vec::new();
        for &(kind, address, value) in &d.trace {
            match (kind, address) {
                (b'W', WINDOW) => selected = value,
                (b'W', 0x70_0000..0x71_0000) if selected == window && image.len() < 0x240 => {
                    image.push(value);
                }
                _ => (),
            }
        }
        assert_eq!(image.len(), 0x240);
        image
    })
}

/// The VBIOS may leave SEC2 on or off; that must not change which signature is used.
#[test]
fn the_debug_fuse_is_read_from_a_powered_sec2() {
    let production = staged_image(false, true);
    assert_eq!(staged_image(false, false), production);
    let debug = staged_image(true, true);
    assert_eq!(staged_image(true, false), debug);
    assert_ne!(debug, production);
}

/// Starts a card that must fail at `step` and undo everything.
fn fails_cleanly(name: &str, card: &Card, step: StartStep, stages: (AcrStage, Stage)) {
    with_session(card, Chip::Gp104, |session| {
        let mut session = session.unwrap();
        let error = start(&mut session, card).unwrap_err();
        assert_eq!((error.step, error.undo), (step, None), "{name}");
        assert!(!session.is_quarantined(), "{name}");
        assert_eq!(
            (session.acr_stage(), session.graphics_stage()),
            stages,
            "{name}"
        );
        assert_eq!(
            session.sec2_failure().is_some(),
            stages.1 == Stage::LoadFalcons,
            "{name}"
        );
        assert_eq!(on(card, |hw| session.stop(hw)), Ok(()), "{name}");
    });
    card.assert_untouched(name);
}

#[test]
fn a_failed_signed_boot_is_undone() {
    let config = Config {
        sec2_mailbox: 0x31,
        ..Config::new()
    };
    let card = Card::new(&config, &sweep_board(), Fault::None);
    let stages = (AcrStage::Restored, Stage::New);
    fails_cleanly("mailbox", &card, StartStep::SignedBoot, stages);
}

fn graphics_fault(name: &str, fault: Fault, stage: Stage) {
    let card = Card::new(&Config::new(), &sweep_board(), fault);
    let stages = (AcrStage::Restored, stage);
    fails_cleanly(name, &card, StartStep::Graphics, stages);
}

#[test]
fn a_busy_bar1_is_undone() {
    let bound = Fault::Register(0x1704, 0, 0x8000_0123);
    graphics_fault("bar1 in use", bound, Stage::Locate);
}

#[test]
fn a_failed_bar1_mapping_is_undone() {
    graphics_fault("bar1 map", Fault::Bar1(1), Stage::BindBar1);
}

#[test]
fn a_silent_sec2_is_undone() {
    let silent = Fault::Register(SEC2 + 0xa30, 0, 0);
    graphics_fault("sec2 queue", silent, Stage::LoadFalcons);
}

#[test]
fn a_silent_fecs_is_undone() {
    let silent = Fault::Register(0x40_9800, 0, 0);
    graphics_fault("fecs", silent, Stage::StartFalcons);
}

#[test]
fn a_latched_bar1_fault_is_undone() {
    let board = Board {
        latched_fault: 0x11,
        ..sweep_board()
    };
    let card = Card::new(&Config::new(), &board, Fault::None);
    let stages = (AcrStage::Restored, Stage::ContextProbe);
    fails_cleanly("latched fault", &card, StartStep::Graphics, stages);
}

/// After a failed teardown nothing touches the card again and the flush page is never freed.
fn assert_quarantined(session: &mut Session<'_>, card: &Card) {
    assert!(session.is_quarantined());
    assert_eq!(session.golden_image(), None);
    let writes = card.register_writes();
    let stop = on(card, |hw| session.stop(hw)).unwrap_err();
    assert_eq!(
        (stop.step, stop.error),
        (StopStep::Quarantined, Error::Busy)
    );
    assert_eq!(start(session, card).unwrap_err().step, StartStep::State);
    assert_eq!(card.register_writes(), writes);
    assert_eq!(card.pages(), (1, 0));
}

#[test]
fn a_failed_stop_quarantines_the_card() {
    let card = Card::healthy();
    with_session(&card, Chip::Gp104, |session| {
        let mut session = session.unwrap();
        start(&mut session, &card).unwrap();
        card.glue.borrow_mut().stuck_enable = GRAPHICS_ENABLE;
        let error = on(&card, |hw| session.stop(hw)).unwrap_err();
        assert_eq!(
            (error.step, error.error),
            (StopStep::HoldInReset, Error::Io)
        );
        // The memory GR may still use was not overwritten.
        assert_eq!(session.acr_stage(), AcrStage::Loaded);
        assert_eq!(card.glue.borrow().restored_under_reset, None);
        assert_quarantined(&mut session, &card);
    });
    assert_eq!(card.pages(), (1, 0), "dropping it must leak the page");
}

#[test]
fn a_failed_undo_quarantines_the_card() {
    // ACR fails, and then the unload image does too.
    let config = Config {
        sec2_mailbox: 0x31,
        pmu_mailbox: 0,
        ..Config::new()
    };
    let card = Card::new(&config, &sweep_board(), Fault::None);
    with_session(&card, Chip::Gp104, |session| {
        let mut session = session.unwrap();
        let error = start(&mut session, &card).unwrap_err();
        assert_eq!(error.step, StartStep::SignedBoot);
        assert_eq!(error.undo.map(|e| e.step), Some(StopStep::SignedBoot));
        assert_eq!(session.acr_stage(), AcrStage::RunUnload);
        assert_quarantined(&mut session, &card);
    });
}
