//! Differential tests of the GR bring-up: the port runs on the same model as the verbatim Linux
//! code did (`tools/pascal_vectors_gr`) and must make the same accesses in the same order, with
//! the same result, for every board and every injected fault in `gr_vectors.rs`.
extern crate std;

use super::channel::{
    self, userd_bar1_address, Bar1, GRAPHICS_INSTANCE_BYTES, SCRATCH_BYTES, SCRATCH_MAPPED_BYTES,
    USERD_POOL_BYTES,
};
use super::context::{
    restore_pmc_enable, GraphicsEngine, Sec2Loader, Stage, CLONED_CONTEXT_HEADER, MAX_CONTEXT_BYTES,
};
use super::gr::GrInit;
use super::gr_buffers::{Chip, GOLDEN_BUFFER_BYTES};
use super::gr_model::{self, Board, Fault, Model, SCRATCH};
use super::gr_vectors as v;
use super::instance::GRAPHICS_VA;
use super::pramin::{Aperture, PraminLock};
use super::replay::assert_trace;
use super::sec2_queue::QueueError;
use super::Error;
use crate::gpu::gr_netlist::{region, GrTables, Limits, Netlist};
use crate::gpu::MmioAccess;
use crate::platform::{AllocError, Clock, HostBuffer};
use std::cell::RefCell;
use std::rc::Rc;
use std::vec;
use std::vec::Vec;

/// BAR0, clock, lock and BAR1 views of one model.
#[derive(Clone)]
struct Device(Rc<RefCell<Model>>);

impl Device {
    fn new(model: Model) -> Self {
        Self(Rc::new(RefCell::new(model)))
    }

    fn run(&self) -> (u32, u64) {
        self.0.borrow().digest()
    }

    fn restart(&self, fault: Fault) {
        self.0.borrow_mut().restart(fault);
    }

    fn fork(&self) -> Self {
        Self::new(self.0.borrow().clone())
    }

    fn take_trace(&self) -> Vec<(u8, u32, u32)> {
        self.0.borrow_mut().trace.replace(Vec::new()).unwrap()
    }
}

impl MmioAccess for Device {
    fn read32(&self, offset: u32) -> u32 {
        self.0.borrow_mut().read(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) {
        self.0.borrow_mut().write(offset, value);
    }
}

impl Clock for Device {
    fn now_us(&mut self) -> u64 {
        self.0.borrow().now_us()
    }

    fn sleep_us(&mut self, us: u32) {
        self.0.borrow_mut().delay(us);
    }
}

impl Bar1 for Device {
    fn aperture_bytes(&mut self) -> Result<u64, Error> {
        Ok(self.0.borrow().bar1_bytes())
    }

    fn map(&mut self, offset: u64, bytes: u64) -> Result<(), Error> {
        let mapped = self.0.borrow_mut().bar1_map(offset, bytes);
        mapped.map_err(|()| Error::Io)
    }

    fn read32(&mut self, offset: u64) -> Result<u32, Error> {
        self.0
            .borrow_mut()
            .bar1_read(offset)
            .map_err(|()| Error::Io)
    }

    fn write32(&mut self, offset: u64, value: u32) -> Result<(), Error> {
        let written = self.0.borrow_mut().bar1_write(offset, value);
        written.map_err(|()| Error::Io)
    }

    fn unmap(&mut self) {
        self.0.borrow_mut().bar1_unmap();
    }
}

/// The Linux bring-up holds its register lease instead of the PRAMIN lock, so there is nothing to
/// record.
struct Lock;

impl PraminLock for Lock {
    fn acquire(&mut self) {}
    fn release(&mut self) {}
}

#[derive(Clone)]
struct Buffer(Vec<u8>);

impl HostBuffer for Buffer {
    fn zeroed(bytes: usize) -> Result<Self, AllocError> {
        Ok(Self(vec![0; bytes]))
    }

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

struct NoMemory;

impl HostBuffer for NoMemory {
    fn zeroed(_: usize) -> Result<Self, AllocError> {
        Err(AllocError)
    }

    fn as_bytes(&self) -> &[u8] {
        &[]
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut []
    }
}

/// A netlist that carries the model's synthetic tables and placeholder falcon images.
fn netlist() -> Vec<u8> {
    let tables = gr_model::tables();
    let regions: [(u32, &[u8]); 8] = [
        (region::FECS_DATA, &[1; 4]),
        (region::FECS_CODE, &[2; 4]),
        (region::GPCCS_DATA, &[3; 4]),
        (region::GPCCS_CODE, &[4; 4]),
        (region::SW_BUNDLE_INIT, &tables.bundle),
        (region::SW_CTX, &tables.ctx),
        (region::SW_NONCTX, &tables.nonctx),
        (region::SW_METHOD_INIT, &tables.method),
    ];
    let mut head = vec![0, regions.len() as u32];
    let mut body = Vec::new();
    for (id, bytes) in regions {
        let offset = 8 + 12 * regions.len() + body.len();
        head.extend([id, bytes.len() as u32, offset as u32]);
        body.extend_from_slice(bytes);
    }
    let mut out: Vec<u8> = head.iter().flat_map(|word| word.to_le_bytes()).collect();
    out.extend(body);
    out
}

pub(super) fn with_tables<T>(f: impl FnOnce(&GrTables<'_>) -> T) -> T {
    let bytes = netlist();
    let limits = Limits {
        max_bytes: 0x1_0000,
        max_regions: 8,
    };
    f(&GrTables::from_netlist(&Netlist::parse(&bytes, limits).unwrap()).unwrap())
}

fn chip(board: &Board) -> Chip {
    Chip::from_chip_id(board.chip).unwrap()
}

fn code<T>(result: Result<T, Error>) -> i32 {
    result.map_or_else(|error| error.errno(), |_| 0)
}

type Engine<'t> = GraphicsEngine<'t, Buffer>;

fn engine<'t>(board: &Board, tables: &'t GrTables<'t>) -> Engine<'t> {
    GraphicsEngine::new(GrInit::new(chip(board), tables), SCRATCH).unwrap()
}

/// Which part of `start` to run.
#[derive(Clone, Copy)]
enum Part {
    All,
    FirstHalf,
    SecondHalf,
}

fn start(engine: &mut Engine<'_>, device: &Device, part: Part) -> i32 {
    let (mut io, mut clock, mut bar1) = (device.clone(), device.clone(), device.clone());
    let mut lock = Lock;
    let mut aperture = Aperture::open(&mut io, &mut lock).unwrap();
    let mut loader = Sec2Loader::default();
    let result = match part {
        Part::All => engine.start(&mut aperture, &mut clock, &mut bar1, &mut loader),
        Part::FirstHalf => engine.start_channel(&mut aperture, &mut clock, &mut bar1),
        Part::SecondHalf => engine.start_context(&mut aperture, &mut clock, &mut bar1, &mut loader),
    };
    assert_eq!(
        loader.failure.is_some(),
        engine.stage() == Stage::LoadFalcons
    );
    code(aperture.close().and(result))
}

fn teardown(engine: &mut Engine<'_>, device: &Device) -> i32 {
    let (mut io, mut clock) = (device.clone(), device.clone());
    let mut lock = Lock;
    let mut aperture = Aperture::open(&mut io, &mut lock).unwrap();
    let result = engine
        .detach_scratch(aperture.io(), &mut clock)
        .and_then(|()| engine.hold_in_reset(aperture.io()));
    code(aperture.close().and(result))
}

#[test]
fn layout_matches_the_linux_build() {
    assert_eq!(SCRATCH_BYTES, v::SCRATCH_BYTES);
    assert_eq!(SCRATCH_MAPPED_BYTES, v::SCRATCH_MAPPED_BYTES);
    assert_eq!(GRAPHICS_INSTANCE_BYTES, v::GRAPHICS_INSTANCE_BYTES);
    assert_eq!(GOLDEN_BUFFER_BYTES, v::GOLDEN_BUFFER_BYTES);
    assert_eq!(CLONED_CONTEXT_HEADER, v::CLONED_CONTEXT_HEADER);
}

#[test]
fn initialization_matches_linux_on_every_chip() {
    let base = GRAPHICS_VA + channel::GOLDEN_BUFFER_OFFSET as u64;
    let boards = gr_model::boards();
    assert_eq!(boards.len(), v::INITIALIZE.len());
    with_tables(|tables| {
        for ((name, board), expected) in boards.iter().zip(v::INITIALIZE) {
            assert_eq!(*name, expected.name);
            let init = GrInit::new(chip(board), tables);
            let device = Device::new(Model::new(board));
            let (mut io, mut clock) = (device.clone(), device.clone());
            let topology = init.initialize(&mut io, &mut clock);
            let (events, digest) = device.run();
            assert_eq!(
                (code(topology), events, digest),
                expected.initialize,
                "{name}"
            );
            let found = topology.ok().map(|t| {
                let floor = t.floorsweeping();
                (
                    floor.gpc_mask,
                    floor.tpc_masks,
                    t.pes_masks(),
                    t.global_bytes(),
                )
            });
            assert_eq!(found, expected.topology, "{name}");

            device.restart(Fault::None);
            let context = init.initialize_context(&mut io, &mut clock, base);
            let (events, digest) = device.run();
            assert_eq!((code(context), events, digest), expected.context, "{name}");
        }
    });
}

#[test]
fn initialization_matches_linux_on_random_topologies() {
    let base = GRAPHICS_VA + channel::GOLDEN_BUFFER_OFFSET as u64;
    assert_eq!(v::RANDOM.len(), gr_model::RANDOM_BOARDS as usize);
    with_tables(|tables| {
        for (index, expected) in (0..).zip(v::RANDOM) {
            let board = gr_model::random_board(index);
            let init = GrInit::new(chip(&board), tables);
            let device = Device::new(Model::new(&board));
            let (mut io, mut clock) = (device.clone(), device.clone());
            let first = code(init.initialize(&mut io, &mut clock));
            let second = code(init.initialize_context(&mut io, &mut clock, base));
            assert_eq!(
                (first, second, device.run().1),
                *expected,
                "{index}: {board:?}"
            );
        }
    });
    // Both accepted and refused topologies occur.
    assert!(v::RANDOM.iter().filter(|case| case.0 == 0).count() > 100);
    assert!(v::RANDOM.iter().filter(|case| case.0 == -19).count() > 5);
}

fn full(index: usize, board: Board) {
    let expected = &v::FULL[index];
    let name = expected.name;
    with_tables(|tables| {
        let device = Device::new(Model::new(&board).with_vram().recording());
        let mut engine = engine(&board, tables);
        assert_eq!(engine.golden_image(), None);
        let result = start(&mut engine, &device, Part::All);
        let trace = device.take_trace();
        if !expected.trace.is_empty() {
            assert_trace(name, &trace, expected.trace);
        }
        let (events, digest) = device.run();
        assert_eq!((result, events, digest), expected.start, "{name}");
        assert_eq!(engine.stage(), Stage::Ready);
        assert_eq!(device.0.borrow().outside(), 0);
        let golden = engine.golden_image().unwrap();
        let checksum = golden.as_chunks::<4>().0.iter().fold(0u32, |sum, word| {
            sum.rotate_left(5).wrapping_add(u32::from_le_bytes(*word))
        });
        assert_eq!((golden.len(), checksum), expected.golden);

        // The runtime gets nothing while the scratch channel is still on the hardware.
        assert_eq!(engine.resources(SCRATCH), Err(Error::Io));

        device.restart(Fault::None);
        let result = teardown(&mut engine, &device);
        let trace = device.take_trace();
        if !expected.teardown_trace.is_empty() {
            assert_trace(name, &trace, expected.teardown_trace);
        }
        let (events, digest) = device.run();
        assert_eq!((result, events, digest), expected.teardown, "{name}");
        let channel = engine.channel().unwrap();
        assert_eq!(
            (
                channel.chid(),
                channel.runlist(),
                channel.data(),
                channel.runlist_address(),
                channel.userd_bar_va()
            ),
            expected.channel
        );
        let resources = engine.resources(SCRATCH).unwrap();
        assert_eq!(
            (
                resources.vram_limit,
                resources.template,
                resources.template_bytes,
                resources.graphics_runlist
            ),
            expected.resources
        );
        assert_eq!(resources.global_mappings(), expected.global_mappings);
    });
}

#[test]
fn full_bring_up_matches_linux_on_a_gtx_1080_topology() {
    full(0, gr_model::full_gp104());
}

#[test]
fn full_bring_up_matches_linux_on_a_floorswept_topology() {
    full(1, gr_model::floorswept_gp104());
}

#[test]
fn full_bring_up_matches_linux_on_a_gtx_1080_ti() {
    full(2, gr_model::gtx_1080_ti());
}

#[test]
fn unusable_bar1_is_refused_as_on_linux() {
    let boards = gr_model::refused_boards();
    assert_eq!(boards.len(), v::REFUSED.len());
    with_tables(|tables| {
        for ((name, board), expected) in boards.iter().zip(v::REFUSED) {
            let device = Device::new(Model::new(board));
            let mut engine = engine(board, tables);
            let result = start(&mut engine, &device, Part::All);
            let (events, digest) = device.run();
            assert_eq!((result, events, digest), *expected, "{name}");
            assert_eq!(engine.stage(), Stage::Locate);
            assert!(!engine.changed_pmc_enable());
        }
    });
}

fn assert_row(row: &v::Row, start: i32, teardown: i32, device: &Device) {
    let (events, digest) = device.run();
    let found = (start, teardown, events, digest);
    assert_eq!(found, (row.1, row.2, row.3, row.4), "{:x?}", row.0);
}

fn first_half_rows(rows: &[v::Row]) {
    assert!(!rows.is_empty());
    let board = gr_model::sweep_board();
    with_tables(|tables| {
        for row in rows {
            let device = Device::new(Model::new(&board).with_vram());
            device.restart(row.0);
            let mut engine = engine(&board, tables);
            let result = start(&mut engine, &device, Part::FirstHalf);
            let down = teardown(&mut engine, &device);
            assert_row(row, result, down, &device);
        }
    });
}

#[test]
fn faults_before_the_first_vram_write_match_linux() {
    first_half_rows(v::EARLY);
}

#[test]
fn bad_vram_readback_while_staging_matches_linux() {
    first_half_rows(v::STAGING);
}

/// The sweep board with its VRAM staged.
fn staged<'t>(tables: &'t GrTables<'t>) -> (Engine<'t>, Device) {
    let board = gr_model::sweep_board();
    let device = Device::new(Model::new(&board).with_vram());
    let mut engine = engine(&board, tables);
    assert_eq!(start(&mut engine, &device, Part::FirstHalf), 0);
    (engine, device)
}

#[test]
fn every_fault_after_staging_matches_linux() {
    with_tables(|tables| {
        let (engine, device) = staged(tables);
        let mut stages = Vec::new();
        for row in v::SECOND_HALF {
            let device = device.fork();
            device.restart(row.0);
            let mut engine = engine.clone();
            let result = start(&mut engine, &device, Part::SecondHalf);
            let down = teardown(&mut engine, &device);
            assert_row(row, result, down, &device);
            assert_eq!(result == 0, engine.stage() == Stage::Ready, "{:x?}", row.0);
            stages.push(engine.stage());
        }
        // The faults stop the bring-up in every stage it has from here on.
        for stage in [
            Stage::ConfigureMmu,
            Stage::BindBar1,
            Stage::Publish,
            Stage::Initialize,
            Stage::LoadFalcons,
            Stage::StartFalcons,
            Stage::GoldenSave,
            Stage::ContextProbe,
            Stage::Ready,
        ] {
            assert!(stages.contains(&stage), "{stage:?}");
        }
        for errno in [0, -5, -19, -22, -110] {
            assert!(v::SECOND_HALF.iter().any(|row| row.1 == errno), "{errno}");
        }
    });
}

#[test]
fn status_bits_are_tested_as_on_linux() {
    assert!(v::SINGLE_BIT
        .iter()
        .map(|row| row.0)
        .eq(gr_model::TESTED_BITS));
    with_tables(|tables| {
        let (engine, device) = staged(tables);
        for ((register, skip), results, expected) in v::SINGLE_BIT {
            let mut digests = 0;
            for (bit, result) in results.iter().enumerate() {
                let device = device.fork();
                device.restart(Fault::Register(*register, *skip, 1 << bit));
                let mut engine = engine.clone();
                let started = start(&mut engine, &device, Part::SecondHalf);
                let down = teardown(&mut engine, &device);
                assert_eq!((started, down), *result, "{register:#x} bit {bit}");
                digests = gr_model::fold(digests, device.run().1);
            }
            assert_eq!(digests, *expected, "{register:#x}");
        }
    });
}

#[test]
fn every_teardown_fault_matches_linux() {
    with_tables(|tables| {
        let (mut engine, device) = staged(tables);
        assert_eq!(start(&mut engine, &device, Part::SecondHalf), 0);
        for row in v::TEARDOWN {
            let device = device.fork();
            device.restart(row.0);
            let down = teardown(&mut engine.clone(), &device);
            assert_row(row, 0, down, &device);
        }
    });
}

/// The digests notice a single changed bit in any one register write of the bring-up after
/// staging, including the last one.
#[test]
fn a_changed_register_write_is_detected() {
    with_tables(|tables| {
        let (engine, device) = staged(tables);
        let run = |fault| {
            let device = device.fork();
            device.restart(fault);
            let mut engine = engine.clone();
            let result = start(&mut engine, &device, Part::SecondHalf);
            let down = teardown(&mut engine, &device);
            let writes = device.0.borrow().writes();
            (result, down, device.run(), writes)
        };
        let clean = run(Fault::None);
        let expected = &v::SECOND_HALF[0];
        assert_eq!(expected.0, Fault::None);
        assert_eq!(clean.2, (expected.3, expected.4));
        // Every write of the register setup, then a sample of the PRAMIN writes.
        for write in (1..1000)
            .chain((1000..clean.3).step_by(41))
            .chain([clean.3])
        {
            assert_ne!(run(Fault::Write(write)).2 .1, expected.4, "write {write}");
        }
    });
}

#[test]
fn sec2_failures_are_reported_with_their_reason() {
    with_tables(|tables| {
        let (engine, device) = staged(tables);
        let load = |fault| {
            let device = device.fork();
            device.restart(fault);
            let (mut io, mut clock, mut bar1) = (device.clone(), device.clone(), device.clone());
            let mut lock = Lock;
            let mut aperture = Aperture::open(&mut io, &mut lock).unwrap();
            let mut loader = Sec2Loader::default();
            let mut engine = engine.clone();
            let result = engine.start_context(&mut aperture, &mut clock, &mut bar1, &mut loader);
            (result, loader.failure.map(|failure| failure.error))
        };
        assert_eq!(load(Fault::None), (Ok(()), None));
        // A dead SEC2: every message queue read is a PRI error.
        assert_eq!(
            load(Fault::Register(0x8_7a30, 0, gr_model::PRI_ERROR)),
            (Err(Error::Io), Some(QueueError::Malformed))
        );
        // The message queue never moves.
        assert_eq!(
            load(Fault::Register(0x8_7a30, 0, 0x100_0080)),
            (Err(Error::Timeout), Some(QueueError::Timeout))
        );
        // The ACR status word of the first reply, and the falcon id (2, FECS) after it.
        assert_eq!(
            load(Fault::Register(0x8_7ac4, 10, 2)),
            (Err(Error::Io), Some(QueueError::Firmware(2)))
        );
        assert_eq!(
            load(Fault::Register(0x8_7ac4, 8, 5)),
            (Err(Error::Io), Some(QueueError::UnexpectedReply))
        );
        assert_eq!(
            load(Fault::Register(0x8_7ac4, 0, 5)),
            (Err(Error::Io), Some(QueueError::Malformed))
        );
    });
}

#[test]
fn a_bad_scratch_address_or_a_second_start_touches_nothing() {
    let board = gr_model::full_gp104();
    with_tables(|tables| {
        for scratch in [0, SCRATCH + 0x800, (1 << 40) - 0x1000, !0xfff] {
            let device = Device::new(Model::new(&board));
            let init = GrInit::new(chip(&board), tables);
            let mut engine: Engine<'_> = GraphicsEngine::new(init, scratch).unwrap();
            let before = {
                let device = Device::new(Model::new(&board));
                let (mut io, mut lock) = (device.clone(), Lock);
                Aperture::open(&mut io, &mut lock).unwrap().close().unwrap();
                device.run()
            };
            assert_eq!(start(&mut engine, &device, Part::All), -22);
            assert_eq!(device.run(), before);
            assert_eq!(start(&mut engine, &device, Part::All), -16);
            assert_eq!(engine.stage(), Stage::Locate);
            // Nothing to undo.
            device.restart(Fault::None);
            assert_eq!(teardown(&mut engine, &device), 0);
            assert_eq!(device.0.borrow().writes(), 0);
        }
    });
}

#[test]
fn allocation_failure_is_reported_before_any_access() {
    let board = gr_model::full_gp104();
    with_tables(|tables| {
        let init = GrInit::new(chip(&board), tables);
        assert!(GraphicsEngine::<NoMemory>::new(init, SCRATCH).is_err());
    });
    const { assert!(MAX_CONTEXT_BYTES >= 0xb_8b00) };
}

#[test]
fn pmc_enable_restore_checks_the_readback() {
    let device = Device::new(Model::new(&gr_model::full_gp104()));
    let mut io = device.clone();
    assert_eq!(restore_pmc_enable(&mut io, 0x4000_0120), Ok(()));
    assert_eq!(MmioAccess::read32(&io, 0x200), 0x4000_0120);
    device.restart(Fault::Register(0x200, 0, 0));
    assert_eq!(restore_pmc_enable(&mut io, 0x4000_3121), Err(Error::Io));
}

/// From Linux `gp107_userd.rs`; the 32 GiB case is what stock 580.178.04 programs on a Tesla P40.
#[test]
fn userd_pool_sits_at_the_end_of_bar1() {
    const POOL: u64 = USERD_POOL_BYTES as u64;
    assert_eq!(userd_bar1_address(0x40_0000, POOL), Some(0x1f_0000));
    assert_eq!(userd_bar1_address(0x1000_0000, POOL), Some(0x0fdf_0000));
    let address = userd_bar1_address(0x8_0000_0000, POOL).unwrap();
    assert_eq!(0x1000_0000 | (address >> 12), 0x107f_fdf0);
    for aperture in [0, 0x20_0000, 0x3000_0000, 1 << 41] {
        assert_eq!(userd_bar1_address(aperture, POOL), None);
    }
    assert_eq!(userd_bar1_address(0x40_0000, 0x40_0000), None);
}

#[test]
fn only_covered_chips_are_named() {
    assert_eq!(Chip::from_chip_id(0x134), Some(Chip::Gp104));
    for other in [0x130, 0x138, 0x124, 0x140, 0] {
        assert_eq!(Chip::from_chip_id(other), None);
    }
}
