//! Software model of the GR-related hardware, shared by the Linux vector generator
//! (`tools/pascal_vectors_gr` includes this file) and by the tests that replay its output. Only
//! the model and its inputs live here; every expected value comes from running the Linux code.
//!
//! The model answers the way the bring-up needs to get to its end: VRAM behind PRAMIN, BAR1
//! through the page tables of the bound instance block, the SEC2 queues, the FECS methods, the
//! runlist and one compute-class channel that executes the probe's push buffer. It folds every
//! access into a digest, so changing, adding, dropping or reordering a single access changes it.
//!
//! One access pattern is normalized: selecting the PRAMIN window that is already selected (the
//! write and its read-back) is not recorded. The Windows `Aperture::io` forgets the selected
//! window and Linux keeps it, so the Windows side repeats such selections.
//!
//! All data is synthetic. Nothing here comes from NVIDIA firmware.
#![forbid(unsafe_code)]
extern crate std;

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::vec::Vec;

/// VRAM address of the scratch reservation in every case.
pub const SCRATCH: u64 = 0x1_e020_3000;
/// VRAM the model holds from [`SCRATCH`]; other addresses read [`OUTSIDE`].
pub const VRAM_BYTES: usize = 0x110_0000;
/// What VRAM holds before the bring-up.
const DIRTY: u32 = 0x5a5a_a5a5;
const OUTSIDE: u32 = 0xdead_0000;
const MMU_FAULT: u32 = 0xbad0_fb00;
/// A PRI error value.
pub const PRI_ERROR: u32 = 0xbadf_1100;

const SEC2: u32 = 0x8_7000;
const EMEM_BASE: u32 = 0x100_0000;
const FECS: u32 = 0x40_9000;
const MAILBOX0: u32 = FECS + 0x800;
const GR_STATUS: u32 = 0x40_060c;
const GR_ACTIVITY: u32 = 0x40_0700;
const PRAMIN: core::ops::Range<u32> = 0x70_0000..0x71_0000;
const WINDOW: u32 = 0x1700;

/// Registers the bring-up after staging, or the teardown, tests bits of, and how many reads to
/// leave alone first. FECS mailbox 0 is read for its boot, the context bind and the golden save.
pub const TESTED_BITS: [(u32, u32); 13] = [
    (0x1710, 0),
    (0x2284, 0),
    (0x2634, 0),
    (0x7_0000, 0),
    (0x10_0c80, 0),
    (0x40_4170, 0),
    (GR_STATUS, 0),
    (GR_ACTIVITY, 0),
    (FECS + 0x614, 0),
    (0x80_001c, 0),
    (MAILBOX0, 0),
    (MAILBOX0, MAILBOX_READS - 7),
    (MAILBOX0, MAILBOX_READS - 3),
];
/// Reads of FECS mailbox 0 in a clean run; the last four are the golden save, the four before
/// them the bind. The first read of each four belongs to a read-modify-write.
pub const MAILBOX_READS: u32 = 21;

/// Adds one word to a digest.
pub fn fold(digest: u64, word: u64) -> u64 {
    (digest ^ word)
        .wrapping_mul(0x100_0000_01b3)
        .rotate_left(29)
}

/// One modelled board.
#[derive(Clone, Debug)]
pub struct Board {
    /// `PMC_BOOT_42` chip id.
    pub chip: u32,
    /// PCI device and vendor id word (`0x88000`).
    pub pci_id: u32,
    /// A BAR1 fault latched before the bring-up (`0x259c`).
    pub latched_fault: u32,
    /// PES TPC masks of each GPC.
    pub pes: Vec<[u8; 3]>,
    pub rops: u32,
    pub bar1_bytes: u64,
    /// Context image size FECS reports.
    pub main_bytes: u32,
    /// FECS raises its host interrupt while booting.
    pub boot_interrupt: bool,
    /// SEC2 queues start close to their ends and swap descriptors.
    pub wrapped_queues: bool,
}

const FULL_GPC: [u8; 3] = [0x09, 0x12, 0x04];
const FOUR_TPC_GPC: [u8; 3] = [0x01, 0x0a, 0x04];

/// GP104 with 4 GPCs of 5 TPCs (20 SMs), the GTX 1080 configuration.
pub fn full_gp104() -> Board {
    Board {
        chip: 0x134,
        pci_id: 0x1b80_10de,
        latched_fault: 0,
        pes: std::vec![FULL_GPC; 4],
        rops: 8,
        bar1_bytes: 0x1000_0000,
        main_bytes: 0xb_8b00,
        boot_interrupt: true,
        wrapped_queues: false,
    }
}

/// GP104 with GPCs of 5, 4, 5 and 1 TPCs, one PES gone and fewer ROPs.
pub fn floorswept_gp104() -> Board {
    Board {
        pes: std::vec![FULL_GPC, FOUR_TPC_GPC, FULL_GPC, [0x00, 0x02, 0x00]],
        rops: 7,
        bar1_bytes: 0x2_0000_0000,
        main_bytes: 0x9_1004,
        boot_interrupt: false,
        wrapped_queues: true,
        ..full_gp104()
    }
}

/// GTX 1080 Ti (28 SMs) after a cold POST, which takes the GP102 BIF quirk.
pub fn gtx_1080_ti() -> Board {
    Board {
        chip: 0x132,
        pci_id: 0x1b06_10de,
        latched_fault: 0x11,
        pes: std::vec![
            FOUR_TPC_GPC,
            FOUR_TPC_GPC,
            FULL_GPC,
            FULL_GPC,
            FULL_GPC,
            FULL_GPC
        ],
        rops: 11,
        ..full_gp104()
    }
}

/// [`full_gp104`] with a small context image, for the fault sweeps.
pub fn sweep_board() -> Board {
    Board {
        main_bytes: 0x1804,
        ..full_gp104()
    }
}

/// Boards on which the bring-up must stop before it writes anything.
pub fn refused_boards() -> Vec<(&'static str, Board)> {
    let bar1 = |bar1_bytes| Board {
        bar1_bytes,
        ..full_gp104()
    };
    std::vec![
        ("bar1_too_small", bar1(0x20_0000)),
        ("bar1_not_a_power_of_two", bar1(0x3000_0000)),
        ("no_bar1", bar1(0)),
    ]
}

/// The boards whose `initialize` and `initialize_context` traces are recorded.
pub fn boards() -> Vec<(&'static str, Board)> {
    let gp107 = Board {
        chip: 0x137,
        pes: std::vec![[0x07, 0, 0]; 2],
        rops: 4,
        ..full_gp104()
    };
    std::vec![
        ("gp104_4x5", full_gp104()),
        ("gp104_5_4_5_1", floorswept_gp104()),
        ("gp102_28", gtx_1080_ti()),
        ("gp107_2x3", gp107),
    ]
}

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn below(&mut self, bound: u32) -> u32 {
        self.next() % bound
    }
}

/// How many [`random_board`]s the topology digests cover.
pub const RANDOM_BOARDS: u32 = 160;

/// A board with random floorsweeping, all chips in turn. About one in eight is one the driver
/// must refuse (overlapping PES masks, a wide mask or no ROP).
pub fn random_board(index: u32) -> Board {
    let mut random = Random::new(u64::from(index) + 1);
    let chip = [0x134, 0x134, 0x132, 0x136, 0x137][index as usize % 5];
    let (gpc_max, tpc_max, ppcs) = if chip == 0x137 { (2, 3, 1) } else { (6, 5, 3) };
    let gpcs = 1 + random.below(gpc_max);
    let pes = (0..gpcs)
        .map(|_| {
            let mut mask = random.next() & ((1 << tpc_max) - 1);
            if mask == 0 {
                mask = 1;
            }
            let mut pes = [0u8; 3];
            for bit in (0..tpc_max).filter(|bit| mask >> bit & 1 != 0) {
                pes[random.below(ppcs) as usize] |= 1 << bit;
            }
            pes
        })
        .collect();
    let mut board = Board {
        chip,
        pes,
        rops: 1 + random.below(15),
        ..full_gp104()
    };
    match random.below(24) {
        0 => board.pes[0] = [0x03, 0x02, 0x00],
        1 => board.pes[0] = [0x21, 0x00, 0x00],
        2 => board.rops = 0,
        _ => (),
    }
    board
}

/// Synthetic `sw_nonctx`, `sw_ctx`, `sw_bundle_init` and `sw_method_init`, little endian.
#[derive(Clone)]
pub struct Tables {
    pub nonctx: Vec<u8>,
    pub ctx: Vec<u8>,
    pub bundle: Vec<u8>,
    pub method: Vec<u8>,
}

/// Tables with random rows, repeated data words, both kinds of bundle wait and all classes.
pub fn tables() -> Tables {
    fn push(table: &mut Vec<u8>, words: &[u32]) {
        table.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    }
    let mut random = Random::new(0x6772);
    let mut tables = Tables {
        nonctx: Vec::new(),
        ctx: Vec::new(),
        bundle: Vec::new(),
        method: Vec::new(),
    };
    for _ in 0..24 {
        let address = 0x41_7000 + random.below(0x400) * 4;
        push(&mut tables.nonctx, &[address, random.next()]);
        let address = 0x41_6000 + random.below(0x400) * 4;
        push(&mut tables.ctx, &[address, 0, random.next()]);
    }
    let mut data = 0;
    for row in 0..28 {
        if row % 3 != 1 {
            data = random.next();
        }
        let address = match row {
            9 => 0xe100,
            17 => 0x1_e100,
            _ => random.below(0x2_0000) & !0xff,
        };
        push(&mut tables.bundle, &[address, data]);
        let class = [0x902d, 0xc197, 0xc1c0][row as usize % 3];
        push(
            &mut tables.method,
            &[random.below(0x1000) << 16 | class, data],
        );
    }
    tables
}

/// One injected fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// After `skip` reads of the register, every read of it returns the value.
    Register(u32, u32, u32),
    /// The numbered BAR1 map, read or write fails.
    Bar1(u32),
    /// The numbered BAR1 read returns a changed value.
    Bar1Data(u32),
    /// The numbered PRAMIN data read returns a changed value.
    Vram(u32),
    /// FECS reports this context image size.
    MainBytes(u32),
    /// The numbered register write is changed on its way to the device.
    Write(u32),
}

/// `remaining` more reads return `busy`, later ones `done`.
#[derive(Clone, Copy)]
struct Countdown {
    remaining: u32,
    busy: u32,
    done: u32,
}

#[derive(Clone)]
pub struct Model {
    board: Board,
    /// VRAM address of the reservation, [`SCRATCH`] unless [`Model::at`] moved it.
    base: u64,
    regs: HashMap<u32, u32>,
    countdowns: HashMap<u32, Countdown>,
    vram: Rc<Vec<u32>>,
    /// Writes since the model was forked from another one that shares `vram`.
    overlay: HashMap<usize, u32>,
    emem: Vec<u8>,
    emem_position: usize,
    message_head: u32,
    bar1: Option<u64>,
    job: Option<(u32, u64)>,
    fault: Fault,
    fault_reads: u32,
    bar1_operations: u32,
    bar1_reads: u32,
    vram_reads: u32,
    writes: u32,
    selected: Option<u32>,
    skip_select_read: bool,
    outside: u32,
    now_us: u64,
    digest: u64,
    events: u32,
    /// Register reads by address, without PRAMIN.
    pub reads: BTreeMap<u32, u32>,
    /// Accesses other than PRAMIN data and window selection, when recording.
    pub trace: Option<Vec<(u8, u32, u32)>>,
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

impl Model {
    /// The board after the ACR: GR and FIFO idle, two channel slots in use.
    pub fn new(board: &Board) -> Self {
        let mut regs = HashMap::new();
        for (register, value) in [
            (0x200, 0x4000_3121),
            (0x204, 0),
            (0x1700, 0x0000_0040),
            (0x1704, 0x0000_0123),
            (0x1710, 0),
            (0x2100, 0x1000_0000),
            (0x2254, 0x0000_0456),
            (0x2270, 0x0000_0789),
            (0x252c, 0),
            (0x259c, board.latched_fault),
            (0x25a0, 0),
            (0x2630, 0x0000_0005),
            (0x2a04, 0x77),
            // PTOP: GR on runlist 0 with reset bit 12, two copy engines, SEC2 with bit 14.
            (0x2_2700, 0x8000_0003),
            (0x2_2704, 0x0000_1816),
            (0x2_270c, 0x8000_004f),
            (0x2_2710, 0x0020_0c16),
            (0x2_2714, 0x8000_0037),
            (0x2_2718, 0x00a0_1c16),
            (0x8_8000, board.pci_id),
            (0x8_8014, 0xe000_000c),
            (0x8_8018, 0x0000_0002),
            (0x12d0, 0xc000_0000),
            (SEC2 + 0x100, 0x40),
            (FECS + 0x100, 0x40),
            (0x41_a100, 0x10),
            (0x10_0800, 0x0000_0002),
            (0x10_0804, 0x0000_0201),
            (0x10_0c80, 0x0000_0006),
            (0x10_0cc4, 0x0002_0011),
            (0x10_0cc8, 0x0000_0aaa),
            (0x10_0ccc, 0x0000_0bbb),
            (0x40_0100, 0),
            (0x40_0500, 0x0101_0101),
            (GR_STATUS, 0),
            (GR_ACTIVITY, 0),
            (MAILBOX0, 0),
            (FECS + 0xc18, 0),
            (FECS + 0x604, board.pes.len() as u32 | 0x0900),
            (0x12_006c, board.rops | 0x0300),
            (0x80_0008, 0x0000_1111),
            (0x80_0014, 0x0000_0001),
        ] {
            regs.insert(register, value);
        }
        for (gpc, pes) in board.pes.iter().enumerate() {
            let base = 0x50_0000 + gpc as u32 * 0x8000;
            let union = pes.iter().fold(0, |all, mask| all | mask);
            regs.insert(base + 0x2608, union.count_ones() | 0x0003_0000);
            for (ppc, mask) in pes.iter().enumerate() {
                regs.insert(base + 0xc30 + ppc as u32 * 4, u32::from(*mask) | 0x0100);
            }
        }
        Self {
            board: board.clone(),
            base: SCRATCH,
            regs,
            countdowns: HashMap::new(),
            vram: Rc::new(Vec::new()),
            overlay: HashMap::new(),
            emem: std::vec![0; 0x100],
            emem_position: 0,
            message_head: 0,
            bar1: None,
            job: None,
            fault: Fault::None,
            fault_reads: 0,
            bar1_operations: 0,
            bar1_reads: 0,
            vram_reads: 0,
            writes: 0,
            selected: None,
            skip_select_read: false,
            outside: 0,
            now_us: 0,
            digest: 0xcbf2_9ce4_8422_2325,
            events: 0,
            reads: BTreeMap::new(),
            trace: None,
        }
    }

    pub fn with_vram(mut self) -> Self {
        self.vram = Rc::new(std::vec![DIRTY; VRAM_BYTES / 4]);
        self
    }

    /// Moves the reservation, for the test that joins this model with the ACR one.
    #[allow(dead_code)]
    pub fn at(mut self, base: u64) -> Self {
        self.base = base;
        self
    }

    /// Whether the reservation holds what it held before the bring-up.
    #[allow(dead_code)]
    pub fn vram_is_original(&self) -> bool {
        self.overlay.is_empty() && self.vram.iter().all(|&word| word == DIRTY)
    }

    pub fn recording(mut self) -> Self {
        self.trace = Some(Vec::new());
        self
    }

    /// Restarts the digest and the fault counters, and injects `fault` from here on.
    pub fn restart(&mut self, fault: Fault) {
        self.fault = fault;
        self.fault_reads = 0;
        self.bar1_operations = 0;
        self.bar1_reads = 0;
        self.vram_reads = 0;
        self.writes = 0;
        self.digest = 0xcbf2_9ce4_8422_2325;
        self.events = 0;
        self.reads.clear();
    }

    /// `(recorded accesses, digest)`.
    pub fn digest(&self) -> (u32, u64) {
        (self.events, self.digest)
    }

    // The next three counts tell the generator how many faults of a kind there are to inject.

    #[allow(dead_code)]
    pub fn bar1_operations(&self) -> u32 {
        self.bar1_operations
    }

    #[allow(dead_code)]
    pub fn bar1_reads(&self) -> u32 {
        self.bar1_reads
    }

    #[allow(dead_code)]
    pub fn vram_reads(&self) -> u32 {
        self.vram_reads
    }

    pub fn writes(&self) -> u32 {
        self.writes
    }

    /// PRAMIN and engine accesses to VRAM the reservation does not cover.
    pub fn outside(&self) -> u32 {
        self.outside
    }

    pub fn now_us(&self) -> u64 {
        self.now_us
    }

    fn record(&mut self, kind: u8, address: u32, value: u32) {
        for part in [u64::from(address) << 8 | u64::from(kind), u64::from(value)] {
            self.digest = fold(self.digest, part);
        }
        self.events += 1;
        if let Some(trace) = &mut self.trace {
            if !PRAMIN.contains(&address) && address != WINDOW {
                trace.push((kind, address, value));
            }
        }
    }

    pub fn delay(&mut self, us: u32) {
        self.now_us += u64::from(us);
        self.record(b'D', us, 0);
    }

    /// The PRAMIN lock was taken (`b'L'`) or released (`b'U'`). Linux takes it only for a shared
    /// aperture, which the bring-up does not use, so no vector has it.
    #[allow(dead_code)]
    pub fn lock(&mut self, kind: u8) {
        self.record(kind, 0, 0);
    }

    // VRAM

    pub fn vram(&mut self, address: u64) -> u32 {
        let index = (address.wrapping_sub(self.base) / 4) as usize;
        if let Some(value) = self.overlay.get(&index) {
            return *value;
        }
        match self.vram.get(index) {
            Some(value) => *value,
            None => {
                self.outside += 1;
                OUTSIDE
            }
        }
    }

    pub fn store(&mut self, address: u64, value: u32) {
        let index = (address.wrapping_sub(self.base) / 4) as usize;
        if index >= self.vram.len() {
            self.outside += 1;
        } else if let Some(vram) = Rc::get_mut(&mut self.vram) {
            vram[index] = value;
        } else {
            self.overlay.insert(index, value);
        }
    }

    fn entry(&mut self, address: u64) -> u64 {
        u64::from(self.vram(address)) | u64::from(self.vram(address + 4)) << 32
    }

    /// Pascal v2 walk of the address space of the instance block at `instance`.
    pub fn translate(&mut self, instance: u64, va: u64) -> Option<u64> {
        let pdb = self.entry(instance + 0x200);
        if pdb & 0xc00 != 0xc00 {
            return None;
        }
        let mut table = pdb & !0xfff;
        for (shift, mask) in [(47, 3), (38, 0x1ff), (29, 0x1ff)] {
            let entry = self.entry(table + (va >> shift & mask) * 8);
            if entry & 7 != 2 {
                return None;
            }
            table = (entry & !0xf) << 4;
        }
        let entry = self.entry(table + (va >> 21 & 0xff) * 16 + 8);
        if entry & 7 != 2 {
            return None;
        }
        table = (entry & !0xf) << 4;
        let entry = self.entry(table + (va >> 12 & 0x1ff) * 8);
        (entry & 1 != 0).then_some((entry & !0xff) << 4 | va & 0xfff)
    }

    // Registers

    fn reg(&self, address: u32) -> u32 {
        self.regs
            .get(&address)
            .copied()
            .unwrap_or_else(|| match address {
                // Unknown GR registers hold something, so read-modify-write is visible.
                0x40_0000..0x60_0000 => address.wrapping_mul(0x9e37_79b1) >> 4,
                _ => 0,
            })
    }

    fn after(&mut self, register: u32, remaining: u32, busy: u32, done: u32) {
        self.countdowns.insert(
            register,
            Countdown {
                remaining,
                busy,
                done,
            },
        );
    }

    fn device_read(&mut self, address: u32) -> u32 {
        if PRAMIN.contains(&address) {
            let window = u64::from(self.reg(WINDOW));
            let value = self.vram(window << 16 | u64::from(address & 0xffff));
            self.vram_reads += 1;
            let changed = self.fault == Fault::Vram(self.vram_reads);
            return value ^ u32::from(changed);
        }
        if let Some(mut countdown) = self.countdowns.get(&address).copied() {
            if countdown.remaining > 0 {
                countdown.remaining -= 1;
                self.countdowns.insert(address, countdown);
                return countdown.busy;
            }
            self.countdowns.remove(&address);
            self.regs.insert(address, countdown.done);
        }
        match address {
            0x10_0c80 => self.reg(address) | 0x00ff_8000,
            0x40_0100 => {
                self.run_job();
                self.reg(address)
            }
            _ if address == SEC2 + 0xac4 => {
                let value = word(&self.emem, self.emem_position);
                self.emem_position = (self.emem_position + 4) % self.emem.len();
                value
            }
            _ => self.reg(address),
        }
    }

    pub fn read(&mut self, address: u32) -> u32 {
        let mut value = self.device_read(address);
        if let Fault::Register(register, skip, forced) = self.fault {
            if register == address {
                self.fault_reads += 1;
                if self.fault_reads > skip {
                    value = forced;
                }
            }
        }
        if !PRAMIN.contains(&address) {
            *self.reads.entry(address).or_default() += 1;
        }
        if address == WINDOW && core::mem::take(&mut self.skip_select_read) {
            return value;
        }
        self.record(b'R', address, value);
        value
    }

    pub fn write(&mut self, address: u32, mut value: u32) {
        if address == WINDOW {
            if self.selected == Some(value) {
                self.skip_select_read = true;
                self.regs.insert(WINDOW, value);
                return;
            }
            self.selected = Some(value);
        }
        self.writes += 1;
        if self.fault == Fault::Write(self.writes) {
            value ^= 1;
        }
        self.record(b'W', address, value);
        self.device_write(address, value);
    }

    fn device_write(&mut self, address: u32, value: u32) {
        if PRAMIN.contains(&address) {
            let window = u64::from(self.reg(WINDOW));
            self.store(window << 16 | u64::from(address & 0xffff), value);
            return;
        }
        let previous = self.reg(address);
        self.countdowns.remove(&address);
        self.regs.insert(address, value);
        match address {
            0x1704 => self.after(0x1710, 1, 2, 0),
            // Write one to clear.
            0x2100 | 0x259c | 0x40_0100 => {
                self.regs.insert(address, previous & !value);
            }
            0x40_9c20 => {
                let pending = self.reg(FECS + 0xc18);
                self.regs.insert(FECS + 0xc18, pending & !value);
            }
            0x2274 => {
                let (runlist, count) = (value >> 20 & 15, value & 0xffff);
                self.after(0x2284 + runlist * 8, 2, 0x0010_0000 | count, count);
            }
            0x2634 => self.after(address, 2, value | 0x0010_0000, value),
            0x7_0000 => self.after(address, 2, value | 2, 0),
            0x40_0500 => self.after(GR_STATUS, 2, 1, 0),
            0x40_0200 => {
                self.after(GR_ACTIVITY, 1, 4, 0);
                if value as u16 == 0xe100 {
                    self.after(GR_STATUS, 2, 1, 0);
                }
            }
            0x40_4170 => self.after(address, 1, value | 0x10, value & !0x10),
            0x40_9504 => self.fecs_method(value),
            0x40_9100 | 0x40_9130 if value == 2 => {
                self.after(MAILBOX0, 3, 0, 1);
                if self.board.boot_interrupt {
                    self.regs.insert(FECS + 0xc18, 0x0008_0000);
                    self.regs.insert(FECS + 0x818, 0x18);
                }
            }
            _ => self.sec2_write(address, value),
        }
    }

    // FECS

    fn fecs_method(&mut self, method: u32) {
        let data = self.reg(FECS + 0x500);
        let mailbox = self.reg(MAILBOX0);
        let reply = match method {
            0x10 => match self.fault {
                Fault::MainBytes(bytes) => bytes,
                _ => self.board.main_bytes,
            },
            0x16 => 0x1_2300,
            0x25 => 0x4500,
            0x03 => {
                self.regs.insert(FECS + 0xb00, data);
                mailbox | 0x10
            }
            0x09 => {
                self.save_context(u64::from(data & 0x0fff_ffff) << 12);
                mailbox | 1
            }
            _ => return,
        };
        self.after(MAILBOX0, 2, mailbox, reply);
    }

    fn save_context(&mut self, instance: u64) {
        let va = self.entry(instance + 0x210) & !0xfff;
        for page in (0..u64::from(self.board.main_bytes)).step_by(0x1000) {
            let Some(physical) = self.translate(instance, va + page) else {
                return;
            };
            for offset in (page..u64::from(self.board.main_bytes).min(page + 0x1000)).step_by(4) {
                if offset % 12 == 0 {
                    let value = (offset as u32).wrapping_mul(0x9e37_79b1) | 1;
                    self.store(physical + (offset - page), value);
                }
            }
        }
    }

    // SEC2: command ring at 0x00, message ring at 0x80, 128 bytes each.

    fn sec2_write(&mut self, address: u32, value: u32) {
        match address.wrapping_sub(SEC2) {
            0x100 | 0x130 if value == 2 => {
                let wrapped = self.board.wrapped_queues;
                let command: [u8; 8] = [0, 0, 0, 1, 0x80, 0, 0, 0];
                let message: [u8; 8] = [0x80, 0, 0, 1, 0x80, 0, 0, 1];
                let tail = if wrapped { 0xd0 } else { 0x80 };
                self.emem[tail..tail + 8].copy_from_slice(&[1, 32, 0, 0, 0, 2, 0, 0]);
                let (first, second) = if wrapped {
                    (message, command)
                } else {
                    (command, message)
                };
                self.emem[tail + 8..tail + 16].copy_from_slice(&first);
                self.emem[tail + 16..tail + 24].copy_from_slice(&second);
                let position = EMEM_BASE + if wrapped { 0x70 } else { 0 };
                self.regs.insert(SEC2 + 0xa00, position);
                self.regs.insert(SEC2 + 0xa04, position);
                let tail = EMEM_BASE + tail as u32;
                self.regs.insert(SEC2 + 0xa34, tail);
                self.message_head = tail + 32;
                self.after(SEC2 + 0xa30, 2, tail, tail + 32);
            }
            0xac0 => self.emem_position = (value & 0xff) as usize,
            0xac4 => {
                let at = self.emem_position;
                self.emem[at..at + 4].copy_from_slice(&value.to_le_bytes());
                self.emem_position = (at + 4) % self.emem.len();
            }
            0xa00 => {
                let mut at = (self.reg(SEC2 + 0xa04) & 0x7c) as usize;
                if self.emem[at] == 0 {
                    at = 0;
                }
                let (sequence, falcon) = (self.emem[at + 3], self.emem[at + 12]);
                self.regs.insert(SEC2 + 0xa04, value);
                let previous = self.message_head;
                let start = if EMEM_BASE + 0x100 - previous < 20 {
                    EMEM_BASE + 0x80
                } else {
                    previous
                };
                let reply = (start & 0xff) as usize;
                self.emem[reply..reply + 16].fill(0);
                self.emem[reply..reply + 4].copy_from_slice(&[8, 16, 0, sequence]);
                self.emem[reply + 12] = falcon;
                self.message_head = start + 16;
                self.after(SEC2 + 0xa30, 1, previous, start + 16);
            }
            _ => (),
        }
    }

    // BAR1

    fn bar1_fails(&mut self) -> bool {
        self.bar1_operations += 1;
        self.fault == Fault::Bar1(self.bar1_operations)
    }

    pub fn bar1_bytes(&self) -> u64 {
        self.board.bar1_bytes
    }

    pub fn bar1_map(&mut self, offset: u64, bytes: u64) -> Result<(), ()> {
        self.record(b'M', (offset >> 12) as u32, bytes as u32);
        if self.bar1_fails()
            || self.bar1.is_some()
            || (offset | bytes) & 0xfff != 0
            || offset + bytes > self.board.bar1_bytes
        {
            return Err(());
        }
        self.bar1 = Some(offset);
        Ok(())
    }

    pub fn bar1_unmap(&mut self) {
        self.record(b'm', 0, 0);
        self.bar1 = None;
    }

    fn bar1_physical(&mut self, offset: u64) -> Option<u64> {
        let block = self.reg(0x1704);
        if block & 0x8000_0000 == 0 || offset >= 0x1000 {
            return None;
        }
        let va = self.bar1? + offset;
        self.translate(u64::from(block & 0x0fff_ffff) << 12, va)
    }

    pub fn bar1_read(&mut self, offset: u64) -> Result<u32, ()> {
        let failed = self.bar1_fails();
        self.bar1_reads += 1;
        let mut value = match self.bar1_physical(offset) {
            Some(physical) => self.vram(physical),
            None => MMU_FAULT,
        };
        if self.fault == Fault::Bar1Data(self.bar1_reads) {
            value ^= 1;
        }
        self.record(b'r', offset as u32, value);
        if failed {
            return Err(());
        }
        Ok(value)
    }

    pub fn bar1_write(&mut self, offset: u64, value: u32) -> Result<(), ()> {
        self.record(b'w', offset as u32, value);
        if self.bar1_fails() {
            return Err(());
        }
        if let Some(physical) = self.bar1_physical(offset) {
            self.store(physical, value);
            self.ring(physical);
        }
        Ok(())
    }

    // Host and compute engine

    /// A USERD write: if it is `GP_PUT` of a channel that is enabled and on the submitted
    /// runlist, the channel runs a few polls later.
    fn ring(&mut self, physical: u64) {
        for chid in 0..128 {
            let channel = self.reg(0x80_0000 + chid * 8);
            if channel & 0x8000_0000 == 0 {
                continue;
            }
            let instance = u64::from(channel & 0x0fff_ffff) << 12;
            if self.entry(instance + 8) + 0x8c != physical {
                continue;
            }
            let runlist = u64::from(self.reg(0x2270)) << 12;
            let group = self.vram(runlist);
            let listed = [self.vram(runlist + 8), self.vram(runlist + 12)];
            if group & 0x2fff == 0x2000 | chid && listed == [chid, channel & 0x0fff_ffff] {
                self.job = Some((3, instance));
            }
        }
    }

    fn run_job(&mut self) {
        let Some((polls, instance)) = self.job else {
            return;
        };
        if polls > 0 {
            self.job = Some((polls - 1, instance));
            return;
        }
        self.job = None;
        let _ = self.execute(instance);
    }

    /// Runs the first GPFIFO entry: incrementing methods of class C1C0, of which it knows the
    /// inline-to-memory line.
    fn execute(&mut self, instance: u64) -> Option<()> {
        let gpfifo = u64::from(self.vram(instance + 0x48))
            | u64::from(self.vram(instance + 0x4c) & 0xff) << 32;
        let gpfifo = self.translate(instance, gpfifo)?;
        let low = self.vram(gpfifo);
        let high = self.vram(gpfifo + 4);
        let push = self.translate(instance, u64::from(high & 0xff) << 32 | u64::from(low))?;
        let count = high >> 10 & 0x1f_ffff;
        let mut methods = BTreeMap::new();
        let mut at = 0;
        while at < count {
            let header = self.vram(push + u64::from(at) * 4);
            let (method, length) = ((header & 0x1fff) << 2, header >> 16 & 0x1fff);
            for index in 0..length {
                let value = self.vram(push + u64::from(at + 1 + index) * 4);
                methods.insert(method + index * 4, value);
            }
            at += 1 + length;
        }
        if methods.get(&0) != Some(&0xc1c0) || methods.get(&0x180) != Some(&4) {
            return None;
        }
        let output = u64::from(*methods.get(&0x188)?) << 32 | u64::from(*methods.get(&0x18c)?);
        let output = self.translate(instance, output)?;
        self.store(output, *methods.get(&0x1b4)?);
        let userd = self.entry(instance + 8);
        self.store(userd + 0x88, 1);
        self.regs
            .insert(FECS + 0xb00, 0x8000_0000 | (instance >> 12) as u32);
        Some(())
    }
}
