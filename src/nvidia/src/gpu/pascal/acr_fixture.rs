//! Inputs shared by the ACR tests and their Linux oracle: synthetic firmware files, a modelled
//! device, and the list of cases.
//!
//! `tools/pascal_vectors_acr` compiles this same file, runs the verbatim Linux functions on it
//! and writes their results to `*_vectors.rs`; the tests run the port on it. So this file must
//! not use anything of either crate. All firmware content comes from [`Rng`]; no byte is
//! NVIDIA's.
#![allow(dead_code)]

extern crate std;

use std::collections::BTreeMap;
use std::vec::Vec;

// ------------------------------------------------------------------ helpers

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
    pub fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }
}

/// FNV-1a, 64 bits.
#[derive(Clone, Copy)]
pub struct Hash(pub u64);

impl Hash {
    pub fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    pub fn byte(&mut self, byte: u8) {
        self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
    pub fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.byte(byte);
        }
    }
    pub fn word(&mut self, word: u32) {
        self.0 = (self.0 ^ u64::from(word)).wrapping_mul(0x100_0000_01b3);
        self.0 ^= self.0 >> 29;
    }
}

pub fn put(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_all(bytes: &mut [u8], offset: usize, values: &[u32]) {
    for (index, &value) in values.iter().enumerate() {
        put(bytes, offset + index * 4, value);
    }
}

// ------------------------------------------------------------------ synthetic files

/// The `0x10de` container with its header at 0x20 and its image at 0x100.
fn container(header: &[u32], image: &[u8]) -> Vec<u8> {
    let mut file = std::vec![0u8; 0x100 + image.len()];
    let total = file.len() as u32;
    put_all(
        &mut file,
        0,
        &[0x10de, 1, total, 0x20, 0x100, image.len() as u32],
    );
    put_all(&mut file, 0x20, header);
    file[0x100..].copy_from_slice(image);
    file
}

/// `acr/bl.bin`: 0x200 bytes of code started at 0xfd00.
pub fn acr_bootloader(seed: u64, code_bytes: u32) -> Vec<u8> {
    let image = Rng(seed).bytes(code_bytes as usize);
    container(&[0xfd, 0, 0, code_bytes, 0, 0], &image)
}

/// Segments of the ACR image: plain code, secure code, data.
pub const ACR_PLAIN: (u32, u32) = (0, 0x100);
pub const ACR_SECURE: (u32, u32) = (0x100, 0x500);
pub const ACR_DATA: (u32, u32) = (0x600, 0x300);
pub const ACR_PATCH: u32 = 0x650;

/// An ACR image as its raw records: image, layout, production and debug signature, patch
/// location, patch index.
pub type Records = [Vec<u8>; 6];

/// The segments of one ACR image and its signature slot.
#[derive(Clone, Copy)]
pub struct Shape {
    pub bytes: u32,
    pub data: (u32, u32),
    pub secure: (u32, u32),
    /// The two words behind the secure segment, which nothing reads.
    pub tail: [u32; 2],
    pub patch: u32,
}

/// The small shape most cases use.
pub const SMALL: Shape = Shape {
    bytes: ACR_DATA.0 + ACR_DATA.1,
    data: ACR_DATA,
    secure: ACR_SECURE,
    tail: [0, 0],
    patch: ACR_PATCH,
};

const fn shape(bytes: u32, data: (u32, u32), secure_bytes: u32, patch: u32) -> Shape {
    Shape {
        bytes,
        data,
        secure: (0x100, secure_bytes),
        tail: [0x100, 0],
        patch,
    }
}

/// The shapes (not the contents) of the three R580 load and unload pairs for GP104: default,
/// scratch, display.
pub const PAIRS: [[Shape; 2]; 3] = [
    [
        shape(17152, (0x2b00, 0x1000), 0x2a00, 0x3a20),
        shape(5376, (0xf00, 0x600), 0xe00, 0x1410),
    ],
    [
        shape(15616, (0x2600, 0xf00), 0x2500, 0x3410),
        shape(2816, (0xa00, 0x100), 0x900, 0xa00),
    ],
    [
        shape(16640, (0x2900, 0x1000), 0x2800, 0x3820),
        shape(2816, (0xa00, 0x100), 0x900, 0xa00),
    ],
];

pub fn acr_records(seed: u64, shape: Shape) -> Records {
    let mut rng = Rng(seed);
    let Shape {
        bytes,
        data,
        secure,
        tail,
        patch,
    } = shape;
    let image = rng.bytes(bytes as usize);
    let signatures = [rng.bytes(16), rng.bytes(16)];
    let mut layout = std::vec![0u8; 36];
    let words = [
        ACR_PLAIN.0,
        ACR_PLAIN.1,
        data.0,
        data.1,
        1,
        secure.0,
        secure.1,
        tail[0],
        tail[1],
    ];
    put_all(&mut layout, 0, &words);
    let [debug, production] = signatures;
    [
        image,
        layout,
        production,
        debug,
        patch.to_le_bytes().to_vec(),
        std::vec![0u8; 4],
    ]
}

/// The same image as linux-firmware `acr/ucode_load.bin` or `acr/ucode_unload.bin`.
pub fn acr_file(records: &Records) -> Vec<u8> {
    let [image, layout, production, debug, patch_location, patch_index] = records;
    // Debug and production signature, patch location and index, load header.
    let mut file = container(&[0x80, 16, 0x90, 16, 0xa0, 0xa4, 0xb0, 0x24], image);
    for (offset, bytes) in [
        (0x80, debug),
        (0x90, production),
        (0xa0, patch_location),
        (0xa4, patch_index),
        (0xb0, layout),
    ] {
        file[offset..offset + bytes.len()].copy_from_slice(bytes);
    }
    file
}

pub fn acr_ucode(seed: u64) -> Vec<u8> {
    acr_file(&acr_records(seed, SMALL))
}

fn ls_signature(rng: &mut Rng, falcon: u32) -> Vec<u8> {
    let mut signature = rng.bytes(192);
    put_all(&mut signature, 64, &[1, 1, falcon, 1, 3, 0]);
    signature
}

/// Bootloader, instructions, data, signature.
pub type GraphicsFiles = [Vec<u8>; 4];

pub fn graphics_files(seed: u64, falcon: u32, code: usize, data: usize) -> GraphicsFiles {
    let mut rng = Rng(seed);
    let image = rng.bytes(0x200);
    let mut bootloader = container(&[0x7e, 0, 0, 0x1c1, 0, 0], &image);
    // The fields `compose` reads directly: header, image start, image size.
    put_all(&mut bootloader, 12, &[0x20, 0x100, 0x200]);
    let instructions = rng.bytes(code);
    let data = rng.bytes(data);
    let signature = ls_signature(&mut rng, falcon);
    [bootloader, instructions, data, signature]
}

/// Descriptor, image, signature.
pub fn sec2_files(seed: u64, code: u32, data: u32) -> [Vec<u8>; 3] {
    let mut rng = Rng(seed);
    let mut descriptor = std::vec![0u8; 0x294];
    let code_span = code.next_multiple_of(256);
    let app = code_span + data.next_multiple_of(256);
    put(&mut descriptor, 0, 0x294);
    put_all(
        &mut descriptor,
        84,
        &[
            0x2e5, 0x4200, 0, 0x300, app, 0, 0x40, 0, 0, code, code_span, data,
        ],
    );
    let image = rng.bytes((0x300 + app) as usize);
    let signature = ls_signature(&mut rng, 7);
    [descriptor, image, signature]
}

/// `nvdec/scrubber.bin`: 256 bytes of plain code, `secure` bytes of secure code, 256 bytes of
/// data that hold the signature slot.
pub fn scrubber_file(seed: u64, secure: u32) -> Vec<u8> {
    let mut rng = Rng(seed);
    let image = rng.bytes((0x200 + secure) as usize);
    let mut file = container(&[0x80, 16, 0x90, 16, 0xa0, 0xa4, 0xb0, 0x24], &image);
    file[0x80..0xa0].copy_from_slice(&rng.bytes(32));
    put_all(&mut file, 0xa0, &[0x110 + secure, 0]);
    put_all(
        &mut file,
        0xb0,
        &[0, 0x100, 0x100 + secure, 0x100, 1, 0x100, secure],
    );
    file
}

/// Load and unload image with the shapes of `PAIRS[pair]`.
pub fn pair_records(pair: usize) -> [Records; 2] {
    let [load, unload] = PAIRS[pair];
    let seed = 40 + 2 * pair as u64;
    [acr_records(seed, load), acr_records(seed + 1, unload)]
}

/// Every file of one chip, all synthetic.
pub struct Files {
    pub fecs: GraphicsFiles,
    pub gpccs: GraphicsFiles,
    pub sec2: [Vec<u8>; 3],
    pub load: Vec<u8>,
    pub load_bootloader: Vec<u8>,
    pub unload: Vec<u8>,
    pub unload_bootloader: Vec<u8>,
    pub scrubber: Vec<u8>,
}

impl Files {
    /// With ACR images of the shape of `PAIRS[pair]`.
    pub fn of(pair: Option<usize>) -> Self {
        let mut files = Self::new();
        if let Some(records) = pair.map(pair_records) {
            [files.load, files.unload] = records.each_ref().map(acr_file);
        }
        files
    }

    pub fn new() -> Self {
        Self {
            fecs: graphics_files(1, 2, 0x1234, 0x6fc),
            gpccs: graphics_files(2, 3, 0xb01, 0x208),
            sec2: sec2_files(3, 0x1a40, 0x780),
            load: acr_ucode(4),
            load_bootloader: acr_bootloader(5, 0x200),
            unload: acr_ucode(6),
            unload_bootloader: acr_bootloader(7, 0x100),
            scrubber: scrubber_file(8, 0x200),
        }
    }

    /// By linux-firmware name without directory of the chip.
    pub fn by_name(&self, name: &str) -> Option<&[u8]> {
        Some(match name {
            "gr/fecs_bl" => &self.fecs[0],
            "gr/fecs_inst" => &self.fecs[1],
            "gr/fecs_data" => &self.fecs[2],
            "gr/fecs_sig" => &self.fecs[3],
            "gr/gpccs_bl" => &self.gpccs[0],
            "gr/gpccs_inst" => &self.gpccs[1],
            "gr/gpccs_data" => &self.gpccs[2],
            "gr/gpccs_sig" => &self.gpccs[3],
            "sec2/desc-1" => &self.sec2[0],
            "sec2/image-1" => &self.sec2[1],
            "sec2/sig-1" => &self.sec2[2],
            "acr/ucode_load" => &self.load,
            "acr/bl" => &self.load_bootloader,
            "acr/ucode_unload" => &self.unload,
            "acr/unload_bl" => &self.unload_bootloader,
            "nvdec/scrubber" => &self.scrubber,
            _ => return None,
        })
    }
}

/// Changes one to three words of `file` in `header`, or cuts its end. Values are the ones that
/// parsers get wrong: limits, neighbours of the old value, single bits.
pub fn mutate(file: &mut Vec<u8>, header: core::ops::Range<usize>, rng: &mut Rng) {
    if rng.below(12) == 0 {
        let cut = rng.below(file.len().min(0x120)) + 1;
        file.truncate(file.len() - cut);
    }
    for _ in 0..=rng.below(3) {
        let words = header.len() / 4;
        let offset = header.start + rng.below(words) * 4;
        if offset + 4 > file.len() {
            continue;
        }
        let old = u32::from_le_bytes([
            file[offset],
            file[offset + 1],
            file[offset + 2],
            file[offset + 3],
        ]);
        let value = match rng.below(10) {
            0 => 0,
            1 => u32::MAX,
            2 => 0x8000_0000,
            3 => old.wrapping_add(1),
            4 => old.wrapping_sub(1),
            5 => old.wrapping_add(4),
            6 => old.wrapping_add(0x100),
            7 => old.wrapping_sub(0x100),
            8 => old ^ (1 << rng.below(32)),
            _ => file.len() as u32,
        };
        put(file, offset, value);
    }
}

// ------------------------------------------------------------------ mutated inputs

pub const ACR_MUTATIONS: usize = 600;

/// A changed ACR image and bootloader. The first one is unchanged.
pub fn acr_mutation(index: usize) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Rng(0xacc0 + index as u64);
    let (mut ucode, mut boot) = (acr_ucode(20), acr_bootloader(21, 0x200));
    if index > 0 {
        if rng.below(4) == 0 {
            mutate(&mut boot, 0..0x38, &mut rng);
        } else {
            // Container and header (0..0x40) or the records it points to (0xa0..0xd4).
            let header = if rng.below(2) == 0 {
                0..0x40
            } else {
                0xa0..0xd4
            };
            mutate(&mut ucode, header, &mut rng);
        }
    }
    (ucode, boot)
}

pub const STOCK_MUTATIONS: usize = 300;

/// Changed stock records and bootloader. The first one is unchanged.
pub fn stock_mutation(index: usize) -> (Records, Vec<u8>) {
    let mut rng = Rng(0x570c + index as u64);
    let (mut records, mut boot) = (acr_records(22, SMALL), acr_bootloader(23, 0x100));
    if index > 0 {
        match rng.below(8) {
            0 => mutate(&mut boot, 0..0x38, &mut rng),
            1 => {
                let record = rng.below(6);
                records[record].push(0);
            }
            2 => {
                let record = rng.below(6);
                records[record].pop();
            }
            3 => mutate(&mut records[4], 0..4, &mut rng),
            4 => mutate(&mut records[5], 0..4, &mut rng),
            _ => mutate(&mut records[1], 0..36, &mut rng),
        }
    }
    (records, boot)
}

/// Region placements for `prepare_load`: shadow, protected, size. The first is valid.
pub const PLACEMENTS: [(u64, u64, u32); 11] = [
    (0x1_f800_0000, 0x1_f804_0000, 0x4_0000),
    (0x2_b800_0000, 0x2_b810_0000, 0x10_0000),
    (0x1_f800_0000, 0x1_f808_0000, 0x4_0000),
    (0x1_f800_0000, 0x1_f800_0000, 0),
    (0x1_f802_0000, 0x1_f806_0000, 0x4_0000),
    (0x1_f800_0000, 0x1_f802_0000, 0x2_0000),
    (0xff_fff8_0000, 0xff_fffc_0000, 0x4_0000),
    (0xff_fff4_0000, 0xff_fff8_0000, 0x4_0000),
    (0x100_0000_0000, 0x100_0004_0000, 0x4_0000),
    (u64::MAX - 0x7_ffff, u64::MAX - 0x3_ffff, 0x4_0000),
    (0x1_f804_0000, 0x1_f800_0000, 0x4_0000),
];

/// Falcon image addresses for `boot_descriptor`. The first is the one the driver uses.
pub const IMAGE_ADDRESSES: [u64; 5] = [0x10000, 0x1_2345_6700, 0x10080, u64::MAX - 0xff, 0];

pub const WPR_MUTATIONS: usize = 500;

/// Changed WPR clients: FECS, GPCCS, SEC2. The first are sizes, not mutations.
pub fn wpr_mutation(index: usize) -> (GraphicsFiles, GraphicsFiles, [Vec<u8>; 3]) {
    let mut rng = Rng(0x3b9 + index as u64);
    let (code, data) = [
        (0x1234, 0x6fc),
        (0x100, 0x100),
        (0x101, 1),
        (1, 0xfff),
        (0x2_0000, 0x1000),
        (0x4_0000, 0x1000),
    ][if index < 6 { index } else { 0 }];
    let mut fecs = graphics_files(30, 2, code, data);
    let mut gpccs = graphics_files(31, 3, 0xb01, 0x208);
    let mut sec2 = sec2_files(32, 0x1a40, 0x780);
    if index >= 6 {
        let graphics = if rng.below(2) == 0 {
            &mut fecs
        } else {
            &mut gpccs
        };
        match rng.below(8) {
            0 => mutate(&mut graphics[0], 12..24, &mut rng),
            1 => mutate(&mut graphics[0], 0x20..0x38, &mut rng),
            2 => mutate(&mut graphics[3], 64..88, &mut rng),
            3 => {
                let part = 1 + rng.below(2);
                graphics[part].clear();
            }
            4 => mutate(&mut sec2[2], 64..88, &mut rng),
            _ => mutate(&mut sec2[0], 80..132, &mut rng),
        }
    }
    (fecs, gpccs, sec2)
}

/// Protected addresses for `compose`. The first is valid.
pub const WPR_ADDRESSES: [u64; 4] = [0x1_f804_0000, 0x1_f802_0000, u64::MAX - 0x3_ffff, 0];

pub const SCRUB_MUTATIONS: usize = 400;

/// A changed scrubber file. The first ones are sizes, not mutations.
pub fn scrub_mutation(index: usize) -> Vec<u8> {
    let mut rng = Rng(0x5c2b + index as u64);
    let mut file = scrubber_file(40, [0x200, 0x100, 0x900][if index < 3 { index } else { 0 }]);
    if index >= 3 {
        let header = if rng.below(2) == 0 {
            0..0x40
        } else {
            0xa0..0xcc
        };
        mutate(&mut file, header, &mut rng);
    }
    file
}

// ------------------------------------------------------------------ modelled device

pub const SEC2: u32 = 0x8_7000;
pub const PMU: u32 = 0x10_a000;
pub const NVDEC: u32 = 0x8_4000;
const PMC_ENABLE: u32 = 0x200;
const PRAMIN_WINDOW: u32 = 0x1700;
const PRAMIN: u32 = 0x70_0000;
const PRAMIN_END: u32 = 0x71_0000;
const TOP: u32 = 0x2_2700;
const VPR_INFO: u32 = 0x10_0cd0;
const WPR_INDEX: u32 = 0x10_0cd4;
const PCI_COMMAND: u32 = 0x8_8004;
const FLUSH_ADDRESS: u32 = 0x10_0c10;
/// Bits of the engines in `NV_PMC_ENABLE`.
pub const SEC2_ENABLE: u32 = 1 << 14;
pub const NVDEC_ENABLE: u32 = 1 << 15;
pub const GRAPHICS_ENABLE: u32 = (1 << 12) | (1 << 8);

pub const SHADOW: u64 = 0x1_f800_0000;
pub const FB_BYTES: u64 = 0x2_0000_0000;
pub const SCRATCH_BYTES: u64 = 0x3000;
/// VRAM the cycle uses: two regions, code, instance pages, scratch.
pub const VRAM_BYTES: u64 = 2 * 0x4_0000 + 0x1_0000 + 0x6000 + SCRATCH_BYTES;
/// WPR bound registers (indexes 2 to 5, bits 31:8) for the region the cycle asks for.
pub const LOADED: [u32; 4] = [0x01f8_0400, 0x01f8_0600, 0x0fff_ff00, 0];

/// What a PRI read of a missing unit returns.
pub const PRI_ERROR: u32 = 0xbadf_1100;

/// Changes the value of register reads. Reads are counted from 0, PRAMIN data excluded.
#[derive(Clone, Copy, Debug)]
pub struct ReadFault {
    pub index: u32,
    pub value: u32,
    /// All later reads of the same register return `value` too.
    pub sticky: bool,
}

/// How the device behaves.
#[derive(Clone, Debug)]
pub struct Config {
    pub wpr: [u32; 4],
    /// Bounds after ACR halts on SEC2, and after the unload image halts on the PMU.
    pub wpr_loaded: [u32; 4],
    pub wpr_unloaded: [u32; 4],
    pub sec2_mailbox: u32,
    pub pmu_mailbox: u32,
    pub sec2_halts: bool,
    pub pmu_halts: bool,
    pub bus_master: bool,
    pub page_address: u64,
    pub page_fails: bool,
    pub debug: bool,
    pub shadow: u64,
    pub fb_bytes: u64,
    pub vpr_locked: bool,
    pub scrubber_mailbox: u32,
    pub scrubber_halts: bool,
    pub scrubber_releases: bool,
    /// No scrubber file on disk.
    pub scrubber_missing: bool,
    /// The SEC2 or NVDEC entry of the device table has no reset bit.
    pub no_reset_bit: bool,
    pub read_fault: Option<ReadFault>,
    /// The register write with this index (PRAMIN data excluded) has no effect.
    pub lost_write: Option<u32>,
    /// Writes to this VRAM word store a wrong value.
    pub bad_vram: Option<u64>,
    /// The bus-master operation with this index fails with [`BUS_ERROR`].
    pub bus_fails: Option<u32>,
    /// The graphics part reset GR and FIFO before the teardown.
    pub graphics: bool,
    /// ACR images with the shapes of this entry of [`PAIRS`]; `None`: the small ones.
    pub pair: Option<usize>,
}

/// Errno of a failed bus-master operation.
pub const BUS_ERROR: i32 = -5;
/// Errno of a failed page allocation.
pub const PAGE_ERROR: i32 = -12;

impl Config {
    pub fn new() -> Self {
        Self {
            // The VBIOS leaves an inverted range and a zero one.
            wpr: [0x0fff_ff00, 0, 0, 0],
            wpr_loaded: LOADED,
            wpr_unloaded: [0x0fff_fe00, 0, 0x0fff_ff00, 0],
            sec2_mailbox: 0,
            pmu_mailbox: 0x1d,
            sec2_halts: true,
            pmu_halts: true,
            bus_master: true,
            page_address: 0x1234_5000,
            page_fails: false,
            debug: false,
            shadow: SHADOW,
            fb_bytes: FB_BYTES,
            vpr_locked: true,
            scrubber_mailbox: 0,
            scrubber_halts: true,
            scrubber_releases: true,
            scrubber_missing: false,
            no_reset_bit: false,
            read_fault: None,
            lost_write: None,
            bad_vram: None,
            bus_fails: None,
            graphics: false,
            pair: None,
        }
    }
}

/// `(kind, address or us, value)`: R/W register read and write, D delay, A/F flush page
/// allocated and freed, M bus master set to `address`, Q DMA quiesced, B file requested.
pub type Event = (u8, u32, u32);

#[derive(Clone, Copy, Default)]
struct Falcon {
    scrubbing: u32,
    bind_delay: u32,
    bind_state: u32,
    interrupts: u32,
    running: u32,
    halted: bool,
    dmem_at: usize,
    dmem: [u32; 32],
}

/// The modelled GPU. The three falcons scrub after a reset, bind after a delay, keep the start
/// of their DMEM and halt a few polls after a start; SEC2 and the PMU then change the WPR
/// bounds, NVDEC releases VPR.
pub struct Device {
    pub config: Config,
    pub trace: Vec<Event>,
    pub now_us: u64,
    pub reads: u32,
    pub writes: u32,
    regs: BTreeMap<u32, u32>,
    vram: Vec<u32>,
    vram_other: BTreeMap<u64, u32>,
    falcons: [Falcon; 3],
    bus_operations: u32,
    stuck: Option<(u32, u32)>,
}

fn background(address: u64) -> u32 {
    (address as u32).wrapping_mul(0x9e37_79b1) ^ 0x5a5a_1234
}

impl Device {
    pub fn new(config: Config) -> Self {
        let sec2_reset = if config.no_reset_bit { 2 } else { 0x1d16 };
        let nvdec_reset = if config.no_reset_bit { 2 } else { 0x1e16 };
        let debug = u32::from(config.debug) << 20;
        let regs = [
            (0, 0x1340_00a1),
            (PMC_ENABLE, 0x4000_3121),
            (PRAMIN_WINDOW, 0x0001_0123),
            // GR (type 0), SEC2 (type 0x0d), NVDEC (type 0x10); entries 0 and 4 are unused.
            (TOP + 4, 0x8000_0003),
            (TOP + 8, 0x8040_9001),
            (TOP + 12, 0x0000_1836),
            (TOP + 20, 0x8000_0037),
            (TOP + 24, 0x8008_7001),
            (TOP + 28, sec2_reset),
            (TOP + 32, 0x8000_0043),
            (TOP + 36, 0x8008_4001),
            (TOP + 40, nvdec_reset),
            (WPR_INDEX, 0x9),
            (FLUSH_ADDRESS, 0x0055_aa00),
            (PCI_COMMAND, 0x0010_0003 | u32::from(config.bus_master) << 2),
            (SEC2 + 0x108, 0x0004_2100),
            (PMU + 0x108, 0x0004_2080),
            (SEC2 + 0x408, debug),
            (PMU + 0xc08, debug),
            (NVDEC + 0xd00, debug),
            (SEC2 + 0x604, 0x7),
            (SEC2 + 0x0a4, 0x5550_0000),
            (PMU + 0x090, 0x0000_0011),
        ];
        let words = (VRAM_BYTES / 4) as usize;
        Self {
            trace: Vec::new(),
            now_us: 0,
            reads: 0,
            writes: 0,
            regs: regs.into_iter().collect(),
            vram: (0..words)
                .map(|word| background(config.shadow + word as u64 * 4))
                .collect(),
            vram_other: BTreeMap::new(),
            falcons: [Falcon::default(); 3],
            bus_operations: 0,
            stuck: None,
            config,
        }
    }

    fn reg(&self, offset: u32) -> u32 {
        *self.regs.get(&offset).unwrap_or(&0)
    }

    fn vram_word(&self, address: u64) -> Option<usize> {
        let offset = address.checked_sub(self.config.shadow)?;
        (offset < VRAM_BYTES).then_some((offset / 4) as usize)
    }

    fn pramin_address(&self, offset: u32) -> u64 {
        (u64::from(self.reg(PRAMIN_WINDOW)) << 16) + u64::from(offset - PRAMIN)
    }

    /// The word at a VRAM address, without a trace.
    pub fn vram(&self, address: u64) -> u32 {
        match self.vram_word(address) {
            Some(word) => self.vram[word],
            None => *self
                .vram_other
                .get(&address)
                .unwrap_or(&background(address)),
        }
    }

    /// Whether all VRAM holds what it held at the start.
    pub fn vram_is_original(&self) -> bool {
        let base = self.config.shadow;
        self.vram
            .iter()
            .enumerate()
            .all(|(word, &value)| value == background(base + word as u64 * 4))
            && self.vram_other.iter().all(|(&a, &v)| v == background(a))
    }

    /// Current WPR bound registers.
    pub fn wpr(&self) -> [u32; 4] {
        self.config.wpr
    }

    pub fn bus_mastering(&self) -> bool {
        self.reg(PCI_COMMAND) & 4 != 0
    }

    /// A register without side effects or trace.
    pub fn peek(&self, offset: u32) -> u32 {
        self.reg(offset)
    }

    fn falcon_at(offset: u32) -> Option<(usize, u32)> {
        [SEC2, PMU, NVDEC]
            .iter()
            .position(|&base| (base..base + 0x1000).contains(&offset))
            .map(|index| (index, offset - [SEC2, PMU, NVDEC][index]))
    }

    fn falcon_read(&mut self, index: usize, offset: u32, stored: u32) -> u32 {
        let enable = [SEC2_ENABLE, 0, NVDEC_ENABLE][index];
        if self.reg(PMC_ENABLE) & enable != enable {
            return PRI_ERROR;
        }
        let falcon = &mut self.falcons[index];
        match offset {
            0x008 => falcon.interrupts,
            0x0dc => {
                if falcon.bind_delay > 0 {
                    falcon.bind_delay -= 1;
                    1 << 12
                } else {
                    falcon.bind_state << 12
                }
            }
            0x100 => {
                if falcon.running > 1 {
                    falcon.running -= 1;
                } else if falcon.running == 1 {
                    falcon.running = 0;
                    falcon.halted = true;
                    self.finish(index);
                }
                u32::from(self.falcons[index].halted) << 4
            }
            0x10c => {
                if falcon.scrubbing > 0 {
                    falcon.scrubbing -= 1;
                    6
                } else {
                    0
                }
            }
            0x1c4 => {
                let value = falcon.dmem.get(falcon.dmem_at).copied().unwrap_or(0);
                falcon.dmem_at += 1;
                value
            }
            _ => stored,
        }
    }

    /// The firmware on a falcon halted.
    fn finish(&mut self, index: usize) {
        match index {
            0 => {
                self.regs.insert(SEC2 + 0x040, self.config.sec2_mailbox);
                self.config.wpr = self.config.wpr_loaded;
            }
            1 => {
                self.regs.insert(PMU + 0x040, self.config.pmu_mailbox);
                self.config.wpr = self.config.wpr_unloaded;
            }
            _ => {
                self.regs
                    .insert(NVDEC + 0x040, self.config.scrubber_mailbox);
                if self.config.scrubber_releases {
                    self.config.vpr_locked = false;
                }
            }
        }
    }

    fn falcon_write(&mut self, index: usize, offset: u32, value: u32) {
        let halts = [
            self.config.sec2_halts,
            self.config.pmu_halts,
            self.config.scrubber_halts,
        ][index];
        let falcon = &mut self.falcons[index];
        match offset {
            0x004 => falcon.interrupts &= !value,
            0x054 if index == 0 => {
                (falcon.bind_state, falcon.bind_delay) = (5, 2);
                falcon.interrupts |= 8;
            }
            0x480 if index == 1 => (falcon.bind_state, falcon.bind_delay) = (5, 1),
            0x058 if value & 2 != 0 => (falcon.bind_state, falcon.bind_delay) = (0, 1),
            0x100 if value & 2 != 0 => falcon.running = if halts { 3 } else { 0 },
            0x1c0 => falcon.dmem_at = 0,
            0x1c4 => {
                if let Some(word) = falcon.dmem.get_mut(falcon.dmem_at) {
                    *word = value;
                }
                falcon.dmem_at += 1;
            }
            0x3c0 if value & 1 != 0 => {
                *falcon = Falcon {
                    scrubbing: 2,
                    ..Falcon::default()
                };
            }
            _ => {}
        }
    }

    pub fn read(&mut self, offset: u32) -> u32 {
        if (PRAMIN..PRAMIN_END).contains(&offset) {
            let value = self.vram(self.pramin_address(offset));
            self.trace.push((b'R', offset, value));
            return value;
        }
        let stored = self.reg(offset);
        let mut value = match offset {
            WPR_INDEX => match stored & 0xf {
                index @ 2..=5 => self.config.wpr[index as usize - 2] | index,
                index => index,
            },
            VPR_INFO if stored & 3 == 2 => 0x2a02 | u32::from(self.config.vpr_locked) << 4,
            _ => match Self::falcon_at(offset) {
                Some((index, register)) => self.falcon_read(index, register, stored),
                None => stored,
            },
        };
        if let Some(fault) = self.config.read_fault {
            if fault.index == self.reads {
                value = fault.value;
                if fault.sticky {
                    self.stuck = Some((offset, fault.value));
                }
            }
        }
        if let Some((_, stuck)) = self.stuck.filter(|&(register, _)| register == offset) {
            value = stuck;
        }
        self.reads += 1;
        self.trace.push((b'R', offset, value));
        value
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        self.trace.push((b'W', offset, value));
        if (PRAMIN..PRAMIN_END).contains(&offset) {
            let address = self.pramin_address(offset);
            let value = value ^ u32::from(self.config.bad_vram == Some(address));
            match self.vram_word(address) {
                Some(word) => self.vram[word] = value,
                None => {
                    self.vram_other.insert(address, value);
                }
            }
            return;
        }
        let index = self.writes;
        self.writes += 1;
        if self.config.lost_write == Some(index) {
            return;
        }
        // The configuration mirror is read-only here; `bus_master` changes it.
        if offset != PCI_COMMAND {
            self.regs.insert(offset, value);
        }
        if offset == PMC_ENABLE && value & NVDEC_ENABLE != 0 {
            self.falcons[2].scrubbing = 2;
        }
        if let Some((index, register)) = Self::falcon_at(offset) {
            self.falcon_write(index, register, value);
        }
    }

    pub fn delay(&mut self, us: u32) {
        self.now_us += u64::from(us);
        self.trace.push((b'D', us, 0));
    }

    pub fn event(&mut self, kind: u8) {
        self.trace.push((kind, 0, 0));
    }

    fn bus_operation(&mut self, kind: u8, enabled: bool) -> Result<(), i32> {
        self.trace.push((kind, u32::from(enabled), 0));
        let index = self.bus_operations;
        self.bus_operations += 1;
        if self.config.bus_fails == Some(index) {
            return Err(BUS_ERROR);
        }
        let command = self.reg(PCI_COMMAND) & !4 | u32::from(enabled) << 2;
        self.regs.insert(PCI_COMMAND, command);
        Ok(())
    }

    pub fn bus_master(&mut self, enabled: bool) -> Result<(), i32> {
        self.bus_operation(b'M', enabled)
    }

    pub fn quiesce(&mut self) -> Result<(), i32> {
        self.bus_operation(b'Q', false)
    }

    /// Bus address of the flush page.
    pub fn allocate_page(&mut self) -> Result<u64, i32> {
        self.event(b'A');
        if self.config.page_fails {
            return Err(PAGE_ERROR);
        }
        Ok(self.config.page_address)
    }
}

/// Events and a hash over all of them.
pub fn digest(trace: &[Event]) -> (usize, u64) {
    let mut hash = Hash::new();
    for &(kind, address, value) in trace {
        hash.word(u32::from(kind));
        hash.word(address);
        hash.word(value);
    }
    (trace.len(), hash.0)
}

/// A line of a shortened trace: `(kind, address, value, 0)`, or for a run of at least eight
/// accesses `(kind, first address, count, hash of the values)` with kind `r`/`w` for
/// consecutive words and `i`/`o` for reads and writes of one port register.
pub type Line = (u8, u32, u32, u32);

pub fn shorten(trace: &[Event]) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut at = 0;
    while at < trace.len() {
        let (kind, address, value) = trace[at];
        let run = |stride: u32| {
            trace[at..]
                .iter()
                .enumerate()
                .take_while(|&(index, event)| {
                    event.0 == kind && event.1 == address.wrapping_add(index as u32 * stride)
                })
                .count()
        };
        let (words, port) = if matches!(kind, b'R' | b'W') {
            (run(4), run(0))
        } else {
            (0, 0)
        };
        let count = words.max(port);
        if count < 8 {
            lines.push((kind, address, value, 0));
            at += 1;
            continue;
        }
        let mut hash = Hash::new();
        for event in &trace[at..at + count] {
            hash.word(event.2);
        }
        let short = match (kind, words > port) {
            (b'R', true) => b'r',
            (_, true) => b'w',
            (b'R', false) => b'i',
            (_, false) => b'o',
        };
        lines.push((
            short,
            address,
            count as u32,
            (hash.0 ^ (hash.0 >> 32)) as u32,
        ));
        at += count;
    }
    lines
}

// ------------------------------------------------------------------ cases

/// Errno of each phase; [`NOT_RUN`] for a phase that was not reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Codes {
    pub prepare: i32,
    pub load: i32,
    pub restore: i32,
}

pub const NOT_RUN: i32 = 1;

fn case(name: &'static str, change: impl FnOnce(&mut Config)) -> (&'static str, Config) {
    let mut config = Config::new();
    change(&mut config);
    (name, config)
}

/// Starts and teardowns of the whole cycle. The first is the normal one.
pub fn cycle_cases() -> Vec<(&'static str, Config)> {
    std::vec![
        case("start_then_restore", |_| {}),
        case("r580_default_shapes", |c| c.pair = Some(0)),
        case("r580_scratch_shapes", |c| c.pair = Some(1)),
        case("r580_display_shapes", |c| c.pair = Some(2)),
        case("debug_fuse", |c| c.debug = true),
        case("bus_master_was_off", |c| c.bus_master = false),
        case("graphics_held_in_reset", |c| c.graphics = true),
        case("first_wpr_already_set", |c| c.wpr = LOADED),
        case("second_wpr_already_set", |c| {
            c.wpr = [0, 0, 0x0100_0000, 0x0100_0200]
        }),
        case("wpr_at_one_unit", |c| c.wpr = [0x100, 0x100, 0, 0]),
        case("no_sec2_reset_bit", |c| c.no_reset_bit = true),
        case("shadow_not_aligned", |c| c.shadow = SHADOW + 0x2_0000),
        case("vram_too_small", |c| {
            c.fb_bytes = SHADOW + VRAM_BYTES - 1;
        }),
        case("vram_just_enough", |c| c.fb_bytes = SHADOW + VRAM_BYTES),
        case("page_allocation_fails", |c| c.page_fails = true),
        case("page_at_zero", |c| c.page_address = 0),
        case("page_not_aligned", |c| c.page_address = 0x1234_5800),
        case("page_above_4_gib", |c| c.page_address = 0x1_0000_0000),
        case("page_last_below_4_gib", |c| c.page_address = 0xffff_f000),
        case("acr_refuses", |c| c.sec2_mailbox = 0x23),
        case("acr_does_not_halt", |c| c.sec2_halts = false),
        case("acr_sets_a_low_bound_too_high", |c| {
            c.wpr_loaded[0] = 0x01f8_0500
        }),
        case("acr_sets_a_high_bound_too_low", |c| {
            c.wpr_loaded[1] = 0x01f8_0400
        }),
        case("acr_protects_nothing", |c| c.wpr_loaded = Config::new().wpr),
        case("unload_refuses", |c| c.pmu_mailbox = 0xcafe_beef),
        case("unload_does_not_halt", |c| c.pmu_halts = false),
        case("unload_keeps_the_region", |c| c.wpr_unloaded = LOADED),
        // Not in the first 64 KiB: see the window select in the documentation of `acr.rs`.
        case("bad_vram_in_shadow", |c| {
            c.bad_vram = Some(SHADOW + 0x3_1230)
        }),
        case("bad_vram_in_code", |c| c.bad_vram = Some(SHADOW + 0x8_0010)),
        case("bad_vram_in_scratch", |c| {
            c.bad_vram = Some(SHADOW + 0x9_7ff0)
        }),
        case("enable_bus_master_fails", |c| {
            c.bus_master = false;
            c.bus_fails = Some(0);
        }),
        case("quiesce_fails", |c| c.bus_fails = Some(0)),
        case("bus_master_again_fails", |c| c.bus_fails = Some(1)),
    ]
}

pub fn scrub_cases() -> Vec<(&'static str, Config)> {
    std::vec![
        case("scrub", |_| {}),
        case("not_locked", |c| c.vpr_locked = false),
        case("debug_fuse", |c| c.debug = true),
        case("no_file", |c| c.scrubber_missing = true),
        case("no_nvdec_reset_bit", |c| c.no_reset_bit = true),
        case("scrubber_refuses", |c| c.scrubber_mailbox = 0x1d),
        case("scrubber_does_not_halt", |c| c.scrubber_halts = false),
        case("still_locked", |c| c.scrubber_releases = false),
    ]
}

/// Raw bound registers and a VRAM range for `wpr_bounds` and `avoid_protected`.
pub fn bounds_cases() -> Vec<([u32; 4], u64, u64)> {
    let values = [
        0,
        0x100,
        0x01f8_0400,
        0x01f8_0600,
        0x01f8_0800,
        0x0fff_ff00,
        0xffff_ff00,
        PRI_ERROR & !0xff,
    ];
    let edge = 0x1_f808_0000u64;
    let ranges = [
        (SHADOW, SHADOW + VRAM_BYTES),
        (edge, edge + 0x1000),
        (edge - 4, edge),
        (0x1_f800_0000, 0x1_f804_0000),
        (0x1_f800_0000, 0x1_f804_0004),
        (0, 4),
    ];
    let mut rng = Rng(77);
    (0..240)
        .map(|_| {
            let bounds = [(); 4].map(|()| values[rng.below(values.len())]);
            let (start, end) = ranges[rng.below(ranges.len())];
            (bounds, start, end)
        })
        .collect()
}
