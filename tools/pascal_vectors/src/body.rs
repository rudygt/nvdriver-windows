use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;

pub const TICK_US: u64 = 1000;

#[derive(Default)]
pub struct Fake {
    regs: BTreeMap<u32, u32>,
    scripts: BTreeMap<u32, VecDeque<u32>>,
    trace: Vec<(u8, u32, u32)>,
    pub now_us: u64,
}

thread_local! {
    pub static FAKE: RefCell<Fake> = RefCell::new(Fake::default());
}

#[derive(Clone, Default)]
pub struct Fixture {
    pub init: Vec<(u32, u32)>,
    pub scripts: Vec<(u32, Vec<u32>)>,
}

impl Fixture {
    fn new() -> Self {
        Self::default()
    }
    fn reg(mut self, a: u32, v: u32) -> Self {
        self.init.push((a, v));
        self
    }
    fn script(mut self, a: u32, v: &[u32]) -> Self {
        self.scripts.push((a, v.to_vec()));
        self
    }
}

fn reset(f: &Fixture) {
    FAKE.with(|x| {
        let mut x = x.borrow_mut();
        *x = Fake::default();
        for &(a, v) in &f.init {
            x.regs.insert(a, v);
        }
        for (a, v) in &f.scripts {
            x.scripts.insert(*a, v.iter().copied().collect());
        }
    });
}

fn take_trace() -> Vec<(u8, u32, u32)> {
    let raw = FAKE.with(|x| std::mem::take(&mut x.borrow_mut().trace));
    compress(&raw)
}

/// Greedy block compression: a block of `k` ops (k <= 4) repeated `n >= 3` times in a row is
/// written once followed by `(b'*', k, n)` ("the previous k ops occur n times in total").
fn compress(raw: &[(u8, u32, u32)]) -> Vec<(u8, u32, u32)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let mut best = (0usize, 1usize);
        for k in 1..=4 {
            if i + k > raw.len() {
                break;
            }
            let mut n = 1;
            while i + (n + 1) * k <= raw.len() && raw[i + n * k..i + (n + 1) * k] == raw[i..i + k] {
                n += 1;
            }
            if n >= 3 && n * k > best.0 * best.1 {
                best = (k, n);
            }
        }
        if best.0 == 0 {
            out.push(raw[i]);
            i += 1;
        } else {
            let (k, n) = best;
            out.extend_from_slice(&raw[i..i + k]);
            out.push((b'*', k as u32, n as u32));
            i += k * n;
        }
    }
    out
}

pub mod shim {
    use super::*;
    pub use core::ffi::c_void;
    pub use nv_rs_core::gpu::gp10x_gr_buffers::{self, ChipGr, GP102_GR};
    pub use nv_rs_core::gpu::gp107_sec2::GP107_SEC2 as SEC2;
    pub use nv_rs_core::gpu::legacy_hal::chip::ChipId;

    pub const REGION_BYTES: u32 = 0x40000;
    pub const USERD_STRIDE: u64 = 0x200;

    pub struct LockedGpuRegisters;
    impl LockedGpuRegisters {
        pub fn read(&mut self, reg: u32) -> Result<u32, i32> {
            Ok(FAKE.with(|x| {
                let mut x = x.borrow_mut();
                let v = match x.scripts.get_mut(&reg).and_then(|q| q.pop_front()) {
                    Some(v) => v,
                    None => *x.regs.get(&reg).unwrap_or(&0),
                };
                x.trace.push((b'R', reg, v));
                v
            }))
        }
        pub fn write(&mut self, reg: u32, value: u32) -> Result<(), i32> {
            FAKE.with(|x| {
                let mut x = x.borrow_mut();
                x.regs.insert(reg, value);
                x.trace.push((b'W', reg, value));
            });
            Ok(())
        }
        pub fn pci_token(&self) -> *mut c_void {
            1usize as *mut c_void
        }
    }

    pub unsafe fn nv_rs_bringup_note(_pci: *mut c_void, _stage: u32, _value: u32) {}
    pub unsafe fn nv_rs_os_busy_us(us: u32) {
        FAKE.with(|x| {
            let mut x = x.borrow_mut();
            x.now_us += u64::from(us);
            x.trace.push((b'D', us, 0));
        });
    }
    pub unsafe fn nv_rs_os_schedule_tick() {
        FAKE.with(|x| {
            let mut x = x.borrow_mut();
            x.now_us += TICK_US;
            x.trace.push((b'D', TICK_US as u32, 0));
        });
    }
    pub unsafe fn nv_rs_pci_pramin_lock(_pci: *mut c_void) {
        FAKE.with(|x| x.borrow_mut().trace.push((b'L', 0, 0)));
    }
    pub unsafe fn nv_rs_pci_pramin_unlock(_pci: *mut c_void) {
        FAKE.with(|x| x.borrow_mut().trace.push((b'U', 0, 0)));
    }

    pub struct AcrFirmware<'a> {
        pub bootloader: &'a [u8],
        pub boot_address: u32,
        pub descriptor: &'a [u8],
    }
    impl AcrFirmware<'_> {
        pub fn boot_descriptor_bytes(&self) -> usize {
            self.descriptor.len()
        }
        pub fn boot_descriptor(&self, _image_address: u64, out: &mut [u8]) -> Result<(), ()> {
            out.copy_from_slice(self.descriptor);
            Ok(())
        }
    }

    pub struct FakeGraphics(pub ChipId);
    impl FakeGraphics {
        pub fn chip(&self) -> ChipId {
            self.0
        }
    }
}


use shim::*;
include!("verbatim.rs");

// ---------------------------------------------------------------- emit helpers

fn hex32(v: u32) -> String {
    format!("0x{v:08x}")
}
fn hex64(v: u64) -> String {
    format!("0x{v:x}")
}

fn emit_fixture(f: &Fixture) -> String {
    let init: Vec<String> = f.init.iter().map(|(a, v)| format!("({}, {})", hex32(*a), hex32(*v))).collect();
    let scripts: Vec<String> = f
        .scripts
        .iter()
        .map(|(a, v)| {
            let vs: Vec<String> = v.iter().map(|x| hex32(*x)).collect();
            format!("({}, &[{}])", hex32(*a), vs.join(", "))
        })
        .collect();
    format!("Fixture {{ init: &[{}], scripts: &[{}] }}", init.join(", "), scripts.join(", "))
}

fn emit_trace(t: &[(u8, u32, u32)]) -> String {
    let mut s = String::from("&[\n");
    for (k, a, v) in t {
        if *k == b'*' {
            let _ = writeln!(s, "            Op(b'*', {a}, {v}),");
        } else {
            let _ = writeln!(s, "            Op(b'{}', {}, {}),", *k as char, hex32(*a), hex32(*v));
        }
    }
    s.push_str("        ]");
    s
}

fn emit_bytes(b: &[u8]) -> String {
    let v: Vec<String> = b.iter().map(|x| format!("0x{x:02x}")).collect();
    format!("&[{}]", v.join(", "))
}

fn result_unit(r: Result<(), i32>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) => e,
    }
}

fn header(name: &str, what: &str) -> String {
    let body = if name == "vram" || name == "encoders" {
        "// Oracle: the nv-rs-core functions of nvdriver (Linux) c47cf337, called on the host:\n\
         // {what}.\n// Pure functions: inputs and outputs only.\n\n"
    } else {
        "// Oracle: verbatim functions from nvdriver (Linux) c47cf337, run on the host against a\n\
         // recording fake BAR0: {what}.\n\
         // Register address/value traces only; no firmware bytes.\n\
         // `Op(kind, address_or_us, value)`: R read, W write, D delay (us), L/U PRAMIN lock;\n\
         // `Op(b'*', k, n)`: the previous k ops occur n times in total.\n\n"
    };
    format!(
        "// Generated by nvdriver-windows-pascal/pr2-harness ({name}); do not edit.\n{}",
        body.replace("{what}", what)
    )
}

// ---------------------------------------------------------------- PRAMIN

#[derive(Clone)]
enum Step {
    Read(u64),
    Write(u64, u32),
    Snapshot(u64, usize),
    WriteImage(u64, Vec<u8>),
    CheckImage(u64, Vec<u8>),
}

fn emit_step(s: &Step) -> String {
    match s {
        Step::Read(a) => format!("Step::Read({})", hex64(*a)),
        Step::Write(a, v) => format!("Step::Write({}, {})", hex64(*a), hex32(*v)),
        Step::Snapshot(a, n) => format!("Step::Snapshot({}, {})", hex64(*a), n),
        Step::WriteImage(a, b) => format!("Step::WriteImage({}, {})", hex64(*a), emit_bytes(b)),
        Step::CheckImage(a, b) => format!("Step::CheckImage({}, {})", hex64(*a), emit_bytes(b)),
    }
}

fn run_aperture(shared: bool, steps: &[Step]) -> (i32, Vec<i64>, i32) {
    let mut guard = LockedGpuRegisters;
    let mut ap = if shared {
        Aperture::open_shared(&mut guard)
    } else {
        match Aperture::open(&mut guard) {
            Ok(a) => a,
            Err(e) => return (e, vec![], 0),
        }
    };
    let mut results = Vec::new();
    for s in steps {
        let r: Result<i64, i32> = match s {
            Step::Read(a) => ap.read(*a).map(i64::from),
            Step::Write(a, v) => ap.write(*a, *v).map(|_| 0),
            Step::Snapshot(a, n) => {
                let mut buf = vec![0u8; *n];
                read_snapshot(&mut ap, *a, &mut buf).map(|_| {
                    // fold the bytes into one checksum-free value: first word
                    i64::from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
                })
            }
            Step::WriteImage(a, b) => write_image(&mut ap, *a, b).map(|_| 0),
            Step::CheckImage(a, b) => check_image(&mut ap, *a, b).map(|_| 0),
        };
        results.push(match r {
            Ok(v) => v,
            Err(e) => i64::from(e),
        });
    }
    let close = result_unit(ap.close());
    (0, results, close)
}

fn pramin_vectors() -> String {
    let img: Vec<u8> = (0u8..24).map(|i| i.wrapping_mul(37).wrapping_add(5)).collect();
    let base = Fixture::new().reg(0x1700, 0x0000_0012);
    let cases: Vec<(&str, bool, Fixture, Vec<Step>)> = vec![
        (
            "exclusive_read_write_and_window_moves",
            false,
            base.clone(),
            vec![
                Step::Write(0x1000_0000, 0xdead_beef),
                Step::Read(0x1000_0000),
                Step::Write(0x1000_fffc, 0x0102_0304),
                Step::Write(0x1001_0000, 0x0506_0708),
                Step::Read(0x1000_0004),
            ],
        ),
        (
            "shared_read_write_and_window_moves",
            true,
            base.clone(),
            vec![
                Step::Write(0x1000_0000, 0xdead_beef),
                Step::Read(0x1000_0000),
                Step::Write(0x1001_0000, 0x0506_0708),
            ],
        ),
        (
            "exclusive_image_across_a_window_boundary",
            false,
            base.clone(),
            vec![
                Step::WriteImage(0x2000_fff8, img.clone()),
                Step::CheckImage(0x2000_fff8, img.clone()),
                Step::Snapshot(0x2000_fff8, 24),
            ],
        ),
        (
            "shared_image_across_a_window_boundary",
            true,
            base.clone(),
            vec![
                Step::WriteImage(0x2000_fff8, img.clone()),
                Step::CheckImage(0x2000_fff8, img.clone()),
                Step::Snapshot(0x2000_fff8, 24),
            ],
        ),
        (
            "exclusive_check_image_mismatch",
            false,
            base.clone().script(0x70_0000, &[0x0a0f_1405, 0xffff_ffff]),
            vec![Step::CheckImage(0x3000_0000, img[..8].to_vec())],
        ),
        (
            "exclusive_open_refuses_a_pri_error",
            false,
            Fixture::new().reg(0x1700, 0xbadf_1100),
            vec![],
        ),
        (
            "exclusive_open_refuses_all_ones",
            false,
            Fixture::new().reg(0x1700, 0xffff_ffff),
            vec![],
        ),
        (
            "exclusive_window_readback_mismatch",
            false,
            base.clone().script(0x1700, &[0x12, 0x4000]),
            vec![Step::Read(0x1000_0000), Step::Read(0x1000_0000)],
        ),
        (
            "exclusive_address_beyond_window_field",
            false,
            base.clone(),
            vec![Step::Read(1 << 48), Step::Write(0xffff_ffff_0000, 1)],
        ),
        (
            "shared_restore_failure_is_sticky",
            true,
            base.clone().script(0x1700, &[0x12, 0x1000, 0x99]),
            vec![Step::Write(0x1000_0000, 7), Step::Read(0x1000_0000)],
        ),
        (
            "exclusive_close_restore_mismatch",
            false,
            base.clone().script(0x1700, &[0x12, 0x1000, 0x1000]),
            vec![Step::Write(0x1000_0000, 7)],
        ),
    ];
    let mut s = header("pramin", "gp107_firmware.rs:614-758 (PraminLockGuard, Aperture, read_snapshot/write_image/check_image)");
    s.push_str("use super::replay::{Fixture, Op};\nuse super::pramin_tests::{ApertureCase, Step};\n\n");
    s.push_str("pub const APERTURE: &[ApertureCase] = &[\n");
    for (name, shared, fx, steps) in cases {
        reset(&fx);
        let (open, results, close) = run_aperture(shared, &steps);
        let trace = take_trace();
        let st: Vec<String> = steps.iter().map(emit_step).collect();
        let rs: Vec<String> = results.iter().map(|r| r.to_string()).collect();
        let _ = write!(
            s,
            "    ApertureCase {{\n        name: \"{name}\",\n        shared: {shared},\n        fixture: {},\n        steps: &[{}],\n        open: {open},\n        results: &[{}],\n        close: {close},\n        trace: {},\n    }},\n",
            emit_fixture(&fx),
            st.join(", "),
            rs.join(", "),
            emit_trace(&trace)
        );
    }
    s.push_str("];\n");
    s
}

// ---------------------------------------------------------------- VRAM layout

fn vram_vectors() -> String {
    use nv_rs_core::gpu::chip_arch::ArchFamily;
    use nv_rs_core::mmu::vram;
    let mut s = header("vram", "src/nvidia/src/mmu/vram.rs:36-52, :194-247, :370-451 (nv-rs-core)");
    s.push_str("/// `(raw 0x100ce0, usable_bytes(raw), read_vram_bytes_for_family(Pascal, raw))`.\n");
    s.push_str("pub const LOCAL_MEMORY_RANGE: &[(u32, u64, Option<u64>)] = &[\n");
    let mut raws: Vec<u32> = vec![
        0, 0xba, 0x4000_00ba, 0x80, 0x209, 0x4000_0209, 0x19a, 0x1aa, 0x1ba, 0xffff_ffff, 0xbadf_3000,
        0x0000_0010, 0x0000_0040, 0x3f0, 0x3ff, 0x8555_5400, 0xc555_54b0, 0x0000_00b9, 0x0000_00ca,
    ];
    for mag in [1u32, 3, 6, 8, 11, 12, 16, 24, 63] {
        for scale in [4u32, 8, 9, 10] {
            raws.push((mag << 4) | scale);
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    raws.retain(|r| seen.insert(*r));
    for raw in raws {
        let usable = vram::usable_bytes(raw);
        let fam = vram::read_vram_bytes_for_family(ArchFamily::Pascal, |r| (r == 0x100ce0).then_some(raw));
        let _ = writeln!(s, "    ({}, {}, {:?}),", hex32(raw), hex64(usable), fam.map(hex64).map(|h| format!("@{h}")));
    }
    s.push_str("];\n\n");
    s.push_str("/// `(vram_bytes, pascal_signed_vram_window, legacy_vram_window, pascal_signed_shadow_base)`.\n");
    s.push_str("pub const WINDOWS: &[(u64, (u64, u64, u64), (u64, u64, u64), Option<u64>)] = &[\n");
    let mib = 1u64 << 20;
    let sizes = [
        0, 64 * mib, 128 * mib, 256 * mib, 300 * mib + 0x1234, 511 * mib, 512 * mib, 513 * mib, 700 * mib,
        768 * mib, 1024 * mib, 2048 * mib, 3072 * mib, 4096 * mib, 6144 * mib, 8192 * mib, 11264 * mib,
        12288 * mib, 16384 * mib, 24576 * mib, 32768 * mib, (11264 * mib) + 0x3_0000, 0x1_0000_0fff,
    ];
    for b in sizes {
        let p = vram::pascal_signed_vram_window(b);
        let l = vram::legacy_vram_window(b);
        let sh = vram::pascal_signed_shadow_base(b);
        let _ = writeln!(
            s,
            "    ({}, ({}, {}, {}), ({}, {}, {}), {}),",
            hex64(b),
            hex64(p.0),
            hex64(p.1),
            hex64(p.2),
            hex64(l.0),
            hex64(l.1),
            hex64(l.2),
            match sh {
                Some(v) => format!("Some({})", hex64(v)),
                None => "None".into(),
            }
        );
    }
    s.push_str("];\n");
    // Option formatting fix: "Some(\"@0x..\")" -> Some(0x..)
    s.replace("Some(\"@", "Some(").replace("\")", ")")
}

// ---------------------------------------------------------------- MMU

fn image_words(img: &[u8]) -> Vec<(usize, u64)> {
    img.chunks_exact(8)
        .enumerate()
        .filter_map(|(i, c)| {
            let v = u64::from_le_bytes(c.try_into().unwrap());
            (v != 0).then_some((i * 8, v))
        })
        .collect()
}

fn mmu_vectors() -> String {
    let mut s = header(
        "mmu",
        "gp107_firmware.rs:444-470, :891-933 (instance_image), :1244-1282 (read_pri_status, wait_register, invalidate_context_table), :1525-1533 (activate_bar1), :2780-2794 (GP102 BIF quirk)",
    );
    s.push_str("use super::replay::{Fixture, Op};\n\n");
    let _ = writeln!(s, "/// `GRAPHICS_LEAVES` as evaluated by the Linux build.\npub const GRAPHICS_LEAVES: u64 = {GRAPHICS_LEAVES};\n");
    let _ = writeln!(s, "/// `GRAPHICS_INSTANCE_BYTES` / `SCRATCH_MAPPED_BYTES` as evaluated by the Linux build.\npub const GRAPHICS_INSTANCE_BYTES: usize = {};\npub const SCRATCH_MAPPED_BYTES: usize = {};\n", hex64(GRAPHICS_INSTANCE_BYTES as u64), hex64(SCRATCH_MAPPED_BYTES as u64));

    // instance_image
    s.push_str("pub struct ImageCase {\n    pub name: &'static str,\n    pub instance: u64,\n    pub data: u64,\n    pub virtual_base: u64,\n    pub bytes: usize,\n    pub engine_pointer: u64,\n    pub image_len: usize,\n    pub result: i32,\n    /// Non-zero 64-bit words `(byte offset, value)`; every other word is zero.\n    pub words: &'static [(usize, u64)],\n}\n\n");
    s.push_str("pub const INSTANCE_IMAGE: &[ImageCase] = &[\n");
    let p = 0x1000usize;
    let gr_ctx = (GRAPHICS_VA + CONTEXT_PREFIX as u64) | 4;
    let cases: Vec<(&str, u64, u64, u64, usize, u64, usize)> = vec![
        ("acr_code_space", 0x2_bf6c_0000, 0x2_bf6d_0000, CODE_VA, 0x10000, 0, 6 * p),
        ("acr_code_space_unaligned_size", 0x2_bf6c_0000, 0x2_bf6d_0000, CODE_VA, 0x9a10, 0, 6 * p),
        ("graphics_scratch", 0x2_bf00_0000, 0x2_bf10_0000, GRAPHICS_VA, SCRATCH_MAPPED_BYTES, gr_ctx, GRAPHICS_INSTANCE_BYTES),
        ("userd_bar1_high_va", 0x2_be00_0000, 0x2_be10_0000, 0x0fdf_0000, 0x20_0000, 0, 7 * p),
        ("pmu_surface_va", 0x2_bd00_0000, 0x2_bd10_0000, 0x2300_0000, 0x7a00, 0, 6 * p),
        ("crosses_into_second_leaf", 0x1000_0000, 0x1100_0000, 0x1f_f000, 0x2000, 0, 7 * p),
        ("top_of_49_bit_space", 0x1000_0000, 0x1100_0000, (1 << 49) - 0x20_0000, 0x1000, 0, 6 * p),
        ("misaligned_instance", 0x1000_0800, 0x1100_0000, CODE_VA, 0x1000, 0, 6 * p),
        ("misaligned_data", 0x1000_0000, 0x1100_0010, CODE_VA, 0x1000, 0, 6 * p),
        ("misaligned_va", 0x1000_0000, 0x1100_0000, CODE_VA + 4, 0x1000, 0, 6 * p),
        ("va_beyond_49_bits", 0x1000_0000, 0x1100_0000, 1 << 49, 0x1000, 0, 6 * p),
        ("zero_bytes", 0x1000_0000, 0x1100_0000, CODE_VA, 0, 0, 6 * p),
        ("image_too_short", 0x1000_0000, 0x1100_0000, CODE_VA, 0x1000, 0, 5 * p),
        ("image_too_long", 0x1000_0000, 0x1100_0000, CODE_VA, 0x1000, 0, 7 * p),
        ("too_many_leaves", 0x1000_0000, 0x1100_0000, 0, (GRAPHICS_LEAVES as usize + 1) * 0x20_0000, 0, (6 + GRAPHICS_LEAVES as usize) * p),
        ("leaf_index_wraps_256", 0x1000_0000, 0x1100_0000, 255 * 0x20_0000, 0x20_1000, 0, 7 * p),
    ];
    for (name, inst, data, va, bytes, ep, len) in cases {
        let mut img = vec![0u8; len];
        let r = result_unit(instance_image(inst, data, va, bytes, ep, &mut img));
        let words: Vec<String> = image_words(&img).iter().map(|(o, v)| format!("(0x{o:x}, {})", hex64(*v))).collect();
        let _ = writeln!(
            s,
            "    ImageCase {{ name: \"{name}\", instance: {}, data: {}, virtual_base: {}, bytes: {}, engine_pointer: {}, image_len: {}, result: {r}, words: &[{}] }},",
            hex64(inst), hex64(data), hex64(va), hex64(bytes as u64), hex64(ep), hex64(len as u64), words.join(", ")
        );
    }
    s.push_str("];\n\n");

    // register sequences
    s.push_str("pub struct SequenceCase {\n    pub name: &'static str,\n    pub fixture: Fixture,\n    /// Function-specific argument (see the replay test).\n    pub arg: u64,\n    pub flag: bool,\n    pub result: i32,\n    pub trace: &'static [Op],\n}\n\n");
    let emit_seq = |s: &mut String, list: &str, cases: Vec<(&str, Fixture, u64, bool, Box<dyn Fn(u64, bool) -> i32>)>| {
        let _ = writeln!(s, "pub const {list}: &[SequenceCase] = &[");
        for (name, fx, arg, flag, f) in cases {
            reset(&fx);
            let r = f(arg, flag);
            let t = take_trace();
            let _ = write!(
                s,
                "    SequenceCase {{\n        name: \"{name}\",\n        fixture: {},\n        arg: {},\n        flag: {flag},\n        result: {r},\n        trace: {},\n    }},\n",
                emit_fixture(&fx),
                hex64(arg),
                emit_trace(&t)
            );
        }
        s.push_str("];\n\n");
    };
    let inv = || -> Box<dyn Fn(u64, bool) -> i32> {
        Box::new(|root, hub| result_unit(invalidate_context_table(&mut LockedGpuRegisters, root, hub)))
    };
    emit_seq(
        &mut s,
        "INVALIDATE",
        vec![
            ("hub_and_gpc", Fixture::new().reg(0x100c80, 0x00ff_8000), 0x2_bf6c_1000, false, inv()),
            ("hub_only", Fixture::new().reg(0x100c80, 0x00ff_8000), 0x2_bf6c_1000, true, inv()),
            ("high_pdb", Fixture::new().reg(0x100c80, 0x00ff_8000), 0x7f_ffff_f000, false, inv()),
            (
                "waits_for_space_then_empty",
                Fixture::new().script(0x100c80, &[0, 0, 0x0001_0000, 0x0001_0000, 0x0001_0000, 0x0001_8000]),
                0x1000,
                false,
                inv(),
            ),
            ("space_timeout", Fixture::new().reg(0x100c80, 0), 0x1000, false, inv()),
            ("empty_timeout", Fixture::new().script(0x100c80, &[0x00ff_0000]).reg(0x100c80, 0x00ff_0000), 0x1000, false, inv()),
            ("pri_error", Fixture::new().reg(0x100c80, 0xbadf_5040), 0x1000, false, inv()),
        ],
    );
    let bar1 = || -> Box<dyn Fn(u64, bool) -> i32> {
        Box::new(|inst, _| {
            let mut g = LockedGpuRegisters;
            let mut ap = Aperture::open(&mut g).unwrap();
            let _ = take_trace();
            let r = result_unit(ScratchChannel::activate_bar1(&mut ap, inst));
            r
        })
    };
    // activate_bar1 opens an aperture first (one 0x1700 read), dropped from the trace above.
    emit_seq(
        &mut s,
        "ACTIVATE_BAR1",
        vec![
            ("bound", Fixture::new().reg(0x100c80, 0x00ff_8000), 0x2_be00_0000, false, bar1()),
            ("bind_pending", Fixture::new().reg(0x100c80, 0x00ff_8000).script(0x1710, &[3, 2, 1, 0]), 0x2_be00_0000, false, bar1()),
            ("bind_timeout", Fixture::new().reg(0x1710, 1), 0x2_be00_0000, false, bar1()),
            ("block_readback_mismatch", Fixture::new().script(0x1704, &[0]), 0x2_be00_0000, false, bar1()),
            ("status_pri_error", Fixture::new().reg(0x1710, 0xbadf_1200), 0x2_be00_0000, false, bar1()),
        ],
    );
    let bif = |chip: ChipId| -> Box<dyn Fn(u64, bool) -> i32> {
        Box::new(move |_, _| {
            let mut g = LockedGpuRegisters;
            let mut ap = Aperture::open(&mut g).unwrap();
            let _ = take_trace();
            result_unit(bif_quirk(&mut ap, &FakeGraphics(chip)))
        })
    };
    let ti = Fixture::new().reg(0x88000, 0x1b06_10de).reg(0x88014, 0xe000_000c).reg(0x88018, 0);
    emit_seq(
        &mut s,
        "BIF_QUIRK",
        vec![
            ("gtx_1080_ti_latched_fault", ti.clone().reg(0x259c, 0x0000_0123), 0, true, bif(ChipId::Gp102)),
            ("gtx_1080_ti_no_fault", ti.clone(), 0, true, bif(ChipId::Gp102)),
            ("gtx_1080_ti_bar1_above_4g", ti.clone().reg(0x88014, 0x0000_000c).reg(0x88018, 0x0000_0038), 0, true, bif(ChipId::Gp102)),
            ("other_gp102_device_id", ti.clone().reg(0x88000, 0x1b02_10de), 0, true, bif(ChipId::Gp102)),
            ("not_gp102", ti.clone(), 0, false, bif(ChipId::Gp104)),
        ],
    );
    s
}

// ---------------------------------------------------------------- MMU v2 encoders

fn encoder_vectors() -> String {
    use nv_rs_core::gpu::legacy_hal::{mmu_v2_pascal as v2, MmioOp};
    use nv_rs_core::mmu::ramin;
    let mut s = header("encoders", "src/nvidia/src/gpu/legacy_hal.rs:753-1257 (mmu_v2_pascal) and src/nvidia/src/mmu/ramin.rs:56-105 (encode_pdb)");
    s.push_str("use super::pascal_v2::Aperture as A;\n\n");
    let ap = |a: v2::Aperture| match a {
        v2::Aperture::Invalid => "A::Invalid",
        v2::Aperture::VideoMemory => "A::VideoMemory",
        v2::Aperture::SysMemCoh => "A::SysMemCoh",
        v2::Aperture::SysMemNcoh => "A::SysMemNcoh",
    };
    let aps = [v2::Aperture::Invalid, v2::Aperture::VideoMemory, v2::Aperture::SysMemCoh, v2::Aperture::SysMemNcoh];
    let addrs: [u64; 6] = [0, 0x1000, 0x2_bf6c_1000, 0x1f_ffff_f000, 0x3fff_ffff_ffff_f000, 0xffff_ffff_ffff_ffff];
    s.push_str("/// `(aperture, volatile, addr, encode_pde_single)`.\npub const PDE_SINGLE: &[(A, bool, u64, u64)] = &[\n");
    for a in aps {
        for vol in [false, true] {
            for addr in addrs {
                let raw = v2::encode_pde_single(v2::PdeSingleParams { aperture: a, volatile: vol, addr });
                let _ = writeln!(s, "    ({}, {vol}, {}, {}),", ap(a), hex64(addr), hex64(raw));
            }
        }
    }
    s.push_str("];\n\n/// `(big aperture, big vol, big addr, small aperture, small vol, small addr, encode_pde_multi)`.\npub const PDE_MULTI: &[(A, bool, u64, A, bool, u64, [u64; 2])] = &[\n");
    for (i, a) in aps.iter().enumerate() {
        for (j, b) in aps.iter().enumerate() {
            let ab = addrs[(i + j) % addrs.len()] & !0xff;
            let asm = addrs[(i * 2 + j + 1) % addrs.len()];
            let vb = (i + j) % 2 == 0;
            let vs = j % 2 == 1;
            let raw = v2::encode_pde_multi(v2::PdeMultiParams {
                aperture_big: *a,
                vol_big: vb,
                addr_big: ab,
                aperture_small: *b,
                vol_small: vs,
                addr_small: asm,
            });
            let _ = writeln!(s, "    ({}, {vb}, {}, {}, {vs}, {}, [{}, {}]),", ap(*a), hex64(ab), ap(*b), hex64(asm), hex64(raw[0]), hex64(raw[1]));
        }
    }
    s.push_str("];\n\n/// `(valid, aperture, volatile, encrypted, privilege, read_only, atomic_disable, phys, peer, comptagline, kind, encode_pte)`.\n");
    s.push_str("#[allow(clippy::type_complexity)]\npub const PTE: &[(bool, A, bool, bool, bool, bool, bool, u64, u8, u32, u8, u64)] = &[\n");
    let mut n = 0u32;
    for a in aps {
        for addr in addrs {
            for flags in [0u8, 0x7f, 0x15, 0x6a] {
                n = n.wrapping_mul(1103515245).wrapping_add(12345);
                let p = v2::PteParams {
                    valid: flags & 1 != 0,
                    aperture: a,
                    volatile: flags & 2 != 0,
                    encrypted: flags & 4 != 0,
                    privilege: flags & 8 != 0,
                    read_only: flags & 16 != 0,
                    atomic_disable: flags & 32 != 0,
                    phys_addr: addr,
                    peer_id: (n >> 3) as u8,
                    comptagline: n >> 5,
                    kind: (n >> 11) as u8,
                };
                let raw = v2::encode_pte(p);
                let _ = writeln!(
                    s,
                    "    ({}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}),",
                    p.valid, ap(a), p.volatile, p.encrypted, p.privilege, p.read_only, p.atomic_disable,
                    hex64(addr), p.peer_id, hex32(p.comptagline), p.kind, hex64(raw)
                );
            }
        }
    }
    s.push_str("];\n\n/// `(va, walk_va -> Some([pde3, pde2, pde1, pde0, pte_64k, pte_4k]) or None)`.\npub const WALK: &[(u64, Option<[u32; 6]>)] = &[\n");
    for va in [0u64, 0x10000, 0x40_0000, 0x0fdf_0000, 0x2300_0000, 0x1_2345_6789_a000, (1 << 49) - 1, 1 << 49, u64::MAX] {
        let w = v2::walk_va(va).ok().map(|w| [w.pde3, w.pde2, w.pde1, w.pde0, w.pte_64k, w.pte_4k]);
        let _ = writeln!(s, "    ({}, {:?}),", hex64(va), w);
    }
    s.push_str("];\n\n/// `(pdb, aperture, volatile, big64, va_base, va_limit, (word_200, word_204, va_limit_208))`.\n#[allow(clippy::type_complexity)]\npub const INST_PDB: &[(u64, A, bool, bool, u64, u64, (u32, u32, u64))] = &[\n");
    for (i, a) in aps.iter().enumerate() {
        for (pdb, vb, vl) in [(0x2_bf6c_1000u64, 0u64, (1u64 << 49) - 1), (0x1234_5678_9000, 0x1000, 0x23ff_ffff), (0x1fff, 0, 0)] {
            let vol = i % 2 == 1;
            let big = i < 2;
            let r = v2::encode_inst_pdb(pdb, *a, vol, big, vb, vl);
            let _ = writeln!(s, "    ({}, {}, {vol}, {big}, {}, {}, ({}, {}, {})),", hex64(pdb), ap(*a), hex64(vb), hex64(vl), hex32(r.word_200), hex32(r.word_204), hex64(r.va_limit_208));
        }
    }
    s.push_str("];\n\n/// `(pdb, sysmem, all_va, all_pdb, replay, sys_membar, ack, cache, [(reg, value)] writes, poll (reg, mask, expect))`.\n#[allow(clippy::type_complexity)]\npub const TLB: &[(u64, bool, bool, bool, u8, bool, u8, u8, [(u32, u32); 3], (u32, u32, u32))] = &[\n");
    for (pdb, sys, all_va, all_pdb, rep, mb, ack, cache) in [
        (0x2_bf6c_1000u64, false, true, false, 0u8, false, 0u8, 0u8),
        (0x2_bf6c_1000, true, false, true, 7, true, 3, 7),
        (0xfff_ffff_f000, false, true, true, 0x5a, false, 0x6, 0x9),
        (0x1234_5678_9abc_d000, true, true, true, 1, true, 1, 1),
    ] {
        let ops = v2::encode_tlb_invalidate_mmio(v2::TlbInvalidateParams {
            pdb_phys: pdb,
            pdb_is_sysmem: sys,
            all_va,
            all_pdb,
            replay_mode: rep,
            sys_membar: mb,
            ack_type: ack,
            cache_level: cache,
        });
        let w = |o: &MmioOp| match *o {
            MmioOp::Write32 { reg, val } => format!("({}, {})", hex32(reg), hex32(val)),
            _ => panic!(),
        };
        let poll = match ops[3] {
            MmioOp::Poll32 { reg, mask, expect } => format!("({}, {}, {})", hex32(reg), hex32(mask), hex32(expect)),
            _ => panic!(),
        };
        let _ = writeln!(s, "    ({}, {sys}, {all_va}, {all_pdb}, {rep}, {mb}, {ack}, {cache}, [{}, {}, {}], {poll}),", hex64(pdb), w(&ops[0]), w(&ops[1]), w(&ops[2]));
    }
    s.push_str("];\n\n/// `(table, data, bytes, Some((directories, ptes)) or None)` for `Bar1VramSpan`.\n#[allow(clippy::type_complexity)]\npub const BAR1_SPAN: &[(u64, u64, u64, Option<([(u64, u64); 4], &[(u64, u64)])>)] = &[\n");
    for (t, d, b) in [
        (0x2_be00_0000u64, 0x2_be10_0000u64, 0x4000u64),
        (0x10_0000, 0x20_0000, 0x20_0000),
        (0x10_0000, 0x20_0000, 0x20_1000),
        (0, 0x20_0000, 0x1000),
        (0x10_0000, 0x10_2000, 0x1000),
        (0x10_0000, 0x20_0000, 0x800),
        (0x20_0000_0000, 0x10_0000, 0x1000),
    ] {
        match v2::Bar1VramSpan::new(t, d, b) {
            None => {
                let _ = writeln!(s, "    ({}, {}, {}, None),", hex64(t), hex64(d), hex64(b));
            }
            Some(span) => {
                let dirs: Vec<String> = span.directories().iter().map(|(o, v)| format!("({}, {})", hex64(*o), hex64(*v))).collect();
                let mut ptes = Vec::new();
                let mut i = 0u16;
                while let Some((o, v)) = span.pte(i) {
                    if i < 4 || u64::from(i) + 1 == b / 0x1000 {
                        ptes.push(format!("({}, {})", hex64(o), hex64(v)));
                    }
                    i += 1;
                }
                assert!(span.pte(i).is_none());
                let _ = writeln!(s, "    ({}, {}, {}, Some(([{}], &[{}]))),", hex64(t), hex64(d), hex64(b), dirs.join(", "), ptes.join(", "));
            }
        }
    }
    s.push_str("];\n\n/// GP100 base-target `ramin::encode_pdb`: `(dma, aperture 0/2/3, volatile, replayable, version2, big64, Some((low, high)) or None)`.\n#[allow(clippy::type_complexity)]\npub const RAMIN_PDB: &[(u64, u8, bool, bool, bool, bool, Option<(u32, u32)>)] = &[\n");
    for (dma, a) in [(0x2_bf6c_1000u64, 0u8), (0x1234_5678_9000, 2), (0xffff_ffff_ffff_f000, 3), (0x1_0000_0800, 0)] {
        for bits in 0u8..16 {
            let aperture = match a {
                0 => ramin::Aperture::Video,
                2 => ramin::Aperture::SystemCoherent,
                _ => ramin::Aperture::SystemNoncoherent,
            };
            let (vol, rep, v2b, big) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0);
            let r = ramin::encode_pdb(
                Some(ramin::RootDescriptor { dma_address: dma, aperture, volatile: vol }),
                ramin::Target::Base,
                rep,
                ramin::BaseFeatures { version2: v2b, big_page_64k: big },
            );
            let out = match r {
                Ok(w) => {
                    assert_eq!((w.low.offset, w.high.offset), (512, 516));
                    format!("Some(({}, {}))", hex32(w.low.value), hex32(w.high.value))
                }
                Err(_) => "None".into(),
            };
            let _ = writeln!(s, "    ({}, {a}, {vol}, {rep}, {v2b}, {big}, {out}),", hex64(dma));
        }
    }
    s.push_str("];\n");
    s
}

// ---------------------------------------------------------------- falcon

fn falcon_vectors() -> String {
    let mut s = header(
        "falcon",
        "gp107_firmware.rs:760-874 (masked_write, engine_pmc_mask, reset_falcon, reset_pmu_for_cold_post, bind_falcon_instance, wait_bind, stage_falcon_bootloader), :1017-1055 (bind_pmu_instance, run_falcon_bootloader), :1099-1108 (start_falcon)",
    );
    s.push_str("use super::replay::{Fixture, Op};\n\n");
    s.push_str("pub struct FalconCase {\n    pub name: &'static str,\n    pub fixture: Fixture,\n    pub base: u32,\n    pub arg: u64,\n    pub expected: u32,\n    pub result: i64,\n    pub trace: &'static [Op],\n}\n\n");
    type F = Box<dyn Fn(u32, u64, u32) -> i64>;
    let unit = |r: Result<(), i32>| i64::from(result_unit(r));
    let emit = |s: &mut String, list: &str, cases: Vec<(&str, Fixture, u32, u64, u32, F)>| {
        let _ = writeln!(s, "pub const {list}: &[FalconCase] = &[");
        for (name, fx, base, arg, exp, f) in cases {
            reset(&fx);
            let r = f(base, arg, exp);
            let t = take_trace();
            let _ = write!(
                s,
                "    FalconCase {{\n        name: \"{name}\",\n        fixture: {},\n        base: {},\n        arg: {},\n        expected: {},\n        result: {r},\n        trace: {},\n    }},\n",
                emit_fixture(&fx),
                hex32(base),
                hex64(arg),
                hex32(exp),
                emit_trace(&t)
            );
        }
        s.push_str("];\n\n");
    };
    let reset_f = || -> F { Box::new(move |b, _, _| unit(reset_falcon(&mut LockedGpuRegisters, b))) };
    emit(
        &mut s,
        "RESET",
        vec![
            ("sec2_scrub_done", Fixture::new().reg(SEC2 + 0x3c0, 0x10).script(SEC2 + 0x10c, &[6, 2]), SEC2, 0, 0, reset_f()),
            ("pmu_immediate", Fixture::new().reg(PMU + 0x3c0, 0xfffe), PMU, 0, 0, reset_f()),
            ("scrub_timeout", Fixture::new().reg(PMU + 0x10c, 4), PMU, 0, 0, reset_f()),
            ("pri_error", Fixture::new().reg(SEC2 + 0x10c, 0xbadf_0001), SEC2, 0, 0, reset_f()),
            ("all_ones", Fixture::new().reg(SEC2 + 0x10c, 0xffff_ffff), SEC2, 0, 0, reset_f()),
        ],
    );
    emit(
        &mut s,
        "RESET_PMU_FOR_COLD_POST",
        vec![(
            "pmu",
            Fixture::new().script(PMU + 0x10c, &[6]),
            PMU,
            0,
            0,
            Box::new(move |_, _, _| unit(reset_pmu_for_cold_post(&mut LockedGpuRegisters))),
        )],
    );
    let sec2_ok = Fixture::new().reg(SEC2 + 0x008, 8).script(SEC2 + 0x0dc, &[0x5000]).reg(SEC2 + 0x0dc, 0);
    let bind_f = || -> F { Box::new(move |_, a, _| unit(bind_falcon_instance(&mut LockedGpuRegisters, a))) };
    emit(
        &mut s,
        "BIND_SEC2",
        vec![
            ("bound", sec2_ok.clone().reg(SEC2 + 0x048, 0x10).reg(SEC2 + 0x604, 0xff), SEC2, 0x2_bf6c_0000, 0, bind_f()),
            (
                "bound_after_polls",
                Fixture::new().script(SEC2 + 0x008, &[0, 0, 8]).reg(SEC2 + 0x008, 8).script(SEC2 + 0x0dc, &[0x1000, 0x5000, 0x5000, 0x2000]).reg(SEC2 + 0x0dc, 0),
                SEC2,
                0x1_0000_0000,
                0,
                bind_f(),
            ),
            ("no_interrupt", Fixture::new().reg(SEC2 + 0x0dc, 0x5000), SEC2, 0x2_bf6c_0000, 0, bind_f()),
            ("context_never_idle", sec2_ok.clone().reg(SEC2 + 0x0dc, 0x5000).script(SEC2 + 0x0dc, &[0x5000]), SEC2, 0x2_bf6c_0000, 0, bind_f()),
            ("pri_error", Fixture::new().reg(SEC2 + 0x008, 0xbadf_1000), SEC2, 0x2_bf6c_0000, 0, bind_f()),
        ],
    );
    let pmu_bind = || -> F { Box::new(move |_, a, _| unit(bind_pmu_instance(&mut LockedGpuRegisters, a))) };
    emit(
        &mut s,
        "BIND_PMU",
        vec![
            ("bound", Fixture::new().script(PMU + 0x0dc, &[0x5000]).reg(PMU + 0x048, 2), PMU, 0x2_bf6c_6000, 0, pmu_bind()),
            ("state_timeout", Fixture::new().reg(PMU + 0x0dc, 0x1000), PMU, 0x2_bf6c_6000, 0, pmu_bind()),
        ],
    );
    // stage_falcon_bootloader: synthetic (non-firmware) bootloader and descriptor bytes.
    let boot: Vec<u8> = (0..0x200u32).map(|i| (i.wrapping_mul(29) ^ 0x5a) as u8).collect();
    let desc: Vec<u8> = (0..0x54u32).map(|i| (i.wrapping_mul(13) + 1) as u8).collect();
    let desc_words: Vec<u32> = desc.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    s.push_str("/// Synthetic bootloader / descriptor used by `STAGE` (not firmware).\n");
    let _ = writeln!(s, "pub const STAGE_BOOTLOADER: &[u8] = {};", emit_bytes(&boot));
    let _ = writeln!(s, "pub const STAGE_DESCRIPTOR: &[u8] = {};\n", emit_bytes(&desc));
    s.push_str("/// `arg` = bootloader length used (prefix of STAGE_BOOTLOADER), `expected` = boot_address;\n/// descriptor length = `STAGE_DESCRIPTOR_LEN[i]`.\n");
    let stage_cases: Vec<(&str, Fixture, u32, usize, u32, usize)> = vec![
        ("sec2_two_blocks", Fixture::new().reg(SEC2 + 0x108, 0x0400_0100).script(SEC2 + 0x1c4, &desc_words), SEC2, 0x200, 0x0000_fd00, 0x54),
        ("pmu_one_block", Fixture::new().reg(PMU + 0x108, 0x2000_0180).script(PMU + 0x1c4, &desc_words[..4]), PMU, 0x100, 0x1200, 0x10),
        ("descriptor_readback_mismatch", Fixture::new().reg(SEC2 + 0x108, 0x100).script(SEC2 + 0x1c4, &desc_words[..2]), SEC2, 0x100, 0, 0x54),
        ("empty_bootloader", Fixture::new().reg(SEC2 + 0x108, 0x100), SEC2, 0, 0, 0x54),
        ("unaligned_bootloader", Fixture::new().reg(SEC2 + 0x108, 0x100), SEC2, 0x180, 0, 0x54),
        ("bootloader_larger_than_imem", Fixture::new().reg(SEC2 + 0x108, 0x1), SEC2, 0x200, 0, 0x54),
    ];
    let _ = writeln!(s, "pub const STAGE_DESCRIPTOR_LEN: &[usize] = &[{}];\n", stage_cases.iter().map(|c| format!("0x{:x}", c.5)).collect::<Vec<_>>().join(", "));
    let mut boxed: Vec<(&str, Fixture, u32, u64, u32, F)> = Vec::new();
    for (name, fx, base, blen, addr, dlen) in stage_cases {
        let boot = boot.clone();
        let desc = desc.clone();
        boxed.push((
            name,
            fx,
            base,
            blen as u64,
            addr,
            Box::new(move |b, l, a| {
                let acr = AcrFirmware { bootloader: &boot[..l as usize], boot_address: a, descriptor: &desc[..dlen] };
                unit(stage_falcon_bootloader(&mut LockedGpuRegisters, b, &acr))
            }),
        ));
    }
    emit(&mut s, "STAGE", boxed);
    let run_f = || -> F { Box::new(move |b, a, e| unit(run_falcon_bootloader(&mut LockedGpuRegisters, b, a as u32, e))) };
    emit(
        &mut s,
        "RUN",
        vec![
            ("sec2_acr_halts_clean", Fixture::new().script(SEC2 + 0x100, &[0, 0, 0x12]).script(SEC2 + 0x040, &[0]), SEC2, 0xfd00, 0, run_f()),
            ("pmu_unload_halts_0x1d", Fixture::new().script(PMU + 0x100, &[0x10]).script(PMU + 0x040, &[0x1d]), PMU, 0x1200, 0x1d, run_f()),
            ("mailbox_mismatch", Fixture::new().script(SEC2 + 0x100, &[0x10]).script(SEC2 + 0x040, &[0xbad1]), SEC2, 0xfd00, 0, run_f()),
            ("never_halts", Fixture::new().reg(SEC2 + 0x100, 0), SEC2, 0xfd00, 0, run_f()),
        ],
    );
    let start_f = || -> F { Box::new(move |b, _, _| unit(start_falcon(&mut LockedGpuRegisters, b))) };
    emit(
        &mut s,
        "START",
        vec![
            ("alias_doorbell", Fixture::new().reg(SEC2 + 0x100, 0x40), SEC2, 0, 0, start_f()),
            ("plain_doorbell", Fixture::new().reg(FECS + 0x100, 0x10), FECS, 0, 0, start_f()),
            ("gpccs", Fixture::new().reg(GPCCS + 0x100, 0), GPCCS, 0, 0, start_f()),
        ],
    );
    let mw = || -> F {
        Box::new(move |reg, arg, val| unit(masked_write(&mut LockedGpuRegisters, reg, arg as u32, val)))
    };
    emit(
        &mut s,
        "MASKED_WRITE",
        vec![
            ("set_bit", Fixture::new().reg(0x200, 0x4000_0100), 0x200, 0x1000, 0xffff_ffff, mw()),
            ("clear_bits", Fixture::new().reg(0x200, 0xffff_ffff), 0x200, 0x0000_1100, 0, mw()),
        ],
    );
    // engine_pmc_mask: synthetic PTOP device-info tables (format per gp107_firmware.rs:776-798).
    let table = |entries: &[u32]| {
        let mut f = Fixture::new();
        for (i, e) in entries.iter().enumerate() {
            f = f.reg(0x22700 + 4 * i as u32, *e);
        }
        f
    };
    let enum_entry = |reset_bit: u32| 0x8000_0000 | (reset_bit << 9) | 4 | 2;
    let type_entry = |kind: u32, chained: bool| (if chained { 0x8000_0000 } else { 0 }) | (kind << 2) | 3;
    let pmc = || -> F { Box::new(move |_, engine, _| match engine_pmc_mask(&mut LockedGpuRegisters, engine as u32) { Ok(v) => i64::from(v), Err(e) => i64::from(e) }) };
    let gr_sec2 = table(&[
        0x8000_0001,
        enum_entry(12),
        type_entry(0, false),
        enum_entry(22),
        type_entry(0x0d, false),
    ]);
    emit(
        &mut s,
        "ENGINE_PMC_MASK",
        vec![
            ("graphics", gr_sec2.clone(), 0, 0, 0, pmc()),
            ("sec2", gr_sec2.clone(), 0, 0x0d, 0, pmc()),
            ("absent_engine", gr_sec2.clone(), 0, 0x13, 0, pmc()),
            ("engine_without_reset", table(&[type_entry(0x0d, false)]), 0, 0x0d, 0, pmc()),
            ("empty_table", Fixture::new(), 0, 0, 0, pmc()),
        ],
    );
    s
}

pub fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "out".into());
    std::fs::create_dir_all(&out).unwrap();
    let w = |name: &str, body: String| std::fs::write(format!("{out}/{name}"), body).unwrap();
    w("pramin_vectors.rs", pramin_vectors());
    w("vram_vectors.rs", vram_vectors());
    w("instance_vectors.rs", mmu_vectors());
    w("pascal_v2_vectors.rs", encoder_vectors());
    w("falcon_vectors.rs", falcon_vectors());
    println!("wrote vectors to {out}");
}
