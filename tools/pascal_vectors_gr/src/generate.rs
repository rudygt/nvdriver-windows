//! Drives the verbatim functions of the parent module and prints `gr_vectors.rs`.
use super::*;
use crate::MODEL;
use crate::gr_model::{self, Board, Fault, Model, SCRATCH, VRAM_BYTES};
use std::collections::BTreeMap;
use std::fmt::Write as _;

type Trace = Vec<(u8, u32, u32)>;

fn code(result: Result<(), i32>) -> i32 {
    match result {
        Ok(()) => 0,
        // `-EOPNOTSUPP` of an unusable BAR1 is `Error::Invalid` in the port.
        Err(-95) => -22,
        Err(error) => error,
    }
}

fn install(model: Model) {
    MODEL.with(|slot| *slot.borrow_mut() = model);
}

fn take() -> Model {
    MODEL.with(|slot| slot.replace(Model::new(&gr_model::full_gp104())))
}

fn graphics(board: &Board) -> NonContextInit {
    let chip = match board.chip {
        0x132 => ChipId::Gp102,
        0x134 => ChipId::Gp104,
        0x136 => ChipId::Gp106,
        _ => ChipId::Gp107,
    };
    unsafe { NonContextInit::request(core::ptr::null_mut(), chip, true) }.unwrap()
}

/// Runs `f` with an open aperture and closes it.
fn with_aperture(f: impl FnOnce(&mut Aperture<'_>) -> Result<(), i32>) -> i32 {
    let mut guard = LockedGpuRegisters;
    let mut aperture = Aperture::open(&mut guard).unwrap();
    let result = f(&mut aperture);
    code(aperture.close().and(result))
}

fn copy(state: &AcrState) -> AcrState {
    AcrState {
        graphics_state: state.graphics_state,
        // A plain record of integers.
        channel: state.channel.as_ref().map(|channel| unsafe { core::ptr::read(channel) }),
        ..AcrState::default()
    }
}

/// Detach, then the GR/FIFO reset hold, stopping at the first error as Linux does.
fn teardown(state: AcrState) -> (i32, ActiveAcrCycle) {
    let mut cycle = ActiveAcrCycle { shadow: SCRATCH, state };
    let result = with_aperture(|aperture| {
        cycle.detach_scratch(aperture.guard)?;
        hold_in_reset(aperture, &cycle.state)
    });
    (result, cycle)
}

struct Row {
    fault: Fault,
    start: i32,
    teardown: i32,
    events: u32,
    digest: u64,
}

fn emit_rows(out: &mut String, doc: &str, name: &str, rows: &[Row]) {
    let _ = writeln!(out, "/// {doc}\npub const {name}: &[Row] = &[");
    for row in rows {
        let fault = match row.fault {
            Fault::Register(a, b, c) => format!("Register({a:#x}, {b}, {c:#x})"),
            other => format!("{other:?}"),
        };
        let _ = writeln!(
            out,
            "    Row({fault}, {}, {}, {}, {:#x}),",
            row.start, row.teardown, row.events, row.digest
        );
    }
    out.push_str("];\n\n");
}

fn emit_trace(trace: &Trace) -> String {
    let mut out = String::from("&[");
    for (index, (kind, address, value)) in trace.iter().enumerate() {
        out.push_str(if index % 4 == 0 { "\n            " } else { " " });
        let _ = write!(out, "Op(b'{}', {address:#x}, {value:#x}),", *kind as char);
    }
    out.push_str("\n        ]");
    out
}

/// Faults for each register the fault-free run read: dead from the first read, stuck at zero,
/// stuck at ones, and dead from the last read.
fn register_faults(reads: &BTreeMap<u32, u32>) -> Vec<Fault> {
    let mut faults = Vec::new();
    for (&register, &count) in reads {
        if register == PRAMIN_WINDOW {
            continue;
        }
        faults.push(Fault::Register(register, 0, gr_model::PRI_ERROR));
        faults.push(Fault::Register(register, 0, 0));
        faults.push(Fault::Register(register, 0, u32::MAX));
        if count > 1 {
            faults.push(Fault::Register(register, count - 1, gr_model::PRI_ERROR));
        }
    }
    faults
}

fn topology_words(topology: &(nv_rs_core::rmapi::gpu::GrFloorsweeping,
    nv_rs_core::gpu::pascal_sm_order::PesMasks, usize)) -> String {
    let (floor, pes, bytes) = topology;
    format!(
        "Some(({:#x}, {:?}, PesMasks {{ gpcs: {}, ppc_nr: {}, masks: {:?} }}, {bytes:#x}))",
        floor.gpc_mask, floor.tpc_masks, pes.gpcs, pes.ppc_nr, pes.masks
    )
}

fn initialization(out: &mut String) {
    let base = GRAPHICS_VA + GOLDEN_BUFFER_OFFSET as u64;
    let _ = writeln!(
        out,
        "/// `initialize`, then `initialize_context` with buffers at {base:#x}, per modelled board.\n\
         pub const INITIALIZE: &[Initialize] = &["
    );
    for (name, board) in gr_model::boards() {
        let graphics = graphics(&board);
        install(Model::new(&board));
        let topology = graphics.initialize(&mut LockedGpuRegisters);
        let mut model = take();
        let (events, digest) = model.digest();
        model.restart(Fault::None);
        install(model);
        let context = graphics.initialize_context(&mut LockedGpuRegisters, base);
        let (context_events, context_digest) = take().digest();
        let _ = writeln!(
            out,
            "    Initialize {{\n        name: \"{name}\",\n        topology: {},\n        \
             initialize: ({}, {events}, {digest:#x}),\n        \
             context: ({}, {context_events}, {context_digest:#x}),\n    }},",
            topology.as_ref().map_or("None".into(), topology_words),
            code(topology.map(|_| ())),
            code(context),
        );
    }
    out.push_str("];\n\n");

    out.push_str(
        "/// `(initialize result, context result, digest of both)` of `random_board(index)`.\n\
         pub const RANDOM: &[(i32, i32, u64)] = &[\n",
    );
    for index in 0..gr_model::RANDOM_BOARDS {
        let board = gr_model::random_board(index);
        let graphics = graphics(&board);
        install(Model::new(&board));
        let first = code(graphics.initialize(&mut LockedGpuRegisters).map(|_| ()));
        let second = code(graphics.initialize_context(&mut LockedGpuRegisters, base));
        let _ = writeln!(out, "    ({first}, {second}, {:#x}),", take().digest().1);
    }
    out.push_str("];\n\n");
}

fn full_runs(out: &mut String) {
    out.push_str(
        "/// The whole `start_graphics` and teardown, one call each.\npub const FULL: &[Full] = &[\n",
    );
    for (name, board, traced) in [
        ("gp104_4x5", gr_model::full_gp104(), true),
        ("gp104_5_4_5_1", gr_model::floorswept_gp104(), true),
        ("gtx_1080_ti", gr_model::gtx_1080_ti(), false),
    ] {
        let graphics = graphics(&board);
        install(Model::new(&board).with_vram().recording());
        let mut state = AcrState::default();
        let start =
            with_aperture(|ap| start_graphics(ap, &graphics, SCRATCH, &mut state, None));
        assert_eq!(start, 0, "{name}");
        let mut model = take();
        let (events, digest) = model.digest();
        assert_eq!(model.outside(), 0, "{name}");
        let trace = model.trace.replace(Vec::new()).unwrap();
        model.restart(Fault::None);
        install(model);
        let golden = state.golden_image.take().unwrap();
        let checksum = golden.bytes().chunks_exact(4).fold(0u32, |sum, word| {
            sum.rotate_left(5).wrapping_add(get_word(word))
        });
        let (result, cycle) = teardown(state);
        let model = take();
        let (down_events, down_digest) = model.digest();
        let resources = cycle.resources().unwrap();
        let channel = cycle.state.channel.as_ref().unwrap();
        let show = |trace: &Trace| if traced { emit_trace(trace) } else { "&[]".into() };
        let _ = writeln!(
            out,
            "    Full {{\n        name: \"{name}\",\n        start: ({start}, {events}, {digest:#x}),\n        \
             teardown: ({result}, {down_events}, {down_digest:#x}),\n        \
             channel: ({}, {}, {:#x}, {:#x}, {:#x}),\n        \
             golden: ({:#x}, {checksum:#x}),\n        \
             resources: ({:#x}, {:#x}, {:#x}, {}),\n        global_mappings: {:?},\n        \
             trace: {},\n        teardown_trace: {},\n    }},",
            channel.chid, channel.runlist, channel.data, channel.runlist_address, channel.userd_bar_va,
            golden.bytes().len(),
            resources.vram_limit, resources.template, resources.template_bytes,
            resources.graphics_runlist, resources.global_mappings(),
            show(&trace), show(model.trace.as_ref().unwrap()),
        );
    }
    out.push_str("];\n\n");
}

fn refusals(out: &mut String) {
    out.push_str("/// `start_graphics` on `refused_boards`: `(result, accesses, digest)`.\n");
    out.push_str("pub const REFUSED: &[(i32, u32, u64)] = &[\n");
    for (_, board) in gr_model::refused_boards() {
        let graphics = graphics(&board);
        install(Model::new(&board));
        let mut state = AcrState::default();
        let result =
            with_aperture(|ap| start_graphics(ap, &graphics, SCRATCH, &mut state, None));
        let (events, digest) = take().digest();
        let _ = writeln!(out, "    ({result}, {events}, {digest:#x}),");
    }
    out.push_str("];\n\n");
}

fn sweeps(out: &mut String) {
    let board = gr_model::sweep_board();
    let graphics = graphics(&board);

    // First half: channel choice, resets and the PRAMIN writes.
    let first_half = |fault| {
        let mut model = Model::new(&board).with_vram();
        model.restart(fault);
        install(model);
        let mut state = AcrState::default();
        let start =
            with_aperture(|ap| start_first_half(ap, &graphics, SCRATCH, &mut state, None));
        let (down, _) = teardown(copy(&state));
        (start, down, state, take())
    };
    let row = |fault, start, teardown, model: &Model| {
        let (events, digest) = model.digest();
        Row { fault, start, teardown, events, digest }
    };
    let (_, _, _, clean) = first_half(Fault::None);
    let mut rows = Vec::new();
    for fault in register_faults(&clean.reads) {
        let (start, down, _, model) = first_half(fault);
        // A tolerated fault runs through all of the writes; the second-half sweep has those.
        if start != 0 && model.digest().0 < 5000 {
            rows.push(row(fault, start, down, &model));
        }
    }
    emit_rows(out, "`start` and teardown with a fault before the first VRAM write.", "EARLY", &rows);

    let reads = clean.vram_reads();
    let tables = GRAPHICS_INSTANCE_BYTES as u32 / 4;
    let rows: Vec<Row> = [1, tables, tables + 3, tables + 4 + 0x700, tables + 0x3000, reads]
        .into_iter()
        .map(|read| {
            let fault = Fault::Vram(read);
            let (start, down, _, model) = first_half(fault);
            assert_eq!(start, -5);
            row(fault, start, down, &model)
        })
        .collect();
    emit_rows(out, "`start` and teardown with a bad VRAM read-back while staging.", "STAGING", &rows);

    // Second half: every case starts from the same staged VRAM.
    install(Model::new(&board).with_vram());
    let mut staged_state = AcrState::default();
    let start =
        with_aperture(|ap| start_first_half(ap, &graphics, SCRATCH, &mut staged_state, None));
    assert_eq!(start, 0);
    let staged = take();
    let second_half = |fault| {
        let mut model = staged.clone();
        model.restart(fault);
        install(model);
        let mut state = copy(&staged_state);
        let start =
            with_aperture(|ap| start_second_half(ap, &graphics, SCRATCH, &mut state, None));
        (start, state)
    };
    let (start, ready_state) = second_half(Fault::None);
    assert_eq!(start, 0);
    let ready = take();
    let mut faults = vec![Fault::None];
    faults.extend(register_faults(&ready.reads));
    // FECS: every reply in turn is lost or reports the failure bit of its method. SEC2: every
    // word of its messages in turn is bad.
    const FECS_MAILBOX: u32 = 0x40_9800;
    const SEC2_EMEM: u32 = SEC2 + 0xac4;
    for skip in 1..ready.reads[&FECS_MAILBOX] {
        faults.extend([0, 0x22].map(|value| Fault::Register(FECS_MAILBOX, skip, value)));
    }
    faults.extend((1..ready.reads[&SEC2_EMEM]).map(|skip| Fault::Register(SEC2_EMEM, skip, 5)));
    faults.extend((1..=ready.bar1_operations()).map(Fault::Bar1));
    faults.extend((1..=ready.bar1_reads()).map(Fault::Bar1Data));
    let reads = ready.vram_reads();
    faults.extend((1..=24).chain((1..=40).map(|n| 24 + (reads - 24) * n / 40)).map(Fault::Vram));
    faults.extend([0x800, 0xffc, 0x1006, 0x16_0004, 0x2c_0000, 0x2c_0004, u32::MAX].map(Fault::MainBytes));
    let rows: Vec<Row> = faults
        .into_iter()
        .map(|fault| {
            let (start, state) = second_half(fault);
            let (down, _) = teardown(state);
            row(fault, start, down, &take())
        })
        .collect();
    emit_rows(
        out,
        "`start` after staging, then teardown, with one fault active throughout.",
        "SECOND_HALF",
        &rows,
    );

    out.push_str(
        "/// Each register of `TESTED_BITS` stuck at a single bit, for all 32 bits.\n\
         /// Register and reads left alone, then `(start, teardown)` results per bit, then the digest of the 32 digests.\n\
         pub const SINGLE_BIT: &[SingleBit] = &[\n",
    );
    assert_eq!(ready.reads[&FECS_MAILBOX], gr_model::MAILBOX_READS);
    for (register, skip) in gr_model::TESTED_BITS {
        let mut results = [(0, 0); 32];
        let mut digests = 0;
        for (bit, result) in results.iter_mut().enumerate() {
            let (start, state) = second_half(Fault::Register(register, skip, 1 << bit));
            let (down, _) = teardown(state);
            *result = (start, down);
            digests = gr_model::fold(digests, take().digest().1);
        }
        let _ = writeln!(out, "    (({register:#x}, {skip}), {results:?}, {digests:#x}),");
    }
    out.push_str("];\n\n");

    // Teardown alone, after a clean start.
    let down = |fault| {
        let mut model = ready.clone();
        model.restart(fault);
        install(model);
        let (result, _) = teardown(copy(&ready_state));
        (result, take())
    };
    let (_, clean) = down(Fault::None);
    let mut faults = vec![Fault::None];
    faults.extend(register_faults(&clean.reads));
    let rows: Vec<Row> = faults
        .into_iter()
        .map(|fault| {
            let (result, model) = down(fault);
            row(fault, 0, result, &model)
        })
        .collect();
    emit_rows(out, "Teardown after a clean start, with one fault.", "TEARDOWN", &rows);
}

pub fn vectors() -> String {
    let mut out = String::from(
        "// Generated by tools/pascal_vectors_gr; do not edit.\n\
         // Oracle: verbatim functions of nvdriver (Linux) aaeb3499, src/nvidia/kernel/gp107_gr.rs and\n\
         // gp107_firmware.rs, run on the host against the model in gr_model.rs with synthetic tables.\n\
         // Register addresses, values, digests and results only; no firmware bytes.\n\
         // `Op(kind, address, value)`: R read, W write, D delay (us), M/m BAR1 map/unmap (page), r/w BAR1\n\
         // read/write. Traces leave out PRAMIN data and window selection; digests include them.\n\n\
         use super::gr_model::Fault::{self, *};\nuse super::replay::Op;\nuse super::sm_order::PesMasks;\n\n\
         /// `(result, recorded accesses, digest)`.\npub type Run = (i32, u32, u64);\n\n\
         pub type SingleBit = ((u32, u32), [(i32, i32); 32], u64);\n\n\
         /// Fault, start result, teardown result, recorded accesses, digest.\n\
         pub struct Row(pub Fault, pub i32, pub i32, pub u32, pub u64);\n\n\
         pub struct Initialize {\n    pub name: &'static str,\n    \
         /// GPC mask, TPC masks, PES masks, global context buffer bytes.\n    \
         pub topology: Option<(u32, [u32; 8], PesMasks, usize)>,\n    \
         pub initialize: Run,\n    pub context: Run,\n}\n\n\
         pub struct Full {\n    pub name: &'static str,\n    pub start: Run,\n    pub teardown: Run,\n    \
         /// Channel, runlist, data, runlist address, USERD BAR1 address.\n    \
         pub channel: (u32, u32, u64, u64, u64),\n    /// Golden image bytes and checksum.\n    \
         pub golden: (usize, u32),\n    /// VRAM limit, template address, template bytes, runlist.\n    \
         pub resources: (u64, u64, u64, u32),\n    pub global_mappings: [(u64, u64, u64); 3],\n    \
         pub trace: &'static [Op],\n    pub teardown_trace: &'static [Op],\n}\n\n",
    );
    for (name, value) in [
        ("SCRATCH_BYTES", SCRATCH_BYTES),
        ("SCRATCH_MAPPED_BYTES", SCRATCH_MAPPED_BYTES),
        ("GRAPHICS_INSTANCE_BYTES", GRAPHICS_INSTANCE_BYTES),
        ("GOLDEN_BUFFER_BYTES", GOLDEN_BUFFER_BYTES),
    ] {
        let _ = writeln!(out, "pub const {name}: usize = {value:#x};");
    }
    let _ = writeln!(out, "pub const CLONED_CONTEXT_HEADER: [(usize, u32); 9] = {CLONED_CONTEXT_HEADER:?};\n");
    assert!(SCRATCH_BYTES <= VRAM_BYTES);
    initialization(&mut out);
    full_runs(&mut out);
    refusals(&mut out);
    sweeps(&mut out);
    out
}
