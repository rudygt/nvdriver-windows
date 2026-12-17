//! Replays the Linux falcon register traces (`falcon_vectors.rs`) against [`super::falcon`].
use super::falcon::*;
use super::falcon_vectors as v;
use super::replay::{assert_trace, Fake, Fixture};
use super::Error;

fn code(r: Result<(), Error>) -> i64 {
    i64::from(r.map_or_else(|e| e.errno(), |()| 0))
}

fn replay(
    list: &[v::FalconCase],
    run: impl Fn(&mut Fake, &mut Fake, usize, &v::FalconCase) -> i64,
) {
    assert!(!list.is_empty());
    for (index, case) in list.iter().enumerate() {
        let mut io = Fake::new(&case.fixture);
        let mut clock = io.clone();
        let result = run(&mut io, &mut clock, index, case);
        assert_eq!(result, case.result, "{}: result", case.name);
        assert_trace(case.name, &io.take_trace(), case.trace);
    }
}

#[test]
fn reset_matches_linux() {
    replay(v::RESET, |io, clock, _, c| {
        code(reset_falcon(io, clock, c.base))
    });
    replay(v::RESET_PMU_FOR_COLD_POST, |io, clock, _, _| {
        code(reset_pmu_for_cold_post(io, clock))
    });
}

#[test]
fn instance_bind_matches_linux() {
    replay(v::BIND_SEC2, |io, clock, _, c| {
        assert_eq!(c.base, SEC2);
        code(bind_falcon_instance(io, clock, c.arg))
    });
    replay(v::BIND_PMU, |io, clock, _, c| {
        assert_eq!(c.base, PMU);
        code(bind_pmu_instance(io, clock, c.arg))
    });
}

#[test]
fn bootloader_staging_matches_linux() {
    assert_eq!(v::STAGE.len(), v::STAGE_DESCRIPTOR_LEN.len());
    replay(v::STAGE, |io, _, index, c| {
        let bootloader = &v::STAGE_BOOTLOADER[..c.arg as usize];
        let descriptor = &v::STAGE_DESCRIPTOR[..v::STAGE_DESCRIPTOR_LEN[index]];
        code(stage_falcon_bootloader(
            io, c.base, bootloader, c.expected, descriptor,
        ))
    });
}

/// SEC2 with one 256-byte IMEM block (HWCFG = 1), so a 256-byte bootloader passes the
/// capacity check and staging reaches the descriptor checks.
fn sec2_with_one_imem_block() -> Fake {
    Fake::new(&Fixture {
        init: &[(SEC2 + 0x108, 1)],
        scripts: &[],
    })
}

#[test]
fn oversized_descriptor_is_refused_before_any_write() {
    let mut io = sec2_with_one_imem_block();
    let descriptor = [0u8; MAX_DESCRIPTOR_BYTES + 4];
    let r = stage_falcon_bootloader(&mut io, SEC2, &[0; 0x100], 0, &descriptor);
    assert_eq!(r, Err(Error::Invalid));
    assert!(io.take_trace().iter().all(|e| e.0 == b'R'));
}

#[test]
fn partial_descriptor_word_is_refused_before_any_write() {
    for len in [1, 2, 3, 0x51, 0x53] {
        let mut io = sec2_with_one_imem_block();
        let descriptor = [0xa5u8; MAX_DESCRIPTOR_BYTES];
        let r = stage_falcon_bootloader(&mut io, SEC2, &[0; 0x100], 0, &descriptor[..len]);
        assert_eq!(r, Err(Error::Invalid), "{len:#x}");
        assert!(io.take_trace().iter().all(|e| e.0 == b'R'), "{len:#x}");
    }
    // Whole-word descriptors still stage (the Fake reads the DMEM port back as written).
    for len in [0, 4, MAX_DESCRIPTOR_BYTES] {
        let mut io = sec2_with_one_imem_block();
        let descriptor = [0u8; MAX_DESCRIPTOR_BYTES];
        let r = stage_falcon_bootloader(&mut io, SEC2, &[0; 0x100], 0, &descriptor[..len]);
        assert_eq!(r, Ok(()), "{len:#x}");
    }
}

#[test]
fn run_to_halt_matches_linux() {
    replay(v::RUN, |io, clock, _, c| {
        code(run_falcon_bootloader(
            io,
            clock,
            c.base,
            c.arg as u32,
            c.expected,
        ))
    });
}

#[test]
fn start_matches_linux() {
    replay(v::START, |io, _, _, c| {
        start_falcon(io, c.base);
        0
    });
}

#[test]
fn masked_write_and_engine_reset_bits_match_linux() {
    replay(v::MASKED_WRITE, |io, _, _, c| {
        masked_write(io, c.base, c.arg as u32, c.expected);
        0
    });
    replay(v::ENGINE_PMC_MASK, |io, _, _, c| {
        engine_pmc_mask(io, c.arg as u32).map_or_else(|e| i64::from(e.errno()), i64::from)
    });
}
