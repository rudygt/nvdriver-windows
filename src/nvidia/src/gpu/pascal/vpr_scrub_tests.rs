//! Compares [`super::vpr_scrub`] with the Linux results in `vpr_scrub_vectors.rs`.
extern crate std;

use super::acr_fixture::{
    digest, scrub_cases, scrub_mutation, scrubber_file, shorten, Config, Files, ReadFault, NVDEC,
    NVDEC_ENABLE, SCRUB_MUTATIONS,
};
use super::acr_tests::Gpu;
use super::vpr_scrub::{
    scrub, scrub_protected_video, top_engine, Engine, ScrubError, Scrubber, TOP_NVDEC,
};
use super::vpr_scrub_vectors as v;
use super::Error;
use crate::gpu::MmioAccess;

fn run(gpu: &Gpu, files: &Files) -> v::Outcome {
    let (mut io, mut clock) = (gpu.clone(), gpu.clone());
    let result = scrub_protected_video(&mut io, &mut clock, || {
        let missing = gpu.with(|d| {
            d.event(b'B');
            d.config.scrubber_missing
        });
        // Linux: -ENOENT, which has no counterpart here; the loader picks the error.
        if missing {
            Err(Error::NoDevice)
        } else {
            Ok(&files.scrubber)
        }
    });
    let (errno, kind, mailbox) = match result {
        Ok(_) => (0, 0, 0),
        Err(ScrubError::Firmware(_)) => (-2, 0, 0),
        Err(error) => match error {
            ScrubError::Image => (error.error().errno(), 2, 0),
            ScrubError::NoEngine => (error.error().errno(), 3, 0),
            ScrubError::Timeout => (error.error().errno(), 4, 0),
            ScrubError::Mailbox(mailbox) => (error.error().errno(), 5, mailbox),
            _ => (error.error().errno(), 6, 0),
        },
    };
    let (events, hash) = gpu.with(|d| digest(&d.trace));
    (errno, kind, mailbox, events, hash)
}

#[test]
fn scrub_cases_match_linux() {
    let files = Files::new();
    let cases = scrub_cases();
    assert_eq!(cases.len(), v::SCRUB.len());
    for (index, ((name, config), linux)) in cases.into_iter().zip(v::SCRUB).enumerate() {
        assert_eq!(name, linux.0);
        let gpu = Gpu::new(&config);
        let outcome = run(&gpu, &files);
        if index == 0 {
            let trace = gpu.with(|d| shorten(&d.trace));
            for (line, (actual, linux)) in trace.iter().zip(v::SCRUB_TRACE).enumerate() {
                assert_eq!(actual, linux, "event {line}");
            }
            assert_eq!(trace.len(), v::SCRUB_TRACE.len());
            // NVDEC stays enabled.
            assert_ne!(gpu.with(|d| d.peek(0x200)) & NVDEC_ENABLE, 0);
        }
        assert_eq!(outcome, linux.1, "{name}");
    }
}

#[test]
fn changed_register_reads_match_linux() {
    let files = Files::new();
    assert!(v::READ_FAULTS.len() > 100);
    for &(index, value, sticky, linux) in v::READ_FAULTS {
        let mut config = Config::new();
        config.read_fault = Some(ReadFault {
            index,
            value,
            sticky,
        });
        let outcome = run(&Gpu::new(&config), &files);
        assert_eq!(outcome, linux, "read {index} = {value:#x}, sticky {sticky}");
    }
}

/// The two checks that c47cf337 has and aaeb3499 lacks.
fn refused_only_by_the_added_checks(file: &[u8]) -> bool {
    let at = |offset: usize| u32::from_le_bytes(file[offset..offset + 4].try_into().unwrap());
    let load = at(at(12) as usize + 24) as usize;
    let entry = |index: usize| at(load + index * 4);
    let (plain, secure) = (entry(0), entry(5));
    let secure_bytes = entry(5 + entry(4) as usize);
    secure & 3 != 0
        || plain.saturating_add(entry(1)) > 0x1_0000
        || secure.next_multiple_of(0x100) + secure_bytes > 0x1_0000
}

#[test]
fn scrubber_images_match_linux() {
    assert_eq!(v::IMAGES.len(), SCRUB_MUTATIONS);
    let (mut accepted, mut added) = (0, 0);
    for (index, &linux) in v::IMAGES.iter().enumerate() {
        let file = scrub_mutation(index);
        let gpu = Gpu::new(&Config::new());
        if Scrubber::parse(&file).is_none() {
            assert_eq!(
                scrub(&mut gpu.clone(), &mut gpu.clone(), &file),
                Err(ScrubError::Image)
            );
            assert!(gpu.with(|d| d.trace.is_empty()), "image {index}");
            if linux != v::REFUSED {
                assert!(refused_only_by_the_added_checks(&file), "image {index}");
                added += 1;
            }
            continue;
        }
        let _ = scrub(&mut gpu.clone(), &mut gpu.clone(), &file);
        assert_eq!(gpu.with(|d| digest(&d.trace).1), linux, "image {index}");
        accepted += 1;
    }
    assert!(accepted > 50, "{accepted} accepted");
    assert!(added > 0, "no mutation reached the added checks");
}

#[test]
fn every_truncated_scrubber_file_is_refused() {
    let file = scrubber_file(60, 0x100);
    assert!(Scrubber::parse(&file).is_some());
    for len in 0..file.len() {
        assert!(Scrubber::parse(&file[..len]).is_none(), "{len}");
    }
}

#[test]
fn nvdec_is_found_in_the_device_table() {
    let gpu = Gpu::new(&Config::new());
    let nvdec = Engine {
        base: NVDEC,
        reset: NVDEC_ENABLE,
    };
    assert_eq!(top_engine(&gpu, TOP_NVDEC), Some(nvdec));
    assert_eq!(top_engine(&gpu, 0x3f), None);
    assert_eq!(gpu.read32(0x2_2700), 0);
}
