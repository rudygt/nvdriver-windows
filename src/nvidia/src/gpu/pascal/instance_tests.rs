//! Replays the Linux instance-image outputs and MMU register traces (`instance_vectors.rs`).
extern crate std;

use super::instance::{
    activate_bar1, apply_gp102_bif_quirk, instance_image, invalidate_context_table, CODE_VA,
    GRAPHICS_LEAVES, PAGE,
};
use super::instance_vectors as v;
use super::replay::{assert_trace, Fake};
use crate::mmu::pascal_v2::{
    encode_pde_single, encode_pte, Aperture, PdeSingleParams, PteAperture, PteParams,
};
use crate::mmu::ramin::{encode_pdb, BaseFeatures, RootDescriptor, Target};
use std::vec;

fn word(image: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(image[offset..offset + 8].try_into().unwrap())
}

#[test]
fn graphics_leaf_limit_matches_the_linux_build() {
    assert_eq!(GRAPHICS_LEAVES, v::GRAPHICS_LEAVES);
    assert_eq!(
        v::GRAPHICS_INSTANCE_BYTES as u64,
        (5 + GRAPHICS_LEAVES) * PAGE
    );
    // The GR scratch space of the Linux bring-up fills all eight leaves.
    assert!(v::INSTANCE_IMAGE
        .iter()
        .any(|c| c.name == "graphics_scratch"
            && c.bytes == v::SCRATCH_MAPPED_BYTES
            && c.result == 0));
}

#[test]
fn instance_images_match_linux() {
    assert!(v::INSTANCE_IMAGE.len() >= 15);
    for case in v::INSTANCE_IMAGE {
        let mut image = vec![0u8; case.image_len];
        let result = instance_image(
            case.instance,
            case.data,
            case.virtual_base,
            case.bytes,
            case.engine_pointer,
            &mut image,
        );
        assert_eq!(
            result.map_or_else(|e| e.errno(), |()| 0),
            case.result,
            "{}",
            case.name
        );
        let mut expected = vec![0u8; case.image_len];
        for &(offset, value) in case.words {
            expected[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        assert!(image == expected, "{}: image differs", case.name);
    }
}

/// A byte count that overflows the leaf arithmetic is rejected, not a panic (the release
/// profile keeps overflow checks on).
#[test]
fn instance_image_rejects_an_overflowing_size() {
    let mut image = vec![0u8; 6 * PAGE as usize];
    for bytes in [usize::MAX, usize::MAX - 0xffff] {
        assert_eq!(
            instance_image(0x10_0000, 0x20_0000, 0x1_0000, bytes, 0, &mut image),
            Err(super::Error::Invalid)
        );
    }
    assert!(image.iter().all(|&b| b == 0));
    // The largest single-leaf size at this base still maps.
    assert_eq!(
        instance_image(0x10_0000, 0x20_0000, 0x1_0000, 0x1f_0000, 0, &mut image),
        Ok(())
    );
}

/// The hand-built entries are the v2 encoder outputs: VRAM PDEs, VRAM PTEs with the GP100
/// PTE aperture 0, and a version-2, 64 KiB big-page PDB.
#[test]
fn instance_image_entries_are_pascal_v2_encodings() {
    let (instance, data) = (0x2_bf6c_0000u64, 0x2_bf6d_0000u64);
    let mut image = vec![0u8; 6 * PAGE as usize];
    instance_image(instance, data, CODE_VA, 0x3000, 0, &mut image).unwrap();
    let pdb = encode_pdb(
        Some(RootDescriptor {
            dma_address: instance + PAGE,
            aperture: crate::mmu::ramin::Aperture::Video,
            volatile: false,
        }),
        Target::Base,
        false,
        BaseFeatures {
            version2: true,
            big_page_64k: true,
        },
    )
    .unwrap();
    assert_eq!(word(&image, 0x200) as u32, pdb.low.value);
    assert_eq!((word(&image, 0x200) >> 32) as u32, pdb.high.value);
    let pde = |page: u64| {
        encode_pde_single(PdeSingleParams {
            aperture: Aperture::VideoMemory,
            volatile: false,
            addr: instance + page * PAGE,
        })
    };
    // CODE_VA = 0x10000: directory entries 0, PDE0 index 0 (small half at +8), PTE index 16.
    assert_eq!(word(&image, PAGE as usize), pde(2));
    assert_eq!(word(&image, 2 * PAGE as usize), pde(3));
    assert_eq!(word(&image, 3 * PAGE as usize), pde(4));
    assert_eq!(word(&image, 4 * PAGE as usize + 8), pde(5));
    for page in 0..3u64 {
        let pte = encode_pte(PteParams {
            valid: true,
            aperture: PteAperture::VideoMemory,
            volatile: false,
            encrypted: false,
            privilege: false,
            read_only: false,
            atomic_disable: false,
            phys_addr: data + page * PAGE,
            peer_id: 0,
            comptagline: 0,
            kind: 0,
        });
        assert_eq!(
            word(&image, 5 * PAGE as usize + (16 + page as usize) * 8),
            pte
        );
    }
}

fn replay(list: &[v::SequenceCase], run: impl Fn(&mut Fake, u64, bool) -> i32) {
    assert!(!list.is_empty());
    for case in list {
        let mut fake = Fake::new(&case.fixture);
        let result = run(&mut fake, case.arg, case.flag);
        assert_eq!(result, case.result, "{}: result", case.name);
        assert_trace(case.name, &fake.take_trace(), case.trace);
    }
}

#[test]
fn tlb_invalidate_matches_linux() {
    replay(v::INVALIDATE, |fake, root, hub_only| {
        let mut clock = fake.clone();
        invalidate_context_table(fake, &mut clock, root, hub_only)
            .map_or_else(|e| e.errno(), |()| 0)
    });
}

#[test]
fn bar1_bind_matches_linux() {
    replay(v::ACTIVATE_BAR1, |fake, instance, _| {
        let mut clock = fake.clone();
        activate_bar1(fake, &mut clock, instance).map_or_else(|e| e.errno(), |()| 0)
    });
}

#[test]
fn gp102_bif_quirk_matches_linux() {
    replay(v::BIF_QUIRK, |fake, _, gp102| {
        apply_gp102_bif_quirk(fake, gp102);
        0
    });
}
