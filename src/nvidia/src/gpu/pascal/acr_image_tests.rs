//! Compares [`super::acr_image`] and [`super::wpr`] with the Linux results in
//! `acr_image_vectors.rs` and `wpr_vectors.rs`.
extern crate std;

use super::acr_fixture::{
    acr_bootloader, acr_file, acr_mutation, acr_ucode, pair_records, stock_mutation, wpr_mutation,
    GraphicsFiles, Hash, Records, ACR_MUTATIONS, IMAGE_ADDRESSES, PAIRS, PLACEMENTS,
    STOCK_MUTATIONS, WPR_ADDRESSES, WPR_MUTATIONS,
};
use super::acr_image::{AcrBootloader, AcrFirmware, AcrRecords, AcrUcode};
use super::wpr::{compose, GraphicsFirmware, Sec2Firmware};
use super::{acr_image_vectors as image_v, wpr_vectors as wpr_v, Error};
use std::vec;
use std::vec::Vec;

fn parse<'a>(ucode: &'a [u8], boot: &'a [u8]) -> Result<AcrFirmware<'a>, Error> {
    AcrFirmware::parse(AcrUcode::File(ucode), AcrBootloader::File(boot))
}

pub fn acr_records(records: &Records) -> AcrRecords<'_> {
    let [image, layout, production, debug, patch_location, patch_index] = records;
    AcrRecords {
        image,
        layout,
        production,
        debug,
        patch_location,
        patch_index,
    }
}

/// The bootloader file as its two records.
pub fn boot_records(file: &[u8]) -> AcrBootloader<'_> {
    AcrBootloader::Records {
        header: &file[0x20..0x38],
        image: &file[0x100..],
    }
}

fn parse_records<'a>(records: &'a Records, boot: &'a [u8]) -> Result<AcrFirmware<'a>, Error> {
    AcrFirmware::parse(
        AcrUcode::Records(acr_records(records)),
        AcrBootloader::File(boot),
    )
}

/// The hash the generator builds from the Linux `AcrFirmware`.
fn image_hash(acr: &AcrFirmware<'_>) -> u64 {
    let mut hash = Hash::new();
    hash.bytes(acr.bootloader);
    hash.word(acr.boot_address);
    for range in [acr.non_secure_code(), acr.secure_code(), acr.dmem()] {
        hash.word(range.start);
        hash.word(range.end);
    }
    hash.word(acr.image_size() as u32);
    hash.word(u32::from(acr.validate_dma().is_ok()));
    let mut output = vec![0xeeu8; acr.image_size() + 8];
    for debug in [false, true] {
        for (shadow, protected, size) in PLACEMENTS {
            output.fill(0xee);
            let result = acr.prepare_load(shadow, protected, size, debug, &mut output);
            hash.word(u32::from(result.is_ok()));
            hash.bytes(&output);
        }
        output.fill(0xee);
        hash.word(u32::from(acr.prepare_unload(debug, &mut output).is_ok()));
        hash.bytes(&output);
        let short = output.len() - 9;
        let result = acr.prepare_unload(debug, &mut output[..short]);
        hash.word(u32::from(result.is_ok()));
    }
    for address in IMAGE_ADDRESSES {
        let mut descriptor = vec![0xeeu8; acr.boot_descriptor_bytes()];
        hash.word(u32::from(
            acr.boot_descriptor(address, &mut descriptor).is_ok(),
        ));
        hash.bytes(&descriptor);
    }
    hash.0
}

/// Compares one result with a vector entry; an input Linux panics on must be refused.
fn assert_result(what: &str, index: usize, actual: Result<u64, Error>, linux: u64) {
    match linux {
        image_v::REFUSED | image_v::PANIC => {
            assert_eq!(actual, Err(Error::Invalid), "{what} {index}");
        }
        hash => assert_eq!(actual, Ok(hash), "{what} {index}"),
    }
}

/// Most mutations are refused; some must survive, or the comparison says little.
fn assert_mix(linux: &[u64]) {
    let refused = linux.iter().filter(|&&r| r <= image_v::PANIC).count();
    assert!(refused > 100 && linux.len() - refused > 50, "{refused}");
}

#[test]
fn acr_images_match_linux() {
    assert_eq!(image_v::PARSE.len(), ACR_MUTATIONS);
    assert_mix(image_v::PARSE);
    assert!(image_v::PARSE[0] > image_v::PANIC);
    for (index, &linux) in image_v::PARSE.iter().enumerate() {
        let (ucode, boot) = acr_mutation(index);
        let actual = parse(&ucode, &boot).map(|acr| image_hash(&acr));
        assert_result("parse", index, actual, linux);
    }
}

#[test]
fn stock_load_images_match_linux() {
    assert_eq!(image_v::PARSE_STOCK.len(), STOCK_MUTATIONS);
    assert_mix(image_v::PARSE_STOCK);
    assert!(image_v::PARSE_STOCK[0] > image_v::PANIC);
    for (index, &linux) in image_v::PARSE_STOCK.iter().enumerate() {
        let (records, boot) = stock_mutation(index);
        let actual = parse_records(&records, &boot).map(|acr| image_hash(&acr));
        assert_result("parse_stock_load", index, actual, linux);
    }
}

/// Load and unload images of all three R580 pairs, as files and as records, with the bootloader
/// as a file and as records.
#[test]
fn r580_shapes_match_linux() {
    let boot = acr_bootloader(5, 0x200);
    let boots = [AcrBootloader::File(&boot), boot_records(&boot)];
    assert_eq!(image_v::PAIRS.len(), PAIRS.len());
    for (pair, linux) in image_v::PAIRS.iter().enumerate() {
        for (records, linux) in pair_records(pair).iter().zip(linux) {
            let file = acr_file(records);
            let ucodes = [
                AcrUcode::File(&file),
                AcrUcode::Records(acr_records(records)),
            ];
            for (ucode, &linux) in ucodes.into_iter().zip(linux) {
                for boot in boots {
                    let acr = AcrFirmware::parse(ucode, boot).unwrap();
                    assert_eq!(image_hash(&acr), linux, "pair {pair}");
                    assert_eq!(acr.validate_dma(), Ok(()));
                    assert_eq!(acr.image_size(), records[0].len());
                }
            }
        }
    }
}

/// Only the signature slot of an unload image changes, wherever its layout puts it.
#[test]
fn unload_images_change_only_in_the_signature_slot() {
    for (pair, [_, shape]) in PAIRS.into_iter().enumerate() {
        let [_, records] = pair_records(pair);
        let acr = AcrFirmware::parse(
            AcrUcode::Records(acr_records(&records)),
            boot_records(&acr_bootloader(5, 0x200)),
        )
        .map(|acr| (acr.image_size(), acr.dmem()));
        assert_eq!(acr, Ok((shape.bytes as usize, shape.data.0..shape.bytes)));
        for (debug, signature) in [(false, &records[2]), (true, &records[3])] {
            let boot = acr_bootloader(5, 0x200);
            let acr = parse_records(&records, &boot).unwrap();
            let mut output = records[0].clone();
            acr.prepare_unload(debug, &mut output).unwrap();
            let slot = shape.patch as usize..shape.patch as usize + 16;
            assert_eq!(&output[slot.clone()], &signature[..]);
            output[slot.clone()].copy_from_slice(&records[0][slot]);
            assert_eq!(output, records[0]);
        }
    }
}

#[test]
fn bad_bootloader_records_are_refused() {
    let file = acr_bootloader(5, 0x200);
    let ucode = acr_ucode(4);
    let parse = |header, image| {
        let boot = AcrBootloader::Records { header, image };
        AcrFirmware::parse(AcrUcode::File(&ucode), boot).map(|acr| acr.boot_address)
    };
    let (header, image) = (&file[0x20..0x38], &file[0x100..]);
    assert_eq!(parse(header, image), Ok(0xfd00));
    assert_eq!(parse(&file[0x20..0x34], image), Err(Error::Invalid));
    assert_eq!(parse(&file[0x20..0x3c], image), Err(Error::Invalid));
    assert_eq!(parse(header, &image[1..]), Err(Error::Invalid));
    assert_eq!(parse(&[0xff; 24], image), Err(Error::Invalid));
}

#[test]
fn every_truncated_acr_file_is_refused() {
    let (ucode, boot) = acr_mutation(0);
    for len in 0..ucode.len() {
        assert!(parse(&ucode[..len], &boot).is_err(), "{len}");
    }
    for len in 0..boot.len() {
        assert!(parse(&ucode, &boot[..len]).is_err(), "{len}");
    }
}

/// Linux `load_rejects_a_signature_slot_that_overlaps_descriptor_fields`.
#[test]
fn a_signature_over_the_region_descriptor_is_refused() {
    let (_, boot) = acr_mutation(0);
    let mut ucode = acr_ucode(50);
    let mut output = vec![0u8; ucode.len()];
    // The data segment starts at 0x600; the descriptor fields lie at 0x210..0x23c in it.
    for (patch, accepted) in [
        (0x600 + 0x200, true),
        (0x600 + 0x201, false),
        (0x810, false),
    ] {
        ucode[0xa0..0xa4].copy_from_slice(&u32::to_le_bytes(patch));
        let acr = parse(&ucode, &boot).unwrap();
        let (shadow, protected, size) = PLACEMENTS[0];
        let result = acr.prepare_load(shadow, protected, size, false, &mut output);
        assert_eq!(result.is_ok(), accepted, "{patch:#x}");
    }
}

fn graphics(files: &GraphicsFiles) -> GraphicsFirmware<'_> {
    let [bootloader, instructions, data, signature] = files;
    GraphicsFirmware {
        bootloader,
        instructions,
        data,
        signature,
    }
}

fn sec2(files: &[Vec<u8>; 3]) -> Sec2Firmware<'_> {
    let [descriptor, image, signature] = files;
    Sec2Firmware {
        descriptor,
        image,
        signature,
    }
}

fn wpr_hash(size: u32, output: &[u8]) -> u64 {
    let mut hash = Hash::new();
    hash.word(size);
    hash.bytes(output);
    hash.0
}

#[test]
fn wpr_images_match_linux() {
    assert_eq!(wpr_v::COMPOSE.len(), WPR_MUTATIONS);
    assert_mix(wpr_v::COMPOSE);
    // The size cases at the front are all valid.
    assert!(wpr_v::COMPOSE[..6].iter().all(|&r| r > wpr_v::PANIC));
    let mut output = vec![0u8; 0x10_0000];
    for (index, &linux) in wpr_v::COMPOSE.iter().enumerate() {
        let (fecs, gpccs, controller) = wpr_mutation(index);
        output.fill(0xee);
        let actual = compose(
            graphics(&fecs),
            graphics(&gpccs),
            sec2(&controller),
            WPR_ADDRESSES[0],
            &mut output,
        );
        // A refused input leaves the output alone.
        if actual.is_err() {
            assert!(output.iter().all(|&b| b == 0xee), "compose {index}");
        }
        let actual = actual.map(|size| wpr_hash(size, &output));
        assert_result("compose", index, actual, linux);
    }
}

#[test]
fn wpr_address_and_output_limits_match_linux() {
    let (fecs, gpccs, controller) = wpr_mutation(0);
    assert_eq!(wpr_v::ADDRESSES.len(), WPR_ADDRESSES.len());
    for (address, linux) in WPR_ADDRESSES.into_iter().zip(wpr_v::ADDRESSES) {
        for (room, &linux) in [0x4_0000, 0x3_ffff].into_iter().zip(linux) {
            let mut output = vec![0xeeu8; room];
            let actual = compose(
                graphics(&fecs),
                graphics(&gpccs),
                sec2(&controller),
                address,
                &mut output,
            )
            .map(|size| wpr_hash(size, &output));
            assert_result("address", room, actual, linux);
        }
    }
}
