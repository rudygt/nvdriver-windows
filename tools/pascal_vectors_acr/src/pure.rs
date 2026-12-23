//! Results of the parsers and composers, and of the scrub sequence.
use crate::fixture::{self, Config, Hash, ReadFault};
use crate::{header, linux, trace_lines};
use nv_rs_core::gpu::gp107_acr::{AcrFirmware, StockLoad};
use nv_rs_core::gpu::gp107_wpr::{self, GraphicsFirmware, Sec2Firmware};
use nv_rs_core::gpu::gp10x_vpr_scrub::Scrubber;
use std::fmt::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// `f`, or `None` when the Linux code panics (an overflow or an index out of range).
fn guarded<T>(f: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(f)).ok()
}

/// Everything an `AcrFirmware` yields. The tests build the same hash from the port.
fn image_hash(acr: &AcrFirmware<'_>) -> u64 {
    let mut hash = Hash::new();
    hash.bytes(acr.bootloader);
    hash.word(acr.boot_address);
    for range in [acr.non_secure_code(), acr.secure_code(), acr.dmem()] {
        hash.word(range.start);
        hash.word(range.end);
    }
    hash.word(acr.image_size() as u32);
    hash.word(u32::from(linux::validate(acr)));
    let mut output = vec![0xeeu8; acr.image_size() + 8];
    for debug in [false, true] {
        for (shadow, protected, size) in fixture::PLACEMENTS {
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
    for address in fixture::IMAGE_ADDRESSES {
        let mut descriptor = vec![0xeeu8; acr.boot_descriptor_bytes()];
        hash.word(u32::from(
            acr.boot_descriptor(address, &mut descriptor).is_ok(),
        ));
        hash.bytes(&descriptor);
    }
    hash.0
}

fn list(s: &mut String, name: &str, doc: &str, values: impl Iterator<Item = Option<Option<u64>>>) {
    writeln!(s, "/// {doc}\npub const {name}: &[u64] = &[").unwrap();
    for value in values {
        match value {
            Some(Some(hash)) => writeln!(s, "    {hash:#018x},").unwrap(),
            Some(None) => s.push_str("    REFUSED,\n"),
            None => s.push_str("    PANIC,\n"),
        }
    }
    s.push_str("];\n\n");
}

const REFUSED: &str = "/// Linux refused the input.\npub const REFUSED: u64 = 0;\n\n";
const PANIC: &str =
    "/// Linux panicked on the input; the port must refuse it.\npub const PANIC: u64 = 1;\n\n";

fn stock(records: &fixture::Records) -> StockLoad<'_> {
    let [image, layout, production, debug, patch_location, patch_index] = records;
    StockLoad {
        image,
        layout,
        production,
        debug,
        patch_location,
        patch_index,
    }
}

pub fn image_vectors() -> String {
    let mut s = header("gp107_acr.rs AcrFirmware and gp107_firmware.rs validate_acr_dma");
    s.push_str(REFUSED);
    s.push_str(PANIC);
    list(
        &mut s,
        "PARSE",
        "`acr_mutation` inputs through `AcrFirmware::parse`: hash of everything it yields.",
        (0..fixture::ACR_MUTATIONS).map(|index| {
            let (ucode, boot) = fixture::acr_mutation(index);
            guarded(|| {
                AcrFirmware::parse(&ucode, &boot)
                    .ok()
                    .map(|a| image_hash(&a))
            })
        }),
    );
    list(
        &mut s,
        "PARSE_STOCK",
        "`stock_mutation` inputs through `AcrFirmware::parse_stock_load`.",
        (0..fixture::STOCK_MUTATIONS).map(|index| {
            let (records, boot) = fixture::stock_mutation(index);
            guarded(|| {
                AcrFirmware::parse_stock_load(&stock(&records), &boot)
                    .ok()
                    .map(|a| image_hash(&a))
            })
        }),
    );
    s.push_str(
        "/// Load and unload image of each of `PAIRS`: the hash of the file form, then of the\n\
         /// records through `parse_stock_load`, which Linux itself uses for one of them only.\n\
         pub const PAIRS: &[[[u64; 2]; 2]] = &[\n",
    );
    let boot = fixture::acr_bootloader(5, 0x200);
    for pair in 0..fixture::PAIRS.len() {
        let [load, unload] = fixture::pair_records(pair).map(|records| {
            let file = fixture::acr_file(&records);
            let file = image_hash(&AcrFirmware::parse(&file, &boot).unwrap());
            let load = stock(&records);
            let records = image_hash(&AcrFirmware::parse_stock_load(&load, &boot).unwrap());
            format!("[{file:#018x}, {records:#018x}]")
        });
        writeln!(s, "    [{load}, {unload}],").unwrap();
    }
    s.push_str("];\n\n");
    s
}

fn graphics(files: &fixture::GraphicsFiles) -> GraphicsFirmware<'_> {
    let [bootloader, instructions, data, signature] = files;
    GraphicsFirmware {
        bootloader,
        instructions,
        data,
        signature,
    }
}

pub fn wpr_vectors() -> String {
    let mut s = header("gp107_wpr.rs compose");
    s.push_str(REFUSED);
    s.push_str(PANIC);
    list(
        &mut s,
        "COMPOSE",
        "`wpr_mutation` inputs through `compose`: hash of region size and image.",
        (0..fixture::WPR_MUTATIONS).map(|index| {
            let (fecs, gpccs, [descriptor, image, signature]) = fixture::wpr_mutation(index);
            let mut output = vec![0xeeu8; 0x10_0000];
            let sec2 = Sec2Firmware {
                descriptor: &descriptor,
                image: &image,
                signature: &signature,
            };
            guarded(|| {
                let address = fixture::WPR_ADDRESSES[0];
                gp107_wpr::compose(
                    graphics(&fecs),
                    graphics(&gpccs),
                    sec2,
                    address,
                    &mut output,
                )
                .ok()
            })
            .map(|size| {
                size.map(|size| {
                    let mut hash = Hash::new();
                    hash.word(size);
                    hash.bytes(&output);
                    hash.0
                })
            })
        }),
    );
    s.push_str(
        "/// The unchanged input at `WPR_ADDRESSES`, with room for one region and with one\n",
    );
    s.push_str("/// byte less: region size and image hash, `REFUSED` for an error.\n");
    s.push_str("pub const ADDRESSES: &[[u64; 2]] = &[\n");
    let (fecs, gpccs, [descriptor, image, signature]) = fixture::wpr_mutation(0);
    for address in fixture::WPR_ADDRESSES {
        let results = [0x4_0000, 0x3_ffff].map(|room| {
            let mut output = vec![0xeeu8; room];
            let sec2 = Sec2Firmware {
                descriptor: &descriptor,
                image: &image,
                signature: &signature,
            };
            gp107_wpr::compose(
                graphics(&fecs),
                graphics(&gpccs),
                sec2,
                address,
                &mut output,
            )
            .map_or(0, |size| {
                let mut hash = Hash::new();
                hash.word(size);
                hash.bytes(&output);
                hash.0
            })
        });
        writeln!(s, "    [{:#018x}, {:#018x}],", results[0], results[1]).unwrap();
    }
    s.push_str("];\n");
    s
}

fn scrub(config: &Config) -> (String, crate::fixture::Device) {
    linux::install(config);
    let (error, kind, mailbox) = linux::scrub();
    let device = linux::take_device();
    let (events, hash) = fixture::digest(&device.trace);
    (
        format!("({error}, {kind}, {mailbox:#x}, {events}, {hash:#018x})"),
        device,
    )
}

pub fn scrub_vectors() -> String {
    let mut s = header("gp10x_vpr_scrub.rs and gp107_firmware.rs scrub_protected_video");
    s.push_str("use super::acr_fixture::Line;\n\n");
    s.push_str(REFUSED);
    s.push_str(
        "/// Errno, failure kind (1 to 6, 0 for none or no scrub), mailbox, event count, hash.\n",
    );
    s.push_str("pub type Outcome = (i32, u32, u32, usize, u64);\n\n");
    s.push_str(
        "/// Results of `scrub_cases`, in order.\npub const SCRUB: &[(&str, Outcome)] = &[\n",
    );
    for (name, config) in fixture::scrub_cases() {
        writeln!(s, "    (\"{name}\", {}),", scrub(&config).0).unwrap();
    }
    s.push_str("];\n\n");
    let normal = scrub(&Config::new()).1;
    s.push_str("/// Every event of the first case.\n");
    s.push_str(&trace_lines("SCRUB_TRACE", &normal.trace));
    s.push_str("/// The normal scrub with one register read changed: index, value, sticky.\n");
    s.push_str("pub const READ_FAULTS: &[(u32, u32, bool, Outcome)] = &[\n");
    for index in 0..normal.reads {
        for (value, sticky) in [(fixture::PRI_ERROR, false), (u32::MAX, true), (0, true)] {
            let mut config = Config::new();
            config.read_fault = Some(ReadFault {
                index,
                value,
                sticky,
            });
            let text = scrub(&config).0;
            writeln!(s, "    ({index}, {value:#010x}, {sticky}, {text}),").unwrap();
        }
    }
    s.push_str("];\n\n");
    list(
        &mut s,
        "IMAGES",
        "`scrub_mutation` inputs through `scrub`: hash of the errors and events.",
        (0..fixture::SCRUB_MUTATIONS).map(|index| {
            let file = fixture::scrub_mutation(index);
            guarded(|| Scrubber::parse(&file).map(|_| ()))?;
            Some(guarded(|| {
                if Scrubber::parse(&file).is_none() {
                    return None;
                }
                linux::install(&Config::new());
                linux::scrub_file(&file);
                Some(fixture::digest(&linux::take_device().trace).1)
            })?)
        }),
    );
    s
}
