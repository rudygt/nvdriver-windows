//! Pair one workload's KMTQAITYPE_UMDRIVERPRIVATE query with the Rust core.
//! Consume the narrow CDB stream over a pipe. Never echo arbitrary debugger output.
use nv_win_abi::{wddm::UMDRIVERPRIVATE_SIZE_621 as SIZE, NtStatus};
use nv_win_core::{
    gpu::{
        chip_arch::{ArchFamily, BootId},
        gsp_rpc::GspAbiVersion,
        ProbedIdentity,
    },
    rmapi::{engines::EngineInventory, fill_umdriver_private_with_inventory},
};
use std::io::BufRead;

const FIELDS: [(&str, usize); 15] = [
    ("signature", 0),
    ("version", 4),
    ("size", 8),
    ("producer", 12),
    ("status", 16),
    ("bus_type", 0x20),
    ("width_bits", 0x24),
    ("device", 0x30),
    ("vendor_device", 0x3c),
    ("cpu_type_caps", 0x40),
    ("cpu_mhz", 0x44),
    ("node_count", 0x77ff),
    ("flag", 0x14),
    ("ddi_version", 0x1763),
    ("d3d_support", 0xcca4),
];

fn words<const N: usize>(line: &str) -> Result<[u32; N], &'static str> {
    let mut parts = line.split_whitespace();
    let mut values = [0; N];
    for x in &mut values {
        *x = u32::from_str_radix(parts.next().ok_or("Missing scalar")?, 16)
            .map_err(|_| "Invalid scalar")?;
    }
    if parts.next().is_some() {
        return Err("Extra scalar");
    }
    Ok(values)
}

// Read precisely one dd /c 8 block. Neither addresses nor opaque bytes
// leave this process. Check every row, including the six-word final row.
fn read_block(
    lines: &mut impl Iterator<Item = std::io::Result<String>>,
    buffer: &mut [u8],
) -> Result<u64, &'static str> {
    let mut base = None;
    for (row, chunk) in buffer.chunks_mut(32).enumerate() {
        let line = lines
            .next()
            .ok_or("Missing row")?
            .map_err(|_| "Unreadable row")?;
        let mut parts = line.split_whitespace();
        let address = parts.next().ok_or("Missing address")?.replace('`', "");
        let address = u64::from_str_radix(&address, 16).map_err(|_| "Invalid address")?;
        let first = *base.get_or_insert(address);
        if first == 0 || first.checked_add(32 * row as u64) != Some(address) {
            return Err("Discontinuous rows");
        }
        for dst in chunk.as_chunks_mut::<4>().0 {
            let word = parts
                .next()
                .filter(|s| s.len() == 8)
                .ok_or("Incomplete row")?;
            dst.copy_from_slice(
                &u32::from_str_radix(word, 16)
                    .map_err(|_| "Unreadable DWORD")?
                    .to_le_bytes(),
            );
        }
        if parts.next().is_some() {
            return Err("Excess data");
        }
    }
    if !matches!(lines.next(),Some(Ok(line)) if line.trim_end()=="KMT end") {
        return Err("Unterminated buffer");
    }
    base.ok_or("No data")
}

fn compare_full(
    caller_pid: u32,
    lines: &mut impl Iterator<Item = std::io::Result<String>>,
    dispatch: impl FnOnce(&mut [u8]) -> NtStatus,
    mut emit: impl FnMut(String),
) -> Result<usize, &'static str> {
    let mut shadow = vec![0; SIZE];
    let base = read_block(lines, &mut shadow)?;
    let expected = dispatch(&mut shadow).raw() as u32;
    if expected == 0 {
        // The debugger supplies the originating process ID at entry,
        // independently of the returned private data and our own PID.
        nv_win_core::rmapi::fill_private_empty_process_table(
            Some(gb202()),
            caller_pid,
            &mut shadow,
        );
    }
    let reply = lines
        .find_map(|line| match line {
            Ok(s) => s.strip_prefix("KMT ").map(|s| Ok(s.to_owned())),
            Err(_) => Some(Err("Reply stream failed")),
        })
        .ok_or("Missing result")??;
    let [status] = words::<1>(reply.strip_prefix("result ").ok_or("Unverified return")?)?;
    let mut live = vec![0; SIZE];
    if status == 0 {
        if read_block(lines, &mut live)? != base {
            return Err("Different return buffer");
        }
        if live[0x30..0x34] != 0x2b85u32.to_le_bytes()
            || live[0x3c..0x40] != 0x2b8510deu32.to_le_bytes()
        {
            return Err("Expected GB202");
        }
    }
    if expected != status {
        emit(format!("status live {status:#x} shadow {expected:#x}"));
        emit("Compared 1 query, 1 difference in status, 0 payload bytes checked".into());
        return Ok(1);
    }
    if status != 0 {
        return Err("Both failed");
    }
    compare_payloads(&live, &shadow, "shadow", emit)
}

// The wire probe also uses this for a pair of successful, validated KMT
// replies. These are output data only. Never send one to a driver.
pub(super) fn compare_payloads(
    live: &[u8],
    shadow: &[u8],
    peer: &str,
    mut emit: impl FnMut(String),
) -> Result<usize, &'static str> {
    if live.len() != SIZE || shadow.len() != SIZE {
        return Err("Partial private reply");
    }
    let mut named = 0;
    for (name, offset) in FIELDS {
        let value = |b: &[u8]| u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap());
        let (x, y) = (value(&live), value(&shadow));
        if x != y {
            named += 1;
            emit(format!("{name} +{offset:#x} live {x:#x} {peer} {y:#x}"));
        }
    }
    // Allowlisted MiB counts only. Both adapter IDs and opaque values
    // remain private, even on a mismatch.
    for (name, offset) in [
        ("system_mib", 0x48),
        ("aperture_mib", 0x4c),
        ("coherent_mib", 0x50),
        ("third_aperture_mib", 0x54),
    ] {
        let mib = |b: &[u8]| u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap());
        if mib(&live) != mib(&shadow) {
            emit(format!(
                "{name} +{offset:#x} live {} {peer} {}",
                mib(&live),
                mib(&shadow)
            ));
        }
    }
    // 621.01 0x141956654..6c5. The 3 x 0x18 resolver records are
    // transposed into four triples. The A026 row can fall back to A.
    // Keep the two A028 selectors distinct without guessing their policy.
    let mut clocks = 0;
    for (i, row) in ["current", "a028_a", "a028_b", "a026_or_a"]
        .iter()
        .enumerate()
    {
        for (j, domain) in ["graphics", "memory", "domain8"].iter().enumerate() {
            let offset = 0xa8 + 4 * (3 * i + j);
            let khz = |b: &[u8]| u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap());
            let (x, y) = (khz(live), khz(shadow));
            if x != y {
                clocks += 1;
                emit(format!(
                    "clock_{row}_{domain}_khz +{offset:#x} live {x} {peer} {y}"
                ));
            }
        }
    }
    // Absolute byte ranges, including dynamic fields. Never skip padding
    // or renumber engine rows. No payload values for opaque fields.
    let mut ranges = Vec::new();
    let mut n = 0;
    let mut i = 0;
    while i < SIZE {
        if live[i] == shadow[i] {
            i += 1;
            continue;
        }
        let first = i;
        while i < SIZE && live[i] != shadow[i] {
            i += 1;
        }
        n += i - first;
        ranges.push(if i == first + 1 {
            format!("{first:#x}")
        } else {
            format!("{first:#x}..{i:#x}")
        });
    }
    for row in ranges.chunks(12) {
        emit(format!("offsets {}", row.join(" ")));
    }
    let count = ranges.len();
    let byte = if n == 1 { "byte" } else { "bytes" };
    let range = if count == 1 { "range" } else { "ranges" };
    emit(format!("Compared 1 query, {SIZE} bytes, {n} differing {byte} in {count} {range}, named fields differing {named}/{}, clock words differing {clocks}/12",FIELDS.len()));
    Ok(n)
}

#[cfg(test)]
#[test]
fn only_changed_clock_words_and_no_neighbors() {
    let mut a = vec![0; SIZE];
    let b = a.clone();
    assert!(compare_payloads(&a[1..], &b, "reference", |_| panic!()).is_err());
    a[0xa7] = 0x55;
    a[0xd8] = 0x66;
    for i in 0..12 {
        let off = 0xa8 + 4 * i;
        a[off..off + 4].copy_from_slice(&(0x010001u32 + i as u32).to_le_bytes());
    }
    let mut out = Vec::new();
    assert_eq!(
        compare_payloads(&a, &b, "reference", |s| out.push(s)),
        Ok(26)
    );
    assert_eq!(
        out[0],
        "clock_current_graphics_khz +0xa8 live 65537 reference 0"
    );
    assert_eq!(
        out[11],
        "clock_a026_or_a_domain8_khz +0xd4 live 65548 reference 0"
    );
    assert!(out[12].starts_with("offsets "));
    assert_eq!(out.iter().filter(|s| s.starts_with("clock_")).count(), 12);
    assert_eq!(
        compare_payloads(&a, &a, "reference", |s| assert!(s.starts_with("Compared"))),
        Ok(0)
    );
}

#[cfg(test)]
#[test]
fn full_stream_requires_contiguous_matching_buffers_and_never_emits_opaque_values() {
    use std::fmt::Write;
    let mut data = vec![0u8; SIZE];
    data[0x30..0x34].copy_from_slice(&0x2b85u32.to_le_bytes());
    data[0x3c..0x40].copy_from_slice(&0x2b8510deu32.to_le_bytes());
    data[0x7c6f..0x7c73].copy_from_slice(&0x1234abcdu32.to_le_bytes());
    data[SIZE - 4..].copy_from_slice(&0xfeedfaceu32.to_le_bytes());
    let mut block = String::new();
    for (row, bytes) in data.chunks(32).enumerate() {
        write!(block, "00000001`{:08x}", row * 32).unwrap();
        for word in bytes.as_chunks::<4>().0 {
            write!(block, " {:08x}", u32::from_le_bytes(*word)).unwrap();
        }
        block.push('\n');
    }
    block.push_str("KMT end\n");
    let good = format!("KMT full 1234abcd\n{block}KMT result 0\n{block}");
    let mut out = vec![];
    assert_eq!(
        compare_with(
            good.as_bytes(),
            |b| {
                assert_eq!(b, data);
                b[0x7c6f..0x7c77].fill(0);
                b[SIZE - 4..].fill(0);
                NtStatus::SUCCESS
            },
            |s| out.push(s)
        ),
        Ok(4)
    );
    assert_eq!(out[0], "offsets 0xcdf4..0xcdf8");
    assert_eq!(out.len(), 2);
    assert!(!out.join("").contains("feedface"));
    assert_eq!(
        compare_with(
            good.as_bytes(),
            |_| NtStatus::SUCCESS,
            |s| assert!(s.starts_with("Compared"))
        ),
        Ok(0)
    );
    let mut changed = vec![];
    assert_eq!(
        compare_with(
            good.replacen("1234abcd", "1235abcd", 1).as_bytes(),
            |_| NtStatus::SUCCESS,
            |s| changed.push(s)
        ),
        Ok(1)
    );
    assert_eq!(changed[0], "offsets 0x7c71");
    assert!(!changed.join("").contains("abcd"));
    for bad in [
        good.replacen("full 1234abcd", "full", 1),
        good.replacen("full 1234abcd", "full 0", 1),
        good.replacen("00000001`00000020", "00000001`00000040", 1),
        good.replacen("feedface", "????????", 1),
        good.replacen("KMT end", "", 1),
        good.replacen("KMT result 0", "KMT ambiguous", 1),
    ] {
        assert!(compare_with(bad.as_bytes(), |_| NtStatus::SUCCESS, |_| panic!()).is_err());
    }
}

fn compare_with(
    reader: impl BufRead,
    reply: impl FnOnce(&mut [u8]) -> NtStatus,
    mut emit: impl FnMut(String),
) -> Result<usize, &'static str> {
    let mut shadow = vec![0u8; SIZE];
    let mut dispatch = Some(reply);
    let mut pending = None;
    // Exactly one call. Never pair a second entry, a short read, or an
    // ambiguous thread/stack return with this request.
    let mut lines = reader.lines();
    while let Some(line) = lines.next() {
        let line = line.map_err(|_| "Cannot read debugger stream")?;
        let Some(event) = line.strip_prefix("KMT ") else {
            continue;
        };
        if let Some(input) = event.strip_prefix("full ") {
            let [caller_pid] = words::<1>(input)?;
            if caller_pid == 0 {
                return Err("Missing caller identity");
            }
            return compare_full(
                caller_pid,
                &mut lines,
                dispatch.take().ok_or("Overlapping queries")?,
                emit,
            );
        }
        if let Some(input) = event.strip_prefix("begin ") {
            let request = words::<6>(input)?;
            for (dst, val) in shadow.as_chunks_mut::<4>().0.iter_mut().zip(request) {
                dst.copy_from_slice(&val.to_le_bytes());
            }
            let status = dispatch.take().ok_or("Overlapping queries")?(&mut shadow);
            pending = Some((status.raw() as u32, request[3]));
            continue;
        }
        let (expected, client) = pending.take().ok_or("No query in flight")?;
        let (actual, values) = if let Some(data) = event.strip_prefix("reply ") {
            let row = words::<{ FIELDS.len() }>(data)?;
            if row[7] != 0x2b85 || row[8] != 0x2b85_10de {
                return Err("Expected GB202");
            }
            (0, Some(row))
        } else if let Some(data) = event.strip_prefix("status ") {
            let [status] = words::<1>(data)?;
            if status == 0 {
                return Err("Missing response");
            }
            (status, None)
        } else {
            return Err("Unverified return");
        };
        if actual != expected {
            let source = match client {
                0x4e56_4458 => "NVDX",
                0x4e56_2a2a => "NV**",
                0x4e56_474c => "NVGL",
                0 => "zero",
                _ => "other",
            };
            emit(format!(
                "status ({source}) live {actual:#x} shadow {expected:#x}"
            ));
            emit("Compared 1 query, 1 difference in status, 0 payload fields checked".into());
            return Ok(1);
        }
        let mut n = 0;
        for ((name, at), value) in FIELDS.into_iter().zip(values.ok_or("Both failed")?) {
            let model = u32::from_le_bytes(shadow[at..at + 4].try_into().unwrap());
            if value != model {
                emit(format!("{name} +{at:#x} live {value:#x} shadow {model:#x}"));
                n += 1;
            }
        }
        emit(format!(
            "Compared 1 query, {} payload fields, {n} differences",
            FIELDS.len()
        ));
        return Ok(n);
    }
    Err("No paired workload query")
}

pub fn gb202() -> ProbedIdentity {
    let boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
    ProbedIdentity {
        boot0: 0,
        boot42,
        boot_id: BootId::decode(0, boot42),
        arch_family: ArchFamily::Blackwell2,
        gsp_abi: GspAbiVersion::R620,
        gsp_firmware: Some("gsp_ga10x.bin"),
        pci: Default::default(),
    }
}

// Inputs from a separate KMT enumeration and compact call, never the
// private response being compared. The offline mode has no device context.
pub struct AdapterInputs {
    pub luid: u64,
    pub engines: EngineInventory,
}

pub fn compare(
    reader: impl BufRead,
    id: u32,
    device: Option<AdapterInputs>,
    cpu: &nv_win_core::rmapi::cpu::CpuInfo,
    physical_bytes: u64,
    emit: impl FnMut(String),
) -> Result<usize, &'static str> {
    let adapter = device.unwrap_or(AdapterInputs {
        luid: 0,
        engines: EngineInventory::EMPTY,
    });
    compare_with(
        reader,
        |buffer| {
            match fill_umdriver_private_with_inventory(
                Some(gb202()),
                1,
                id,
                cpu,
                &adapter.engines,
                physical_bytes,
                buffer,
            ) {
                Ok(()) => {
                    // 621.01 0x1418b49e6 and 0x141957738. Same final fixup
                    // as DxgkDdiQueryAdapterInfo after successful serialization.
                    if adapter.luid != 0 {
                        buffer[0xccac..0xccb4].copy_from_slice(&adapter.luid.to_le_bytes());
                    }
                    NtStatus::SUCCESS
                }
                Err(e) => NtStatus::from_nv_status(e),
            }
        },
        emit,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    const BEGIN: &str = "KMT begin 4e564441 10004 cdf8 4e564458 1 1\n";
    const REPLY: &str = "KMT reply 0 0 0 0 0 0 0 2b85 2b8510de 0 0 0 0 0 0\n";
    fn render(data: &mut [u8]) -> NtStatus {
        assert_eq!(&data[12..16], &0x4e56_4458u32.to_le_bytes());
        assert_eq!(data[0x14], 1);
        data.fill(0);
        data[0x30..0x34].copy_from_slice(&0x2b85u32.to_le_bytes());
        data[0x3c..0x40].copy_from_slice(&0x2b85_10deu32.to_le_bytes());
        NtStatus::SUCCESS
    }
    #[test]
    fn only_mismatches_and_totals() {
        let text = format!("untrusted debugger noise\n{BEGIN}{REPLY}");
        let mut log = vec![];
        assert_eq!(
            compare_with(text.as_bytes(), render, |s| log.push(s)),
            Ok(0)
        );
        assert_eq!(log, ["Compared 1 query, 15 payload fields, 0 differences"]);
        log.clear();
        assert_eq!(
            compare_with(
                text.as_bytes(),
                |d| {
                    render(d);
                    d[0x40] = 3;
                    NtStatus::SUCCESS
                },
                |s| log.push(s)
            ),
            Ok(1)
        );
        assert_eq!(log.len(), 2);
        assert_eq!(log[0], "cpu_type_caps +0x40 live 0x0 shadow 0x3");
        log.clear();
        assert_eq!(
            compare_with(
                text.as_bytes(),
                |_| NtStatus::INVALID_PARAMETER,
                |s| log.push(s)
            ),
            Ok(1)
        );
        assert_eq!(log[0], "status (NVDX) live 0x0 shadow 0xc000000d");
    }
    #[test]
    fn fail_closed_on_gaps_or_wrong_target() {
        for text in [
            String::new(),
            BEGIN.to_owned(),
            REPLY.to_owned(),
            format!("{BEGIN}{BEGIN}{REPLY}"),
            format!("{BEGIN}KMT ambiguous\n"),
            format!("{BEGIN}KMT reply 0 1\n"),
            format!("{BEGIN}{}", REPLY.replace("2b85", "1b80")),
            format!("{BEGIN}{REPLY}").replace("2b8510de", "????????"),
        ] {
            assert!(compare_with(text.as_bytes(), render, |_| panic!("leak")).is_err())
        }
    }
}
