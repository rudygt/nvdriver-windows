//! Bounds-checked borrowed GR netlist catalog and the Falcon-era GR tables it carries.
//!
//! [`Netlist`] mirrors `nvdriver`'s `nv_rs_core::gpu::gr_netlist` (same layout, same API
//! names, same first-matching-id lookup as original 032983). It reads an already
//! decoded netlist; the R580 record itself is raw DEFLATE and is decoded with
//! [`super::firmware_unpack`] first. For GP102 that record is
//! [`super::firmware_pack::Gp102Role::GrNetlist`] (descriptor 0x11482d0).
//!
//! Layout, little endian:
//!
//! ```text
//!   0   u32 word0 (not interpreted; 0 in every R580 netlist seen)
//!   4   u32 region count
//!   8   count entries of 12 bytes: u32 id, u32 size, u32 offset (from the netlist start)
//! ```
//!
//! [`GrTables`] then names the regions that a Falcon (pre-RISC-V) GR bring-up consumes and
//! applies the acceptance checks of `nvdriver`'s GP10x GR path (`kernel/gp107_gr.rs`
//! `NonContextInit` / `GoldenInit`). Region ids [A]: 1/0 and 3/2 are FECS and GPCCS
//! code/data (`nv_rs_core::gpu::gr_images`, original 033231); 4/5/6/7 are sw_bundle_init,
//! sw_ctx, sw_nonctx and sw_method_init (byte compares against linux-firmware gp102, and
//! `gr_golden.rs`). The other regions (ctxsw register lists on GP102) are reachable through
//! [`Netlist::get`] but not named here. Nothing in this module grants firmware
//! authentication or hardware readiness: only the ACR signature checks on the GPU do.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_bytes: usize,
    pub max_regions: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Shorter than the 8-byte header or than the region table it declares.
    Header,
    /// Larger than `max_bytes` or more than `max_regions` regions.
    Budget,
    /// A region leaves the netlist.
    RegionBounds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region<'a> {
    pub id: u32,
    pub offset: u32,
    pub bytes: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
pub struct Netlist<'a> {
    bytes: &'a [u8],
    count: u32,
}

fn word(bytes: &[u8], offset: usize) -> Option<u32> {
    let b = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

const HEADER: usize = 8;
const ENTRY: usize = 12;

impl<'a> Netlist<'a> {
    /// Validate the header and every region once so later lookups cannot leave the netlist.
    pub fn parse(bytes: &'a [u8], limits: Limits) -> Result<Self, Error> {
        if bytes.len() > limits.max_bytes {
            return Err(Error::Budget);
        }
        let count = word(bytes, 4).ok_or(Error::Header)?;
        if count > limits.max_regions {
            return Err(Error::Budget);
        }
        let table_end = (count as usize)
            .checked_mul(ENTRY)
            .and_then(|n| n.checked_add(HEADER))
            .ok_or(Error::Header)?;
        if table_end > bytes.len() {
            return Err(Error::Header);
        }
        for index in 0..count as usize {
            let entry = HEADER + index * ENTRY;
            let size = word(bytes, entry + 4).ok_or(Error::Header)? as usize;
            let offset = word(bytes, entry + 8).ok_or(Error::Header)? as usize;
            if offset.checked_add(size).is_none_or(|end| end > bytes.len()) {
                return Err(Error::RegionBounds);
            }
        }
        Ok(Self { bytes, count })
    }

    pub fn header_word0(&self) -> u32 {
        // parse() checked the header; the fallback is unreachable and panic-free.
        word(self.bytes, 0).unwrap_or(0)
    }

    pub fn region_count(&self) -> u32 {
        self.count
    }

    /// The region at table position `index` (not region id).
    pub fn region(&self, index: u32) -> Option<Region<'a>> {
        if index >= self.count {
            return None;
        }
        let entry = HEADER + index as usize * ENTRY;
        let size = word(self.bytes, entry + 4)? as usize;
        let offset = word(self.bytes, entry + 8)?;
        let start = offset as usize;
        Some(Region {
            id: word(self.bytes, entry)?,
            offset,
            bytes: self.bytes.get(start..start.checked_add(size)?)?,
        })
    }

    pub fn regions(&self) -> impl Iterator<Item = Region<'a>> + '_ {
        (0..self.count).filter_map(|index| self.region(index))
    }

    /// Original 032983 returns the first matching id, including duplicate ids.
    /// Absence corresponds to its 0xffff status, not a null region.
    pub fn get(&self, id: u32) -> Option<Region<'a>> {
        self.regions().find(|region| region.id == id)
    }
}

/// Region ids of a Falcon-architecture GR netlist (Pascal, Volta).
pub mod region {
    pub const FECS_DATA: u32 = 0;
    pub const FECS_CODE: u32 = 1;
    pub const GPCCS_DATA: u32 = 2;
    pub const GPCCS_CODE: u32 = 3;
    /// 8-byte `(bundle address, data)` rows.
    pub const SW_BUNDLE_INIT: u32 = 4;
    /// 12-byte `(register, index, value)` rows.
    pub const SW_CTX: u32 = 5;
    /// 8-byte `(register, value)` rows.
    pub const SW_NONCTX: u32 = 6;
    /// 8-byte `(method << 16 | class, data)` rows.
    pub const SW_METHOD_INIT: u32 = 7;
}

/// Upper bound on rows per table, as in `nvdriver`'s GP10x GR path.
pub const MAX_TABLE_ROWS: usize = 4096;
/// PGRAPH register window the sw_nonctx and sw_ctx rows must stay in.
pub const PGRAPH_WINDOW: core::ops::Range<u32> = 0x40_0000..0x42_0000;
/// sw_bundle_init addresses are below this bound.
pub const BUNDLE_ADDRESS_LIMIT: u32 = 0x2_0000;
/// Classes sw_method_init may address (low 16 bits of the row's first word).
pub const METHOD_CLASSES: [u16; 3] = [0x902d, 0xc197, 0xc1c0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableError {
    /// The region id is absent from the netlist.
    Missing(u32),
    /// The region is present but empty.
    Empty(u32),
    /// The region is not a whole number of rows.
    RowSize(u32),
    /// More than [`MAX_TABLE_ROWS`] rows.
    RowCount(u32),
    /// A row fails the region's address check.
    Row { region: u32, row: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressValue {
    pub address: u32,
    pub value: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressIndexValue {
    pub address: u32,
    pub index: u32,
    pub value: u32,
}

/// Code and data of one GR falcon, borrowed from the netlist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FalconImage<'a> {
    pub code: Region<'a>,
    pub data: Region<'a>,
}

/// The regions a Falcon GR bring-up consumes, each checked once.
#[derive(Clone, Copy, Debug)]
pub struct GrTables<'a> {
    pub fecs: FalconImage<'a>,
    pub gpccs: FalconImage<'a>,
    sw_bundle_init: &'a [[u8; 8]],
    sw_ctx: &'a [[u8; 12]],
    sw_nonctx: &'a [[u8; 8]],
    sw_method_init: &'a [[u8; 8]],
}

fn le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn present<'a>(netlist: &Netlist<'a>, id: u32) -> Result<Region<'a>, TableError> {
    let region = netlist.get(id).ok_or(TableError::Missing(id))?;
    if region.bytes.is_empty() {
        return Err(TableError::Empty(id));
    }
    Ok(region)
}

fn rows<'a, const N: usize>(
    netlist: &Netlist<'a>,
    id: u32,
    accept: impl Fn(&[u8; N]) -> bool,
) -> Result<&'a [[u8; N]], TableError> {
    let (rows, remainder) = present(netlist, id)?.bytes.as_chunks::<N>();
    if !remainder.is_empty() {
        return Err(TableError::RowSize(id));
    }
    if rows.len() > MAX_TABLE_ROWS {
        return Err(TableError::RowCount(id));
    }
    match rows.iter().position(|row| !accept(row)) {
        Some(row) => Err(TableError::Row {
            region: id,
            row: row as u32,
        }),
        None => Ok(rows),
    }
}

fn pgraph_register(address: u32) -> bool {
    PGRAPH_WINDOW.contains(&address) && address & 3 == 0
}

impl<'a> GrTables<'a> {
    /// Name and check the FECS/GPCCS images and the four sw tables. Fails on the first
    /// missing, empty, ragged, oversized or out-of-range region; never substitutes.
    pub fn from_netlist(netlist: &Netlist<'a>) -> Result<Self, TableError> {
        let image = |code, data| {
            Ok::<_, TableError>(FalconImage {
                code: present(netlist, code)?,
                data: present(netlist, data)?,
            })
        };
        Ok(Self {
            fecs: image(region::FECS_CODE, region::FECS_DATA)?,
            gpccs: image(region::GPCCS_CODE, region::GPCCS_DATA)?,
            sw_bundle_init: rows(netlist, region::SW_BUNDLE_INIT, |row: &[u8; 8]| {
                le(&row[..4]) < BUNDLE_ADDRESS_LIMIT
            })?,
            sw_ctx: rows(netlist, region::SW_CTX, |row: &[u8; 12]| {
                pgraph_register(le(&row[..4])) && le(&row[4..8]) == 0
            })?,
            sw_nonctx: rows(netlist, region::SW_NONCTX, |row: &[u8; 8]| {
                pgraph_register(le(&row[..4]))
            })?,
            sw_method_init: rows(netlist, region::SW_METHOD_INIT, |row: &[u8; 8]| {
                let address = le(&row[..4]);
                address & 0xf000_0000 == 0 && METHOD_CLASSES.contains(&(address as u16))
            })?,
        })
    }

    pub fn sw_bundle_init(&self) -> impl ExactSizeIterator<Item = AddressValue> + 'a {
        self.sw_bundle_init.iter().map(pair)
    }

    pub fn sw_ctx(&self) -> impl ExactSizeIterator<Item = AddressIndexValue> + 'a {
        self.sw_ctx.iter().map(|row| AddressIndexValue {
            address: le(&row[..4]),
            index: le(&row[4..8]),
            value: le(&row[8..]),
        })
    }

    pub fn sw_nonctx(&self) -> impl ExactSizeIterator<Item = AddressValue> + 'a {
        self.sw_nonctx.iter().map(pair)
    }

    pub fn sw_method_init(&self) -> impl ExactSizeIterator<Item = AddressValue> + 'a {
        self.sw_method_init.iter().map(pair)
    }
}

fn pair(row: &[u8; 8]) -> AddressValue {
    AddressValue {
        address: le(&row[..4]),
        value: le(&row[4..]),
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;
    use std::vec::Vec;

    const LIMITS: Limits = Limits {
        max_bytes: 128 * 1024,
        max_regions: 64,
    };

    /// Netlist with regions in the given order; payloads follow the table back to back.
    fn build(regions: &[(u32, &[u8])]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(regions.len() as u32).to_le_bytes());
        let mut offset = HEADER + ENTRY * regions.len();
        for (id, payload) in regions {
            for value in [*id, payload.len() as u32, offset as u32] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            offset += payload.len();
        }
        for (_, payload) in regions {
            bytes.extend_from_slice(payload);
        }
        bytes
    }

    fn words(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    struct Tables {
        bundle: Vec<u8>,
        ctx: Vec<u8>,
        nonctx: Vec<u8>,
        method: Vec<u8>,
    }

    fn good_tables() -> Tables {
        Tables {
            bundle: words(&[0x1000, 7, 0x1004, 7, 0xe100, 0]),
            ctx: words(&[0x41_9f7c, 0, 0x3c4, 0x40_4000, 0, 1]),
            nonctx: words(&[0x41_a8a0, 0, 0x40_0500, 0]),
            method: words(&[0x0044_c197, 1, 0x0200_902d, 2, 0x0300_c1c0, 3]),
        }
    }

    fn falcon_netlist(t: &Tables) -> Vec<u8> {
        build(&[
            (region::FECS_CODE, &[0xf1; 7]),
            (region::FECS_DATA, &[0xd1; 4]),
            (region::GPCCS_CODE, &[0xf2; 5]),
            (region::GPCCS_DATA, &[0xd2; 3]),
            (region::SW_BUNDLE_INIT, &t.bundle),
            (region::SW_CTX, &t.ctx),
            (region::SW_NONCTX, &t.nonctx),
            (region::SW_METHOD_INIT, &t.method),
            (8, &[0; 12]),
        ])
    }

    #[test]
    fn catalog_borrows_regions_in_place() {
        let bytes = build(&[(1, b"code"), (0, b"da"), (9, b"")]);
        let netlist = Netlist::parse(&bytes, LIMITS).unwrap();
        assert_eq!(netlist.header_word0(), 0);
        assert_eq!(netlist.region_count(), 3);
        let code = netlist.get(1).unwrap();
        assert_eq!(code.bytes, b"code");
        assert_eq!(code.offset as usize, HEADER + 3 * ENTRY);
        assert!(core::ptr::eq(
            code.bytes.as_ptr(),
            bytes[code.offset as usize..].as_ptr()
        ));
        assert_eq!(netlist.get(9).unwrap().bytes, b"");
        assert_eq!(netlist.get(2), None);
        let ids: Vec<u32> = netlist.regions().map(|r| r.id).collect();
        assert_eq!(ids, [1, 0, 9]);
        assert_eq!(netlist.region(3), None);
    }

    #[test]
    fn duplicate_ids_resolve_to_the_first_entry() {
        let bytes = build(&[(5, b"first"), (5, b"second")]);
        let netlist = Netlist::parse(&bytes, LIMITS).unwrap();
        assert_eq!(netlist.get(5).unwrap().bytes, b"first");
    }

    #[test]
    fn malformed_headers_and_regions_are_rejected() {
        assert_eq!(Netlist::parse(&[], LIMITS).unwrap_err(), Error::Header);
        assert_eq!(Netlist::parse(&[0; 7], LIMITS).unwrap_err(), Error::Header);
        // Empty catalog is structurally valid.
        assert_eq!(Netlist::parse(&[0; 8], LIMITS).unwrap().region_count(), 0);
        let bytes = build(&[(1, b"code"), (0, b"data")]);
        // Region table cut short.
        assert_eq!(
            Netlist::parse(&bytes[..HEADER + ENTRY + 4], LIMITS).unwrap_err(),
            Error::Header
        );
        // Payload truncated: the last region leaves the netlist.
        assert_eq!(
            Netlist::parse(&bytes[..bytes.len() - 1], LIMITS).unwrap_err(),
            Error::RegionBounds
        );
        // Offset past the end, and offset + size overflowing usize arithmetic on 32-bit values.
        for (field, value) in [(8, bytes.len() as u32 + 1), (4, u32::MAX)] {
            let mut bad = bytes.clone();
            bad[HEADER + field..HEADER + field + 4].copy_from_slice(&value.to_le_bytes());
            assert_eq!(
                Netlist::parse(&bad, LIMITS).unwrap_err(),
                Error::RegionBounds
            );
        }
        // Region count claiming a table longer than the file (3 entries need 44 bytes; the
        // file has 40), and huge counts.
        let mut bad = bytes.clone();
        bad[4..8].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(Netlist::parse(&bad, LIMITS).unwrap_err(), Error::Header);
        bad[4..8].copy_from_slice(&40u32.to_le_bytes());
        assert_eq!(Netlist::parse(&bad, LIMITS).unwrap_err(), Error::Header);
        bad[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(Netlist::parse(&bad, LIMITS).unwrap_err(), Error::Budget);
        // Byte budget.
        let small = Limits {
            max_bytes: bytes.len() - 1,
            ..LIMITS
        };
        assert_eq!(Netlist::parse(&bytes, small).unwrap_err(), Error::Budget);
    }

    #[test]
    fn falcon_tables_are_named_and_decoded() {
        let t = good_tables();
        let bytes = falcon_netlist(&t);
        let netlist = Netlist::parse(&bytes, LIMITS).unwrap();
        let tables = GrTables::from_netlist(&netlist).unwrap();
        assert_eq!(tables.fecs.code.bytes, [0xf1; 7]);
        assert_eq!(tables.fecs.data.bytes, [0xd1; 4]);
        assert_eq!(tables.gpccs.code.bytes, [0xf2; 5]);
        assert_eq!(tables.gpccs.data.bytes, [0xd2; 3]);
        assert_eq!(tables.sw_bundle_init().len(), 3);
        assert_eq!(
            tables.sw_bundle_init().last(),
            Some(AddressValue {
                address: 0xe100,
                value: 0
            })
        );
        assert_eq!(
            tables.sw_ctx().next(),
            Some(AddressIndexValue {
                address: 0x41_9f7c,
                index: 0,
                value: 0x3c4
            })
        );
        assert_eq!(tables.sw_nonctx().len(), 2);
        let classes: Vec<u16> = tables.sw_method_init().map(|r| r.address as u16).collect();
        assert_eq!(classes, [0xc197, 0x902d, 0xc1c0]);
    }

    /// A mutation of the good tables and the error it must produce.
    type Case = (fn(&mut Tables), TableError);

    fn table_error(t: &Tables) -> TableError {
        let bytes = falcon_netlist(t);
        let netlist = Netlist::parse(&bytes, LIMITS).unwrap();
        GrTables::from_netlist(&netlist).unwrap_err()
    }

    #[test]
    fn table_checks_fail_closed() {
        let row = |region, row| TableError::Row { region, row };
        let cases: [Case; 10] = [
            (|t| t.ctx.truncate(11), TableError::RowSize(region::SW_CTX)),
            (|t| t.nonctx.clear(), TableError::Empty(region::SW_NONCTX)),
            (
                |t| t.method.push(0),
                TableError::RowSize(region::SW_METHOD_INIT),
            ),
            // Register outside PGRAPH, misaligned register, non-zero sw_ctx index.
            (
                |t| t.nonctx[..4].copy_from_slice(&0x42_0000u32.to_le_bytes()),
                row(6, 0),
            ),
            (
                |t| t.nonctx[8..12].copy_from_slice(&0x40_0502u32.to_le_bytes()),
                row(6, 1),
            ),
            (
                |t| t.ctx[16..20].copy_from_slice(&1u32.to_le_bytes()),
                row(5, 1),
            ),
            // Bundle address too large.
            (
                |t| t.bundle[8..12].copy_from_slice(&0x2_0000u32.to_le_bytes()),
                row(4, 1),
            ),
            // Unknown method class, and high address bits set.
            (
                |t| t.method[16..20].copy_from_slice(&0x0300_c1c1u32.to_le_bytes()),
                row(7, 2),
            ),
            (
                |t| t.method[..4].copy_from_slice(&0x1044_c197u32.to_le_bytes()),
                row(7, 0),
            ),
            // Too many rows.
            (
                |t| t.nonctx = words(&[0x40_0000, 0].repeat(MAX_TABLE_ROWS + 1)),
                TableError::RowCount(region::SW_NONCTX),
            ),
        ];
        for (mutate, expected) in cases {
            let mut t = good_tables();
            mutate(&mut t);
            assert_eq!(table_error(&t), expected);
        }
        // Exactly MAX_TABLE_ROWS rows is accepted.
        let mut t = good_tables();
        t.nonctx = words(&[0x40_0000, 0].repeat(MAX_TABLE_ROWS));
        let bytes = falcon_netlist(&t);
        let netlist = Netlist::parse(&bytes, LIMITS).unwrap();
        assert!(GrTables::from_netlist(&netlist).is_ok());
    }

    #[test]
    fn missing_or_empty_falcon_images_fail_closed() {
        let t = good_tables();
        let bytes = build(&[
            (region::FECS_CODE, &[1]),
            (region::FECS_DATA, &[1]),
            (region::GPCCS_CODE, &[1]),
            (region::GPCCS_DATA, &[]),
            (region::SW_BUNDLE_INIT, &t.bundle),
        ]);
        let netlist = Netlist::parse(&bytes, LIMITS).unwrap();
        assert_eq!(
            GrTables::from_netlist(&netlist).unwrap_err(),
            TableError::Empty(region::GPCCS_DATA)
        );
        let bytes = build(&[(region::FECS_CODE, &[1])]);
        let netlist = Netlist::parse(&bytes, LIMITS).unwrap();
        assert_eq!(
            GrTables::from_netlist(&netlist).unwrap_err(),
            TableError::Missing(region::FECS_DATA)
        );
    }

    /// Decodes and parses GP102 netlist 0x11482d0 from a container staged by
    /// `tools/stage_pascal_firmware.py`. Skipped unless `NV_WIN_PASCAL_FIRMWARE` names the file.
    /// The expected sizes are the R580 values recorded in nvdriver's GP102 bench notes
    /// (4c470580/0581 code sizes, 4c470583..0586 table sizes).
    #[test]
    fn staged_gp102_netlist_from_env_decodes_and_passes_the_table_checks() {
        use super::super::firmware_pack::{Gp102Role, Pack};
        use super::super::firmware_unpack::{self, Workspace};
        let Some(path) = std::env::var_os("NV_WIN_PASCAL_FIRMWARE") else {
            std::eprintln!("NV_WIN_PASCAL_FIRMWARE unset; skipping");
            return;
        };
        let file = std::fs::read(path).unwrap();
        let pack = Pack::parse(&file).unwrap();
        let record = pack.gp102(Gp102Role::GrNetlist).unwrap();
        let mut decoded = vec![0u8; record.header.decoded_size as usize];
        let mut workspace = std::boxed::Box::new(Workspace::new());
        let done = firmware_unpack::unpack(
            record.header,
            record.stored,
            &mut decoded,
            &mut workspace,
            firmware_unpack::Limits {
                max_output: 128 * 1024,
                max_blocks: 65536,
                max_symbols: 2_000_000,
            },
        )
        .unwrap();
        assert_eq!(done.bytes(), 90504);
        // The DEFLATE stream ends 8 bytes before the stored record (34204 of 34212 B);
        // unpack() leaves trailing container bytes uninterpreted, as on Linux.
        assert_eq!(record.stored.len(), 34_212);
        assert_eq!(done.input_consumed(), 34_204);

        let netlist = Netlist::parse(&decoded, LIMITS).unwrap();
        assert_eq!(netlist.header_word0(), 0);
        assert_eq!(netlist.region_count(), 32);
        let tables = GrTables::from_netlist(&netlist).unwrap();
        assert_eq!(tables.fecs.code.bytes.len(), 0x5add);
        assert_eq!(tables.fecs.data.bytes.len(), 2792);
        assert_eq!(tables.gpccs.code.bytes.len(), 0x3362);
        assert_eq!(tables.gpccs.data.bytes.len(), 2084);
        assert_eq!(tables.sw_nonctx().len() * 8, 0x9a8);
        assert_eq!(tables.sw_ctx().len() * 12, 0x1848);
        assert_eq!(tables.sw_bundle_init().len() * 8, 0x1e00);
        assert_eq!(tables.sw_method_init().len() * 8, 0x3000);
        // [A] STEP3 findings: the one sw_ctx row R580 changes, and the sw_nonctx row it adds.
        assert!(tables
            .sw_ctx()
            .any(|r| r.address == 0x41_9f7c && r.value == 0x3c4));
        assert!(tables.sw_nonctx().any(|r| r.address == 0x41_a8a0));
        std::eprintln!(
            "staged GP102 netlist: {} regions, FECS {} + {} B, GPCCS {} + {} B",
            netlist.region_count(),
            tables.fecs.code.bytes.len(),
            tables.fecs.data.bytes.len(),
            tables.gpccs.code.bytes.len(),
            tables.gpccs.data.bytes.len()
        );
    }
}
