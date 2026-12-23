//! `NVRSFW01` container of packed pre-GSP firmware records.
//!
//! Mirrors `nvdriver`'s `nv_rs_core::gpu::firmware_pack` (same layout, same API names).
//! On Linux the container is written by `nvdriver/tools/extract_gv100_firmware.py` from
//! the user's 580.178.04 `nv-kernel.o_binary`; on Windows `tools/stage_pascal_firmware.py`
//! writes it from the user's own installed R580 `nvlddmkm.sys` into
//! `\SystemRoot\System32\drivers\pascal_gp10x.bin`. Both carry the same records with the
//! same descriptor/bundle/tag/flags values, so lookups are identical on both platforms.
//! The staged file holds the 22 [`Gp10xRole`] records followed by the 21 [`Gp102Role`]
//! records (the Linux `gp102-gr.fw` and `gp102-r580-l2.fw` packs); descriptors are unique
//! across all five Linux packs, so one container answers every Linux lookup.
//! With `--chip gp104` the file holds the 56 [`Gp104Role`] records instead.
//!
//! Layout, little endian:
//!
//! ```text
//!   0   magic "NVRSFW01"
//!   8   u32 version (1), u32 record count
//!   16  SHA-256 of the source driver file
//!   48  records, 64 bytes each:
//!         u32 descriptor, u32 bundle, u32 tag, u32 decoded_size,
//!         u32 stored_bytes, u32 flags, u32 offset, u32 reserved,
//!         SHA-256 of the stored bytes
//!   ..  stored payload bytes, each 8-byte aligned
//! ```
//!
//! Parsing validates structure only. This crate has no SHA-256 implementation, so the
//! per-record digests are *not* re-checked here; `tools/stage_pascal_firmware.py` checks
//! every decoded and stored payload digest against its allow-list before writing the file.
//! The payloads stay packed and untrusted: only the GPU's own falcon signature checks
//! establish that an image is genuine.

pub const MAGIC: [u8; 8] = *b"NVRSFW01";
pub const VERSION: u32 = 1;
const PREFIX: usize = 48;
const RECORD: usize = 64;
/// Upper bound on records; the largest Linux container (GV100) has 81.
pub const MAX_RECORDS: u32 = 4096;
/// File name of the staged GP10x container below `\SystemRoot\System32\drivers\`.
pub const DRIVER_STORE_PASCAL_FILENAME: &str = "pascal_gp10x.bin";

/// Decoded size and storage flags of one record (`nv_rs_core::gpu::firmware_unpack::Header`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub decoded_size: u32,
    /// Bit 0 set: payload is raw DEFLATE; clear: stored as-is.
    pub flags: u32,
}

impl Header {
    pub fn is_deflated(self) -> bool {
        self.flags & 1 != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Truncated,
    Magic,
    Version,
    RecordCount,
    /// A record's payload leaves the file or overlaps the record table.
    Bounds(u32),
    /// Two records carry the same descriptor.
    Duplicate(u32),
    /// A stored-only record whose declared and stored sizes differ.
    Size(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct Record<'a> {
    /// Original descriptor address in nvdriver's 580.178.04 analysis database.
    pub descriptor: u32,
    /// Tagged bundle address and entry tag; both zero when selected directly.
    pub bundle: u32,
    pub tag: u32,
    pub header: Header,
    /// Stored bytes exactly as the original driver carries them.
    pub stored: &'a [u8],
    /// SHA-256 of `stored` recorded by the staging tool. Not verified here.
    pub stored_sha256: &'a [u8; 32],
}

#[derive(Clone, Copy, Debug)]
pub struct Pack<'a> {
    bytes: &'a [u8],
    count: u32,
}

fn word(bytes: &[u8], offset: usize) -> Option<u32> {
    let b = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

impl<'a> Pack<'a> {
    /// Validate the whole table once so later lookups cannot leave the file.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        if bytes.len() < PREFIX {
            return Err(Error::Truncated);
        }
        if bytes[..8] != MAGIC {
            return Err(Error::Magic);
        }
        if word(bytes, 8) != Some(VERSION) {
            return Err(Error::Version);
        }
        let count = word(bytes, 12).ok_or(Error::Truncated)?;
        if count == 0 || count > MAX_RECORDS {
            return Err(Error::RecordCount);
        }
        let table_end = PREFIX + RECORD * count as usize;
        if bytes.len() < table_end {
            return Err(Error::Truncated);
        }
        for index in 0..count as usize {
            let base = PREFIX + RECORD * index;
            let field = |at: usize| word(bytes, base + at).ok_or(Error::Truncated);
            let descriptor = field(0)?;
            let decoded = field(12)? as usize;
            let stored = field(16)? as usize;
            let flags = field(20)?;
            let offset = field(24)? as usize;
            let end = offset
                .checked_add(stored)
                .ok_or(Error::Bounds(descriptor))?;
            if offset < table_end || end > bytes.len() {
                return Err(Error::Bounds(descriptor));
            }
            if flags & 1 == 0 && decoded != stored {
                return Err(Error::Size(descriptor));
            }
            for earlier in 0..index {
                if word(bytes, PREFIX + RECORD * earlier) == Some(descriptor) {
                    return Err(Error::Duplicate(descriptor));
                }
            }
        }
        Ok(Self { bytes, count })
    }

    /// SHA-256 of the driver file the payloads were copied from.
    pub fn source_sha256(&self) -> &'a [u8; 32] {
        // parse() checked the prefix length; the fallback is unreachable and panic-free.
        self.bytes
            .get(16..PREFIX)
            .and_then(|digest| digest.try_into().ok())
            .unwrap_or(&[0; 32])
    }

    pub fn len(&self) -> u32 {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn record(&self, index: u32) -> Option<Record<'a>> {
        if index >= self.count {
            return None;
        }
        let base = PREFIX + RECORD * index as usize;
        let offset = word(self.bytes, base + 24)? as usize;
        let stored = word(self.bytes, base + 16)? as usize;
        Some(Record {
            descriptor: word(self.bytes, base)?,
            bundle: word(self.bytes, base + 4)?,
            tag: word(self.bytes, base + 8)?,
            header: Header {
                decoded_size: word(self.bytes, base + 12)?,
                flags: word(self.bytes, base + 20)?,
            },
            stored: self.bytes.get(offset..offset.checked_add(stored)?)?,
            stored_sha256: self.bytes.get(base + 32..base + 64)?.try_into().ok()?,
        })
    }

    pub fn records(&self) -> impl Iterator<Item = Record<'a>> + '_ {
        (0..self.count).filter_map(|index| self.record(index))
    }

    /// The descriptor the original selects directly by address.
    pub fn descriptor(&self, descriptor: u32) -> Option<Record<'a>> {
        self.records()
            .find(|record| record.descriptor == descriptor)
    }

    /// The entry with `tag` in the tagged bundle at `bundle`.
    pub fn tagged(&self, bundle: u32, tag: u32) -> Option<Record<'a>> {
        self.records()
            .find(|record| record.bundle == bundle && record.tag == tag)
    }

    /// The record that fills a GP10x role, if present with the expected identity and size.
    pub fn gp10x(&self, role: Gp10xRole) -> Option<Record<'a>> {
        self.role(role.spec())
    }

    /// The record that fills a GP102 role, if present with the expected identity and size.
    pub fn gp102(&self, role: Gp102Role) -> Option<Record<'a>> {
        self.role(role.spec())
    }

    /// Check that every GP102-specific role is present; returns the first missing role.
    /// A complete GP102 container also needs [`Pack::validate_gp10x`].
    pub fn validate_gp102(&self) -> Result<(), Gp102Role> {
        match Gp102Role::ALL
            .iter()
            .find(|role| self.gp102(**role).is_none())
        {
            Some(role) => Err(*role),
            None => Ok(()),
        }
    }

    /// The record that fills a GP104 role, if present with the expected identity and size.
    /// Roles outside [`Gp104Role::ALL`] never resolve, even if the container has the
    /// GP102 record.
    pub fn gp104(&self, role: Gp104Role) -> Option<Record<'a>> {
        if !Gp104Role::ALL.contains(&role) {
            return None;
        }
        self.role(role.spec())
    }

    /// Check a container staged with `--chip gp104`. This covers the bring-up without PMU
    /// clock control, so [`Pack::validate_gp10x`] is not needed as well (and fails).
    pub fn validate_gp104(&self) -> Result<(), Gp104Role> {
        match Gp104Role::ALL
            .iter()
            .find(|role| self.gp104(**role).is_none())
        {
            Some(role) => Err(*role),
            None => Ok(()),
        }
    }

    /// Look a role up the way nvdriver does (by descriptor, or by bundle and tag) and
    /// accept it only with the expected identity, header and stored size.
    fn role(&self, spec: RoleSpec) -> Option<Record<'a>> {
        let record = if spec.bundle == 0 {
            self.descriptor(spec.descriptor)?
        } else {
            self.tagged(spec.bundle, spec.tag)?
        };
        (record.descriptor == spec.descriptor
            && record.bundle == spec.bundle
            && record.tag == spec.tag
            && record.header == spec.header()
            && record.stored.len() == spec.stored_size as usize)
            .then_some(record)
    }

    /// Check that every GP10x role is present; returns the first missing role.
    pub fn validate_gp10x(&self) -> Result<(), Gp10xRole> {
        match Gp10xRole::ALL
            .iter()
            .find(|role| self.gp10x(**role).is_none())
        {
            Some(role) => Err(*role),
            None => Ok(()),
        }
    }
}

/// Identity of one GP10x, GP102 or GP104 record in the Linux 580.178.04 packs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleSpec {
    pub name: &'static str,
    pub descriptor: u32,
    pub bundle: u32,
    pub tag: u32,
    pub flags: u32,
    pub decoded_size: u32,
    pub stored_size: u32,
}

impl RoleSpec {
    pub fn header(&self) -> Header {
        Header {
            decoded_size: self.decoded_size,
            flags: self.flags,
        }
    }
}

/// The NVIDIA-sourced records the nvdriver Linux GP102 path loads: `gp107-acr.fw`
/// (HS ACR load), `gp107-pmu.fw` (LS PMU/SEC2/DPU/NVDEC for the WPR image) and the
/// `gp10x.fw` legacy-pack records not already in those (PMU HS boot loaders).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gp10xRole {
    AcrLoadImage,
    AcrLoadLayout,
    AcrLoadSigProd,
    AcrLoadSigDebug,
    AcrLoadPatchLocation,
    AcrLoadPatchIndex,
    PmuLsLayout,
    PmuLsImage,
    PmuLsSig,
    Sec2LsImage,
    Sec2LsDesc,
    Sec2LsSig,
    DpuLsImage,
    DpuLsDesc,
    DpuLsSig,
    NvdecLsImage,
    NvdecLsDesc,
    NvdecLsSig,
    PmuHsBlHeader,
    PmuHsBlCode,
    AcrUnloadBlHeader,
    AcrUnloadBlCode,
}

const fn spec(
    name: &'static str,
    descriptor: u32,
    bundle: u32,
    tag: u32,
    flags: u32,
    decoded_size: u32,
    stored_size: u32,
) -> RoleSpec {
    RoleSpec {
        name,
        descriptor,
        bundle,
        tag,
        flags,
        decoded_size,
        stored_size,
    }
}

impl Gp10xRole {
    /// All roles, in the order `tools/stage_pascal_firmware.py` writes them.
    pub const ALL: [Self; 22] = [
        Self::AcrLoadImage,
        Self::AcrLoadLayout,
        Self::AcrLoadSigProd,
        Self::AcrLoadSigDebug,
        Self::AcrLoadPatchLocation,
        Self::AcrLoadPatchIndex,
        Self::PmuLsLayout,
        Self::PmuLsImage,
        Self::PmuLsSig,
        Self::Sec2LsImage,
        Self::Sec2LsDesc,
        Self::Sec2LsSig,
        Self::DpuLsImage,
        Self::DpuLsDesc,
        Self::DpuLsSig,
        Self::NvdecLsImage,
        Self::NvdecLsDesc,
        Self::NvdecLsSig,
        Self::PmuHsBlHeader,
        Self::PmuHsBlCode,
        Self::AcrUnloadBlHeader,
        Self::AcrUnloadBlCode,
    ];

    pub const fn spec(self) -> RoleSpec {
        match self {
            Self::AcrLoadImage => spec(
                "acr_load_image",
                0x114fcb0,
                0x1143150,
                0x23,
                0xb,
                17152,
                7572,
            ),
            Self::AcrLoadLayout => spec("acr_load_layout", 0x114fcc8, 0x1143150, 0x18, 0xb, 36, 27),
            Self::AcrLoadSigProd => {
                spec("acr_load_sig_prod", 0x114fce0, 0x1143150, 0x3d, 0xa, 16, 16)
            }
            Self::AcrLoadSigDebug => spec(
                "acr_load_sig_debug",
                0x114fcf8,
                0x1143150,
                0x39,
                0xa,
                16,
                16,
            ),
            Self::AcrLoadPatchLocation => spec(
                "acr_load_patch_location",
                0x114fd10,
                0x1143150,
                0x3b,
                0xa,
                4,
                4,
            ),
            Self::AcrLoadPatchIndex => spec(
                "acr_load_patch_index",
                0x114fd28,
                0x1143150,
                0x3a,
                0xa,
                4,
                4,
            ),
            Self::PmuLsLayout => spec("pmu_ls_layout", 0x114f680, 0x1143768, 0x12, 0xb, 940, 679),
            Self::PmuLsImage => spec(
                "pmu_ls_image",
                0x114f698,
                0x1143768,
                0x23,
                0xb,
                300288,
                126032,
            ),
            Self::PmuLsSig => spec("pmu_ls_sig", 0x114b120, 0, 0, 0x2, 192, 192),
            Self::Sec2LsImage => spec(
                "sec2_ls_image",
                0x1153af0,
                0x11404c8,
                0x23,
                0xb,
                221440,
                88529,
            ),
            Self::Sec2LsDesc => spec("sec2_ls_desc", 0x1153b08, 0x11404c8, 0x12, 0xb, 656, 322),
            Self::Sec2LsSig => spec("sec2_ls_sig", 0x1153b20, 0x11404c8, 0x27, 0x2, 192, 192),
            Self::DpuLsImage => spec(
                "dpu_ls_image",
                0x114c278,
                0x1146300,
                0x23,
                0xb,
                72960,
                36474,
            ),
            Self::DpuLsDesc => spec("dpu_ls_desc", 0x114c290, 0x1146300, 0x12, 0xb, 660, 345),
            Self::DpuLsSig => spec("dpu_ls_sig", 0x1147a60, 0, 0, 0x2, 192, 192),
            Self::NvdecLsImage => spec("nvdec_ls_image", 0x11471c0, 0, 0, 0xb, 230144, 105082),
            Self::NvdecLsDesc => spec("nvdec_ls_desc", 0x1147190, 0, 0, 0xb, 364, 172),
            Self::NvdecLsSig => spec("nvdec_ls_sig", 0x11475f8, 0, 0, 0x2, 192, 192),
            Self::PmuHsBlHeader => {
                spec("pmu_hs_bl_header", 0x114fad0, 0x1143308, 0x12, 0x2, 24, 24)
            }
            Self::PmuHsBlCode => spec("pmu_hs_bl_code", 0x114fae8, 0x1143308, 0x23, 0xb, 768, 292),
            Self::AcrUnloadBlHeader => spec(
                "acr_unload_bl_header",
                0x114fb00,
                0x11432e0,
                0x12,
                0x2,
                24,
                24,
            ),
            Self::AcrUnloadBlCode => spec(
                "acr_unload_bl_code",
                0x114fb18,
                0x11432e0,
                0x23,
                0xb,
                768,
                303,
            ),
        }
    }
}

/// The GP102 (chip HAL 0x1e) records that replace linux-firmware `nvidia/gp102/*`,
/// from nvdriver's Linux 580.178.04 packs `gp102-gr.fw` (GR netlist, FECS/GPCCS boot
/// loaders, metadata and LSF signatures) and `gp102-r580-l2.fw` (acr/bl, acr/ucode_unload
/// and nvdec/scrubber bundles). The `gp102-r580-l2.fw` pack also carries the acr/unload_bl
/// bundle 0x11432e0; those two records are [`GP102_SHARED_GP10X_ROLES`] and are not
/// repeated here. Only identity and lookup are covered: netlist regions are not parsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gp102Role {
    /// GR netlist 0x11482d0: FECS/GPCCS code and data (regions 1/0/3/2) and the
    /// sw_bundle_init/sw_ctx/sw_nonctx/sw_method_init tables (regions 4-7).
    GrNetlist,
    FecsBl,
    /// 24-byte FECS boot-loader metadata (six-word loader descriptor).
    FecsBlDesc,
    FecsSig,
    GpccsBl,
    GpccsBlDesc,
    GpccsSig,
    AcrBlCode,
    AcrBlHeader,
    AcrUnloadImage,
    AcrUnloadLayout,
    AcrUnloadSigProd,
    AcrUnloadSigDebug,
    AcrUnloadPatchLocation,
    AcrUnloadPatchIndex,
    ScrubberImage,
    ScrubberLayout,
    ScrubberPatchLocation,
    ScrubberPatchIndex,
    /// NVDEC HS signature tag 0xd (debug).
    ScrubberSigDebug,
    /// NVDEC HS signature tag 0xe (production).
    ScrubberSigProd,
}

/// Records of `gp102-r580-l2.fw` that are already GP10x roles (acr/unload_bl, bundle 0x11432e0).
pub const GP102_SHARED_GP10X_ROLES: [Gp10xRole; 2] =
    [Gp10xRole::AcrUnloadBlHeader, Gp10xRole::AcrUnloadBlCode];

impl Gp102Role {
    /// All roles, in the order `tools/stage_pascal_firmware.py` writes them after the GP10x roles.
    pub const ALL: [Self; 21] = [
        Self::GrNetlist,
        Self::FecsBl,
        Self::FecsBlDesc,
        Self::FecsSig,
        Self::GpccsBl,
        Self::GpccsBlDesc,
        Self::GpccsSig,
        Self::AcrBlCode,
        Self::AcrBlHeader,
        Self::AcrUnloadImage,
        Self::AcrUnloadLayout,
        Self::AcrUnloadSigProd,
        Self::AcrUnloadSigDebug,
        Self::AcrUnloadPatchLocation,
        Self::AcrUnloadPatchIndex,
        Self::ScrubberImage,
        Self::ScrubberLayout,
        Self::ScrubberPatchLocation,
        Self::ScrubberPatchIndex,
        Self::ScrubberSigDebug,
        Self::ScrubberSigProd,
    ];

    /// The Linux 580.178.04 pack the record comes from.
    pub const fn linux_pack(self) -> &'static str {
        match self {
            Self::GrNetlist
            | Self::FecsBl
            | Self::FecsBlDesc
            | Self::FecsSig
            | Self::GpccsBl
            | Self::GpccsBlDesc
            | Self::GpccsSig => "gp102-gr",
            _ => "gp102-r580-l2",
        }
    }

    pub const fn spec(self) -> RoleSpec {
        match self {
            Self::GrNetlist => spec("gr_netlist", 0x11482d0, 0, 0, 0xb, 90504, 34212),
            Self::FecsBl => spec("fecs_bl", 0x11492f0, 0, 0, 0xb, 512, 200),
            Self::FecsBlDesc => spec("fecs_bl_desc", 0x11493f8, 0, 0, 0x2, 24, 24),
            Self::FecsSig => spec("fecs_sig", 0x1148ae0, 0, 0, 0x2, 192, 192),
            Self::GpccsBl => spec("gpccs_bl", 0x114a478, 0, 0, 0xb, 512, 199),
            Self::GpccsBlDesc => spec("gpccs_bl_desc", 0x114a568, 0, 0, 0x2, 24, 24),
            Self::GpccsSig => spec("gpccs_sig", 0x1149c98, 0, 0, 0x2, 192, 192),
            Self::AcrBlCode => spec("acr_bl_code", 0x1153d60, 0x11401d8, 0x23, 0xb, 768, 303),
            Self::AcrBlHeader => spec("acr_bl_header", 0x1153d78, 0x11401d8, 0x12, 0x2, 24, 24),
            Self::AcrUnloadImage => spec(
                "acr_unload_image",
                0x1152e48,
                0x1140dd8,
                0x23,
                0xb,
                2816,
                1775,
            ),
            Self::AcrUnloadLayout => {
                spec("acr_unload_layout", 0x1152e60, 0x1140dd8, 0x18, 0xb, 36, 25)
            }
            Self::AcrUnloadSigProd => spec(
                "acr_unload_sig_prod",
                0x1152e78,
                0x1140dd8,
                0x3d,
                0xa,
                16,
                16,
            ),
            Self::AcrUnloadSigDebug => spec(
                "acr_unload_sig_debug",
                0x1152e90,
                0x1140dd8,
                0x39,
                0xa,
                16,
                16,
            ),
            Self::AcrUnloadPatchLocation => spec(
                "acr_unload_patch_location",
                0x1152ea8,
                0x1140dd8,
                0x3b,
                0xa,
                4,
                4,
            ),
            Self::AcrUnloadPatchIndex => spec(
                "acr_unload_patch_index",
                0x1152ec0,
                0x1140dd8,
                0x3a,
                0xa,
                4,
                4,
            ),
            Self::ScrubberImage => spec(
                "scrubber_image",
                0x114b318,
                0x1146f18,
                0x23,
                0xb,
                3584,
                2038,
            ),
            Self::ScrubberLayout => {
                spec("scrubber_layout", 0x114b330, 0x1146f18, 0x18, 0xb, 36, 25)
            }
            Self::ScrubberPatchLocation => spec(
                "scrubber_patch_location",
                0x114b348,
                0x1146f18,
                0x31,
                0xa,
                4,
                4,
            ),
            Self::ScrubberPatchIndex => spec(
                "scrubber_patch_index",
                0x114b360,
                0x1146f18,
                0x32,
                0xa,
                4,
                4,
            ),
            Self::ScrubberSigDebug => {
                spec("scrubber_sig_debug", 0x114b378, 0x1146f18, 0xd, 0xa, 16, 16)
            }
            Self::ScrubberSigProd => {
                spec("scrubber_sig_prod", 0x114b390, 0x1146f18, 0xe, 0xa, 16, 16)
            }
        }
    }
}

/// A record of the GP104 (GTX 1080, chip HAL 0x1f) path without PMU clock control: what the
/// Linux `prepare_image` (`src/nvidia/kernel/gp107_firmware.rs` at aaeb3499) requests as
/// `nvidia/gp104/{gr,sec2,acr}/*`, as R580 records.
///
/// The GR netlist, the two signatures and most ACR images are not in the GP102 set. All
/// identities were read from the Linux 580.178.04 object; Windows 582.78 carries the same
/// stored bytes. [`Gp104Acr`] explains the three ACR pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gp104Role {
    /// GR netlist 0x11484f8, laid out like [`Gp102Role::GrNetlist`].
    GrNetlist,
    FecsSig,
    GpccsSig,
    /// Bundles 0x11413c0 and 0x11410e8: unload of [`Gp104Acr::Default`].
    AcrUnloadDefault(AcrPart),
    /// Bundle 0x11418c8: load of [`Gp104Acr::Scratch`].
    AcrLoadScratch(AcrPart),
    /// Bundle 0x1140e40: unload of [`Gp104Acr::Scratch`].
    AcrUnloadScratch(AcrPart),
    /// Bundle 0x1141860: load of [`Gp104Acr::Display`].
    AcrLoadDisplay(AcrPart),
    /// The same record as on every GP10x.
    Gp10x(Gp10xRole),
    /// The same record as on GP102.
    Gp102(Gp102Role),
}

/// One record of a high-secure ACR image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcrPart {
    Image,
    Layout,
    SigProd,
    SigDebug,
    PatchLocation,
    PatchIndex,
}

/// The ACR load and unload images R580 uses together on GP104. It picks the pair at run time
/// (Linux 580.178.04 `_nv016905rm`, bound for chip HAL 0x1f by `_nv005947rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gp104Acr {
    /// Neither condition below holds.
    Default,
    /// [`Self::SCRATCH_REGISTER`] has a bit of [`Self::SCRATCH_MASK`] set (`_nv016734rm`).
    /// GP102 has no such check.
    Scratch,
    /// The display Falcon at 0x627000 is not halted, or its CPUCTL has bit 6 set, and a fuse
    /// query allows it (`_nv016737rm`).
    Display,
}

impl Gp104Acr {
    pub const SCRATCH_REGISTER: u32 = 0x10_e5f8;
    pub const SCRATCH_MASK: u32 = 0x00f0_0000;

    /// The pair for a value of [`Self::SCRATCH_REGISTER`] and the result of the display check.
    /// `None` if the register did not answer: an error word would otherwise look like a match.
    pub const fn select(scratch: u32, display: bool) -> Option<Self> {
        if scratch == u32::MAX || scratch >> 20 == 0xbad {
            return None;
        }
        Some(if scratch & Self::SCRATCH_MASK != 0 {
            Self::Scratch
        } else if display {
            Self::Display
        } else {
            Self::Default
        })
    }

    pub const fn load(self, part: AcrPart) -> Gp104Role {
        match self {
            Self::Default => Gp104Role::Gp10x(match part {
                AcrPart::Image => Gp10xRole::AcrLoadImage,
                AcrPart::Layout => Gp10xRole::AcrLoadLayout,
                AcrPart::SigProd => Gp10xRole::AcrLoadSigProd,
                AcrPart::SigDebug => Gp10xRole::AcrLoadSigDebug,
                AcrPart::PatchLocation => Gp10xRole::AcrLoadPatchLocation,
                AcrPart::PatchIndex => Gp10xRole::AcrLoadPatchIndex,
            }),
            Self::Scratch => Gp104Role::AcrLoadScratch(part),
            Self::Display => Gp104Role::AcrLoadDisplay(part),
        }
    }

    pub const fn unload(self, part: AcrPart) -> Gp104Role {
        match self {
            Self::Default => Gp104Role::AcrUnloadDefault(part),
            Self::Scratch => Gp104Role::AcrUnloadScratch(part),
            Self::Display => Gp104Role::Gp102(match part {
                AcrPart::Image => Gp102Role::AcrUnloadImage,
                AcrPart::Layout => Gp102Role::AcrUnloadLayout,
                AcrPart::SigProd => Gp102Role::AcrUnloadSigProd,
                AcrPart::SigDebug => Gp102Role::AcrUnloadSigDebug,
                AcrPart::PatchLocation => Gp102Role::AcrUnloadPatchLocation,
                AcrPart::PatchIndex => Gp102Role::AcrUnloadPatchIndex,
            }),
        }
    }
}

impl Gp104Role {
    /// All known roles, in the order `tools/stage_pascal_firmware.py --chip gp104` writes them.
    pub const ALL: [Self; 56] = [
        Self::Gp10x(Gp10xRole::AcrLoadImage),
        Self::Gp10x(Gp10xRole::AcrLoadLayout),
        Self::Gp10x(Gp10xRole::AcrLoadSigProd),
        Self::Gp10x(Gp10xRole::AcrLoadSigDebug),
        Self::Gp10x(Gp10xRole::AcrLoadPatchLocation),
        Self::Gp10x(Gp10xRole::AcrLoadPatchIndex),
        Self::Gp10x(Gp10xRole::Sec2LsImage),
        Self::Gp10x(Gp10xRole::Sec2LsDesc),
        Self::Gp10x(Gp10xRole::Sec2LsSig),
        Self::Gp10x(Gp10xRole::AcrUnloadBlHeader),
        Self::Gp10x(Gp10xRole::AcrUnloadBlCode),
        Self::Gp102(Gp102Role::FecsBl),
        Self::Gp102(Gp102Role::FecsBlDesc),
        Self::Gp102(Gp102Role::GpccsBl),
        Self::Gp102(Gp102Role::GpccsBlDesc),
        Self::Gp102(Gp102Role::AcrBlCode),
        Self::Gp102(Gp102Role::AcrBlHeader),
        Self::Gp102(Gp102Role::AcrUnloadImage),
        Self::Gp102(Gp102Role::AcrUnloadLayout),
        Self::Gp102(Gp102Role::AcrUnloadSigProd),
        Self::Gp102(Gp102Role::AcrUnloadSigDebug),
        Self::Gp102(Gp102Role::AcrUnloadPatchLocation),
        Self::Gp102(Gp102Role::AcrUnloadPatchIndex),
        Self::Gp102(Gp102Role::ScrubberImage),
        Self::Gp102(Gp102Role::ScrubberLayout),
        Self::Gp102(Gp102Role::ScrubberPatchLocation),
        Self::Gp102(Gp102Role::ScrubberPatchIndex),
        Self::Gp102(Gp102Role::ScrubberSigDebug),
        Self::Gp102(Gp102Role::ScrubberSigProd),
        Self::GrNetlist,
        Self::FecsSig,
        Self::GpccsSig,
        Self::AcrUnloadDefault(AcrPart::Image),
        Self::AcrUnloadDefault(AcrPart::Layout),
        Self::AcrUnloadDefault(AcrPart::SigProd),
        Self::AcrUnloadDefault(AcrPart::SigDebug),
        Self::AcrUnloadDefault(AcrPart::PatchLocation),
        Self::AcrUnloadDefault(AcrPart::PatchIndex),
        Self::AcrLoadScratch(AcrPart::Image),
        Self::AcrLoadScratch(AcrPart::Layout),
        Self::AcrLoadScratch(AcrPart::SigProd),
        Self::AcrLoadScratch(AcrPart::SigDebug),
        Self::AcrLoadScratch(AcrPart::PatchLocation),
        Self::AcrLoadScratch(AcrPart::PatchIndex),
        Self::AcrUnloadScratch(AcrPart::Image),
        Self::AcrUnloadScratch(AcrPart::Layout),
        Self::AcrUnloadScratch(AcrPart::SigProd),
        Self::AcrUnloadScratch(AcrPart::SigDebug),
        Self::AcrUnloadScratch(AcrPart::PatchLocation),
        Self::AcrUnloadScratch(AcrPart::PatchIndex),
        Self::AcrLoadDisplay(AcrPart::Image),
        Self::AcrLoadDisplay(AcrPart::Layout),
        Self::AcrLoadDisplay(AcrPart::SigProd),
        Self::AcrLoadDisplay(AcrPart::SigDebug),
        Self::AcrLoadDisplay(AcrPart::PatchLocation),
        Self::AcrLoadDisplay(AcrPart::PatchIndex),
    ];

    pub const fn spec(self) -> RoleSpec {
        match self {
            Self::GrNetlist => spec("gr_netlist", 0x11484f8, 0, 0, 0xb, 90552, 34136),
            Self::FecsSig => spec("fecs_sig", 0x1148cc0, 0, 0, 0x2, 192, 192),
            Self::GpccsSig => spec("gpccs_sig", 0x1149e60, 0, 0, 0x2, 192, 192),
            Self::AcrUnloadDefault(AcrPart::Image) => spec(
                "acr_unload_default_image",
                0x11526c8,
                0x11413c0,
                0x23,
                0xb,
                5376,
                2524,
            ),
            Self::AcrUnloadDefault(AcrPart::Layout) => spec(
                "acr_unload_default_layout",
                0x11526e0,
                0x11413c0,
                0x18,
                0xb,
                36,
                27,
            ),
            Self::AcrUnloadDefault(AcrPart::SigProd) => spec(
                "acr_unload_default_sig_prod",
                0x1152a58,
                0x11410e8,
                0x3d,
                0xa,
                16,
                16,
            ),
            Self::AcrUnloadDefault(AcrPart::SigDebug) => spec(
                "acr_unload_default_sig_debug",
                0x1152a70,
                0x11410e8,
                0x39,
                0xa,
                16,
                16,
            ),
            Self::AcrUnloadDefault(AcrPart::PatchLocation) => spec(
                "acr_unload_default_patch_location",
                0x1152a88,
                0x11410e8,
                0x3b,
                0xa,
                4,
                4,
            ),
            Self::AcrUnloadDefault(AcrPart::PatchIndex) => spec(
                "acr_unload_default_patch_index",
                0x1152aa0,
                0x11410e8,
                0x3a,
                0xa,
                4,
                4,
            ),
            Self::AcrLoadScratch(AcrPart::Image) => spec(
                "acr_load_scratch_image",
                0x1151f78,
                0x11418c8,
                0x23,
                0xb,
                15616,
                6678,
            ),
            Self::AcrLoadScratch(AcrPart::Layout) => spec(
                "acr_load_scratch_layout",
                0x1151f90,
                0x11418c8,
                0x18,
                0xb,
                36,
                27,
            ),
            Self::AcrLoadScratch(AcrPart::SigProd) => spec(
                "acr_load_scratch_sig_prod",
                0x1151fa8,
                0x11418c8,
                0x3d,
                0xa,
                16,
                16,
            ),
            Self::AcrLoadScratch(AcrPart::SigDebug) => spec(
                "acr_load_scratch_sig_debug",
                0x1151fc0,
                0x11418c8,
                0x39,
                0xa,
                16,
                16,
            ),
            Self::AcrLoadScratch(AcrPart::PatchLocation) => spec(
                "acr_load_scratch_patch_location",
                0x1151fd8,
                0x11418c8,
                0x3b,
                0xa,
                4,
                4,
            ),
            Self::AcrLoadScratch(AcrPart::PatchIndex) => spec(
                "acr_load_scratch_patch_index",
                0x1151ff0,
                0x11418c8,
                0x3a,
                0xa,
                4,
                4,
            ),
            Self::AcrUnloadScratch(AcrPart::Image) => spec(
                "acr_unload_scratch_image",
                0x1152db8,
                0x1140e40,
                0x23,
                0xb,
                2816,
                1750,
            ),
            Self::AcrUnloadScratch(AcrPart::Layout) => spec(
                "acr_unload_scratch_layout",
                0x1152dd0,
                0x1140e40,
                0x18,
                0xb,
                36,
                25,
            ),
            Self::AcrUnloadScratch(AcrPart::SigProd) => spec(
                "acr_unload_scratch_sig_prod",
                0x1152de8,
                0x1140e40,
                0x3d,
                0xa,
                16,
                16,
            ),
            Self::AcrUnloadScratch(AcrPart::SigDebug) => spec(
                "acr_unload_scratch_sig_debug",
                0x1152e00,
                0x1140e40,
                0x39,
                0xa,
                16,
                16,
            ),
            Self::AcrUnloadScratch(AcrPart::PatchLocation) => spec(
                "acr_unload_scratch_patch_location",
                0x1152e18,
                0x1140e40,
                0x3b,
                0xa,
                4,
                4,
            ),
            Self::AcrUnloadScratch(AcrPart::PatchIndex) => spec(
                "acr_unload_scratch_patch_index",
                0x1152e30,
                0x1140e40,
                0x3a,
                0xa,
                4,
                4,
            ),
            Self::AcrLoadDisplay(AcrPart::Image) => spec(
                "acr_load_display_image",
                0x1152008,
                0x1141860,
                0x23,
                0xb,
                16640,
                7294,
            ),
            Self::AcrLoadDisplay(AcrPart::Layout) => spec(
                "acr_load_display_layout",
                0x1152020,
                0x1141860,
                0x18,
                0xb,
                36,
                27,
            ),
            Self::AcrLoadDisplay(AcrPart::SigProd) => spec(
                "acr_load_display_sig_prod",
                0x1152038,
                0x1141860,
                0x3d,
                0xa,
                16,
                16,
            ),
            Self::AcrLoadDisplay(AcrPart::SigDebug) => spec(
                "acr_load_display_sig_debug",
                0x1152050,
                0x1141860,
                0x39,
                0xa,
                16,
                16,
            ),
            Self::AcrLoadDisplay(AcrPart::PatchLocation) => spec(
                "acr_load_display_patch_location",
                0x1152068,
                0x1141860,
                0x3b,
                0xa,
                4,
                4,
            ),
            Self::AcrLoadDisplay(AcrPart::PatchIndex) => spec(
                "acr_load_display_patch_index",
                0x1152080,
                0x1141860,
                0x3a,
                0xa,
                4,
                4,
            ),
            Self::Gp10x(role) => role.spec(),
            Self::Gp102(role) => role.spec(),
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    /// Descriptor, bundle, tag, decoded size, flags and stored bytes.
    type Row<'a> = (u32, u32, u32, u32, u32, &'a [u8]);

    fn build(records: &[Row<'_>]) -> Vec<u8> {
        let table_end = PREFIX + RECORD * records.len();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&(records.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&[0x5a; 32]);
        let mut payload = Vec::new();
        for (descriptor, bundle, tag, decoded, flags, stored) in records {
            while !(table_end + payload.len()).is_multiple_of(8) {
                payload.push(0);
            }
            let offset = (table_end + payload.len()) as u32;
            for value in [
                *descriptor,
                *bundle,
                *tag,
                *decoded,
                stored.len() as u32,
                *flags,
                offset,
                0,
            ] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes.extend_from_slice(&[0xa5; 32]);
            payload.extend_from_slice(stored);
        }
        bytes.extend_from_slice(&payload);
        bytes
    }

    #[test]
    fn lookups_return_the_stored_bytes_and_header() {
        let bytes = build(&[
            (0x114fd58, 0x11430c8, 0x26, 18176, 0xb, &[1, 2, 3]),
            (0x1149410, 0, 0, 4, 0x2, &[9, 8, 7, 6]),
        ]);
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.len(), 2);
        assert!(!pack.is_empty());
        assert_eq!(pack.source_sha256(), &[0x5a; 32]);
        let acr = pack.tagged(0x11430c8, 0x26).unwrap();
        assert_eq!(acr.descriptor, 0x114fd58);
        assert_eq!(acr.stored, &[1, 2, 3]);
        assert_eq!(acr.stored_sha256, &[0xa5; 32]);
        assert_eq!((acr.header.decoded_size, acr.header.flags), (18176, 0xb));
        assert!(acr.header.is_deflated());
        let direct = pack.descriptor(0x1149410).unwrap();
        assert_eq!(direct.stored, &[9, 8, 7, 6]);
        assert!(!direct.header.is_deflated());
        assert!(pack.descriptor(0x1234).is_none());
        assert!(pack.tagged(0x11430c8, 0x24).is_none());
        assert!(pack.record(2).is_none());
        assert_eq!(pack.records().count(), 2);
    }

    #[test]
    fn malformed_containers_are_rejected() {
        let good = build(&[(1, 0, 0, 3, 0xb, &[1, 2, 3])]);
        assert!(Pack::parse(&good).is_ok());
        assert_eq!(Pack::parse(&[]).unwrap_err(), Error::Truncated);
        assert_eq!(Pack::parse(&good[..40]).unwrap_err(), Error::Truncated);
        assert_eq!(Pack::parse(&good[..80]).unwrap_err(), Error::Truncated);
        // Every truncation inside the payload is a bounds failure, never a panic.
        for len in PREFIX + RECORD..good.len() {
            assert_eq!(Pack::parse(&good[..len]).unwrap_err(), Error::Bounds(1));
        }
        let mut bytes = good.clone();
        bytes[0] ^= 1;
        assert_eq!(Pack::parse(&bytes).unwrap_err(), Error::Magic);
        let mut bytes = good.clone();
        bytes[8] = 2;
        assert_eq!(Pack::parse(&bytes).unwrap_err(), Error::Version);
        for count in [0u32, MAX_RECORDS + 1] {
            let mut bytes = good.clone();
            bytes[12..16].copy_from_slice(&count.to_le_bytes());
            assert_eq!(Pack::parse(&bytes).unwrap_err(), Error::RecordCount);
        }
        // A count larger than the table the file holds.
        let mut bytes = good.clone();
        bytes[12..16].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(Pack::parse(&bytes).unwrap_err(), Error::Truncated);
        // Payload past the end, inside the table, and an overflowing range.
        for (offset, stored) in [(good.len() as u32 - 2, 3u32), (48, 3), (u32::MAX, 3)] {
            let mut bytes = good.clone();
            bytes[PREFIX + 16..PREFIX + 20].copy_from_slice(&stored.to_le_bytes());
            bytes[PREFIX + 24..PREFIX + 28].copy_from_slice(&offset.to_le_bytes());
            assert_eq!(Pack::parse(&bytes).unwrap_err(), Error::Bounds(1));
        }
        let duplicate = build(&[(7, 0, 0, 1, 0xb, &[1]), (7, 0, 0, 1, 0xb, &[2])]);
        assert_eq!(Pack::parse(&duplicate).unwrap_err(), Error::Duplicate(7));
        let unequal = build(&[(7, 0, 0, 5, 0x2, &[1])]);
        assert_eq!(Pack::parse(&unequal).unwrap_err(), Error::Size(7));
    }

    fn synthetic(specs: &[RoleSpec]) -> Vec<u8> {
        let payloads: Vec<Vec<u8>> = specs
            .iter()
            .map(|s| std::vec![0x3c; s.stored_size as usize])
            .collect();
        let rows: Vec<Row<'_>> = specs
            .iter()
            .zip(&payloads)
            .map(|(s, payload)| {
                (
                    s.descriptor,
                    s.bundle,
                    s.tag,
                    s.decoded_size,
                    s.flags,
                    payload.as_slice(),
                )
            })
            .collect();
        build(&rows)
    }

    fn gp10x_specs() -> Vec<RoleSpec> {
        Gp10xRole::ALL.iter().map(|role| role.spec()).collect()
    }

    /// Every role in staging order: the 22 GP10x roles, then the 21 GP102 roles.
    fn pascal_specs() -> Vec<RoleSpec> {
        let mut specs = gp10x_specs();
        specs.extend(Gp102Role::ALL.iter().map(|role| role.spec()));
        specs
    }

    fn synthetic_gp10x() -> Vec<u8> {
        synthetic(&gp10x_specs())
    }

    #[test]
    fn gp10x_role_table_is_consistent() {
        for (index, role) in Gp10xRole::ALL.iter().enumerate() {
            let s = role.spec();
            assert!(s.stored_size <= s.decoded_size, "{}", s.name);
            assert_eq!(
                s.flags & 1 == 0,
                s.stored_size == s.decoded_size,
                "{}",
                s.name
            );
            assert_eq!(s.bundle == 0, s.tag == 0, "{}", s.name);
            for other in &Gp10xRole::ALL[..index] {
                let o = other.spec();
                assert_ne!(o.descriptor, s.descriptor);
                assert_ne!(o.name, s.name);
                if s.bundle != 0 {
                    assert!(o.bundle != s.bundle || o.tag != s.tag);
                }
            }
        }
    }

    #[test]
    fn gp10x_roles_resolve_in_a_complete_container() {
        let bytes = synthetic_gp10x();
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.validate_gp10x(), Ok(()));
        for role in Gp10xRole::ALL {
            let record = pack.gp10x(role).unwrap();
            assert_eq!(record.descriptor, role.spec().descriptor);
        }
        // The two identical 24-byte loader headers resolve by bundle, not by content.
        assert_eq!(
            pack.gp10x(Gp10xRole::PmuHsBlHeader).unwrap().descriptor,
            0x114fad0
        );
        assert_eq!(
            pack.gp10x(Gp10xRole::AcrUnloadBlHeader).unwrap().descriptor,
            0x114fb00
        );
    }

    #[test]
    fn gp10x_validation_reports_missing_or_altered_roles() {
        // Drop the last role: the container still parses but is incomplete.
        let rows: Vec<Vec<u8>> = Gp10xRole::ALL[..21]
            .iter()
            .map(|role| std::vec![0; role.spec().stored_size as usize])
            .collect();
        let table: Vec<Row<'_>> = Gp10xRole::ALL[..21]
            .iter()
            .zip(&rows)
            .map(|(role, payload)| {
                let s = role.spec();
                (
                    s.descriptor,
                    s.bundle,
                    s.tag,
                    s.decoded_size,
                    s.flags,
                    payload.as_slice(),
                )
            })
            .collect();
        let bytes = build(&table);
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.validate_gp10x(), Err(Gp10xRole::AcrUnloadBlCode));

        // Wrong decoded size on the PMU LS image.
        let mut bytes = synthetic_gp10x();
        let index = Gp10xRole::ALL
            .iter()
            .position(|role| *role == Gp10xRole::PmuLsImage)
            .unwrap();
        let at = PREFIX + RECORD * index + 12;
        bytes[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
        let pack = Pack::parse(&bytes).unwrap();
        assert!(pack.gp10x(Gp10xRole::PmuLsImage).is_none());
        assert_eq!(pack.validate_gp10x(), Err(Gp10xRole::PmuLsImage));
    }

    #[test]
    fn pascal_role_tables_are_consistent_across_gp10x_and_gp102() {
        let specs = pascal_specs();
        assert_eq!(specs.len(), 43);
        for (index, s) in specs.iter().enumerate() {
            assert!(s.stored_size <= s.decoded_size, "{}", s.name);
            assert_eq!(
                s.flags & 1 == 0,
                s.stored_size == s.decoded_size,
                "{}",
                s.name
            );
            assert_eq!(s.bundle == 0, s.tag == 0, "{}", s.name);
            // One container holds both sets: descriptors, names and (bundle, tag)
            // pairs must stay unique so every lookup matches its Linux pack.
            for o in &specs[..index] {
                assert_ne!(o.descriptor, s.descriptor, "{}", s.name);
                assert_ne!(o.name, s.name);
                if s.bundle != 0 {
                    assert!(o.bundle != s.bundle || o.tag != s.tag, "{}", s.name);
                }
            }
        }
        // Linux pack membership: gp102-gr.fw has 7 records, gp102-r580-l2.fw has 16
        // (14 GP102 roles plus the two shared acr/unload_bl records).
        let count = |pack: &str| {
            Gp102Role::ALL
                .iter()
                .filter(|role| role.linux_pack() == pack)
                .count()
        };
        assert_eq!(count("gp102-gr"), 7);
        assert_eq!(count("gp102-r580-l2") + GP102_SHARED_GP10X_ROLES.len(), 16);
        for role in GP102_SHARED_GP10X_ROLES {
            assert_eq!(role.spec().bundle, 0x11432e0);
        }
        // Bundle tag sets equal the archive groups the Linux extractor reads
        // (GP102_L2_BUNDLES: 0x11401d8 x2, 0x1140dd8 x6, 0x1146f18 x6).
        for (bundle, entries) in [(0x11401d8, 2), (0x1140dd8, 6), (0x1146f18, 6)] {
            let members = Gp102Role::ALL
                .iter()
                .filter(|role| role.spec().bundle == bundle)
                .count();
            assert_eq!(members, entries, "bundle {bundle:#x}");
        }
    }

    #[test]
    fn gp102_roles_resolve_in_a_complete_container() {
        let bytes = synthetic(&pascal_specs());
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.len(), 43);
        assert_eq!(pack.validate_gp10x(), Ok(()));
        assert_eq!(pack.validate_gp102(), Ok(()));
        for role in Gp102Role::ALL {
            let s = role.spec();
            let record = pack.gp102(role).unwrap();
            assert_eq!(record.descriptor, s.descriptor);
            // Same record through either Linux lookup path.
            if s.bundle == 0 {
                assert_eq!(
                    pack.descriptor(s.descriptor).unwrap().descriptor,
                    s.descriptor
                );
            } else {
                assert_eq!(
                    pack.tagged(s.bundle, s.tag).unwrap().descriptor,
                    s.descriptor
                );
            }
        }
        // The three zero patch-index words share content; each resolves by its own bundle.
        assert_eq!(
            pack.gp10x(Gp10xRole::AcrLoadPatchIndex).unwrap().descriptor,
            0x114fd28
        );
        assert_eq!(
            pack.gp102(Gp102Role::AcrUnloadPatchIndex)
                .unwrap()
                .descriptor,
            0x1152ec0
        );
        assert_eq!(
            pack.gp102(Gp102Role::ScrubberPatchIndex)
                .unwrap()
                .descriptor,
            0x114b360
        );
        // NVDEC HS signatures: 0xe production, 0xd debug.
        assert_eq!(
            pack.tagged(0x1146f18, 0xe).unwrap().descriptor,
            Gp102Role::ScrubberSigProd.spec().descriptor
        );
    }

    #[test]
    fn gp102_validation_reports_missing_or_altered_roles() {
        // A step-2 container (GP10x roles only) is complete for GP10x but not for GP102.
        let bytes = synthetic_gp10x();
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.validate_gp10x(), Ok(()));
        assert_eq!(pack.validate_gp102(), Err(Gp102Role::GrNetlist));

        // Drop the last GP102 role.
        let specs = pascal_specs();
        let bytes = synthetic(&specs[..specs.len() - 1]);
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.validate_gp10x(), Ok(()));
        assert_eq!(pack.validate_gp102(), Err(Gp102Role::ScrubberSigProd));

        // Wrong stored size on the netlist, wrong flags on the unload layout,
        // and a scrubber signature filed under the other tag.
        let netlist = specs
            .iter()
            .position(|s| s.descriptor == Gp102Role::GrNetlist.spec().descriptor)
            .unwrap();
        let mut bad = specs.clone();
        bad[netlist].stored_size -= 1;
        let bytes = synthetic(&bad);
        let pack = Pack::parse(&bytes).unwrap();
        assert!(pack.gp102(Gp102Role::GrNetlist).is_none());
        assert_eq!(pack.validate_gp102(), Err(Gp102Role::GrNetlist));

        let layout = specs
            .iter()
            .position(|s| s.descriptor == Gp102Role::AcrUnloadLayout.spec().descriptor)
            .unwrap();
        let mut bytes = synthetic(&specs);
        let at = PREFIX + RECORD * layout + 20;
        bytes[at..at + 4].copy_from_slice(&0x9u32.to_le_bytes());
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.validate_gp102(), Err(Gp102Role::AcrUnloadLayout));

        let prod = specs
            .iter()
            .position(|s| s.descriptor == Gp102Role::ScrubberSigProd.spec().descriptor)
            .unwrap();
        let mut bytes = synthetic(&specs);
        let at = PREFIX + RECORD * prod + 8;
        bytes[at..at + 4].copy_from_slice(&0xfu32.to_le_bytes());
        let pack = Pack::parse(&bytes).unwrap();
        assert!(pack.gp102(Gp102Role::ScrubberSigProd).is_none());
        assert!(pack.gp102(Gp102Role::ScrubberSigDebug).is_some());
        assert_eq!(pack.validate_gp102(), Err(Gp102Role::ScrubberSigProd));
    }

    fn gp104_specs() -> Vec<RoleSpec> {
        Gp104Role::ALL.iter().map(|role| role.spec()).collect()
    }

    #[test]
    fn gp104_role_table_is_consistent() {
        let specs = gp104_specs();
        for (index, s) in specs.iter().enumerate() {
            assert_eq!(
                s.flags & 1 == 0,
                s.stored_size == s.decoded_size,
                "{}",
                s.name
            );
            for o in &specs[..index] {
                assert_ne!(o.descriptor, s.descriptor, "{}", s.name);
                assert_ne!(o.name, s.name);
            }
        }
        // 27 records are not in the GP102 set; the GP102 ones that three of them replace are
        // not shared.
        let gp102 = pascal_specs();
        let own = specs
            .iter()
            .filter(|s| gp102.iter().all(|g| g.descriptor != s.descriptor));
        assert_eq!(own.count(), 27);
        for role in [
            Gp102Role::GrNetlist,
            Gp102Role::FecsSig,
            Gp102Role::GpccsSig,
        ] {
            assert!(!Gp104Role::ALL.contains(&Gp104Role::Gp102(role)));
        }
    }

    #[test]
    fn gp104_acr_pairs_cover_the_staged_images() {
        use AcrPart::*;
        let parts = [Image, Layout, SigProd, SigDebug, PatchLocation, PatchIndex];
        let bundles = |role: fn(Gp104Acr, AcrPart) -> Gp104Role, acr| {
            parts.map(|part| {
                let role = role(acr, part);
                assert!(Gp104Role::ALL.contains(&role));
                role.spec().bundle
            })
        };
        for (acr, load, unload) in [
            (Gp104Acr::Default, 0x1143150, [0x11413c0, 0x11410e8]),
            (Gp104Acr::Scratch, 0x11418c8, [0x1140e40; 2]),
            (Gp104Acr::Display, 0x1141860, [0x1140dd8; 2]),
        ] {
            assert_eq!(bundles(Gp104Acr::load, acr), [load; 6]);
            let [image, sigs] = unload;
            assert_eq!(
                bundles(Gp104Acr::unload, acr),
                [image, image, sigs, sigs, sigs, sigs]
            );
            // The same part has the same tag in every image.
            for part in parts {
                assert_eq!(acr.load(part).spec().tag, acr.unload(part).spec().tag);
            }
        }
    }

    #[test]
    fn gp104_acr_pair_follows_the_registers() {
        for bit in 20..24 {
            assert_eq!(Gp104Acr::select(1 << bit, false), Some(Gp104Acr::Scratch));
            assert_eq!(Gp104Acr::select(1 << bit, true), Some(Gp104Acr::Scratch));
        }
        assert_eq!(
            Gp104Acr::select(0xff0f_ffff, false),
            Some(Gp104Acr::Default)
        );
        assert_eq!(Gp104Acr::select(0, true), Some(Gp104Acr::Display));
        for bad in [u32::MAX, 0xbadf_1100, 0xbad0_ac00] {
            assert_eq!(Gp104Acr::select(bad, true), None);
        }
    }

    /// The staging tool and this table must name the same records in the same order.
    #[test]
    fn gp104_roles_match_the_staging_tool() {
        let tool = include_str!("../../../../tools/stage_pascal_firmware.py");
        let own = tool.split_once("GP104_ONLY: Tuple").unwrap().1;
        let shared = tool.split_once("GP104_SHARED = (").unwrap().1;
        let shared = shared.split_once("\n)").unwrap().0;
        let names: Vec<&str> = shared.split('"').skip(1).step_by(2).collect();
        let specs = gp104_specs();
        assert_eq!(
            names,
            specs[..29].iter().map(|s| s.name).collect::<Vec<_>>()
        );
        let hex = |value: u32| match value {
            0 => std::string::String::from("0"),
            _ => std::format!("{value:#x}"),
        };
        let own: Vec<&str> = own.split("Role(").skip(1).collect();
        assert_eq!(own.len(), specs.len() - 29);
        for (s, line) in specs[29..].iter().zip(own) {
            let expected = std::format!(
                "\"{}\", \"gp104-runtime\", {:#x}, {}, {}, {:#x}, {}, {},",
                s.name,
                s.descriptor,
                hex(s.bundle),
                hex(s.tag),
                s.flags,
                s.decoded_size,
                s.stored_size
            );
            assert!(line.starts_with(&expected), "{expected} vs {line}");
        }
    }

    #[test]
    fn gp104_container_validates() {
        let bytes = synthetic(&gp104_specs());
        let pack = Pack::parse(&bytes).unwrap();
        for role in Gp104Role::ALL {
            assert_eq!(pack.gp104(role).unwrap().descriptor, role.spec().descriptor);
        }
        assert_eq!(pack.validate_gp104(), Ok(()));
        // It is not a GP102 container.
        assert_eq!(pack.validate_gp102(), Err(Gp102Role::GrNetlist));
    }

    #[test]
    fn gp104_validation_reports_missing_or_altered_roles() {
        // A GP102 container has the shared records and none of the others.
        let bytes = synthetic(&pascal_specs());
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.validate_gp104(), Err(Gp104Role::GrNetlist));
        // GP102's netlist is present, but not offered as GP104's.
        let netlist = Gp102Role::GrNetlist;
        assert!(pack.gp102(netlist).is_some());
        assert!(pack.gp104(Gp104Role::Gp102(netlist)).is_none());

        for (index, role) in Gp104Role::ALL.into_iter().enumerate() {
            let mut specs = gp104_specs();
            specs.remove(index);
            let bytes = synthetic(&specs);
            let pack = Pack::parse(&bytes).unwrap();
            assert_eq!(pack.validate_gp104(), Err(role));
        }
        let mut specs = gp104_specs();
        specs[29].stored_size -= 1;
        let bytes = synthetic(&specs);
        let pack = Pack::parse(&bytes).unwrap();
        assert_eq!(pack.validate_gp104(), Err(Gp104Role::GrNetlist));
    }

    /// Parses a container staged by `tools/stage_pascal_firmware.py` from a real
    /// `nvlddmkm.sys`. Skipped unless `NV_WIN_PASCAL_FIRMWARE` names the file.
    #[test]
    fn staged_container_from_env_parses_and_holds_every_pascal_role() {
        let Some(path) = std::env::var_os("NV_WIN_PASCAL_FIRMWARE") else {
            std::eprintln!("NV_WIN_PASCAL_FIRMWARE unset; skipping");
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let pack = Pack::parse(&bytes).unwrap();
        let specs = pascal_specs();
        assert_eq!(pack.len() as usize, specs.len());
        assert_eq!(pack.validate_gp10x(), Ok(()));
        assert_eq!(pack.validate_gp102(), Ok(()));
        for (index, s) in specs.iter().enumerate() {
            let record = pack.record(index as u32).unwrap();
            assert_eq!(record.descriptor, s.descriptor, "{}", s.name);
            assert_eq!(record.header, s.header(), "{}", s.name);
            assert_eq!(record.stored.len(), s.stored_size as usize, "{}", s.name);
            let offset = record.stored.as_ptr() as usize - bytes.as_ptr() as usize;
            assert_eq!(offset % 8, 0, "{}", s.name);
        }
        // The netlist stays packed (raw DEFLATE); it is not parsed in this crate yet.
        let netlist = pack.gp102(Gp102Role::GrNetlist).unwrap();
        assert!(netlist.header.is_deflated());
        std::eprintln!(
            "staged container: {} records, source sha256 prefix {:02x}{:02x}{:02x}{:02x}",
            pack.len(),
            pack.source_sha256()[0],
            pack.source_sha256()[1],
            pack.source_sha256()[2],
            pack.source_sha256()[3]
        );
    }
}
