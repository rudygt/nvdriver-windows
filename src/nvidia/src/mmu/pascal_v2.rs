//! Pascal GMMU v2 formats: page-directory and page-table entry encoders, the 5-level VA walk,
//! the instance-block PDB words, the TLB invalidate MMIO sequence and a one-span BAR1 table.
//!
//! Copied unchanged from nvdriver (Linux) c47cf337 `src/nvidia/src/gpu/legacy_hal.rs:753-1257`
//! (`mmu_v2_pascal`; that file cites its 580.178.04 `nv-kernel.o` REA symbols, which are kept
//! below as Linux-side references, `[A]`). The fault-interrupt helpers and the fault-buffer entry
//! decoder of that module are not ported here (they belong to the runtime interrupt work).
//! `pascal_v2_vectors.rs` holds the Linux outputs for these encoders (`[V]`).
//!
//! One deliberate difference from the Linux helper: PTEs use their own aperture field
//! ([`PteAperture`]). The Linux `encode_pte` writes the PDE value (1) for VRAM, which a GP100
//! PTE reads as peer memory; see [`PteAperture`] and `pte_matches_linux`.
#![forbid(unsafe_code)]

use nv_win_abi::NvStatus;

/// One step of an MMIO sequence (Linux `legacy_hal::MmioOp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmioOp {
    Write32 { reg: u32, val: u32 },
    Read32 { reg: u32 },
    Poll32 { reg: u32, mask: u32, expect: u32 },
}

pub const NV_PFB_PRI_MMU_CTRL: u32 = 0x0010_0c80;
pub const NV_PFB_PRI_MMU_INVALIDATE_PDB: u32 = 0x0010_0cb8;
pub const NV_PFB_PRI_MMU_INVALIDATE: u32 = 0x0010_0cbc;
pub const NV_PFB_PRI_MMU_INVALIDATE_UPPER_PDB: u32 = 0x0010_0cec;
/// `NV_PFB_PRI_MMU_CTRL` bit 15: the PRI request FIFO is empty.
pub const NV_PFB_PRI_MMU_CTRL_PRI_FIFO_EMPTY: u32 = 1 << 15;

/// Exact `_nv040785rm`: Pascal supports MMU version 2.
pub const fn is_version_supported(version: u32) -> bool {
    version == 2
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelFmt {
    pub virt_addr_bit_lo: u8,
    pub virt_addr_bit_hi: u8,
    pub entry_size: u8,
    pub num_sub_levels: u8,
    pub is_page_table: bool,
}

/// One 2 MiB Pascal BAR1 page-table span backed by owned VRAM.
///
/// The caller must zero all five table pages before writing the returned
/// entries. Unused directory slots and PTEs must remain invalid.
pub struct Bar1VramSpan {
    table: u64,
    data: u64,
    pages: u16,
}

impl Bar1VramSpan {
    pub const PAGE: u64 = 0x1000;
    pub const VA: u64 = 0x20_0000;
    pub const TABLE_BYTES: u64 = 5 * Self::PAGE;

    pub fn new(table: u64, data: u64, bytes: u64) -> Option<Self> {
        if table == 0
            || data == 0
            || bytes == 0
            || bytes > Self::VA
            || (table | data | bytes) & (Self::PAGE - 1) != 0
        {
            return None;
        }
        let table_end = table.checked_add(Self::TABLE_BYTES)?;
        let data_end = data.checked_add(bytes)?;
        if table_end > 1 << 37 || data_end > 1 << 37 || (table < data_end && data < table_end) {
            return None;
        }
        Some(Self {
            table,
            data,
            pages: (bytes / Self::PAGE) as u16,
        })
    }

    pub fn directories(&self) -> [(u64, u64); 4] {
        let single = |page| {
            encode_pde_single(PdeSingleParams {
                aperture: Aperture::VideoMemory,
                volatile: false,
                addr: self.table + page * Self::PAGE,
            })
        };
        let dual = encode_pde_multi(PdeMultiParams {
            aperture_big: Aperture::Invalid,
            vol_big: false,
            addr_big: 0,
            aperture_small: Aperture::VideoMemory,
            vol_small: false,
            addr_small: self.table + 4 * Self::PAGE,
        });
        // VA = 2 MiB uses PDE0 index 1 and zero for the upper indices.
        [
            (0, single(1)),
            (Self::PAGE, single(2)),
            (2 * Self::PAGE, single(3)),
            (3 * Self::PAGE + 16 + 8, dual[1]),
        ]
    }

    pub fn pte(&self, index: u16) -> Option<(u64, u64)> {
        if index >= self.pages {
            return None;
        }
        let page = u64::from(index);
        let word = encode_pte(PteParams {
            valid: true,
            aperture: PteAperture::VideoMemory,
            volatile: false,
            encrypted: false,
            privilege: false,
            read_only: false,
            atomic_disable: true,
            phys_addr: self.data + page * Self::PAGE,
            peer_id: 0,
            comptagline: 0,
            kind: 0,
        });
        Some((4 * Self::PAGE + 8 * page, word))
    }
}

/// Exact `_nv040762rm` (`gmmuFmtInitLevels_GP10X`): 6 levels covering 49-bit VA.
pub const fn init_levels_gp10x() -> [LevelFmt; 6] {
    [
        // Level 0: PDE3 (bits 48:47)
        LevelFmt {
            virt_addr_bit_lo: 47,
            virt_addr_bit_hi: 48,
            entry_size: 8,
            num_sub_levels: 1,
            is_page_table: false,
        },
        // Level 1: PDE2 (bits 46:38)
        LevelFmt {
            virt_addr_bit_lo: 38,
            virt_addr_bit_hi: 46,
            entry_size: 8,
            num_sub_levels: 1,
            is_page_table: false,
        },
        // Level 2: PDE1 (bits 37:29)
        LevelFmt {
            virt_addr_bit_lo: 29,
            virt_addr_bit_hi: 37,
            entry_size: 8,
            num_sub_levels: 1,
            is_page_table: false,
        },
        // Level 3: PDE0 / 2M PTE (bits 28:21, 16-byte dual PDE)
        LevelFmt {
            virt_addr_bit_lo: 21,
            virt_addr_bit_hi: 28,
            entry_size: 16,
            num_sub_levels: 2,
            is_page_table: true,
        },
        // Level 4: 64K Big PTE (bits 20:16)
        LevelFmt {
            virt_addr_bit_lo: 16,
            virt_addr_bit_hi: 20,
            entry_size: 8,
            num_sub_levels: 0,
            is_page_table: true,
        },
        // Level 5: 4K Small PTE (bits 20:12)
        LevelFmt {
            virt_addr_bit_lo: 12,
            virt_addr_bit_hi: 20,
            entry_size: 8,
            num_sub_levels: 0,
            is_page_table: true,
        },
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Aperture {
    Invalid = 0,
    VideoMemory = 1,
    SysMemCoh = 2,
    SysMemNcoh = 3,
}

impl Aperture {
    pub const fn from_bits(v: u8) -> Self {
        match v & 3 {
            1 => Self::VideoMemory,
            2 => Self::SysMemCoh,
            3 => Self::SysMemNcoh,
            _ => Self::Invalid,
        }
    }
}

/// GP100 `NV_MMU_VER2_PTE_APERTURE` (PTE bits `2:1`). This is not the PDE field
/// ([`Aperture`]): in a PTE, 0 selects local VRAM and 1 peer memory, while a PDE uses 0 for
/// invalid and 1 for VRAM (`dev_mmu.h` `NV_MMU_VER2_PTE_APERTURE_*`; Nouveau
/// `gp100_vmm_valid`). A PTE has no invalid aperture; `VALID` (bit 0) carries that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PteAperture {
    VideoMemory = 0,
    PeerMemory = 1,
    SysMemCoh = 2,
    SysMemNcoh = 3,
}

impl PteAperture {
    pub const fn from_bits(v: u8) -> Self {
        match v & 3 {
            0 => Self::VideoMemory,
            1 => Self::PeerMemory,
            2 => Self::SysMemCoh,
            _ => Self::SysMemNcoh,
        }
    }

    /// VRAM and peer PTEs use the `ADDRESS_VID` layout (with `PEER` and `COMPTAGLINE`).
    const fn is_video(self) -> bool {
        matches!(self, Self::VideoMemory | Self::PeerMemory)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdeSingleParams {
    pub aperture: Aperture,
    pub volatile: bool,
    pub addr: u64,
}

/// Exact `_nv040768rm` (`gmmuFmtInitPde_GP10X`) 8-byte single PDE (PDE3/2/1).
/// - `IS_PTE`: bit 0 (`0` for PDE)
/// - `APERTURE`: bits `2:1`
/// - `VOL`: bit 3
/// - `ADDR_SYS`: bits `53:8` (phys >> 12); `ADDR_VID`: bits `32:8` (phys >> 12)
pub const fn encode_pde_single(p: PdeSingleParams) -> u64 {
    let mask: u64 = match p.aperture {
        Aperture::VideoMemory => 0x01ff_ffff, // 25 bits (32:8)
        _ => 0x3fff_ffff_ffff,                // 46 bits (53:8)
    };
    let mut raw: u64 = 0;
    raw |= ((p.aperture as u64) & 0x3) << 1;
    raw |= (p.volatile as u64) << 3;
    raw |= ((p.addr >> 12) & mask) << 8;
    raw
}

pub const fn decode_pde_single(raw: u64) -> PdeSingleParams {
    let aperture = Aperture::from_bits(((raw >> 1) & 0x3) as u8);
    let volatile = ((raw >> 3) & 1) != 0;
    let mask: u64 = match aperture {
        Aperture::VideoMemory => 0x01ff_ffff,
        _ => 0x3fff_ffff_ffff,
    };
    let addr = ((raw >> 8) & mask) << 12;
    PdeSingleParams {
        aperture,
        volatile,
        addr,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdeMultiParams {
    pub aperture_big: Aperture,
    pub vol_big: bool,
    pub addr_big: u64,
    pub aperture_small: Aperture,
    pub vol_small: bool,
    pub addr_small: u64,
}

/// Exact `_nv040766rm` (`gmmuFmtInitPdeMulti_GP10X`) 16-byte dual PDE0.
/// - Word 0 (Big 64K PT, 256-byte aligned, shift 8):
///   `APERTURE_BIG` `2:1`, `VOL_BIG` bit 3, `ADDR_BIG_SYS` `53:4` (shift 8), `ADDR_BIG_VID` `32:4` (shift 8).
/// - Word 1 (Small 4K PT, 4K aligned, shift 12):
///   `APERTURE_SMALL` `66:65` (word1 `2:1`), `VOL_SMALL` bit 67 (word1 bit 3),
///   `ADDR_SMALL_SYS` `117:72` (word1 `53:8`, shift 12), `ADDR_SMALL_VID` `96:72` (word1 `32:8`, shift 12).
pub const fn encode_pde_multi(p: PdeMultiParams) -> [u64; 2] {
    let big_mask: u64 = match p.aperture_big {
        Aperture::VideoMemory => 0x1fff_ffff, // 29 bits (32:4)
        _ => 0x0003_ffff_ffff_ffff,           // 50 bits (53:4)
    };
    let small_mask: u64 = match p.aperture_small {
        Aperture::VideoMemory => 0x01ff_ffff, // 25 bits (32:8)
        _ => 0x3fff_ffff_ffff,                // 46 bits (53:8)
    };
    let mut lo: u64 = 0;
    lo |= ((p.aperture_big as u64) & 0x3) << 1;
    lo |= (p.vol_big as u64) << 3;
    lo |= ((p.addr_big >> 8) & big_mask) << 4;

    let mut hi: u64 = 0;
    hi |= ((p.aperture_small as u64) & 0x3) << 1;
    hi |= (p.vol_small as u64) << 3;
    hi |= ((p.addr_small >> 12) & small_mask) << 8;
    [lo, hi]
}

pub const fn decode_pde_multi(raw: [u64; 2]) -> PdeMultiParams {
    let aperture_big = Aperture::from_bits(((raw[0] >> 1) & 0x3) as u8);
    let vol_big = ((raw[0] >> 3) & 1) != 0;
    let big_mask: u64 = match aperture_big {
        Aperture::VideoMemory => 0x1fff_ffff,
        _ => 0x0003_ffff_ffff_ffff,
    };
    let addr_big = ((raw[0] >> 4) & big_mask) << 8;

    let aperture_small = Aperture::from_bits(((raw[1] >> 1) & 0x3) as u8);
    let vol_small = ((raw[1] >> 3) & 1) != 0;
    let small_mask: u64 = match aperture_small {
        Aperture::VideoMemory => 0x01ff_ffff,
        _ => 0x3fff_ffff_ffff,
    };
    let addr_small = ((raw[1] >> 8) & small_mask) << 12;
    PdeMultiParams {
        aperture_big,
        vol_big,
        addr_big,
        aperture_small,
        vol_small,
        addr_small,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PteParams {
    pub valid: bool,
    pub aperture: PteAperture,
    pub volatile: bool,
    pub encrypted: bool,
    pub privilege: bool,
    pub read_only: bool,
    pub atomic_disable: bool,
    pub phys_addr: u64,
    pub peer_id: u8,
    pub comptagline: u32,
    pub kind: u8,
}

/// Exact `_nv040781rm` (`gmmuFmtInitPte_GP10X`) 8-byte PTE encoder.
/// - `VALID`: bit 0, `APERTURE`: bits `2:1` ([`PteAperture`]), `VOL`: bit 3, `ENCRYPTED`: bit 4
/// - `PRIVILEGE`: bit 5, `READ_ONLY`: bit 6, `ATOMIC_DISABLE`: bit 7
/// - `ADDR_SYS`: bits `53:8` (shift 12); `ADDR_VID`: bits `32:8` (shift 12), `PEER`: bits `35:33`
/// - `COMPTAGLINE`: bits `53:36` (18 bits, when VID/PEER), `KIND`: bits `63:56`
pub const fn encode_pte(p: PteParams) -> u64 {
    let mut raw: u64 = 0;
    raw |= p.valid as u64;
    raw |= ((p.aperture as u64) & 0x3) << 1;
    raw |= (p.volatile as u64) << 3;
    raw |= (p.encrypted as u64) << 4;
    raw |= (p.privilege as u64) << 5;
    raw |= (p.read_only as u64) << 6;
    raw |= (p.atomic_disable as u64) << 7;
    if p.aperture.is_video() {
        raw |= ((p.phys_addr >> 12) & 0x01ff_ffff) << 8;
        raw |= ((p.peer_id as u64) & 0x7) << 33;
        raw |= ((p.comptagline as u64) & 0x3_ffff) << 36;
    } else {
        raw |= ((p.phys_addr >> 12) & 0x3fff_ffff_ffff) << 8;
    }
    raw |= (p.kind as u64) << 56;
    raw
}

pub const fn decode_pte(raw: u64) -> PteParams {
    let aperture = PteAperture::from_bits(((raw >> 1) & 0x3) as u8);
    let (phys_addr, peer_id, comptagline) = if aperture.is_video() {
        (
            ((raw >> 8) & 0x01ff_ffff) << 12,
            ((raw >> 33) & 0x7) as u8,
            ((raw >> 36) & 0x3_ffff) as u32,
        )
    } else {
        ((((raw >> 8) & 0x3fff_ffff_ffff) << 12), 0, 0)
    };
    PteParams {
        valid: (raw & 1) != 0,
        aperture,
        volatile: ((raw >> 3) & 1) != 0,
        encrypted: ((raw >> 4) & 1) != 0,
        privilege: ((raw >> 5) & 1) != 0,
        read_only: ((raw >> 6) & 1) != 0,
        atomic_disable: ((raw >> 7) & 1) != 0,
        phys_addr,
        peer_id,
        comptagline,
        kind: ((raw >> 56) & 0xff) as u8,
    }
}

/// Pascal sparse PTE (`VALID=0`, `VOL=1`).
pub const fn encode_sparse_pte() -> u64 {
    1u64 << 3
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaWalkV2 {
    pub pde3: u32,
    pub pde2: u32,
    pub pde1: u32,
    pub pde0: u32,
    pub pte_64k: u32,
    pub pte_4k: u32,
}

/// Walk a 49-bit Pascal VA across all 5 levels.
pub const fn walk_va(va: u64) -> Result<VaWalkV2, NvStatus> {
    if (va >> 49) != 0 {
        return Err(NvStatus(0x1f));
    }
    Ok(VaWalkV2 {
        pde3: ((va >> 47) & 0x3) as u32,
        pde2: ((va >> 38) & 0x1ff) as u32,
        pde1: ((va >> 29) & 0x1ff) as u32,
        pde0: ((va >> 21) & 0xff) as u32,
        pte_64k: ((va >> 16) & 0x1f) as u32,
        pte_4k: ((va >> 12) & 0x1ff) as u32,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstBlkPdbV2 {
    pub word_200: u32,
    pub word_204: u32,
    pub va_limit_208: u64,
}

/// Exact `_nv040837rm` + `_nv040840rm` Pascal instance-block PDB & 49-bit VA limit.
/// Sets bit 10 (`VER2` MMU format), `0x30` (ATS/priv), and bit 11 (64K big page).
pub const fn encode_inst_pdb(
    pdb_phys: u64,
    aperture: Aperture,
    volatile: bool,
    big_page_64k: bool,
    va_base: u64,
    va_limit: u64,
) -> InstBlkPdbV2 {
    let ap_bits = match aperture {
        Aperture::VideoMemory => 0u32,
        Aperture::SysMemCoh => 2u32,
        Aperture::SysMemNcoh => 3u32,
        Aperture::Invalid => 0u32,
    };
    let mut word_200 = ((pdb_phys as u32) & 0xffff_f000)
        | ((volatile as u32) << 2)
        | ap_bits
        | (1 << 10) // NV_RAMIN_PAGE_DIR_BASE_VER2
        | 0x30;
    if big_page_64k {
        word_200 |= 1 << 11;
    }
    let word_204 = (pdb_phys >> 32) as u32;
    let va_limit_208 = (va_limit.wrapping_sub(va_base)) | 0xfff;
    InstBlkPdbV2 {
        word_200,
        word_204,
        va_limit_208,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlbInvalidateParams {
    pub pdb_phys: u64,
    pub pdb_is_sysmem: bool,
    pub all_va: bool,
    pub all_pdb: bool,
    pub replay_mode: u8,
    pub sys_membar: bool,
    pub ack_type: u8,
    pub cache_level: u8,
}

/// Exact `_nv040941rm` + `_nv040663rm` Pascal TLB invalidation MMIO trace.
/// Writes BOTH `0x100cb8` (`INVALIDATE_PDB`) and `0x100cec` (`INVALIDATE_UPPER_PDB`).
pub fn encode_tlb_invalidate_mmio(p: TlbInvalidateParams) -> [MmioOp; 4] {
    let pdb_lo = (((p.pdb_phys >> 12) as u32) << 4) | ((p.pdb_is_sysmem as u32) << 1);
    let pdb_hi = ((p.pdb_phys >> 40) as u32) & 0x000f_ffff;
    let mut inv_val: u32 = 1u32 << 31; // TRIGGER
    if p.all_va {
        inv_val |= 1 << 0;
    }
    if p.all_pdb {
        inv_val |= 1 << 1;
    }
    inv_val |= ((p.replay_mode as u32) & 0x7) << 3;
    if p.sys_membar {
        inv_val |= 1 << 6;
    }
    inv_val |= ((p.ack_type as u32) & 0x3) << 7;
    inv_val |= ((p.cache_level as u32) & 0x7) << 24;
    [
        MmioOp::Write32 {
            reg: NV_PFB_PRI_MMU_INVALIDATE_PDB,
            val: pdb_lo,
        },
        MmioOp::Write32 {
            reg: NV_PFB_PRI_MMU_INVALIDATE_UPPER_PDB,
            val: pdb_hi,
        },
        MmioOp::Write32 {
            reg: NV_PFB_PRI_MMU_INVALIDATE,
            val: inv_val,
        },
        MmioOp::Poll32 {
            reg: NV_PFB_PRI_MMU_CTRL,
            mask: NV_PFB_PRI_MMU_CTRL_PRI_FIFO_EMPTY,
            expect: NV_PFB_PRI_MMU_CTRL_PRI_FIFO_EMPTY,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmu::pascal_v2_vectors as v;

    #[test]
    fn pde_single_matches_linux() {
        for &(aperture, volatile, addr, raw) in v::PDE_SINGLE {
            let p = PdeSingleParams {
                aperture,
                volatile,
                addr,
            };
            assert_eq!(encode_pde_single(p), raw, "{p:?}");
            let back = decode_pde_single(raw);
            assert_eq!(encode_pde_single(back), raw);
        }
    }

    #[test]
    fn pde_multi_matches_linux() {
        for &(aperture_big, vol_big, addr_big, aperture_small, vol_small, addr_small, raw) in
            v::PDE_MULTI
        {
            let p = PdeMultiParams {
                aperture_big,
                vol_big,
                addr_big,
                aperture_small,
                vol_small,
                addr_small,
            };
            assert_eq!(encode_pde_multi(p), raw, "{p:?}");
            assert_eq!(encode_pde_multi(decode_pde_multi(raw)), raw);
        }
    }

    /// The Linux helper's PTE encoder (c47cf337 `mmu_v2_pascal::encode_pte`): it writes the
    /// PDE aperture value, so VRAM is 1 and the `ADDRESS_VID` layout follows that value.
    fn linux_encode_pte(p: PteParams, aperture: Aperture) -> u64 {
        let raw = encode_pte(PteParams {
            aperture: PteAperture::SysMemCoh,
            phys_addr: 0,
            peer_id: 0,
            comptagline: 0,
            ..p
        }) & !(3 << 1);
        let fields = match aperture {
            Aperture::VideoMemory => {
                (((p.phys_addr >> 12) & 0x01ff_ffff) << 8)
                    | ((u64::from(p.peer_id) & 0x7) << 33)
                    | ((u64::from(p.comptagline) & 0x3_ffff) << 36)
            }
            _ => ((p.phys_addr >> 12) & 0x3fff_ffff_ffff) << 8,
        };
        raw | ((aperture as u64) << 1) | fields
    }

    #[test]
    fn pte_matches_linux() {
        assert!(v::PTE.len() >= 90);
        let mut hardware_checked = 0;
        for &(
            valid,
            aperture,
            volatile,
            encrypted,
            privilege,
            read_only,
            atomic_disable,
            phys_addr,
            peer_id,
            comptagline,
            kind,
            raw,
        ) in v::PTE
        {
            let p = PteParams {
                valid,
                aperture: PteAperture::VideoMemory,
                volatile,
                encrypted,
                privilege,
                read_only,
                atomic_disable,
                phys_addr,
                peer_id,
                comptagline,
                kind,
            };
            // The recorded Linux words, as Linux encodes them.
            assert_eq!(
                linux_encode_pte(p, aperture),
                raw,
                "linux {p:?} {aperture:?}"
            );
            // The hardware encoding differs from Linux only in the VRAM aperture field
            // (dev_mmu.h: PTE VIDEO_MEMORY = 0). Linux `Invalid` has no PTE equivalent.
            let (pte_aperture, expected) = match aperture {
                Aperture::VideoMemory => (PteAperture::VideoMemory, raw & !(3 << 1)),
                Aperture::SysMemCoh => (PteAperture::SysMemCoh, raw),
                Aperture::SysMemNcoh => (PteAperture::SysMemNcoh, raw),
                Aperture::Invalid => continue,
            };
            let p = PteParams {
                aperture: pte_aperture,
                ..p
            };
            assert_eq!(encode_pte(p), expected, "{p:?}");
            assert_eq!(encode_pte(decode_pte(expected)), expected);
            hardware_checked += 1;
        }
        assert!(hardware_checked >= 60, "{hardware_checked}");
        assert_eq!(encode_sparse_pte(), 8);
    }

    #[test]
    fn pte_aperture_is_the_gp100_pte_field() {
        let pte = |aperture, phys_addr| PteParams {
            valid: true,
            aperture,
            volatile: false,
            encrypted: false,
            privilege: false,
            read_only: false,
            atomic_disable: false,
            phys_addr,
            peer_id: 0,
            comptagline: 0,
            kind: 0,
        };
        // Local VRAM is aperture 0; the PDE value 1 is peer memory in a PTE.
        assert_eq!(encode_pte(pte(PteAperture::VideoMemory, 0x1000)), 0x101);
        assert_eq!(
            encode_pte(pte(PteAperture::VideoMemory, 0x20_0000)),
            0x2_0001
        );
        assert_eq!(decode_pte(0x101), pte(PteAperture::VideoMemory, 0x1000));
        assert_eq!(
            decode_pte(0x2_0001),
            pte(PteAperture::VideoMemory, 0x20_0000)
        );
        assert_eq!(decode_pte(0x103), pte(PteAperture::PeerMemory, 0x1000));
        assert_eq!(encode_pte(pte(PteAperture::SysMemCoh, 0x1000)), 0x105);
        assert_eq!(encode_pte(pte(PteAperture::SysMemNcoh, 0x1000)), 0x107);
        // Peer PTEs use the VID layout: PEER in 35:33, address capped at 32:8.
        let peer = PteParams {
            peer_id: 5,
            ..pte(PteAperture::PeerMemory, 0x1f_ffff_f000)
        };
        assert_eq!(encode_pte(peer), (5 << 33) | 0x1_ffff_ff03);
        assert_eq!(decode_pte(encode_pte(peer)), peer);
        // The PDE mapping is unchanged.
        let pde = encode_pde_single(PdeSingleParams {
            aperture: Aperture::VideoMemory,
            volatile: false,
            addr: 0x1000,
        });
        assert_eq!(pde, 0x102);
    }

    #[test]
    fn va_walk_matches_linux() {
        for &(va, expected) in v::WALK {
            let walk = walk_va(va)
                .ok()
                .map(|w| [w.pde3, w.pde2, w.pde1, w.pde0, w.pte_64k, w.pte_4k]);
            assert_eq!(walk, expected, "{va:#x}");
        }
        assert_eq!(walk_va(1 << 49), Err(NvStatus(0x1f)));
    }

    #[test]
    fn instance_pdb_matches_linux() {
        for &(pdb, aperture, volatile, big, base, limit, (w200, w204, w208)) in v::INST_PDB {
            let r = encode_inst_pdb(pdb, aperture, volatile, big, base, limit);
            assert_eq!((r.word_200, r.word_204, r.va_limit_208), (w200, w204, w208));
        }
    }

    #[test]
    fn tlb_invalidate_sequence_matches_linux() {
        for &(
            pdb_phys,
            sys,
            all_va,
            all_pdb,
            replay_mode,
            sys_membar,
            ack_type,
            cache_level,
            writes,
            poll,
        ) in v::TLB
        {
            let ops = encode_tlb_invalidate_mmio(TlbInvalidateParams {
                pdb_phys,
                pdb_is_sysmem: sys,
                all_va,
                all_pdb,
                replay_mode,
                sys_membar,
                ack_type,
                cache_level,
            });
            for (op, (reg, val)) in ops.iter().zip(writes) {
                assert_eq!(*op, MmioOp::Write32 { reg, val });
            }
            assert_eq!(
                ops[3],
                MmioOp::Poll32 {
                    reg: poll.0,
                    mask: poll.1,
                    expect: poll.2
                }
            );
        }
    }

    #[test]
    fn bar1_span_matches_linux() {
        for &(table, data, bytes, expected) in v::BAR1_SPAN {
            let span = Bar1VramSpan::new(table, data, bytes);
            assert_eq!(
                span.is_some(),
                expected.is_some(),
                "{table:#x} {data:#x} {bytes:#x}"
            );
            let (Some(span), Some((directories, ptes))) = (span, expected) else {
                continue;
            };
            assert_eq!(span.directories(), directories);
            let pages = (bytes / Bar1VramSpan::PAGE) as u16;
            let sampled = (0..pages).filter(|&i| i < 4 || i + 1 == pages);
            for (index, &expected) in sampled.zip(ptes) {
                assert_eq!(span.pte(index), Some(expected), "pte {index}");
            }
            assert_eq!(span.pte(pages), None);
        }
    }

    #[test]
    fn levels_cover_49_bits() {
        let levels = init_levels_gp10x();
        assert_eq!(levels[0].virt_addr_bit_hi, 48);
        assert_eq!(levels[5].virt_addr_bit_lo, 12);
        assert!(is_version_supported(2) && !is_version_supported(1));
    }
}
