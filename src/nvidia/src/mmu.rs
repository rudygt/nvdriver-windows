//! Pure `#![no_std]`, `#![forbid(unsafe_code)]` NVIDIA GMMU Ver1/Ver2/Ver3 (Maxwell..Blackwell..Rubin)
//! page-table entry codecs, 5-level Blackwell VA indexing, VASpace allocator, and TLB invalidation.
//!
//! Ported from `nvdriver/src/nvidia/src/mmu.rs`.

pub mod activation;
pub mod deadline;
pub mod directory;
pub mod process;
pub mod progress;
pub mod root;
pub mod update;
pub mod wddm;

use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::MmioAccess;

pub mod pascal_v2;
#[cfg(test)]
#[rustfmt::skip]
#[allow(clippy::type_complexity)]
mod pascal_v2_vectors;
pub mod ramin;
pub mod vram;
#[cfg(test)]
#[rustfmt::skip]
#[allow(clippy::type_complexity)]
mod vram_vectors;

/// BAR0 PRI MMU TLB invalidation registers (`NV_PFB_PRI_MMU_INVALIDATE_PDB` / `_INVALIDATE`).
pub const NV_PFB_PRI_MMU_INVALIDATE_PDB: u32 = 0x0010_0cb8;
pub const NV_PFB_PRI_MMU_INVALIDATE: u32 = 0x0010_0cbc;
pub const MMU_INVALIDATE_TRIGGER: u32 = 1 << 31;
pub const MMU_INVALIDATE_ALL_VA: u32 = 1 << 0;
pub const MMU_INVALIDATE_ALL_PDB: u32 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Maxwell,
    Pascal,
    Volta,
    VoltaIntegrated,
    Turing,
    Ampere,
    Hopper,
    Blackwell,
    BlackwellIntegrated,
}

impl Architecture {
    pub const fn from_arch_family(family: ArchFamily) -> Self {
        match family {
            ArchFamily::Maxwell1 | ArchFamily::Maxwell2 => Self::Maxwell,
            ArchFamily::Pascal => Self::Pascal,
            ArchFamily::Volta => Self::Volta,
            ArchFamily::Turing => Self::Turing,
            ArchFamily::Ampere | ArchFamily::Ada => Self::Ampere,
            ArchFamily::Hopper => Self::Hopper,
            ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => Self::Blackwell,
        }
    }

    pub const fn capability(self) -> Capability {
        match self {
            Self::Maxwell => Capability {
                va_bits: 40,
                page_sizes: &[K4, K64, K128],
                format: 1,
                levels: 2,
            },
            Self::Pascal | Self::Volta | Self::VoltaIntegrated | Self::Turing => Capability {
                va_bits: 49,
                page_sizes: &[K4, K64, M2],
                format: 2,
                levels: 4,
            },
            Self::Ampere => Capability {
                va_bits: 49,
                page_sizes: &[K4, K64, M2, M512],
                format: 2,
                levels: 4,
            },
            Self::Hopper => Capability {
                va_bits: 57,
                page_sizes: &[K4, K64, M2, M512],
                format: 3,
                levels: 5,
            },
            Self::Blackwell => Capability {
                va_bits: 57,
                page_sizes: &[K4, K64, M2, M512, G256],
                format: 3,
                levels: 5,
            },
            Self::BlackwellIntegrated => Capability {
                va_bits: 57,
                page_sizes: &[K4, K64, M2],
                format: 3,
                levels: 5,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    pub va_bits: u8,
    pub page_sizes: &'static [u64],
    pub format: u8,
    pub levels: u8,
}

pub const K4: u64 = 4096;
pub const K64: u64 = 65536;
pub const K128: u64 = 131072;
pub const M2: u64 = 2 * 1024 * 1024;
pub const M512: u64 = 512 * 1024 * 1024;
pub const G256: u64 = 256 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Video,
    SystemCoherent,
    SystemNonCoherent,
    Peer(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    ReadOnly,
    ReadWrite,
    ReadWriteAtomic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pte {
    pub address: u64,
    pub aperture: Aperture,
    pub protection: Protection,
    pub cached: bool,
    pub access_counters_disabled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Alignment,
    AddressWidth,
    UnsupportedPage,
    UnsupportedFlags,
    InvalidAperture,
    InvalidEntry,
    NotMapped,
    Overflow,
    BufferTooSmall,
    Conflict,
    InvalidRange,
}

const fn mask(bits: u8) -> u64 {
    (1u64 << bits) - 1
}

const fn address_bits(arch: Architecture, ap: Aperture) -> u8 {
    match (arch, ap) {
        (Architecture::Maxwell, Aperture::SystemCoherent) => 40,
        (Architecture::Maxwell, _) => 37,
        (Architecture::Pascal, Aperture::Video | Aperture::Peer(_)) => 37,
        (
            Architecture::Volta | Architecture::Turing | Architecture::Ampere,
            Aperture::Video | Aperture::Peer(_),
        ) => 47,
        (Architecture::VoltaIntegrated, _) => 40,
        (
            Architecture::Hopper | Architecture::Blackwell | Architecture::BlackwellIntegrated,
            Aperture::Video,
        ) => 40,
        (Architecture::Hopper | Architecture::Blackwell | Architecture::BlackwellIntegrated, _) => {
            52
        }
        _ => 58,
    }
}

pub fn encode_pte(arch: Architecture, p: Pte, page: u64) -> Result<u64, Error> {
    if !arch.capability().page_sizes.contains(&page) {
        return Err(Error::UnsupportedPage);
    }
    if p.address & (page - 1) != 0 {
        return Err(Error::Alignment);
    }
    if p.address > mask(address_bits(arch, p.aperture)) {
        return Err(Error::AddressWidth);
    }
    if matches!(p.aperture, Aperture::Peer(n) if n > 7)
        || (arch == Architecture::VoltaIntegrated
            && !matches!(
                p.aperture,
                Aperture::SystemCoherent | Aperture::SystemNonCoherent
            ))
    {
        return Err(Error::InvalidAperture);
    }
    if arch.capability().format != 3
        && (p.access_counters_disabled
            || (p.aperture == Aperture::SystemNonCoherent && arch != Architecture::VoltaIntegrated))
    {
        return Err(Error::UnsupportedFlags);
    }
    let ap = match p.aperture {
        Aperture::Video => 0,
        Aperture::Peer(_) => 1,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNonCoherent => 3,
    };
    let a = p.address >> 12;
    let peer = match p.aperture {
        Aperture::Peer(n) => u64::from(n),
        _ => 0,
    };
    let ro = p.protection == Protection::ReadOnly;
    let bits = match arch.capability().format {
        1 => {
            1 | ((ro as u64) << 2)
                | ((a & mask(if ap == 2 { 28 } else { 25 })) << 4)
                | (peer << 29)
                | ((!p.cached as u64) << 32)
                | (ap << 33)
                | ((ro as u64) << 63)
        }
        2 => {
            let address = if ap >= 2 {
                a << 8
            } else {
                ((a & mask(25)) << 8) | ((a >> 25) << 36) | (peer << 33)
            };
            let kind = if matches!(arch, Architecture::Turing | Architecture::Ampere) {
                6u64 << 56
            } else {
                0
            };
            1 | (ap << 1)
                | ((!p.cached as u64) << 3)
                | ((ro as u64) << 6)
                | (((p.protection != Protection::ReadWriteAtomic) as u64) << 7)
                | address
                | kind
        }
        _ => {
            let pcf = match p.protection {
                Protection::ReadOnly => 12,
                Protection::ReadWrite => 8,
                Protection::ReadWriteAtomic => 0,
            } | (!p.cached as u64)
                | ((p.access_counters_disabled as u64) << 4);
            1 | (ap << 1) | (pcf << 3) | (6 << 8) | p.address | (peer << 61)
        }
    };
    Ok(bits)
}

pub fn decode_pte(arch: Architecture, bits: u64, page: u64) -> Result<Pte, Error> {
    if bits & 1 == 0 {
        return Err(Error::NotMapped);
    }
    let f = arch.capability().format;
    let ap = if f == 1 {
        (bits >> 33) & 3
    } else {
        (bits >> 1) & 3
    };
    let peer = if f == 1 {
        (bits >> 29) & 7
    } else if f == 2 {
        (bits >> 33) & 7
    } else {
        (bits >> 61) & 7
    };
    let aperture = match ap {
        0 => Aperture::Video,
        1 => Aperture::Peer(peer as u8),
        2 => Aperture::SystemCoherent,
        _ => Aperture::SystemNonCoherent,
    };
    let address = if f == 1 {
        ((bits >> 4) & mask(if ap == 2 { 28 } else { 25 })) << 12
    } else if f == 2 {
        if ap >= 2 {
            ((bits >> 8) & mask(46)) << 12
        } else {
            (((bits >> 8) & mask(25)) | (((bits >> 36) & mask(18)) << 25)) << 12
        }
    } else {
        bits & if ap == 0 {
            0xff_ffff_f000
        } else {
            0x000f_ffff_ffff_f000
        }
    };
    let (protection, cached, access_counters_disabled) = if f == 1 {
        (
            if bits & 4 != 0 {
                Protection::ReadOnly
            } else {
                Protection::ReadWriteAtomic
            },
            bits & (1 << 32) == 0,
            false,
        )
    } else if f == 2 {
        (
            if bits & 64 != 0 {
                Protection::ReadOnly
            } else if bits & 128 != 0 {
                Protection::ReadWrite
            } else {
                Protection::ReadWriteAtomic
            },
            bits & 8 == 0,
            false,
        )
    } else {
        let pcf = (bits >> 3) & 31;
        let prot = match pcf & 14 {
            12 => Protection::ReadOnly,
            8 => Protection::ReadWrite,
            0 => Protection::ReadWriteAtomic,
            _ => return Err(Error::InvalidEntry),
        };
        (prot, pcf & 1 == 0, pcf & 16 != 0)
    };
    let p = Pte {
        address,
        aperture,
        protection,
        cached,
        access_counters_disabled,
    };
    if encode_pte(arch, p, page)? != bits {
        return Err(Error::InvalidEntry);
    }
    Ok(p)
}

/// Encodes a GMMU Ver3 (Hopper/Blackwell) 4 KiB leaf PTE with explicit 4-bit `kind`
/// (`0x0 = NV_MMU_PTE_KIND_PITCH`, `0x6 = NV_MMU_PTE_KIND_GENERIC_MEMORY`).
pub fn encode_pte_v3_with_kind(p: Pte, kind: u8) -> Result<u64, Error> {
    let base = encode_pte(Architecture::Blackwell, p, K4)?;
    Ok((base & !(0xfu64 << 8)) | ((u64::from(kind) & 0xf) << 8))
}

/// Invalid GMMU Ver3 PDE sentinel (`IS_PTE=0, APERTURE=0, PCF=2 INVALID_ATS_NOT_ALLOWED`).
pub const V3_PDE_INVALID: u64 = 0x10;

/// Encodes a GMMU Ver3 single Page Directory Entry (`PDE4`/`PDE3`/`PDE2`/`PDE1`, 8 B)
/// pointing to 4 KiB-aligned `child_pa`.
///
/// Verified against `open-gpu-kernel-modules` `621.73.03` `gh100/dev_mmu.h`:
/// - bit `0`: `IS_PTE = 0`
/// - bits `2:1`: `APERTURE` (`1=VID, 2=SYS_COH, 3=SYS_NCOH`)
/// - bits `5:3`: `PCF` (`2=CACHED_NO_ATS, 3=UNCACHED_NO_ATS`)
/// - bits `51:12`: `ADDRESS` (4 KiB-aligned PA)
pub fn encode_pde_v3(child_pa: u64, aperture: Aperture, volatile: bool) -> Result<u64, Error> {
    if child_pa & 0xfff != 0 {
        return Err(Error::Alignment);
    }
    let ap = match aperture {
        Aperture::Video => 1u64,
        Aperture::SystemCoherent => 2u64,
        Aperture::SystemNonCoherent => 3u64,
        Aperture::Peer(_) => return Err(Error::InvalidAperture),
    };
    let pcf = if volatile { 3u64 } else { 2u64 }; // ATS_NOT_ALLOWED
    Ok((ap << 1) | (pcf << 3) | (child_pa & 0x000f_ffff_ffff_f000))
}

/// Encodes a GMMU Ver3 16-byte dual `PDE0` (`[lo = BIG 64K, hi = SMALL 4K]`).
/// Passing `None` for either half emits `V3_PDE_INVALID` (`0x10`).
pub fn encode_dual_pde0_v3(
    big: Option<(u64, Aperture, bool)>,
    small: Option<(u64, Aperture, bool)>,
) -> Result<[u64; 2], Error> {
    let lo = match big {
        Some((pa, ap, vol)) => {
            if pa & 0xff != 0 {
                return Err(Error::Alignment);
            }
            let ap_bits = match ap {
                Aperture::Video => 1u64,
                Aperture::SystemCoherent => 2u64,
                Aperture::SystemNonCoherent => 3u64,
                Aperture::Peer(_) => return Err(Error::InvalidAperture),
            };
            let pcf = if vol { 3u64 } else { 2u64 };
            (ap_bits << 1) | (pcf << 3) | (pa & 0x000f_ffff_ffff_ff00)
        }
        None => V3_PDE_INVALID,
    };
    let hi = match small {
        Some((pa, ap, vol)) => encode_pde_v3(pa, ap, vol)?,
        None => V3_PDE_INVALID,
    };
    Ok([lo, hi])
}

/// Computes the 5-level Blackwell/Hopper (`Ver3`, 57-bit VA) page-table indices
/// `(pd4, pd3, pd2, pd1, pd0, pte_4k)` for `gpu_va`.
pub const fn v3_va_indices(gpu_va: u64) -> [u16; 6] {
    [
        ((gpu_va >> 56) & 0x1) as u16,   // PD4 (57-bit top bit)
        ((gpu_va >> 47) & 0x1ff) as u16, // PD3
        ((gpu_va >> 38) & 0x1ff) as u16, // PD2
        ((gpu_va >> 29) & 0x1ff) as u16, // PD1
        ((gpu_va >> 21) & 0xff) as u16,  // PD0 (2 MiB cover)
        ((gpu_va >> 12) & 0x1ff) as u16, // PTE (4 KiB leaf)
    ]
}

/// Issues a BAR0 GPU MMU TLB invalidation for a specific PDB (`pdb_pa == 0` invalidates all PDBs).
pub fn invalidate_tlb(mmio: &mut impl MmioAccess, pdb_pa: u64, aperture: Aperture) {
    if pdb_pa != 0 {
        let ap_bit = match aperture {
            Aperture::Video => 0u32,
            _ => 1u32 << 1,
        };
        let pdb_word = (((pdb_pa >> 12) as u32) << 4) | ap_bit;
        mmio.write32(NV_PFB_PRI_MMU_INVALIDATE_PDB, pdb_word);
        mmio.write32(
            NV_PFB_PRI_MMU_INVALIDATE,
            MMU_INVALIDATE_TRIGGER | MMU_INVALIDATE_ALL_VA,
        );
    } else {
        mmio.write32(
            NV_PFB_PRI_MMU_INVALIDATE,
            MMU_INVALIDATE_TRIGGER | MMU_INVALIDATE_ALL_VA | MMU_INVALIDATE_ALL_PDB,
        );
    }
}

/// Per-process `#![no_std]` GPU Virtual Address Space tracker (`VaSpace`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaSpace {
    pub in_use: bool,
    pub process_handle: u32,
    pub arch: Architecture,
    pub root_pdb_pa: u64,
    pub root_aperture: Aperture,
    pub next_va: u64,
    pub mapped_pages: u64,
    pub tlb_generation: u32,
}

/// WDK GetRootPageTableSize, 621.01 1419A03BF-3DB. The byte conversion
/// is 32-bit, but the subsequent page round-up can produce 4 GiB on x64.
/// The rounded count is part of the result, even for a partial first page.
#[must_use]
pub fn root_table_bytes(number_of_pte: &mut u32) -> usize {
    let raw_bytes = number_of_pte.wrapping_mul(8);
    let bytes = u64::from(raw_bytes).next_multiple_of(4096);
    *number_of_pte = (bytes / 8) as u32;
    bytes as usize
}

impl VaSpace {
    pub const fn empty() -> Self {
        Self {
            in_use: false,
            process_handle: 0,
            arch: Architecture::Blackwell,
            root_pdb_pa: 0,
            root_aperture: Aperture::SystemCoherent,
            next_va: 0x0000_0001_0000_0000,
            mapped_pages: 0,
            tlb_generation: 0,
        }
    }

    /// Internal architecture-specific PDB storage, independent of the WDK entry-count query.
    pub const fn root_page_table_size(&self) -> u32 {
        match self.arch.capability().format {
            1 => 0x1000,
            2 => 0x1000,
            _ => 0x2000, // Ver3 57-bit root PDB (8 KiB)
        }
    }

    pub fn set_root_page_table(&mut self, pdb_pa: u64, aperture: Aperture) -> Result<(), Error> {
        if pdb_pa & 0xfff != 0 {
            return Err(Error::Alignment);
        }
        self.root_pdb_pa = pdb_pa;
        self.root_aperture = aperture;
        self.tlb_generation = self.tlb_generation.wrapping_add(1);
        Ok(())
    }

    /// Allocates a page-aligned GPU VA range and writes encoded PTEs into `pte_out` if provided.
    pub fn map_range(
        &mut self,
        phys_base: u64,
        num_pages: usize,
        page_size: u64,
        aperture: Aperture,
        pte_out: Option<&mut [u64]>,
    ) -> Result<u64, Error> {
        if num_pages == 0 || !page_size.is_power_of_two() {
            return Err(Error::InvalidRange);
        }
        let align = page_size.max(K4);
        let va = (self.next_va + align - 1) & !(align - 1);
        let span = (num_pages as u64)
            .checked_mul(page_size)
            .ok_or(Error::Overflow)?;
        if let Some(out) = pte_out {
            if out.len() < num_pages {
                return Err(Error::BufferTooSmall);
            }
            for (i, slot) in out.iter_mut().take(num_pages).enumerate() {
                let pa = phys_base
                    .checked_add((i as u64) * page_size)
                    .ok_or(Error::Overflow)?;
                *slot = encode_pte(
                    self.arch,
                    Pte {
                        address: pa,
                        aperture,
                        protection: Protection::ReadWriteAtomic,
                        cached: true,
                        access_counters_disabled: false,
                    },
                    page_size,
                )?;
            }
        }
        self.next_va = va.checked_add(span).ok_or(Error::Overflow)?;
        self.mapped_pages = self.mapped_pages.saturating_add(num_pages as u64);
        self.tlb_generation = self.tlb_generation.wrapping_add(1);
        Ok(va)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wddm_root_bytes_round_after_the_narrow_conversion() {
        for (input, bytes, entries) in [
            (0, 0, 0),
            (1, 4096, 512),
            (512, 4096, 512),
            (513, 8192, 1024),
            (0x1fff_fe01, 0x1_0000_0000, 0x2000_0000),
            (0x2000_0000, 0, 0),
            (u32::MAX, 0x1_0000_0000, 0x2000_0000),
        ] {
            let mut count = input;
            assert_eq!(root_table_bytes(&mut count), bytes);
            assert_eq!(count, entries);
        }
    }

    #[test]
    fn gmmu_v1_v2_v3_pte_roundtrip_and_v3_vaspace_map() {
        for (arch, page) in [
            (Architecture::Maxwell, K4),
            (Architecture::Pascal, K64),
            (Architecture::Volta, M2),
            (Architecture::Blackwell, K4),
            (Architecture::Blackwell, M2),
        ] {
            let pte = Pte {
                address: 0x2000_0000,
                aperture: Aperture::Video,
                protection: Protection::ReadWriteAtomic,
                cached: true,
                access_counters_disabled: false,
            };
            let bits = encode_pte(arch, pte, page).unwrap();
            assert_eq!(decode_pte(arch, bits, page).unwrap(), pte);
        }

        let mut vas = VaSpace::empty();
        vas.in_use = true;
        vas.set_root_page_table(0x0010_0000, Aperture::SystemCoherent)
            .unwrap();
        assert_eq!(vas.root_page_table_size(), 0x2000);
        let mut ptes = [0u64; 4];
        let va = vas
            .map_range(0x0040_0000, 4, K4, Aperture::Video, Some(&mut ptes))
            .unwrap();
        assert_eq!(va, 0x0000_0001_0000_0000);
        assert_eq!(vas.mapped_pages, 4);
        for (i, &w) in ptes.iter().enumerate() {
            let decoded = decode_pte(Architecture::Blackwell, w, K4).unwrap();
            assert_eq!(decoded.address, 0x0040_0000 + (i as u64) * K4);
        }
        let idx = v3_va_indices(va);
        assert_eq!(idx[3], 8); // (1u64 << 32) >> 29 == 8
        let _ = encode_pde_v3(0x0020_0000, Aperture::Video, false).unwrap();
    }
}
