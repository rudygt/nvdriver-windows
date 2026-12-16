//! Instance-block page-directory-base (PDB) words (`NV_RAMIN_PAGE_DIR_BASE`, offsets 512/516).
//!
//! Copied unchanged from nvdriver (Linux) c47cf337 `src/nvidia/src/mmu/ramin.rs:1-114`
//! (`encode_pdb`, `PdbWords::apply_unpublished`). The base target is the GP100 (Pascal) format
//! that the GP102 instance blocks use; the GV100 subcontext targets come along because the
//! function encodes both. The GV100 ATS helpers of that file are not ported.
//! Linux outputs: `pascal_v2_vectors.rs` `RAMIN_PDB` (`[V]`).
#![forbid(unsafe_code)]

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Alignment,
    Subcontext,
    MissingBaseRoot,
    MissingBaseVaspace,
    BufferTooSmall,
    Pasid,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Video,
    SystemCoherent,
    SystemNoncoherent,
}
impl Aperture {
    const fn bits(self) -> u32 {
        match self {
            Self::Video => 0,
            Self::SystemCoherent => 2,
            Self::SystemNoncoherent => 3,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootDescriptor {
    pub dma_address: u64,
    pub aperture: Aperture,
    pub volatile: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Base,
    Subcontext(u8),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseFeatures {
    pub version2: bool,
    pub big_page_64k: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    pub offset: u32,
    pub value: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdbWords {
    pub high: Word,
    pub low: Word,
}
/// _GV100 delegates the base case to _GP100, including base format/page-size
/// flags. Subcontexts always force version2 and 64K. NULL is allowed only for
/// subcontext teardown, where both words become TARGET_INVALID (1).
pub fn encode_pdb(
    root: Option<RootDescriptor>,
    target: Target,
    replayable: bool,
    base: BaseFeatures,
) -> Result<PdbWords, Error> {
    let (low_offset, high_offset, version2, big64) = match target {
        Target::Base => (512, 516, base.version2, base.big_page_64k),
        Target::Subcontext(id) if id < 64 => (
            672 + u32::from(id) * 16,
            676 + u32::from(id) * 16,
            true,
            true,
        ),
        _ => return Err(Error::Subcontext),
    };
    let (low, high) = if let Some(root) = root {
        if root.dma_address & 4095 != 0 {
            return Err(Error::Alignment);
        }
        let low = (root.dma_address as u32 & 0xfffff000)
            | root.aperture.bits()
            | (u32::from(root.volatile) * 4)
            | if replayable { 0x30 } else { 0 }
            | (u32::from(version2) * 0x400)
            | (u32::from(big64) * 0x800);
        (low, (root.dma_address >> 32) as u32)
    } else if target == Target::Base {
        return Err(Error::MissingBaseRoot);
    } else {
        (1, 1)
    };
    Ok(PdbWords {
        high: Word {
            offset: high_offset,
            value: high,
        },
        low: Word {
            offset: low_offset,
            value: low,
        },
    })
}
impl PdbWords {
    /// Preserve the original kgmmuInstBlkInit write order: high then low. Does
    /// not synchronize a scheduled channel, publish DMA, invalidate TLB or flush.
    pub fn apply_unpublished(self, bytes: &mut [u8]) -> Result<(), Error> {
        let hi = self.high.offset as usize;
        let lo = self.low.offset as usize;
        if hi.checked_add(4).is_none_or(|end| end > bytes.len())
            || lo.checked_add(4).is_none_or(|end| end > bytes.len())
        {
            return Err(Error::BufferTooSmall);
        }
        bytes[hi..hi + 4].copy_from_slice(&self.high.value.to_le_bytes());
        bytes[lo..lo + 4].copy_from_slice(&self.low.value.to_le_bytes());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmu::pascal_v2_vectors::RAMIN_PDB;

    #[test]
    fn base_pdb_matches_linux() {
        assert_eq!(RAMIN_PDB.len(), 64);
        for &(dma_address, aperture, volatile, replayable, version2, big_page_64k, expected) in
            RAMIN_PDB
        {
            let aperture = match aperture {
                0 => Aperture::Video,
                2 => Aperture::SystemCoherent,
                _ => Aperture::SystemNoncoherent,
            };
            let words = encode_pdb(
                Some(RootDescriptor {
                    dma_address,
                    aperture,
                    volatile,
                }),
                Target::Base,
                replayable,
                BaseFeatures {
                    version2,
                    big_page_64k,
                },
            );
            assert_eq!(
                words.ok().map(|w| (w.low.value, w.high.value)),
                expected,
                "{dma_address:#x}"
            );
            if let Ok(w) = words {
                assert_eq!((w.low.offset, w.high.offset), (512, 516));
                let mut block = [0u8; 0x220];
                w.apply_unpublished(&mut block).unwrap();
                assert_eq!(block[512..516], w.low.value.to_le_bytes());
                assert_eq!(block[516..520], w.high.value.to_le_bytes());
                assert_eq!(
                    w.apply_unpublished(&mut [0u8; 516]),
                    Err(Error::BufferTooSmall)
                );
            }
        }
    }

    #[test]
    fn base_target_needs_a_root() {
        let features = BaseFeatures {
            version2: true,
            big_page_64k: true,
        };
        assert_eq!(
            encode_pdb(None, Target::Base, false, features),
            Err(Error::MissingBaseRoot)
        );
        assert_eq!(
            encode_pdb(None, Target::Subcontext(64), false, features),
            Err(Error::Subcontext)
        );
    }
}
