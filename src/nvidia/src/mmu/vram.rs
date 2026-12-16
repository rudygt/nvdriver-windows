//! Pascal VRAM size and the signed-runtime top-of-VRAM layout.
//!
//! Linux: nv-rs-core `src/nvidia/src/mmu/vram.rs` at c47cf337 (`usable_bytes` :36,
//! `read_usable_bytes` :51, the Pascal arm of `read_vram_bytes_for_family` :194-247,
//! `legacy_vram_window` :370, `PASCAL_SIGNED_*` and `pascal_signed_vram_window` :395-451).
//! The functions are copied unchanged; `vram_vectors.rs` holds their Linux outputs.
//!
//! On the `[H]` Linux GTX 1080 Ti runs the layout for an 11 GiB card is:
//! - `[top - 24 MiB, top)`: firmware and scratch (ACR WPR shadow and protected regions, PMU
//!   instance and surface, GR scratch and golden context). Starts at
//!   [`pascal_signed_shadow_base`].
//! - `[top - 96 MiB, top - 24 MiB)`: the 72 MiB runtime engine allocator, growing down.
//! - `[0, top - 96 MiB)`: client heap (`HEAP_SIZE` 11,436,032 KiB on Linux).
//!
//! `0x100ce0` is the addressable size programmed by VBIOS POST. It does not prove the memory is
//! trained, and it reads 0 or a PRI error on a cold card, which [`read_vram_bytes_pascal`]
//! rejects. The runtime allocator itself (Linux `Heap`) is not ported here.
#![forbid(unsafe_code)]

/// Register read by the local-memory-size HAL (`NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`).
pub const LOCAL_MEMORY_RANGE: u32 = 0x0010_0ce0;

/// Decodes [`LOCAL_MEMORY_RANGE`]: magnitude `[9:4]` shifted by scale `[3:0]` + 20; with ECC
/// (bit 30) one sixteenth of the range is not usable. Zero stays zero.
pub fn usable_bytes(raw: u32) -> u64 {
    let bytes = u64::from((raw >> 4) & 0x3f) << ((raw & 15) + 20);
    if raw & (1 << 30) != 0 {
        bytes / 16 * 15
    } else {
        bytes
    }
}

/// One read of [`LOCAL_MEMORY_RANGE`] through the caller's reader, decoded. The reader's error
/// is returned unchanged.
pub fn read_usable_bytes<E>(read: impl FnOnce(u32) -> Result<u32, E>) -> Result<u64, E> {
    read(LOCAL_MEMORY_RANGE).map(usable_bytes)
}

/// Sizes outside 64 MiB..=4 TiB are treated as unreadable.
const VRAM_BYTES_PLAUSIBLE: core::ops::RangeInclusive<u64> = 0x0400_0000..=(1u64 << 42);

/// Pascal (and Volta/Turing) VRAM size: [`LOCAL_MEMORY_RANGE`] decoded, or `None` when the
/// register reads 0, all ones or a `0xbad.....` PRI error, or decodes outside 64 MiB..=4 TiB.
/// This is the `Pascal | Volta | Turing` arm of Linux `read_vram_bytes_for_family`.
pub fn read_vram_bytes_pascal(mut read32: impl FnMut(u32) -> Option<u32>) -> Option<u64> {
    let valid = |v: u32| v != 0 && v != 0xffff_ffff && (v >> 20) != 0xbad;
    let bytes = usable_bytes(read32(LOCAL_MEMORY_RANGE).filter(|&v| valid(v))?);
    if VRAM_BYTES_PLAUSIBLE.contains(&bytes) {
        Some(bytes)
    } else {
        None
    }
}

/// Total top-of-VRAM reservation for signed-runtime Pascal (`GP102`/`GP104`/`GP106`/`GP107`)
/// with at least 768 MiB: 24 MiB firmware and scratch plus the 72 MiB engine allocator.
pub const PASCAL_SIGNED_RESERVE_BYTES: u64 = 96 * 1024 * 1024;

/// Distance below the top of VRAM where signed-runtime Pascal places the ACR WPR shadow base
/// (24 MiB, 256 KiB aligned for the ACR load patching).
pub const PASCAL_SIGNED_SHADOW_FROM_TOP: u64 = 24 * 1024 * 1024;

/// The 256 KiB-aligned ACR WPR shadow base for signed-runtime Pascal, or `None` for 512 MiB
/// and less (the Linux GP102 path refuses such cards).
#[inline]
pub const fn pascal_signed_shadow_base(fb_bytes: u64) -> Option<u64> {
    if fb_bytes <= 512 * 1024 * 1024 {
        return None;
    }
    match fb_bytes.checked_sub(PASCAL_SIGNED_SHADOW_FROM_TOP) {
        Some(base) => Some(base & !0x3_ffff),
        None => None,
    }
}

/// `(vram_cursor, vram_floor, video_last)` for signed-runtime Pascal:
/// - `vram_cursor`: top of the engine allocator = bottom of the 24 MiB firmware area;
/// - `vram_floor`: bottom of the engine allocator (`top - 96 MiB`);
/// - `video_last`: last byte of the client heap (`vram_floor - 1`).
///
/// `vram_bytes == 0` is an unprobed 16 GiB fallback; at least 512 MiB reserves
/// `min(total / 8, 96 MiB)`; below 512 MiB the window scales as [`legacy_vram_window`].
#[inline]
pub const fn pascal_signed_vram_window(vram_bytes: u64) -> (u64, u64, u64) {
    if vram_bytes == 0 {
        let top = 16 * 1024 * 1024 * 1024u64;
        let floor = top - PASCAL_SIGNED_RESERVE_BYTES;
        let cursor = top - PASCAL_SIGNED_SHADOW_FROM_TOP;
        return (cursor, floor, floor - 1);
    }
    if vram_bytes >= 512 * 1024 * 1024 {
        let reserved = if vram_bytes / 8 < PASCAL_SIGNED_RESERVE_BYTES {
            (vram_bytes / 8) & !0xfff
        } else {
            PASCAL_SIGNED_RESERVE_BYTES
        };
        let floor = vram_bytes.saturating_sub(reserved);
        let cursor = vram_bytes.saturating_sub(PASCAL_SIGNED_SHADOW_FROM_TOP) & !0x3_ffff;
        return (cursor, floor, floor.saturating_sub(1));
    }
    legacy_vram_window(vram_bytes)
}

/// `(vram_cursor, vram_floor, video_last)` for Maxwell and unsigned-runtime pre-GSP Pascal
/// (`GP100`, `GP108`); [`pascal_signed_vram_window`] uses it below 512 MiB.
#[inline]
pub const fn legacy_vram_window(vram_bytes: u64) -> (u64, u64, u64) {
    if vram_bytes == 0 {
        let top = 16 * 1024 * 1024 * 1024u64;
        let floor = top - 512 * 1024 * 1024;
        let cursor = top - 48 * 1024 * 1024;
        return (cursor, floor, floor - 1);
    }
    if vram_bytes >= 512 * 1024 * 1024 {
        let reserved = if vram_bytes / 8 < 512 * 1024 * 1024 {
            (vram_bytes / 8) & !0xfff
        } else {
            512 * 1024 * 1024
        };
        let floor = vram_bytes.saturating_sub(reserved);
        let cursor = vram_bytes.saturating_sub(48 * 1024 * 1024);
        return (cursor, floor, floor.saturating_sub(1));
    }
    let top = vram_bytes & !0xfff;
    let reserved = (top / 8) & !0xfff;
    let floor = top.saturating_sub(reserved);
    let top_guard = (reserved / 4) & !0xfff;
    let cursor = top.saturating_sub(top_guard);
    (cursor, floor, floor.saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmu::vram_vectors::{LOCAL_MEMORY_RANGE as RAW, WINDOWS};

    const MIB: u64 = 1 << 20;

    #[test]
    fn local_memory_range_matches_linux() {
        assert!(RAW.len() > 50);
        for &(raw, usable, pascal) in RAW {
            assert_eq!(usable_bytes(raw), usable, "usable_bytes({raw:#x})");
            assert_eq!(read_usable_bytes(|_| Ok::<_, ()>(raw)), Ok(usable));
            let read = read_vram_bytes_pascal(|reg| (reg == LOCAL_MEMORY_RANGE).then_some(raw));
            assert_eq!(read, pascal, "read_vram_bytes_pascal({raw:#x})");
        }
    }

    #[test]
    fn windows_match_linux() {
        for &(bytes, signed, legacy, shadow) in WINDOWS {
            assert_eq!(
                pascal_signed_vram_window(bytes),
                signed,
                "signed {bytes:#x}"
            );
            assert_eq!(legacy_vram_window(bytes), legacy, "legacy {bytes:#x}");
            assert_eq!(
                pascal_signed_shadow_base(bytes),
                shadow,
                "shadow {bytes:#x}"
            );
        }
    }

    #[test]
    fn gtx_1080_ti_11_gib_layout() {
        // 0x100ce0 = 0xba: magnitude 11, scale 10 -> 11 << 30 (the PR-1 synthetic warm fixture).
        let top = read_vram_bytes_pascal(|_| Some(0xba)).unwrap();
        assert_eq!(top, 11 * 1024 * MIB);
        let (cursor, floor, video_last) = pascal_signed_vram_window(top);
        assert_eq!(top - floor, 96 * MIB);
        assert_eq!(top - cursor, 24 * MIB);
        assert_eq!(cursor - floor, 72 * MIB);
        assert_eq!(video_last, floor - 1);
        // Linux HEAP_SIZE on the 11 GiB GP102: 11,436,032 KiB.
        assert_eq!((video_last + 1) / 1024, 11_436_032);
        assert_eq!(pascal_signed_shadow_base(top), Some(cursor));
        assert_eq!(cursor % 0x4_0000, 0);
    }

    #[test]
    fn cold_or_missing_cards_have_no_size() {
        for raw in [0, u32::MAX, 0xbadf_3000, 0xbad0_0100, 0x80] {
            assert_eq!(read_vram_bytes_pascal(|_| Some(raw)), None, "{raw:#x}");
        }
        assert_eq!(read_vram_bytes_pascal(|_| None), None);
        assert_eq!(pascal_signed_shadow_base(512 * MIB), None);
    }

    #[test]
    fn layouts_stay_inside_vram() {
        for &(bytes, ..) in WINDOWS {
            if bytes == 0 {
                continue;
            }
            let (cursor, floor, last) = pascal_signed_vram_window(bytes);
            assert!(
                last < floor && floor <= cursor && cursor <= bytes,
                "{bytes:#x}"
            );
        }
    }
}
