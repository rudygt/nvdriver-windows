//! Boards selected by exact PCI device ID, for products that share a chip.
//!
//! The GTX 1080 and Tesla P4 are both GP104, so `BOOT_42` cannot tell them apart.
//! Only boards with a stock capture belong here. Every other board, and an adapter
//! started without a PCI header, keeps its `chip_specs` family row.

use crate::gpu::{chip_arch::ArchFamily, ProbedIdentity};

#[derive(Debug)]
pub(super) struct Board {
    /// NUL-terminated, as are the wire strings.
    pub name: &'static [u8],
    pub short_name: &'static [u8],
    pub device: u16,
    pub vram_mib: u32,
    /// `cuDeviceTotalMem_v2`.
    pub cuda_bytes: u64,
    pub bar1_mib: u32,
    pub bus_width_bits: u32,
    pub sm_count: u32,
    /// `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2`, in stock order.
    pub classes: &'static [u32],
}

/// `[O]` ASUS GTX 1080 (`10de:1b80`, `1043:85aa`), stock 560.94, 2026-12-23.
/// RM values from `live-wire-probe --capture-identity`, the rest from NVML and CUDA.
static GTX_1080: Board = Board {
    name: b"NVIDIA GeForce GTX 1080\0",
    short_name: b"GP104-A\0",
    device: 0x1b80,
    vram_mib: 8 * 1024,
    cuda_bytes: 8_589_803_520,
    bar1_mib: 256,
    bus_width_bits: 256,
    sm_count: 20,
    classes: &[
        0x9067, 0x902d, 0x90f1, 0x844c, 0x9072, 0x90ec, 0x907f, 0x90e1, 0x90e7, 0x90e6, 0x9074,
        0x9096, 0xa0e1, 0xa0e0, 0xc0e1, 0xc076, 0x85b6, 0xa06c, 0xa080, 0xa140, 0xb069, 0xb6b9,
        0x0060, 0x0040, 0x0070, 0x0073, 0x007d, 0x5080, 0x50a0, 0x503b, 0x503c, 0x917a, 0x917b,
        0x917e, 0x927c, 0x9571, 0x95a1, 0x9870, 0x987d, 0xa081, 0xa082, 0xa084, 0xc2b0, 0xc2b7,
        0xc197, 0xc06f, 0xc1c0, 0xc0b5, 0xc1b5, 0xc572, 0x00de,
    ],
};

/// The captured board, if both the chip and the PCI device ID match.
pub(super) fn measured(identity: Option<ProbedIdentity>) -> Option<&'static Board> {
    let id = identity?;
    let gp104 = id.arch_family == ArchFamily::Pascal && id.boot_id.implementation == 4;
    (gp104 && id.pci.device == GTX_1080.device).then_some(&GTX_1080)
}

/// NUL-terminated product name for the adapter information replies.
pub fn product_name(identity: Option<ProbedIdentity>) -> &'static [u8] {
    if let Some(board) = measured(identity) {
        return board.name;
    }
    match identity.map(|id| id.arch_family) {
        Some(ArchFamily::Volta) => b"NVIDIA Tesla V100-SXM2-32GB\0",
        Some(ArchFamily::Hopper) => b"NVIDIA H100\0",
        Some(ArchFamily::Ada) => b"NVIDIA GeForce RTX 4090\0",
        _ => b"NVIDIA GeForce RTX 5090\0",
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::{chip_arch, GpuAdapter, MmioAccess};
    use crate::rmapi::{controls, fill_umdriver_private, NvStatus};
    use controls::cmd;
    use nv_win_abi::wddm::{
        PciResourceBar, UMDRIVERPRIVATE_COMPACT_SIZE, UMDRIVERPRIVATE_SIZE_621,
    };

    struct Boot42(u32);
    impl MmioAccess for Boot42 {
        fn read32(&self, offset: u32) -> u32 {
            if offset == chip_arch::NV_PMC_BOOT_42 {
                self.0
            } else {
                0
            }
        }
        fn write32(&mut self, _: u32, _: u32) {}
    }

    /// The identity StartDevice would derive for this chip and PCI header.
    fn start(chip: u32, board: Option<(u16, u32)>) -> Option<ProbedIdentity> {
        let header = board.map(|(device, subsystem)| {
            let mut h = [0u8; 256];
            h[..2].copy_from_slice(&0x10deu16.to_le_bytes());
            h[2..4].copy_from_slice(&device.to_le_bytes());
            h[8] = 0xa1;
            h[0x2c..0x30].copy_from_slice(&subsystem.to_le_bytes());
            h
        });
        let bar0 = PciResourceBar {
            size: 16 << 20,
            ..Default::default()
        };
        let none = PciResourceBar::default();
        let mmio = Boot42((chip << 20) | (0xa << 16) | (1 << 12));
        let started =
            GpuAdapter::new_added().start_with_pci(bar0, none, none, &mmio, header.as_ref());
        Some(started.unwrap())
    }

    fn control<const N: usize>(id: Option<ProbedIdentity>, command: u32) -> [u8; N] {
        let mut params = [0u8; N];
        let status = controls::dispatch_rm_control(id, command, &mut params);
        assert_eq!(status, NvStatus::OK, "{command:#x}");
        params
    }

    fn private(id: Option<ProbedIdentity>, size: usize) -> std::vec::Vec<u8> {
        let mut out = std::vec![0u8; size];
        out[..4].copy_from_slice(&nv_win_abi::wddm::NVL_ESC_SIGNATURE.to_le_bytes());
        fill_umdriver_private(id, 1, 0x800, &mut out).unwrap();
        out
    }

    fn word(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    const STRIX: (u16, u32) = (0x1b80, 0x85aa_1043);

    #[test]
    fn gtx_1080_controls_match_the_stock_capture() {
        let id = start(0x134, Some(STRIX));
        let name: [u8; 68] = control(id, cmd::NV2080_CTRL_CMD_GPU_GET_NAME_STRING);
        assert!(name[4..].starts_with(b"NVIDIA GeForce GTX 1080\0"));
        let short: [u8; 64] = control(id, cmd::NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING);
        assert!(short.starts_with(b"GP104-A\0"));
        let pci: [u8; 16] = control(id, cmd::NV2080_CTRL_CMD_BUS_GET_PCI_INFO);
        assert_eq!(
            [0, 4, 8, 12].map(|o| word(&pci, o)),
            [0x1b80_10de, 0x85aa_1043, 0xa1, 0x1b80]
        );
        let bars: [u8; 200] = control(id, cmd::NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO);
        assert_eq!([0x0c, 0x24, 0x3c].map(|o| word(&bars, o)), [16, 256, 32]);
        let classes: [u8; 804] = control(id, cmd::NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2);
        assert_eq!(word(&classes, 0), 51);
        assert_eq!(word(&classes, 4 + 46 * 4), 0xc1c0); // PASCAL_COMPUTE_B
        assert_eq!(word(&classes, 4 + 50 * 4), 0x00de);
    }

    #[test]
    fn gtx_1080_private_data_matches_the_stock_capture() {
        let id = start(0x134, Some(STRIX));
        let full = private(id, UMDRIVERPRIVATE_SIZE_621);
        let has = |value: u32| full.windows(4).any(|w| w == value.to_le_bytes());
        assert!(has(0x1b80_10de) && has(0x85aa_1043));
        assert!(!has(0x2b85_10de) && !has(0x1761_19da));
        assert_eq!(word(&full, 0x11ab + 7 * 8 + 4), 8 * 1024 * 1024); // RAM_SIZE, KiB
        assert_eq!(word(&full, 0x11ab + 0x0b * 8 + 4), 256); // BUS_WIDTH
        let total = u64::from_le_bytes(full[0xb968..0xb970].try_into().unwrap());
        assert_eq!(total, 8_589_803_520);
        assert_eq!(word(&full, 0xb998), 51);
        let name: std::vec::Vec<u8> = full[0xccf8..].iter().step_by(2).copied().collect();
        assert!(name.starts_with(b"NVIDIA GeForce GTX 1080\0"));
        assert!(full[0xcd78..].starts_with(b"GP104-A\0"));

        let compact = private(id, UMDRIVERPRIVATE_COMPACT_SIZE);
        assert_eq!(word(&compact, 0x34), 0x1b80);
        assert_eq!(word(&compact, 0xe9), 51);
    }

    #[test]
    fn the_board_vendor_comes_from_the_header() {
        let founders = start(0x134, Some((0x1b80, 0x119e_10de)));
        let pci: [u8; 16] = control(founders, cmd::NV2080_CTRL_CMD_BUS_GET_PCI_INFO);
        assert_eq!(word(&pci, 4), 0x119e_10de);
    }

    #[test]
    fn other_boards_are_not_selected() {
        for (chip, board) in [
            (0x134, None),                        // GP104 without a header
            (0x134, Some((0x1bb3, 0x11d8_10de))), // Tesla P4
            (0x134, Some((0x1b81, 0x119d_10de))), // GTX 1070
            (0x132, Some(STRIX)),                 // wrong chip for the device ID
        ] {
            assert!(
                measured(start(chip, board)).is_none(),
                "{chip:#x} {board:?}"
            );
        }
        assert!(measured(None).is_none());
        let p4 = start(0x134, Some((0x1bb3, 0x11d8_10de)));
        let name: [u8; 68] = control(p4, cmd::NV2080_CTRL_CMD_GPU_GET_NAME_STRING);
        assert!(name[4..].starts_with(b"NVIDIA Tesla P4\0"));
    }
}
