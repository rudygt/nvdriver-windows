//! Per-chip GR context parameters and the size arithmetic of the global context buffers.
//!
//! Linux: `src/nvidia/src/gpu/gp10x_gr_buffers.rs` and the `GOLDEN_BUFFER_BYTES` derivation of
//! `src/nvidia/kernel/gp107_gr.rs` at aaeb3499 (nvdriver, MIT). Values are unchanged; Linux took
//! them from Nouveau v6.8 (`ctxgp107.c`, `ctxgp104.c`, `ctxgp102.c` and the matching `gp10x.c`).
#![forbid(unsafe_code)]

/// Pascal chips the signed GP10x GR path covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chip {
    Gp102,
    Gp104,
    Gp106,
    Gp107,
}

impl Chip {
    /// From the `PMC_BOOT_42` chip id (GP104 is `0x134`). Other chips are refused; Linux
    /// falls back to the GP107 parameters for them.
    pub const fn from_chip_id(chip_id: u32) -> Option<Self> {
        match chip_id {
            0x132 => Some(Self::Gp102),
            0x134 => Some(Self::Gp104),
            0x136 => Some(Self::Gp106),
            0x137 => Some(Self::Gp107),
            _ => None,
        }
    }
}

/// Graphics context parameters (Nouveau `gf100_grctx_func` / `gf100_gr_func`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipGr {
    /// Most GPCs; also the layout stride of the `0x405ba0` table.
    pub gpc_nr: u32,
    /// Most TPCs per GPC; also the stride of the `0x4041c4` mask.
    pub tpc_nr: u32,
    /// Most PPCs (PES units) per GPC.
    pub ppc_nr: u32,
    pub alpha: u32,
    pub alpha_max: u32,
    pub beta: u32,
    pub gfxp: u32,
    pub token_limit: u32,
    /// The chip has the `0x408840` step after the method init (GP102 only).
    pub r408840: bool,
}

pub const GP107_GR: ChipGr = ChipGr {
    gpc_nr: 2,
    tpc_nr: 3,
    ppc_nr: 1,
    alpha: 0x800,
    alpha_max: 0xc00,
    beta: 0x540,
    gfxp: 0xe94,
    token_limit: 0x300,
    r408840: false,
};
/// GP104 and GP106 (Nouveau drives GP106 with the GP104 functions).
pub const GP104_GR: ChipGr = ChipGr {
    gpc_nr: 6,
    tpc_nr: 5,
    ppc_nr: 3,
    alpha: 0x800,
    alpha_max: 0xc00,
    beta: 0x320,
    gfxp: 0xba8,
    token_limit: 0x900,
    r408840: false,
};
pub const GP102_GR: ChipGr = ChipGr {
    r408840: true,
    ..GP104_GR
};

pub const fn chip_gr(chip: Chip) -> ChipGr {
    match chip {
        Chip::Gp102 => GP102_GR,
        Chip::Gp104 | Chip::Gp106 => GP104_GR,
        Chip::Gp107 => GP107_GR,
    }
}

/// Bundle circular buffer.
pub const BUNDLE_BYTES: u32 = 0x3000;
/// Page pool.
pub const PAGEPOOL_BYTES: u32 = 0x2_0000;
const PAGE_BYTES: usize = 0x1000;
const LEAF_BYTES: usize = 0x20_0000;

/// Attribute circular buffer size (Nouveau `gp102_grctx_generate_attrib_cb_size`).
pub const fn attribute_bytes(
    alpha_max: u32,
    gfxp: u32,
    gpcs: u32,
    ppcs: u32,
    tpcs: u32,
    ppc_tpc_max: u32,
) -> u32 {
    let records = alpha_max * tpcs + gpcs * gfxp * ppcs * ppc_tpc_max;
    (records * 32).next_multiple_of(128)
}

/// Bundle buffer, page pool and attribute buffer together, in whole pages.
pub const fn golden_bytes(attributes: u32) -> usize {
    ((BUNDLE_BYTES + PAGEPOOL_BYTES + attributes) as usize).next_multiple_of(PAGE_BYTES)
}

/// Instance block, four directories and one PTE table per 2 MiB leaf of the mapping.
pub const fn instance_bytes(mapped_bytes: usize, virtual_base: u64) -> usize {
    let offset = (virtual_base % LEAF_BYTES as u64) as usize;
    (5 + (offset + mapped_bytes).div_ceil(LEAF_BYTES)) * PAGE_BYTES
}

/// [`golden_bytes`] of the largest topology the reader accepts, reserved before GR runs.
const fn maximum_golden_bytes(chip: ChipGr) -> usize {
    golden_bytes(attribute_bytes(
        chip.alpha_max,
        chip.gfxp,
        chip.gpc_nr,
        chip.ppc_nr,
        chip.gpc_nr * chip.tpc_nr,
        chip.tpc_nr,
    ))
}

/// Reservation for the global context buffers, enough for every [`Chip`].
pub const GOLDEN_BUFFER_BYTES: usize = maximum_golden_bytes(GP102_GR);
const _: () = assert!(maximum_golden_bytes(GP107_GR) <= GOLDEN_BUFFER_BYTES);
const _: () = assert!(maximum_golden_bytes(GP104_GR) <= GOLDEN_BUFFER_BYTES);
