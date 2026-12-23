//! GPC/TPC/PES discovery and every GR register that depends on it: raster and ZCULL setup, the
//! global context buffers, SM ids and work distribution, the screen tile map and the exception
//! enables.
//!
//! Linux: `struct Topology` and its methods in `src/nvidia/kernel/gp107_gr.rs` at aaeb3499
//! (nvdriver, MIT), whose sequences follow Linux v6.8 Nouveau
//! `nvkm/engine/gr/{gf100,gf117,gk104,gk20a,gm107,gm200,gp100,gp102,gp107}.c`. Register order and
//! values are unchanged; `gr_vectors.rs` holds what the Linux functions write (`[V]`).
//!
//! The discovery reads are plain reads, as at aaeb3499. The older c47cf337 rejected PRI-error
//! values there (`-EIO`); here a dead unit shows up as an impossible count
//! ([`Error::NoDevice`]).
#![forbid(unsafe_code)]

use super::gr_buffers::{
    attribute_bytes, chip_gr, golden_bytes, Chip, BUNDLE_BYTES, GOLDEN_BUFFER_BYTES, PAGEPOOL_BYTES,
};
use super::sm_order::{
    PesMasks, MAX_DIST_WORDS, MAX_GPCS, MAX_GPC_ID_WORDS, MAX_PES_PER_GPC, MAX_TPCS,
    MAX_TPCS_PER_GPC,
};
use super::{read_pri_status, Error};
use crate::gpu::MmioAccess;

/// Active GPCs and the TPC mask of each (PES-aware bit numbers).
///
/// Linux: `rmapi/gpu.rs` `GrFloorsweeping`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrFloorsweeping {
    pub gpc_mask: u32,
    pub tpc_masks: [u32; 8],
}

/// GR topology read from the hardware. Its fields were checked by [`Topology::read`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Topology {
    chip: Chip,
    gpcs: u8,
    tpcs: [u8; MAX_GPCS],
    ppc_masks: [[u8; MAX_PES_PER_GPC]; MAX_GPCS],
    /// `0x12006c` (Nouveau `gm200_gr_rops`).
    rops: u8,
    tpc_total: u8,
    tpc_max: u8,
    ppc_tpc_min: u8,
    ppc_tpc_max: u8,
    row_offset: u8,
}

fn gpc_register(gpc: usize, offset: u32) -> u32 {
    0x50_0000 + gpc as u32 * 0x8000 + offset
}

fn set_bits(io: &mut impl MmioAccess, register: u32, bits: u32) -> Result<(), Error> {
    let value = read_pri_status(io, register)?;
    io.write32(register, value | bits);
    Ok(())
}

impl Topology {
    /// Nouveau `gf100_gr_oneinit`: GPC, TPC and PES discovery, then a check that the screen tile
    /// map can be built. [`Error::NoDevice`] when a count is outside what `chip` can have.
    pub fn read(io: &impl MmioAccess, chip: Chip) -> Result<Self, Error> {
        let limits = chip_gr(chip);
        let gpc_config = io.read32(0x40_9604);
        let rop_config = io.read32(0x12_006c);
        let gpcs = (gpc_config & 0x1f) as usize;
        let rops = rop_config & 0xff;
        if !(1..=(limits.gpc_nr as usize).min(MAX_GPCS)).contains(&gpcs)
            || !(1..=15).contains(&rops)
        {
            return Err(Error::NoDevice);
        }
        let mut t = Self {
            chip,
            gpcs: gpcs as u8,
            tpcs: [0; MAX_GPCS],
            ppc_masks: [[0; MAX_PES_PER_GPC]; MAX_GPCS],
            rops: rops as u8,
            tpc_total: 0,
            tpc_max: 0,
            ppc_tpc_min: 0,
            ppc_tpc_max: 0,
            row_offset: 1,
        };
        for gpc in 0..gpcs {
            let tpcs = io.read32(gpc_register(gpc, 0x2608)) & 0xff;
            if !(1..=limits.tpc_nr.min(MAX_TPCS_PER_GPC)).contains(&tpcs) {
                return Err(Error::NoDevice);
            }
            t.tpcs[gpc] = tpcs as u8;
            t.tpc_total += tpcs as u8;
            t.tpc_max = t.tpc_max.max(tpcs as u8);
            for ppc in 0..limits.ppc_nr {
                let mask = io.read32(gpc_register(gpc, 0x0c30 + ppc * 4)) & 0xff;
                if mask == 0 {
                    continue;
                }
                let n = mask.count_ones() as u8;
                t.ppc_masks[gpc][ppc as usize] = mask as u8;
                if t.ppc_tpc_min == 0 || t.ppc_tpc_min > n {
                    t.ppc_tpc_min = n;
                }
                t.ppc_tpc_max = t.ppc_tpc_max.max(n);
            }
            if t.tpc_mask(gpc).count_ones() != tpcs {
                return Err(Error::NoDevice);
            }
        }
        if t.tpc_total as usize > MAX_TPCS || !t.pes_masks().valid() {
            return Err(Error::NoDevice);
        }
        t.row_offset = match t.tpc_total {
            15 => 6,
            14 => 5,
            13 => 2,
            11 => 7,
            10 => 6,
            7 | 5 => 1,
            3 => 2,
            2 | 1 => 1,
            n => [3u8, 5, 7, 11, 13, 17, 19, 23, 29]
                .iter()
                .copied()
                .find(|p| n % p != 0)
                .unwrap_or(3),
        };
        t.tiles()?;
        Ok(t)
    }

    fn tpc_mask(&self, gpc: usize) -> u32 {
        self.ppc_masks[gpc]
            .iter()
            .fold(0u32, |a, &m| a | u32::from(m))
    }

    fn ppc_tpcs(&self, gpc: usize, ppc: usize) -> u32 {
        u32::from(self.ppc_masks[gpc][ppc]).count_ones()
    }

    /// `(gpc, TPC count)` of every active GPC.
    fn gpc_tpcs(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        let counts = self.tpcs.iter().map(|&tpcs| u32::from(tpcs));
        counts.enumerate().take(self.gpcs as usize)
    }

    /// Active SMs (one per TPC on GP10x).
    pub fn sm_count(&self) -> u32 {
        u32::from(self.tpc_total)
    }

    /// Nouveau `gf100_gr_oneinit_tiles`: the GPC of each screen tile, in TPC proportion.
    #[inline(never)]
    fn tiles(&self) -> Result<[u8; 32], Error> {
        let gpcs = self.gpcs as usize;
        let total = self.tpc_total as usize;
        let mut tile = [0xffu8; 32];
        let mut map = [0usize; MAX_GPCS];
        for (i, m) in map.iter_mut().enumerate().take(gpcs) {
            *m = i;
        }
        let mut sorted = false;
        while !sorted {
            sorted = true;
            for i in 0..gpcs.saturating_sub(1) {
                if self.tpcs[map[i + 1]] > self.tpcs[map[i]] {
                    map.swap(i, i + 1);
                    sorted = false;
                }
            }
        }
        let gpc_nr = gpcs as i32;
        let tpc_max = i32::from(self.tpc_max);
        let mul = if (gpc_nr * tpc_max) & 1 != 0 { 2 } else { 1 };
        let denom = gpc_nr * tpc_max * mul;
        let mut frac = [0i32; MAX_GPCS];
        let mut run = [0i32; MAX_GPCS];
        for i in 0..gpcs {
            frac[i] = i32::from(self.tpcs[map[i]]) * gpc_nr * mul;
            run[i] = frac[i] + i as i32 * tpc_max * mul - denom / 2;
        }
        let mut i = 0usize;
        let mut rounds = 0u32;
        while i < total {
            rounds += 1;
            if rounds > 4096 {
                return Err(Error::Invalid);
            }
            for j in 0..gpcs {
                if run[j] * 2 >= denom && i < total {
                    tile[i] = map[j] as u8;
                    i += 1;
                    run[j] += frac[j] - denom;
                } else {
                    run[j] += frac[j];
                }
            }
        }
        Ok(tile)
    }

    /// TPC count of each GPC, 4 bits each (`0x405870` and `0x406028` layout).
    pub fn num_tpc_per_gpc(&self) -> [u32; 4] {
        let mut out = [0u32; 4];
        for (gpc, tpcs) in self.gpc_tpcs() {
            out[gpc / 8] |= tpcs << ((gpc % 8) * 4);
        }
        out
    }

    pub fn floorsweeping(&self) -> GrFloorsweeping {
        let mut tpc_masks = [0; 8];
        for (gpc, dst) in tpc_masks.iter_mut().enumerate().take(self.gpcs as usize) {
            *dst = self.tpc_mask(gpc);
        }
        GrFloorsweeping {
            gpc_mask: (1 << self.gpcs) - 1,
            tpc_masks,
        }
    }

    pub fn pes_masks(&self) -> PesMasks {
        PesMasks {
            gpcs: self.gpcs,
            ppc_nr: chip_gr(self.chip).ppc_nr as u8,
            masks: self.ppc_masks,
        }
    }

    /// Attribute buffer size for this topology.
    pub fn attr_bytes(&self) -> u32 {
        let c = chip_gr(self.chip);
        attribute_bytes(
            c.alpha_max,
            c.gfxp,
            u32::from(self.gpcs),
            c.ppc_nr,
            u32::from(self.tpc_total),
            u32::from(self.ppc_tpc_max),
        )
    }

    /// Global context buffer bytes this topology uses (at most [`GOLDEN_BUFFER_BYTES`]).
    pub fn global_bytes(&self) -> usize {
        golden_bytes(self.attr_bytes())
    }

    /// Nouveau `gf100_gr_init`: VSC stream master, ZCULL (`gf117_gr_init_zcull`), active LTCs,
    /// ROP FBPs and the SWDX PES mask.
    #[inline(never)]
    pub fn program_raster(&self, io: &mut impl MmioAccess) -> Result<(), Error> {
        io.write32(gpc_register(0, 0x3018), 1);
        let total = u32::from(self.tpc_total);
        let tile = self.tiles()?;
        let zcull_limit = 0x0080_0000u32.div_ceil(total);
        let mut bank = [0u32; MAX_GPCS];
        for reg in 0..8u32 {
            let mut data = 0;
            for j in 0..8u32 {
                let i = (reg * 8 + j) as usize;
                if i >= total as usize {
                    break;
                }
                let gpc = tile[i] as usize;
                data |= bank[gpc] << (j * 4);
                bank[gpc] += 1;
            }
            io.write32(0x41_8980 + reg * 4, data);
        }
        let mut pes = 0;
        for (gpc, tpcs) in self.gpc_tpcs() {
            io.write32(
                gpc_register(gpc, 0x914),
                (u32::from(self.row_offset) << 8) | tpcs,
            );
            io.write32(gpc_register(gpc, 0x910), 0x0004_0000 | total);
            io.write32(gpc_register(gpc, 0x918), zcull_limit);
            pes |= (io.read32(gpc_register(gpc, 0xc50)) & 0xf) << (4 * gpc);
        }
        io.write32(0x41_bfd4, zcull_limit);
        for (source, target) in [(0x10_0800, 0x41_88ac), (0x10_0804, 0x41_833c)] {
            let value = io.read32(source);
            io.write32(target, value);
        }
        for register in [0x40_8850, 0x40_8958] {
            let value = io.read32(register);
            io.write32(register, (value & !0xf) | u32::from(self.rops & 0xf));
        }
        io.write32(0x41_81d0, pes);
        Ok(())
    }

    /// Points GR at the global context buffers at virtual address `base` (page aligned) and
    /// splits the attribute buffer between the PPCs: page pool and bundle (Nouveau gm107),
    /// attribute buffer (gp100, gp102) and the gk104 extras.
    #[inline(never)]
    pub fn program_context_buffers(
        &self,
        io: &mut impl MmioAccess,
        base: u64,
    ) -> Result<(), Error> {
        let c = chip_gr(self.chip);
        let attr_bytes = self.attr_bytes();
        let attr_offset = BUNDLE_BYTES + PAGEPOOL_BYTES;
        if base & 0xfff != 0
            || base >= 1 << 40
            || (attr_offset + attr_bytes) as usize > GOLDEN_BUFFER_BYTES
        {
            return Err(Error::Invalid);
        }
        let bundle = (base >> 8) as u32;
        let pagepool = ((base + u64::from(BUNDLE_BYTES)) >> 8) as u32;
        let attr = ((base + u64::from(attr_offset)) >> 12) as u32;
        let state_limit = 0x180u32.min(BUNDLE_BYTES / 0x20);
        for (register, value) in [
            (0x40_800c, pagepool),
            (0x40_8010, 0x8007_d800),
            (0x41_9004, pagepool),
            (0x41_9008, 0),
            (0x40_8004, bundle),
            (0x40_8008, 0x8000_0000 | (BUNDLE_BYTES >> 8)),
            (0x41_8e24, bundle),
            (0x41_8e28, 0x8000_0000 | (BUNDLE_BYTES >> 8)),
            (0x40_64c8, (state_limit << 16) | c.token_limit),
            (0x41_8810, 0x8000_0000 | attr),
            (0x41_9848, 0x1000_0000 | attr),
            (0x41_9c2c, 0x1000_0000 | attr),
            (0x41_9b00, attr),
            (0x41_9b04, 0x8000_0000 | (attr_bytes >> 7)),
            (0x40_5830, c.beta),
            (0x40_585c, c.alpha),
            (0x40_64c4, ((c.alpha / 4) << 16) | 0xffff),
        ] {
            io.write32(register, value);
        }
        let bs = c.beta * u32::from(self.ppc_tpc_max);
        let gs = c.gfxp * u32::from(self.ppc_tpc_max);
        let mut ao = 0u32;
        let mut bo = c.alpha_max * u32::from(self.tpc_total);
        let mut slot = 0u32;
        for gpc in 0..self.gpcs as usize {
            for ppc in 0..c.ppc_nr {
                let this_slot = slot;
                slot += 1;
                let tpcs = self.ppc_tpcs(gpc, ppc as usize);
                if tpcs == 0 {
                    continue;
                }
                let o = gpc_register(gpc, 0x3000 + ppc * 0x200);
                let p = gpc_register(gpc, 0xc44 + ppc * 4);
                io.write32(o + 0xc0, gs);
                io.write32(p, bs);
                io.write32(o + 0xf4, bo);
                io.write32(o + 0xf0, bs);
                bo += gs;
                io.write32(o + 0xe4, c.alpha * tpcs);
                io.write32(o + 0xf8, ao);
                ao += c.alpha_max * tpcs;
                io.write32(0x41_8ea0 + this_slot * 4, bs);
            }
        }
        io.write32(0x41_81e4, 0x100);
        io.write32(0x41_befc, 0x100);
        for (register, bits) in [
            (0x41_8c6c, 1),
            (0x41_980c, 0x10),
            (0x41_be08, 4),
            (0x40_64c0, 0x8000_0000),
            (0x40_5800, 0x0800_0000),
            (0x41_9c00, 8),
        ] {
            set_bits(io, register, bits)?;
        }
        Ok(())
    }

    /// Nouveau `gf100_grctx_generate_floorsweep` with the PES-aware SM order of
    /// [`super::sm_order`], the gf117 tile mapping, the gm200 distribution skip table and TPC
    /// mask, and the gp100 SM id tables.
    ///
    /// The per-TPC SM id registers (TPC `0x698`, GPC `0xc10`, TPC `0x088`) take the
    /// non-PES-aware TPC index; the distributor tables `0x405b60` and `0x405ba0` take the
    /// PES-aware TPC bit number.
    #[inline(never)]
    pub fn program_context_topology(&self, io: &mut impl MmioAccess) -> Result<(), Error> {
        let c = chip_gr(self.chip);
        let pes = self.pes_masks();
        let order = pes.sm_order().ok_or(Error::NoDevice)?;
        if order.len() != usize::from(self.tpc_total) {
            return Err(Error::NoDevice);
        }
        let mut dist = [0u32; MAX_DIST_WORDS];
        let mut gpc_ids = [0u32; MAX_GPC_ID_WORDS];
        if !order.fill_distributor_tables(c.gpc_nr, &mut dist, &mut gpc_ids) {
            return Err(Error::NoDevice);
        }
        for index in 0..order.len() {
            let slot = order.get(index).ok_or(Error::NoDevice)?;
            let gpc = usize::from(slot.gpc);
            let tpc = pes
                .logical_tpc(gpc, u32::from(slot.pes_tpc))
                .ok_or(Error::NoDevice)?;
            if gpc >= self.gpcs as usize || tpc >= u32::from(self.tpcs[gpc]) {
                return Err(Error::NoDevice);
            }
            let sm = index as u32;
            let tpc_base = gpc_register(gpc, 0x4000 + tpc * 0x800);
            io.write32(tpc_base + 0x698, sm);
            io.write32(gpc_register(gpc, 0xc10 + tpc * 4), sm);
            io.write32(tpc_base + 0x088, sm);
        }
        for (index, count) in (0u32..).zip(self.num_tpc_per_gpc()) {
            io.write32(0x40_5870 + index * 4, count);
            io.write32(0x40_6028 + index * 4, count);
        }
        self.program_tile_mapping(io)?;
        let mut skip = [0u8; 32];
        for (gpc, skipped) in skip.iter_mut().enumerate().take(self.gpcs as usize) {
            for ppc in 0..c.ppc_nr as usize {
                let mask = u32::from(self.ppc_masks[gpc][ppc]);
                let mut kept = mask;
                let mut n = mask.count_ones();
                while n > u32::from(self.ppc_tpc_min) {
                    kept &= kept.wrapping_sub(1);
                    n -= 1;
                }
                *skipped |= ((kept ^ mask) & 0xff) as u8;
            }
        }
        for (index, word) in (0u32..).zip(skip.as_chunks::<4>().0) {
            io.write32(0x40_64d0 + index * 4, u32::from_le_bytes(*word));
        }
        io.write32(0x40_6500, 0);
        io.write32(
            0x40_5b00,
            (u32::from(self.tpc_total) << 8) | u32::from(self.gpcs),
        );
        let mut tpc_mask = 0u32;
        for (gpc, tpcs) in self.gpc_tpcs() {
            tpc_mask |= ((1u32 << tpcs) - 1) << (gpc as u32 * c.tpc_nr);
        }
        io.write32(0x40_41c4, tpc_mask);
        let words = usize::from(self.tpc_total).div_ceil(4);
        for (index, &value) in (0u32..).zip(dist.iter().take(words)) {
            io.write32(0x40_5b60 + index * 4, value);
        }
        for (index, value) in (0u32..).zip(gpc_ids) {
            io.write32(0x40_5ba0 + index * 4, value);
        }
        Ok(())
    }

    /// Nouveau `gf117_grctx_generate_rop_mapping`.
    #[inline(never)]
    fn program_tile_mapping(&self, io: &mut impl MmioAccess) -> Result<(), Error> {
        let tpcs = u32::from(self.tpc_total);
        let tile = self.tiles()?;
        let mut packed = [0u32; 6];
        for (index, &gpc) in tile.iter().enumerate() {
            packed[index / 6] |= u32::from(gpc & 7) << ((index % 6) * 5);
        }
        let shift = tpcs.leading_zeros() - (u32::BITS - 5);
        let normalized = tpcs << shift;
        let mod_first = (32 % normalized) << 24;
        let mut mod_other = 0;
        for index in 0..6 {
            mod_other |= ((1 << (index + 6)) % normalized) << (index * 5);
        }
        let tile_config = (tpcs << 8) | u32::from(self.row_offset);
        io.write32(0x41_8bb8, tile_config);
        io.write32(
            0x41_bfd0,
            tile_config | (normalized << 16) | (shift << 21) | mod_first,
        );
        io.write32(0x41_bfe4, mod_other);
        io.write32(0x40_78bc, tile_config);
        for (index, value) in (0u32..).zip(packed) {
            for register in [0x41_8b08, 0x41_bf00, 0x40_780c] {
                io.write32(register + index * 4, value);
            }
        }
        Ok(())
    }

    /// Clears and enables the GR exceptions of the front end, every GPC, TPC, PPC and ROP.
    #[inline(never)]
    pub fn initialize_exceptions(&self, io: &mut impl MmioAccess) -> Result<(), Error> {
        for (register, value) in [
            (0x40_0100, u32::MAX),
            (0x40_013c, u32::MAX),
            (0x40_0124, 2),
            (0x40_9c24, 0x000e_0002),
            (0x40_5848, 0xc000_0000),
        ] {
            io.write32(register, value);
        }
        set_bits(io, 0x40_584c, 1)?;

        for register in [0x40_4000, 0x40_4600, 0x40_8030, 0x40_6018, 0x40_4490] {
            io.write32(register, 0xc000_0000);
        }
        io.write32(0x40_7020, 0x4000_0000);
        io.write32(0x40_5840, 0xc000_0000);
        io.write32(0x40_5844, 0x00ff_ffff);
        set_bits(io, 0x41_9cc0, 8)?;
        for (gpc, tpcs) in self.gpc_tpcs() {
            for tpc in 0..tpcs {
                io.write32(gpc_register(gpc, 0x448c + tpc * 0x800), 0xc000_0000);
            }
        }
        for gpc in 0..self.gpcs as usize {
            for ppc in 0..chip_gr(self.chip).ppc_nr {
                if self.ppc_masks[gpc][ppc as usize] != 0 {
                    io.write32(gpc_register(gpc, 0x3038 + ppc * 0x200), 0xc000_0000);
                }
            }
        }
        for (gpc, tpcs) in self.gpc_tpcs() {
            for offset in [0x420, 0x900, 0x1028, 0x824] {
                io.write32(gpc_register(gpc, offset), 0xc000_0000);
            }
            for tpc in 0..tpcs {
                let base = gpc_register(gpc, 0x4000 + tpc * 0x800);
                for (offset, value) in [
                    (0x508, u32::MAX),
                    (0x50c, u32::MAX),
                    (0x224, 0xc000_0000),
                    (0x084, 0xc000_0000),
                    (0x430, 0xc000_0000),
                    (0x644, 0x00df_fffe),
                    (0x64c, 0x105),
                ] {
                    io.write32(base + offset, value);
                }
            }
            io.write32(gpc_register(gpc, 0x2c90), u32::MAX);
            io.write32(gpc_register(gpc, 0x2c94), u32::MAX);
        }
        for rop in 0..u32::from(self.rops) {
            let base = 0x41_0000 + rop * 0x400;
            io.write32(base + 0x144, 0x4000_0000);
            io.write32(base + 0x070, 0x4000_0000);
            io.write32(base + 0x204, u32::MAX);
            io.write32(base + 0x208, u32::MAX);
        }
        for register in [
            0x40_0108, 0x40_0138, 0x40_0118, 0x40_0130, 0x40_011c, 0x40_0134,
        ] {
            io.write32(register, u32::MAX);
        }
        Ok(())
    }
}
