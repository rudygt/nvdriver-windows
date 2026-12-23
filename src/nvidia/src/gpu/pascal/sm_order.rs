//! Pascal SM numbering: which TPC gets which SM id, and how a TPC is named in each table.
//!
//! Linux: `src/nvidia/src/gpu/pascal_sm_order.rs` at aaeb3499 (nvdriver, MIT), ported with the
//! same algorithm and its tests (`sm_order_tests.rs`), which hold tables that Linux recorded from
//! stock drivers. `gr_tests.rs` also compares both implementations over random topologies.
//!
//! Generalises dcr000's GP100 fix (2 PES per GPC) to `ppc_nr` PES groups (`1..=3`: 1 on GP107,
//! 2 on GP100, 3 on GP102/GP104/GP106).
//!
//! The PES masks each GPC reports (`GPC 0x0c30 + 4 * pes`, `gr_gpc0_gpm_pd_pes_tpc_id_mask`)
//! name a GPC's active TPCs in a *PES-aware* numbering interleaved across PES units (for
//! example, a full 5-TPC GP102 GPC reads `0x09`, `0x12`, `0x04`; a full GP100 GPC reads
//! `0x15`, `0x0a`). The per-TPC register space (`TPC 0x504000 + 0x800 * tpc`, and
//! `GPC 0x0c10 + 4 * tpc`) is addressed *non-PES-aware*: all TPCs of PES 0 first, then PES 1,
//! then PES 2 (nouveau `gv100_gr_nonpes_aware_tpc`). That register index is `localTpcId` in
//! `NV2080_CTRL_CMD_GR_GET_GLOBAL_SM_ORDER` (`0x2080121b`); the PES-aware bit position is
//! `virtualTpcId` and the TPC number in the work distributor tables (`0x405b60..` and
//! `0x405ba0..`).
//!
//! The SM order follows nouveau's `gv100_gr_oneinit_sm_id` with `gv100_gr_scg_estimate_perf`
//! (ties to the first candidate): each SM id goes to the TPC whose removal from the remaining
//! set yields the highest estimated performance. When there is a single PES per GPC and all
//! GPCs have the same contiguous TPC count (no fused TPCs, as on GP107), `logical_tpc` is the
//! identity and `sm_order` reduces to round-robin across GPCs.
#![forbid(unsafe_code)]

/// Maximum Pascal GPCs (GP100/GP102/GP104 `gpc_nr`).
pub const MAX_GPCS: usize = 6;
/// Maximum PES (PPC) units per Pascal GPC (GP102/GP104/GP106 `ppc_nr`).
pub const MAX_PES_PER_GPC: usize = 3;
/// Maximum TPCs per Pascal GPC (GP100/GP102/GP104/GP106 `tpc_nr`).
pub const MAX_TPCS_PER_GPC: u32 = 5;
/// Maximum active TPCs across a Pascal chip.
pub const MAX_TPCS: usize = MAX_GPCS * MAX_TPCS_PER_GPC as usize;
/// Number of `u32` words in the `0x405b60..` distributor table (`ceil(MAX_TPCS / 4)`).
pub const MAX_DIST_WORDS: usize = MAX_TPCS.div_ceil(4);
/// Number of `u32` words in the `0x405ba0..` GPC/TPC SM-id table.
pub const MAX_GPC_ID_WORDS: usize = 16;

/// Per-GPC, per-PES TPC masks as hardware reports them (`GPC 0x0c30 + 4 * pes`, PES-aware).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PesMasks {
    /// Active GPC count (`1..=MAX_GPCS`).
    pub gpcs: u8,
    /// PES slots per GPC (`1..=MAX_PES_PER_GPC`).
    pub ppc_nr: u8,
    /// Per-GPC PES TPC bitmasks (unused slots `>= ppc_nr` must be zero).
    pub masks: [[u8; MAX_PES_PER_GPC]; MAX_GPCS],
}

/// One SM of the order: its GPC and the PES-aware bit index of its TPC (one SM per TPC).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmSlot {
    pub gpc: u8,
    pub pes_tpc: u8,
}

/// SM ids `0..len()` in order, packed `gpc << 4 | pes_tpc` (33 bytes, fits in registers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmOrder {
    count: u8,
    slots: [u8; 32],
}

/// Work distributor tables built from a Pascal SM order (`0x405b60..` and `0x405ba0..`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistributorTables {
    /// Total active SMs (`1..=MAX_TPCS`).
    pub sm_count: u8,
    /// `0x405b60 + 4 * i`: packed `(gpc << 4 | pes_tpc)` per SM (4 SMs per word).
    pub dist: [u32; MAX_DIST_WORDS],
    /// `0x405ba0 + 4 * i`: SM id at `gpc + gpc_stride * (pes_tpc / 4)`, byte `pes_tpc % 4`.
    pub gpc_ids: [u32; MAX_GPC_ID_WORDS],
}

impl DistributorTables {
    /// The populated prefix of `0x405b60..` (`ceil(sm_count / 4)` words).
    pub fn dist_words(&self) -> &[u32] {
        let words = usize::from(self.sm_count).div_ceil(4).min(MAX_DIST_WORDS);
        &self.dist[..words]
    }
}

impl SmOrder {
    pub fn len(&self) -> usize {
        usize::from(self.count)
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn get(&self, sm: usize) -> Option<SmSlot> {
        (sm < self.len() && sm < self.slots.len()).then(|| SmSlot {
            gpc: self.slots[sm] >> 4,
            pes_tpc: self.slots[sm] & 0xf,
        })
    }

    /// Populates the distributor tables (`0x405b60..` and `0x405ba0..`) in place so kernel
    /// callers do not return a large struct by value.
    ///
    /// `gpc_stride` is the chip's architectural `gpc_nr` (`ChipGr::gpc_nr`: 2 on GP107, 6 on
    /// GP100/GP102/GP104/GP106). Returns `false` if any slot or table index is out of range.
    #[inline(never)]
    pub fn fill_distributor_tables(
        &self,
        gpc_stride: u32,
        dist: &mut [u32; MAX_DIST_WORDS],
        gpc_ids: &mut [u32; MAX_GPC_ID_WORDS],
    ) -> bool {
        if gpc_stride == 0 || self.len() > MAX_TPCS {
            return false;
        }
        *dist = [0; MAX_DIST_WORDS];
        *gpc_ids = [0; MAX_GPC_ID_WORDS];
        for sm in 0..self.len() {
            let Some(slot) = self.get(sm) else {
                return false;
            };
            let gpc = usize::from(slot.gpc);
            let pes_tpc = u32::from(slot.pes_tpc);
            if gpc >= MAX_GPCS || pes_tpc >= MAX_TPCS_PER_GPC {
                return false;
            }
            let Some(table) = (gpc_stride as usize)
                .checked_mul((pes_tpc / 4) as usize)
                .and_then(|base| base.checked_add(gpc))
            else {
                return false;
            };
            if table >= gpc_ids.len() {
                return false;
            }
            dist[sm / 4] |= ((gpc as u32) << 4 | pes_tpc) << (8 * (sm % 4));
            gpc_ids[table] |= (sm as u32) << (8 * (pes_tpc % 4));
        }
        true
    }
}

impl PesMasks {
    /// All active TPCs of `gpc` (PES-aware bitmask), or `0` if `gpc` is out of range.
    pub fn tpc_mask(&self, gpc: usize) -> u32 {
        let gpcs = usize::from(self.gpcs).min(MAX_GPCS);
        if gpc >= gpcs {
            return 0;
        }
        let ppc_nr = usize::from(self.ppc_nr).min(MAX_PES_PER_GPC);
        let mut union = 0u32;
        let mut pes = 0;
        while pes < ppc_nr {
            union |= u32::from(self.masks[gpc][pes]);
            pes += 1;
        }
        union
    }

    pub fn tpc_count(&self, gpc: usize) -> u32 {
        self.tpc_mask(gpc).count_ones()
    }

    pub fn tpc_total(&self) -> u32 {
        let gpcs = usize::from(self.gpcs).min(MAX_GPCS);
        let mut total = 0u32;
        let mut gpc = 0;
        while gpc < gpcs {
            total += self.tpc_count(gpc);
            gpc += 1;
        }
        total
    }

    /// Packed bring-up note value for one GPC: `pes0 | (pes1 << 8) | (pes2 << 16)`.
    pub fn packed_gpc_note(&self, gpc: usize) -> u32 {
        if gpc >= MAX_GPCS {
            return 0;
        }
        u32::from(self.masks[gpc][0])
            | (u32::from(self.masks[gpc][1]) << 8)
            | (u32::from(self.masks[gpc][2]) << 16)
    }

    /// Whether the masks describe a valid Pascal topology: `1..=6` GPCs, `1..=3` PES slots per
    /// GPC, `1..=5` TPCs per active GPC (all bits `< 5`), disjoint PES masks within each GPC,
    /// and zero in unused PES slots `>= ppc_nr`.
    pub fn valid(&self) -> bool {
        let gpcs = usize::from(self.gpcs);
        let ppc_nr = usize::from(self.ppc_nr);
        if !(1..=MAX_GPCS).contains(&gpcs) || !(1..=MAX_PES_PER_GPC).contains(&ppc_nr) {
            return false;
        }
        let mut gpc = 0;
        while gpc < gpcs {
            let mut seen = 0u32;
            let mut pes = 0;
            while pes < ppc_nr {
                let bits = u32::from(self.masks[gpc][pes]);
                if seen & bits != 0 {
                    return false;
                }
                seen |= bits;
                pes += 1;
            }
            while pes < MAX_PES_PER_GPC {
                if self.masks[gpc][pes] != 0 {
                    return false;
                }
                pes += 1;
            }
            if seen == 0 || seen >> MAX_TPCS_PER_GPC != 0 {
                return false;
            }
            gpc += 1;
        }
        true
    }

    /// `gv100_gr_nonpes_aware_tpc`: the register index (`0..tpc_count(gpc)`) of the TPC with
    /// PES-aware bit number `pes_tpc` (TPCs of earlier PES first, then its rank inside its PES).
    pub fn logical_tpc(&self, gpc: usize, pes_tpc: u32) -> Option<u32> {
        let gpcs = usize::from(self.gpcs).min(MAX_GPCS);
        if gpc >= gpcs || pes_tpc >= 8 {
            return None;
        }
        let ppc_nr = usize::from(self.ppc_nr).min(MAX_PES_PER_GPC);
        let mut before = 0u32;
        let mut pes = 0;
        while pes < ppc_nr {
            let mask = u32::from(self.masks[gpc][pes]);
            if (mask >> pes_tpc) & 1 != 0 {
                return Some(before + (mask & ((1u32 << pes_tpc) - 1)).count_ones());
            }
            before += mask.count_ones();
            pes += 1;
        }
        None
    }

    /// The SM order (`gv100_gr_oneinit_sm_id`), or `None` when the masks are invalid.
    /// Out of line so kernel callers keep small stack frames.
    #[inline(never)]
    pub fn sm_order(&self) -> Option<SmOrder> {
        if !self.valid() {
            return None;
        }
        let gpcs = usize::from(self.gpcs);
        let mut left = [0u32; MAX_GPCS];
        let mut total = 0usize;
        for (gpc, mask) in left.iter_mut().enumerate().take(gpcs) {
            *mask = self.tpc_mask(gpc);
            total += mask.count_ones() as usize;
        }
        if total == 0 || total > MAX_TPCS {
            return None;
        }
        let mut order = SmOrder {
            count: 0,
            slots: [0; 32],
        };
        for sm in 0..total {
            let mut best: Option<(u32, usize, u32)> = None;
            for gpc in 0..gpcs {
                for tpc in 0..MAX_TPCS_PER_GPC {
                    if (left[gpc] >> tpc) & 1 == 0 {
                        continue;
                    }
                    let perf = self.estimate_perf(&left, gpc, tpc)?;
                    // nouveau: "nvgpu does >= here, but this gets us RM's numbers".
                    let better = match best {
                        Some((max, _, _)) => perf > max,
                        None => true,
                    };
                    if better {
                        best = Some((perf, gpc, tpc));
                    }
                }
            }
            let (_, gpc, tpc) = best?;
            left[gpc] &= !(1u32 << tpc);
            order.slots[sm] = ((gpc as u8) << 4) | (tpc as u8);
            order.count += 1;
        }
        Some(order)
    }

    /// Computes `sm_order()` and builds the work distributor tables (`0x405b60..`, `0x405ba0..`).
    #[inline(never)]
    pub fn distributor_tables(&self, gpc_stride: u32) -> Option<DistributorTables> {
        let order = self.sm_order()?;
        let mut tables = DistributorTables {
            sm_count: order.count,
            dist: [0; MAX_DIST_WORDS],
            gpc_ids: [0; MAX_GPC_ID_WORDS],
        };
        if !order.fill_distributor_tables(gpc_stride, &mut tables.dist, &mut tables.gpc_ids) {
            return None;
        }
        Some(tables)
    }

    /// Maps each `(gpc, reg_tpc)` per-TPC register slot (`GPC 0xc10 + 4*tpc`, `TPC 0x698`,
    /// `TPC 0x088`) to its assigned SM id (`0xff` for absent TPCs).
    #[inline(never)]
    pub fn reg_sm_ids(
        &self,
        order: &SmOrder,
    ) -> Option<[[u8; MAX_TPCS_PER_GPC as usize]; MAX_GPCS]> {
        if !self.valid() || order.len() != self.tpc_total() as usize {
            return None;
        }
        let mut out = [[0xffu8; MAX_TPCS_PER_GPC as usize]; MAX_GPCS];
        for sm in 0..order.len() {
            let slot = order.get(sm)?;
            let gpc = usize::from(slot.gpc);
            let reg_tpc = self.logical_tpc(gpc, u32::from(slot.pes_tpc))? as usize;
            if gpc >= usize::from(self.gpcs)
                || reg_tpc >= self.tpc_count(gpc) as usize
                || out[gpc][reg_tpc] != 0xff
            {
                return None;
            }
            out[gpc][reg_tpc] = sm as u8;
        }
        Some(out)
    }

    /// `gv100_gr_scg_estimate_perf`: estimated performance of `left` without `dis_tpc` of
    /// `dis_gpc` (fx23.9: pixel throughput in `[29:20]`, surviving PES in `[19:10]`, balance in
    /// `[9:0]`).
    #[inline(never)]
    fn estimate_perf(&self, left: &[u32; MAX_GPCS], dis_gpc: usize, dis_tpc: u32) -> Option<u32> {
        const SCALE: u32 = 512;
        let gpcs = usize::from(self.gpcs);
        let ppc_nr = usize::from(self.ppc_nr);
        if !(1..=MAX_GPCS).contains(&gpcs) || !(1..=MAX_PES_PER_GPC).contains(&ppc_nr) {
            return None;
        }
        let mut num = [0u32; MAX_GPCS];
        let mut sum = 0u32;
        let mut max_tpc = 0u32;
        let mut min_pix = SCALE;
        let mut pes_alive = 0u32;
        let mut pes_total = 0u32;
        let mut removed = false;
        for gpc in 0..gpcs {
            let gpc_tpcs = self.tpc_count(gpc);
            if gpc_tpcs == 0 {
                return None;
            }
            let mut mask = left[gpc];
            if gpc == dis_gpc && dis_tpc < MAX_TPCS_PER_GPC && (mask >> dis_tpc) & 1 != 0 {
                mask &= !(1u32 << dis_tpc);
                removed = true;
            }
            num[gpc] = mask.count_ones();
            sum += num[gpc];
            max_tpc = max_tpc.max(num[gpc]);
            min_pix = min_pix.min(SCALE * num[gpc] / gpc_tpcs);
            for &pes in &self.masks[gpc][..ppc_nr] {
                if pes == 0 {
                    continue;
                }
                pes_total += 1;
                if u32::from(pes) & mask != 0 {
                    pes_alive += 1;
                }
            }
        }
        if !removed || pes_total == 0 {
            return None;
        }
        if max_tpc == 0 {
            return Some(0);
        }
        let world = SCALE * pes_alive / pes_total;
        let average = (SCALE * sum / gpcs as u32) as i32;
        let mut dev_sum = 0u32;
        for &n in &num[..gpcs] {
            dev_sum += (average - (SCALE * n) as i32).unsigned_abs();
        }
        let deviation = dev_sum / gpcs as u32;
        let norm_deviation = deviation / max_tpc;
        if norm_deviation > SCALE || world > SCALE || min_pix > SCALE {
            return None;
        }
        let balance = SCALE - norm_deviation;
        Some((1u32 << 20) * min_pix + (1u32 << 10) * world + balance)
    }
}
