//! Tests of [`super::sm_order`], from Linux `pascal_sm_order.rs` at aaeb3499 (MIT). The expected
//! tables were recorded there from stock drivers on a GTX 1080 Ti and two Tesla P100s.
extern crate std;

use super::sm_order::*;
use std::string::String;
use std::vec::Vec;

/// GTX 1080 Ti (GP102, 6 GPCs, 3 PES/GPC, TPCs 4,4,5,5,5,5) from stock mmiotrace
/// (`GPC 0x0c30/34/38`).
const GTX_1080_TI: PesMasks = PesMasks {
    gpcs: 6,
    ppc_nr: 3,
    masks: [
        [0x01, 0x0a, 0x04],
        [0x01, 0x0a, 0x04],
        [0x09, 0x12, 0x04],
        [0x09, 0x12, 0x04],
        [0x09, 0x12, 0x04],
        [0x09, 0x12, 0x04],
    ],
};

/// Tesla P100 `09:00.0` (GP100, 6 GPCs, 2 PES/GPC; GPC 0 & 1 have 4 TPCs, GPC 1 has 3 in PES 0).
/// Source: dcr000's GP100 commit `2b9a06ce` (bring-up notes `0x4c470336..3b`).
const P100_09: PesMasks = PesMasks {
    gpcs: 6,
    ppc_nr: 2,
    masks: [
        [0x05, 0x0a, 0],
        [0x0d, 0x02, 0],
        [0x15, 0x0a, 0],
        [0x15, 0x0a, 0],
        [0x15, 0x0a, 0],
        [0x15, 0x0a, 0],
    ],
};

/// Tesla P100 `0a:00.0` (GP100, 6 GPCs, 2 PES/GPC; GPC 1 & 2 have 4 TPCs).
/// Source: dcr000's GP100 commit `2b9a06ce`.
const P100_0A: PesMasks = PesMasks {
    gpcs: 6,
    ppc_nr: 2,
    masks: [
        [0x15, 0x0a, 0],
        [0x05, 0x0a, 0],
        [0x05, 0x0a, 0],
        [0x15, 0x0a, 0],
        [0x15, 0x0a, 0],
        [0x15, 0x0a, 0],
    ],
};

fn listed(pes: &PesMasks) -> (String, Vec<u8>) {
    let order = pes.sm_order().unwrap();
    let mut text = Vec::new();
    let mut virt = Vec::new();
    for sm in 0..order.len() {
        let slot = order.get(sm).unwrap();
        let tpc = pes
            .logical_tpc(usize::from(slot.gpc), u32::from(slot.pes_tpc))
            .unwrap();
        text.push(std::format!("{}.{}", slot.gpc, tpc));
        virt.push(slot.pes_tpc);
    }
    (text.join(" "), virt)
}

fn reg_rows(pes: &PesMasks) -> Vec<Vec<u8>> {
    let order = pes.sm_order().unwrap();
    let reg = pes.reg_sm_ids(&order).unwrap();
    (0..usize::from(pes.gpcs))
        .map(|g| reg[g][..pes.tpc_count(g) as usize].to_vec())
        .collect()
}

#[test]
fn gtx_1080_ti_matches_stock_tables_and_sm_ids() {
    let tables = GTX_1080_TI.distributor_tables(6).unwrap();
    assert_eq!(tables.sm_count, 28);
    assert_eq!(
        tables.dist_words(),
        &[
            0x5040_3020,
            0x3121_1101,
            0x1000_5141,
            0x5242_3222,
            0x3323_1202,
            0x1303_5343,
            0x5444_3424,
        ]
    );
    assert_eq!(
        tables.gpc_ids,
        [
            0x1610_040a,
            0x1711_050b,
            0x120c_0600,
            0x130d_0701,
            0x140e_0802,
            0x150f_0903,
            0,
            0,
            0x18,
            0x19,
            0x1a,
            0x1b,
            0,
            0,
            0,
            0,
        ]
    );
    assert_eq!(
        reg_rows(&GTX_1080_TI),
        std::vec![
            std::vec![0x0a, 0x04, 0x16, 0x10],
            std::vec![0x0b, 0x05, 0x17, 0x11],
            std::vec![0x00, 0x12, 0x06, 0x18, 0x0c],
            std::vec![0x01, 0x13, 0x07, 0x19, 0x0d],
            std::vec![0x02, 0x14, 0x08, 0x1a, 0x0e],
            std::vec![0x03, 0x15, 0x09, 0x1b, 0x0f],
        ]
    );

    // PES-aware -> register index mapping on 4-TPC and 5-TPC GPCs.
    let map_4: Vec<u32> = (0..4)
        .map(|t| GTX_1080_TI.logical_tpc(0, t).unwrap())
        .collect();
    assert_eq!(map_4, [0, 1, 3, 2]);
    assert_eq!(GTX_1080_TI.logical_tpc(0, 4), None);
    let map_5: Vec<u32> = (0..5)
        .map(|t| GTX_1080_TI.logical_tpc(2, t).unwrap())
        .collect();
    assert_eq!(map_5, [0, 2, 4, 1, 3]);

    // 0x2080121b order (`gpcId.localTpcId` and `virtualTpcId`).
    let expected_order = "2.0 3.0 4.0 5.0 0.1 1.1 2.2 3.2 4.2 5.2 0.0 1.0 2.4 3.4 4.4 5.4 \
                          0.3 1.3 2.1 3.1 4.1 5.1 0.2 1.2 2.3 3.3 4.3 5.3";
    let expected_virtual: [u8; 28] = [
        0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4,
    ];
    let expected_text: Vec<&str> = expected_order.split_whitespace().collect();
    assert_eq!(
        listed(&GTX_1080_TI),
        (expected_text.join(" "), expected_virtual.to_vec())
    );

    // Bring-up note packing (`pes0 | pes1<<8 | pes2<<16`).
    assert_eq!(GTX_1080_TI.packed_gpc_note(0), 0x0004_0a01);
    assert_eq!(GTX_1080_TI.packed_gpc_note(1), 0x0004_0a01);
    for gpc in 2..6 {
        assert_eq!(GTX_1080_TI.packed_gpc_note(gpc), 0x0004_1209);
    }
}

#[test]
fn both_tesla_p100s_match_dcr000_stock_vectors() {
    // NVIDIA 580.178.04 answers to 0x2080121b and final register writes from dcr000's
    // commit 2b9a06ce.
    let stock_09 = "2.0 3.0 4.0 5.0 0.0 1.0 2.3 3.3 4.3 5.3 0.2 1.1 2.1 3.1 4.1 5.1 \
                    0.1 1.3 2.4 3.4 4.4 5.4 0.3 1.2 2.2 3.2 4.2 5.2";
    let stock_09_virt: [u8; 28] = [
        0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4,
    ];
    let stock_0a = "0.0 3.0 4.0 5.0 1.0 2.0 0.3 3.3 4.3 5.3 1.2 2.2 0.1 3.1 4.1 5.1 \
                    1.1 2.1 0.4 3.4 4.4 5.4 0.2 1.3 2.3 3.2 4.2 5.2";
    let stock_0a_virt: [u8; 28] = [
        0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 3, 3, 4, 4, 4,
    ];

    for (pes, stock, virt) in [
        (P100_09, stock_09, stock_09_virt),
        (P100_0A, stock_0a, stock_0a_virt),
    ] {
        let expected: Vec<&str> = stock.split_whitespace().collect();
        assert_eq!(listed(&pes), (expected.join(" "), virt.to_vec()));
    }

    let t09 = P100_09.distributor_tables(6).unwrap();
    assert_eq!(
        t09.dist_words(),
        &[
            0x5040_3020,
            0x3121_1000,
            0x1201_5141,
            0x5242_3222,
            0x3323_1102,
            0x1303_5343,
            0x5444_3424,
        ]
    );
    assert_eq!(
        &t09.gpc_ids[..12],
        &[
            0x1610_0a04,
            0x170b_1105,
            0x120c_0600,
            0x130d_0701,
            0x140e_0802,
            0x150f_0903,
            0,
            0,
            0x18,
            0x19,
            0x1a,
            0x1b,
        ]
    );
    assert_eq!(
        reg_rows(&P100_09),
        std::vec![
            std::vec![4, 0x10, 0x0a, 0x16],
            std::vec![5, 0x0b, 0x17, 0x11],
            std::vec![0, 0x0c, 0x18, 6, 0x12],
            std::vec![1, 0x0d, 0x19, 7, 0x13],
            std::vec![2, 0x0e, 0x1a, 8, 0x14],
            std::vec![3, 0x0f, 0x1b, 9, 0x15],
        ]
    );

    let t0a = P100_0A.distributor_tables(6).unwrap();
    assert_eq!(
        t0a.dist_words(),
        &[
            0x5040_3000,
            0x3101_2010,
            0x2111_5141,
            0x5242_3202,
            0x3303_2212,
            0x1304_5343,
            0x5444_3423,
        ]
    );
    assert_eq!(
        &t0a.gpc_ids[..12],
        &[
            0x120c_0600,
            0x1710_0a04,
            0x1811_0b05,
            0x130d_0701,
            0x140e_0802,
            0x150f_0903,
            0x16,
            0,
            0,
            0x19,
            0x1a,
            0x1b,
        ]
    );
    assert_eq!(
        reg_rows(&P100_0A),
        std::vec![
            std::vec![0, 0x0c, 0x16, 6, 0x12],
            std::vec![4, 0x10, 0x0a, 0x17],
            std::vec![5, 0x11, 0x0b, 0x18],
            std::vec![1, 0x0d, 0x19, 7, 0x13],
            std::vec![2, 0x0e, 0x1a, 8, 0x14],
            std::vec![3, 0x0f, 0x1b, 9, 0x15],
        ]
    );
}

/// Reference implementation of the previous round-robin loop in `gp107_gr.rs`.
fn legacy_round_robin(
    gpcs: usize,
    tpcs_per_gpc: u32,
    gpc_stride: u32,
) -> ([u32; MAX_DIST_WORDS], [u32; MAX_GPC_ID_WORDS], Vec<Vec<u8>>) {
    let mut dist = [0u32; MAX_DIST_WORDS];
    let mut gpc_ids = [0u32; MAX_GPC_ID_WORDS];
    let mut reg = std::vec![std::vec![0xffu8; tpcs_per_gpc as usize]; gpcs];
    let mut sm = 0u32;
    for tpc in 0..tpcs_per_gpc {
        for (gpc, row) in reg.iter_mut().enumerate() {
            row[tpc as usize] = sm as u8;
            dist[(sm / 4) as usize] |= ((gpc as u32) << 4 | tpc) << (8 * (sm % 4));
            let slot = gpc + (gpc_stride * (tpc / 4)) as usize;
            gpc_ids[slot] |= sm << (8 * (tpc % 4));
            sm += 1;
        }
    }
    (dist, gpc_ids, reg)
}

#[test]
fn single_pes_no_fuse_equals_legacy_round_robin_exactly() {
    // Proves GP107 (2 GPCs x 3 TPCs, ppc_nr = 1, gpc_stride = 2) and every uniform
    // single-PES Pascal topology produce bit-for-bit identical tables and per-TPC SM ids.
    for gpcs in 1..=MAX_GPCS {
        for tpcs in 1..=MAX_TPCS_PER_GPC {
            let mask = ((1u32 << tpcs) - 1) as u8;
            let mut masks = [[0u8; MAX_PES_PER_GPC]; MAX_GPCS];
            for dst in masks.iter_mut().take(gpcs) {
                dst[0] = mask;
            }
            let gpc_stride = if gpcs <= 2 { 2 } else { 6 };
            let (old_dist, old_gpc_ids, old_reg) = legacy_round_robin(gpcs, tpcs, gpc_stride);

            for ppc_nr in [1u8, 3u8] {
                let pes = PesMasks {
                    gpcs: gpcs as u8,
                    ppc_nr,
                    masks,
                };
                let order = pes.sm_order().unwrap();
                assert_eq!(order.len(), gpcs * tpcs as usize);
                for gpc in 0..gpcs {
                    for t in 0..tpcs {
                        assert_eq!(pes.logical_tpc(gpc, t), Some(t));
                    }
                }
                let tables = pes.distributor_tables(gpc_stride).unwrap();
                assert_eq!(tables.dist, old_dist);
                assert_eq!(tables.gpc_ids, old_gpc_ids);
                assert_eq!(reg_rows(&pes), old_reg);
            }
        }
    }
}

#[test]
fn max_sizes_full_30_sms_two_and_three_pes() {
    let full_gp100 = PesMasks {
        gpcs: 6,
        ppc_nr: 2,
        masks: [[0x15, 0x0a, 0]; MAX_GPCS],
    };
    let order = full_gp100.sm_order().unwrap();
    assert_eq!(order.len(), MAX_TPCS);
    for sm in 0..MAX_TPCS {
        let slot = order.get(sm).unwrap();
        assert_eq!((slot.gpc, slot.pes_tpc), ((sm % 6) as u8, (sm / 6) as u8));
    }
    assert_eq!(order.get(MAX_TPCS), None);
    let tables = full_gp100.distributor_tables(6).unwrap();
    assert_eq!(tables.sm_count, 30);
    assert_eq!(tables.dist_words().len(), MAX_DIST_WORDS);

    // Full GP102 (Titan Xp): 6 GPCs x 5 TPCs across 3 PES = 30 SMs.
    let full_gp102 = PesMasks {
        gpcs: 6,
        ppc_nr: 3,
        masks: [[0x09, 0x12, 0x04]; MAX_GPCS],
    };
    let order_102 = full_gp102.sm_order().unwrap();
    assert_eq!(order_102.len(), MAX_TPCS);
    let tables_102 = full_gp102.distributor_tables(6).unwrap();
    assert_eq!(tables_102.sm_count, 30);
    assert_eq!(tables_102.dist_words().len(), MAX_DIST_WORDS);
    let reg_102 = full_gp102.reg_sm_ids(&order_102).unwrap();
    let mut seen = [false; MAX_TPCS];
    for row in &reg_102[..6] {
        for &sm in &row[..5] {
            let sm = sm as usize;
            assert!(sm < MAX_TPCS && !seen[sm]);
            seen[sm] = true;
        }
    }
    assert!(seen.iter().all(|&s| s));
}

#[test]
fn edge_cases_empty_pes_fused_gpc_and_invalid_masks() {
    // Empty PES slots (PES 0 empty, PES 1 empty, PES 1&2 empty) are valid as long as every
    // active GPC retains at least one TPC.
    let empty_pes = PesMasks {
        gpcs: 3,
        ppc_nr: 3,
        masks: [
            [0x00, 0x05, 0x02], // PES 0 empty; PES 1={0,2}, PES 2={1} -> logical: 0->0, 1->2, 2->1
            [0x05, 0x00, 0x02], // PES 1 empty; PES 0={0,2}, PES 2={1} -> logical: 0->0, 1->2, 2->1
            [0x07, 0x00, 0x00], // PES 1 & 2 empty -> identity
            [0; 3],
            [0; 3],
            [0; 3],
        ],
    };
    assert!(empty_pes.valid());
    assert_eq!(empty_pes.logical_tpc(0, 0), Some(0));
    assert_eq!(empty_pes.logical_tpc(0, 1), Some(2));
    assert_eq!(empty_pes.logical_tpc(0, 2), Some(1));
    assert_eq!(empty_pes.logical_tpc(1, 0), Some(0));
    assert_eq!(empty_pes.logical_tpc(1, 1), Some(2));
    assert_eq!(empty_pes.logical_tpc(1, 2), Some(1));
    let order = empty_pes.sm_order().unwrap();
    assert_eq!(order.len(), 9);
    assert!(empty_pes.distributor_tables(6).is_some());
    assert!(empty_pes.reg_sm_ids(&order).is_some());

    // A GPC with all TPCs fused off must be rejected cleanly (no divide-by-zero).
    let mut fused_gpc = GTX_1080_TI;
    fused_gpc.masks[5] = [0, 0, 0];
    assert!(!fused_gpc.valid());
    assert_eq!(fused_gpc.sm_order(), None);
    assert_eq!(fused_gpc.distributor_tables(6), None);

    // Overlapping PES masks within a GPC.
    let mut overlap_01 = GTX_1080_TI;
    overlap_01.masks[2] = [0x09, 0x13, 0x04];
    assert_eq!(overlap_01.sm_order(), None);
    let mut overlap_02 = GTX_1080_TI;
    overlap_02.masks[2] = [0x09, 0x12, 0x05];
    assert_eq!(overlap_02.sm_order(), None);

    // Bit >= MAX_TPCS_PER_GPC (bit 5).
    let mut wide = GTX_1080_TI;
    wide.masks[0][0] = 0x21;
    assert_eq!(wide.sm_order(), None);

    // Non-zero mask beyond ppc_nr.
    let mut extra_pes = P100_09;
    extra_pes.masks[0][2] = 0x04;
    assert!(!extra_pes.valid());
    assert_eq!(extra_pes.sm_order(), None);

    // Invalid counts.
    assert_eq!(
        PesMasks {
            gpcs: 0,
            ppc_nr: 1,
            masks: [[0; 3]; 6]
        }
        .sm_order(),
        None
    );
    assert_eq!(
        PesMasks {
            gpcs: 7,
            ppc_nr: 1,
            masks: [[1, 0, 0]; 6]
        }
        .sm_order(),
        None
    );
    assert_eq!(
        PesMasks {
            gpcs: 1,
            ppc_nr: 0,
            masks: [[1, 0, 0]; 6]
        }
        .sm_order(),
        None
    );
    assert_eq!(
        PesMasks {
            gpcs: 1,
            ppc_nr: 4,
            masks: [[1, 0, 0]; 6]
        }
        .sm_order(),
        None
    );

    // Out-of-bounds logical_tpc and distributor table bounds/overflow.
    assert_eq!(GTX_1080_TI.logical_tpc(6, 0), None);
    assert_eq!(GTX_1080_TI.logical_tpc(0, 8), None);
    assert_eq!(GTX_1080_TI.distributor_tables(0), None);
    assert_eq!(GTX_1080_TI.distributor_tables(u32::MAX), None);
    // gpc_stride = 12 puts GPC 5, pes_tpc 4 at slot 5 + 12 = 17 >= 16.
    assert_eq!(GTX_1080_TI.distributor_tables(12), None);
}
