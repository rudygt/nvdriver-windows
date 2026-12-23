//! `DxgkDdiStartDevice` admission gate: decides, from the probed `PMC_BOOT_42` identity, whether
//! this miniport has a start path for the adapter at all, and formats the `nvwin_klog.txt` line
//! that names the chip when it does not.
//!
//! Only `ArchFamily::Blackwell2` has a live start path today (`GspRuntimeSession::try_start_live`
//! returns `NV_ERR_NOT_SUPPORTED` for every other family before any GSP boot step; it only reads
//! `NV_USABLE_FB_SIZE_IN_MB` first). The old path then still ran the `GspFlr` reset and retry. Reporting
//! `STATUS_SUCCESS` for any other family left VidMm initialising a half-started adapter, which
//! bugchecked `0x7E` in `dxgmms2!VIDMM_GLOBAL::InitPagingProcessVaSpace` on GA106 (issue #55).

use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::pre_gsp::state_probe::{
    format_probe_line, PreGspStateProbe, ProbeLine, PROBE_LINE_CAP,
};
use crate::gpu::{MmioAccess, ProbedIdentity};
use nv_win_abi::NtStatus;

/// NTSTATUS `DxgkDdiStartDevice` returns for an adapter it has no start path for.
///
/// `STATUS_NOT_SUPPORTED` (`0xC00000BB`): the WDK contract only requires "one of the error codes
/// defined in Ntstatus.h" on failure; this is the status the miniport already uses for an
/// unsupported request, and the one the #55 GA106 Hyper-V DDA run reported as giving Code 43
/// with no bugcheck.
pub const fn unsupported_start_status() -> NtStatus {
    NtStatus::NOT_SUPPORTED
}

/// Why `DxgkDdiStartDevice` refuses an adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsupportedReason {
    /// Maxwell/Pascal/Volta: no pre-GSP (devinit/ACR/PMU/FECS) start path is wired into StartDevice.
    NoPreGspStartPath,
    /// GSP-era family other than `Blackwell2`: no GSP-RM boot sequence is wired for it yet.
    NoGspBootPath,
}

impl UnsupportedReason {
    /// Stable numeric code for the `StartUnsup` klog record.
    pub const fn code(self) -> u32 {
        match self {
            Self::NoPreGspStartPath => 1,
            Self::NoGspBootPath => 2,
        }
    }

    const fn text(self) -> &'static [u8] {
        match self {
            Self::NoPreGspStartPath => b"no pre-GSP StartDevice path",
            Self::NoGspBootPath => b"no GSP-RM boot path for this family",
        }
    }
}

/// Result of the StartDevice admission gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartGate {
    /// Run the existing live GSP-RM boot (FSP wait, WPR2 guard, `try_start_live`, `GspFlr` retry).
    LiveGspBoot,
    /// Fail StartDevice before any boot attempt or reset.
    Unsupported(UnsupportedReason),
}

/// Must stay in lockstep with the family check at the top of `GspRuntimeSession::try_start_live`.
pub const fn start_device_gate(family: ArchFamily) -> StartGate {
    match family {
        ArchFamily::Blackwell2 => StartGate::LiveGspBoot,
        f if f.is_pre_gsp() => StartGate::Unsupported(UnsupportedReason::NoPreGspStartPath),
        _ => StartGate::Unsupported(UnsupportedReason::NoGspBootPath),
    }
}

/// Kernel operation the StartDevice refusal needs (`kernel-wddm` implements it over klog and
/// `DbgPrintEx`; host tests record it). Teardown is not part of the gate: the error status
/// returns through `finish_start`, whose `stop_runtime` is the one failed-start unwind.
pub trait StartRefusalOps {
    /// BAR0 register access, still mapped while the refusal is logged.
    type Bar0: MmioAccess;
    /// Shared (read-only) view of the BAR0 mapping: the probe can only read.
    fn bar0(&self) -> &Self::Bar0;
    /// Emit the diagnostic records for a refused adapter (`line` is ASCII, not NUL-terminated).
    fn log_unsupported(
        &mut self,
        identity: &ProbedIdentity,
        reason: UnsupportedReason,
        status: NtStatus,
        line: &[u8],
    );
    /// Emit one read-only pre-GSP state probe line (`line` is ASCII, not NUL-terminated).
    fn log_pre_gsp_probe(&mut self, line: &[u8]);
}

/// StartDevice admission step, run right after the `PMC_BOOT_42` probe and before any GSP boot
/// step, FLR/SBR or GSP DMA.
///
/// - Admitted (`Blackwell2`): returns `Ok(())` and touches nothing; StartDevice continues unchanged.
/// - Refused: logs the named chip line; for pre-GSP families (Maxwell/Pascal/Volta) also logs the
///   read-only card-state probe ([`log_pre_gsp_state`]: BAR0 reads only, no writes); then returns
///   the NTSTATUS StartDevice must return.
///
/// Out of line so the 128-byte line buffer never lands in StartDevice's own stack frame.
#[inline(never)]
pub fn admit_or_refuse(
    identity: &ProbedIdentity,
    ops: &mut impl StartRefusalOps,
) -> Result<(), NtStatus> {
    let StartGate::Unsupported(reason) = start_device_gate(identity.arch_family) else {
        return Ok(());
    };
    let status = unsupported_start_status();
    let mut line = [0u8; UNSUPPORTED_LINE_CAP];
    let n = format_unsupported_line(identity, reason, &mut line);
    ops.log_unsupported(identity, reason, status, &line[..n]);
    if reason == UnsupportedReason::NoPreGspStartPath {
        log_pre_gsp_state(ops);
    }
    Err(status)
}

/// Reads the pre-GSP card state through the still-mapped BAR0 (shared borrow: reads only) and logs
/// it as two lines. PASSIVE_LEVEL, no waits. Out of line so its 160-byte line buffer and the
/// 40-byte probe stay out of [`admit_or_refuse`]'s frame.
#[inline(never)]
pub fn log_pre_gsp_state(ops: &mut impl StartRefusalOps) {
    let probe = PreGspStateProbe::read(ops.bar0());
    let mut line = [0u8; PROBE_LINE_CAP];
    for which in [ProbeLine::Card, ProbeLine::Protection] {
        let n = format_probe_line(&probe, which, &mut line);
        ops.log_pre_gsp_probe(&line[..n]);
    }
}

/// Human-readable family name for diagnostics.
pub const fn family_name(family: ArchFamily) -> &'static str {
    match family {
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 => "Maxwell",
        ArchFamily::Pascal => "Pascal",
        ArchFamily::Volta => "Volta",
        ArchFamily::Turing => "Turing",
        ArchFamily::Ampere => "Ampere",
        ArchFamily::Hopper => "Hopper",
        ArchFamily::Ada => "Ada",
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 => "Blackwell",
        ArchFamily::Rubin => "Rubin",
    }
}

/// Discrete-GPU chip codename for a `PMC_BOOT_42` chip ID (`architecture | implementation`).
///
/// Every entry is the discrete-GPU subset of the public chipset table in Linux nouveau
/// (`drivers/gpu/drm/nouveau/nvkm/engine/device/base.c`, `nvXXX_chipset = { .name = ... }`,
/// torvalds/linux master, checked 2026-12-15). Tegra parts are left out. Unknown IDs return `None`
/// and the diagnostic line falls back to `chip`.
pub const fn chip_codename(chip_id: u32) -> Option<&'static str> {
    Some(match chip_id {
        0x117 => "GM107",
        0x118 => "GM108",
        0x120 => "GM200",
        0x124 => "GM204",
        0x126 => "GM206",
        0x130 => "GP100",
        0x132 => "GP102",
        0x134 => "GP104",
        0x136 => "GP106",
        0x137 => "GP107",
        0x138 => "GP108",
        0x140 => "GV100",
        0x162 => "TU102",
        0x164 => "TU104",
        0x166 => "TU106",
        0x167 => "TU117",
        0x168 => "TU116",
        0x170 => "GA100",
        0x172 => "GA102",
        0x173 => "GA103",
        0x174 => "GA104",
        0x176 => "GA106",
        0x177 => "GA107",
        0x180 => "GH100",
        0x192 => "AD102",
        0x193 => "AD103",
        0x194 => "AD104",
        0x196 => "AD106",
        0x197 => "AD107",
        0x1a0 => "GB100",
        0x1a2 => "GB102",
        0x1b2 => "GB202",
        0x1b3 => "GB203",
        0x1b5 => "GB205",
        0x1b6 => "GB206",
        0x1b7 => "GB207",
        _ => return None,
    })
}

/// Capacity of the buffer [`format_unsupported_line`] writes into (fits `klog::record_str`'s
/// 160-byte cap with room to spare; lives on the caller's stack, well under the 1,024 B budget).
pub const UNSUPPORTED_LINE_CAP: usize = 128;

struct LineWriter<'a> {
    buf: &'a mut [u8; UNSUPPORTED_LINE_CAP],
    len: usize,
}

impl LineWriter<'_> {
    fn push(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.len == self.buf.len() {
                return;
            }
            self.buf[self.len] = b;
            self.len += 1;
        }
    }

    fn push_hex(&mut self, val: u32) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        self.push(b"0x");
        let mut started = false;
        for i in (0..8).rev() {
            let nib = ((val >> (i * 4)) & 0xf) as usize;
            if nib != 0 || started || i == 0 {
                started = true;
                self.push(&[HEX[nib]]);
            }
        }
    }
}

/// Formats `"<Family> <CHIP> (chip_id 0x...) not yet supported: <reason>; failing StartDevice"`
/// into `buf` and returns the number of bytes written (ASCII, no terminator).
pub fn format_unsupported_line(
    identity: &ProbedIdentity,
    reason: UnsupportedReason,
    buf: &mut [u8; UNSUPPORTED_LINE_CAP],
) -> usize {
    let chip_id = identity.boot_id.chip_id;
    let mut w = LineWriter { buf, len: 0 };
    w.push(family_name(identity.arch_family).as_bytes());
    w.push(b" ");
    match chip_codename(chip_id) {
        Some(name) => w.push(name.as_bytes()),
        None => w.push(b"chip"),
    }
    w.push(b" (chip_id ");
    w.push_hex(chip_id);
    w.push(b") not yet supported: ");
    w.push(reason.text());
    w.push(b"; failing StartDevice");
    w.len
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::chip_arch::{NV_PMC_BOOT_0, NV_PMC_BOOT_42};
    use crate::gpu::pre_gsp::state_probe::tests::{FakeBar0, GP102_COLD, GP102_POSTED};
    use crate::gpu::{AdapterLifecycle, GpuAdapter, MmioAccess};
    use nv_win_abi::wddm::PciResourceBar;

    struct Mmio {
        boot42: u32,
    }

    impl MmioAccess for Mmio {
        fn read32(&self, offset: u32) -> u32 {
            match offset {
                NV_PMC_BOOT_0 => 0,
                NV_PMC_BOOT_42 => self.boot42,
                _ => 0,
            }
        }
        fn write32(&mut self, _offset: u32, _value: u32) {}
    }

    const BAR0: PciResourceBar = PciResourceBar {
        bar_index: 0,
        flags: 0,
        physical_address: 0xf600_0000,
        size: 0x0100_0000,
    };

    // GTX 1080 Ti: GP102-A1 (`chip_id 0x132`, PCI `10de:1b06`).
    const GP102: Mmio = Mmio {
        boot42: (0x132 << 20) | (0xa << 16) | (0x1 << 12),
    };
    // RTX 5090: GB202-A1 (`chip_id 0x1b2`, PCI `10de:2b85`).
    const GB202: Mmio = Mmio {
        boot42: (0x1b2 << 20) | (0xa << 16) | (0x1 << 12),
    };

    fn line(identity: &ProbedIdentity) -> ([u8; UNSUPPORTED_LINE_CAP], usize) {
        let StartGate::Unsupported(reason) = start_device_gate(identity.arch_family) else {
            panic!("expected an unsupported family");
        };
        let mut buf = [0u8; UNSUPPORTED_LINE_CAP];
        let n = format_unsupported_line(identity, reason, &mut buf);
        (buf, n)
    }

    #[test]
    fn only_blackwell2_is_admitted_to_live_start() {
        use ArchFamily::*;
        assert_eq!(start_device_gate(Blackwell2), StartGate::LiveGspBoot);
        for f in [Maxwell1, Maxwell2, Pascal, Volta] {
            assert_eq!(
                start_device_gate(f),
                StartGate::Unsupported(UnsupportedReason::NoPreGspStartPath)
            );
        }
        for f in [Turing, Ampere, Hopper, Ada, Blackwell1, Rubin] {
            assert_eq!(
                start_device_gate(f),
                StartGate::Unsupported(UnsupportedReason::NoGspBootPath)
            );
        }
    }

    #[test]
    fn gtx_1080_gp104_is_identified_but_has_no_live_start_path() {
        // Synthetic BOOT42. PCI subsystem IDs from the ASUS Strix and the
        // nvdriver Linux docs/FIELD-REPORT-gtx-1080-gp104.md Founders Edition.
        let gp104 = Mmio {
            boot42: 0x134 << 20,
        };
        for subsystem in [0x85aa_1043u32, 0x119e_10de] {
            let mut header = [0u8; 256];
            header[..4].copy_from_slice(&0x1b80_10deu32.to_le_bytes());
            header[0x2c..0x30].copy_from_slice(&subsystem.to_le_bytes());
            let pci = crate::gpu::startup::PciIdentity::from_header(&header);
            assert_eq!(pci.subsystem, (subsystem >> 16) as u16);
            let mut adapter = GpuAdapter::new_added();
            let id = adapter
                .start_with_pci(
                    BAR0,
                    PciResourceBar::default(),
                    PciResourceBar::default(),
                    &gp104,
                    Some(&header),
                )
                .unwrap();
            assert_eq!(adapter.pci_device_id, 0x1b80);
            assert_eq!(id.pci.device, 0x1b80);
            assert_eq!(id.pci.subsystem, subsystem);
            assert_eq!(id.boot_id.chip_id, 0x134);
            assert_eq!(id.arch_family, ArchFamily::Pascal);
            assert_eq!(id.gsp_firmware, None);
            let (buf, n) = line(&id);
            assert_eq!(
                &buf[..n],
                b"Pascal GP104 (chip_id 0x134) not yet supported: no pre-GSP StartDevice path; failing StartDevice"
            );
            adapter.stop();
            assert_eq!(adapter.lifecycle, AdapterLifecycle::Stopped);
        }
    }

    #[test]
    fn gp102_probe_is_refused_with_named_klog_line_and_unwinds() {
        let mut adapter = GpuAdapter::new_added();
        let id = adapter
            .start_with_bars_mmio(
                BAR0,
                PciResourceBar::default(),
                PciResourceBar::default(),
                &GP102,
            )
            .unwrap();
        assert_eq!(id.arch_family, ArchFamily::Pascal);
        assert_eq!(id.boot_id.chip_id, 0x132);
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Started);

        let (buf, n) = line(&id);
        assert_eq!(
            &buf[..n],
            b"Pascal GP102 (chip_id 0x132) not yet supported: no pre-GSP StartDevice path; failing StartDevice"
        );

        // StartDevice failure unwind (`finish_start` -> `stop_runtime` -> `GpuAdapter::stop`):
        // the adapter must not stay `Started`.
        adapter.stop();
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Stopped);
        // PnP may retry StartDevice on the same context: the probe runs again and is refused again.
        let again = adapter
            .start_with_bars_mmio(
                BAR0,
                PciResourceBar::default(),
                PciResourceBar::default(),
                &GP102,
            )
            .unwrap();
        assert!(matches!(
            start_device_gate(again.arch_family),
            StartGate::Unsupported(_)
        ));
        adapter.stop();
        // ... and DxgkDdiRemoveDevice still completes the lifecycle.
        adapter.remove();
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Removed);
    }

    #[test]
    fn ga106_from_issue_55_is_refused() {
        let ga106 = Mmio {
            boot42: (0x176 << 20) | (0xa << 16) | (0x1 << 12),
        };
        let mut adapter = GpuAdapter::new_added();
        let id = adapter
            .start_with_bars_mmio(
                BAR0,
                PciResourceBar::default(),
                PciResourceBar::default(),
                &ga106,
            )
            .unwrap();
        let (buf, n) = line(&id);
        assert_eq!(
            &buf[..n],
            b"Ampere GA106 (chip_id 0x176) not yet supported: no GSP-RM boot path for this family; failing StartDevice"
        );
    }

    #[test]
    fn gb202_start_is_unchanged() {
        let mut adapter = GpuAdapter::new_added();
        let id = adapter
            .start_with_bars_mmio(
                BAR0,
                PciResourceBar::default(),
                PciResourceBar::default(),
                &GB202,
            )
            .unwrap();
        assert_eq!(id.arch_family, ArchFamily::Blackwell2);
        assert_eq!(id.gsp_firmware, Some("gsp_ga10x.bin"));
        assert_eq!(start_device_gate(id.arch_family), StartGate::LiveGspBoot);
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Started);
        assert_eq!(adapter.identity, Some(id));
    }

    #[test]
    fn unsupported_start_returns_status_not_supported() {
        assert_eq!(unsupported_start_status(), NtStatus::NOT_SUPPORTED);
        assert_eq!(unsupported_start_status().raw() as u32, 0xC000_00BB);
        assert!(
            unsupported_start_status().raw() < 0,
            "must be an NT error status"
        );
    }

    #[test]
    fn unknown_chip_id_falls_back_to_generic_name() {
        assert_eq!(chip_codename(0x1ff), None);
        let mut adapter = GpuAdapter::new_added();
        let unknown_pascal = Mmio {
            boot42: 0x13f << 20,
        };
        let id = adapter
            .start_with_bars_mmio(
                BAR0,
                PciResourceBar::default(),
                PciResourceBar::default(),
                &unknown_pascal,
            )
            .unwrap();
        let (buf, n) = line(&id);
        assert_eq!(
            &buf[..n],
            b"Pascal chip (chip_id 0x13f) not yet supported: no pre-GSP StartDevice path; failing StartDevice"
        );
    }

    #[test]
    fn worst_case_line_fits_and_writer_truncates() {
        // Longest family name, longest reason, widest hex: still well inside the buffer.
        let mut id = GpuAdapter::new_added()
            .start_with_bars_mmio(
                BAR0,
                PciResourceBar::default(),
                PciResourceBar::default(),
                &GB202,
            )
            .unwrap();
        id.boot_id.chip_id = u32::MAX;
        id.arch_family = ArchFamily::Blackwell1;
        let mut buf = [0u8; UNSUPPORTED_LINE_CAP];
        let n = format_unsupported_line(&id, UnsupportedReason::NoGspBootPath, &mut buf);
        assert!(buf[..n].ends_with(b"; failing StartDevice"));
        assert!(n < UNSUPPORTED_LINE_CAP);

        // The writer itself never overruns the buffer.
        let mut big = [0u8; UNSUPPORTED_LINE_CAP];
        let mut w = LineWriter {
            buf: &mut big,
            len: 0,
        };
        w.push(&[b'x'; UNSUPPORTED_LINE_CAP + 40]);
        w.push_hex(0xdead_beef);
        assert_eq!(w.len, UNSUPPORTED_LINE_CAP);
    }

    struct Recorder {
        calls: usize,
        logged: Option<(u32, UnsupportedReason, NtStatus)>,
        line: [u8; UNSUPPORTED_LINE_CAP],
        line_len: usize,
        probe_lines: [([u8; PROBE_LINE_CAP], usize); 2],
        probe_n: usize,
        bar0: FakeBar0,
    }

    impl Recorder {
        fn new() -> Self {
            Self::with_bar0(GP102_COLD)
        }
        fn with_bar0(values: [u32; 10]) -> Self {
            Self {
                calls: 0,
                logged: None,
                line: [0; UNSUPPORTED_LINE_CAP],
                line_len: 0,
                probe_lines: [([0; PROBE_LINE_CAP], 0); 2],
                probe_n: 0,
                bar0: FakeBar0::new(values),
            }
        }
        fn probe_line(&self, i: usize) -> &[u8] {
            &self.probe_lines[i].0[..self.probe_lines[i].1]
        }
    }

    impl StartRefusalOps for Recorder {
        type Bar0 = FakeBar0;
        fn bar0(&self) -> &FakeBar0 {
            &self.bar0
        }
        fn log_pre_gsp_probe(&mut self, line: &[u8]) {
            let slot = &mut self.probe_lines[self.probe_n];
            slot.0[..line.len()].copy_from_slice(line);
            slot.1 = line.len();
            self.probe_n += 1;
        }
        fn log_unsupported(
            &mut self,
            identity: &ProbedIdentity,
            reason: UnsupportedReason,
            status: NtStatus,
            line: &[u8],
        ) {
            self.calls += 1;
            self.logged = Some((identity.boot_id.chip_id, reason, status));
            self.line[..line.len()].copy_from_slice(line);
            self.line_len = line.len();
        }
    }

    fn probe(adapter: &mut GpuAdapter, mmio: &Mmio) -> ProbedIdentity {
        adapter
            .start_with_bars_mmio(
                BAR0,
                PciResourceBar::default(),
                PciResourceBar::default(),
                mmio,
            )
            .unwrap()
    }

    #[test]
    fn startdevice_gp102_fails_not_supported_and_logs_once() {
        let mut adapter = GpuAdapter::new_added();
        let id = probe(&mut adapter, &GP102);
        let mut ops = Recorder::new();
        assert_eq!(admit_or_refuse(&id, &mut ops), Err(NtStatus::NOT_SUPPORTED));
        assert_eq!(ops.calls, 1);
        assert_eq!(
            ops.logged,
            Some((
                0x132,
                UnsupportedReason::NoPreGspStartPath,
                NtStatus::NOT_SUPPORTED
            ))
        );
        assert!(
            ops.line[..ops.line_len].starts_with(b"Pascal GP102 (chip_id 0x132) not yet supported")
        );
        // Pre-GSP refusal logs the two read-only probe lines, with zero BAR0 writes.
        assert_eq!(ops.probe_n, 2);
        assert_eq!(ops.bar0.nwrites, 0, "the refusal path must not write BAR0");
        assert!(ops
            .probe_line(0)
            .starts_with(b"card: boot0=0x132000a1 post=0x00000000 posted=no"));
        assert!(ops.probe_line(1).ends_with(b"(read-only, no index writes)"));

        // The gate does no teardown itself: the failed start is unwound by `stop_runtime`.
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Started);
        adapter.stop();
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Stopped);

        // PnP start retry on the same context: refused again.
        let id = probe(&mut adapter, &GP102);
        let mut ops = Recorder::new();
        assert_eq!(admit_or_refuse(&id, &mut ops), Err(NtStatus::NOT_SUPPORTED));
        assert_eq!(ops.calls, 1);
        adapter.stop();
        adapter.remove();
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Removed);
    }

    #[test]
    fn startdevice_gb202_is_admitted_without_side_effects() {
        let mut adapter = GpuAdapter::new_added();
        let id = probe(&mut adapter, &GB202);
        let mut ops = Recorder::new();
        assert_eq!(admit_or_refuse(&id, &mut ops), Ok(()));
        assert_eq!(ops.calls, 0, "Blackwell2 must not log here");
        assert_eq!(ops.probe_n, 0, "Blackwell2 must not probe");
        assert_eq!(ops.bar0.nwrites, 0);
        assert_eq!(adapter.lifecycle, AdapterLifecycle::Started);
        assert_eq!(adapter.identity, Some(id));
    }

    #[test]
    fn startdevice_refuses_every_non_blackwell2_family() {
        use ArchFamily::*;
        for (chip, family) in [
            (0x124, Maxwell2),
            (0x132, Pascal),
            (0x140, Volta),
            (0x162, Turing),
            (0x176, Ampere),
            (0x180, Hopper),
            (0x192, Ada),
            (0x1a0, Blackwell1),
        ] {
            let mut adapter = GpuAdapter::new_added();
            let id = probe(&mut adapter, &Mmio { boot42: chip << 20 });
            assert_eq!(id.arch_family, family);
            let mut ops = Recorder::new();
            assert_eq!(admit_or_refuse(&id, &mut ops), Err(NtStatus::NOT_SUPPORTED));
            assert_eq!(ops.calls, 1);
            // Pre-GSP families add the two read-only probe lines; GSP-era families log only the
            // refusal line.
            assert_eq!(ops.probe_n, if family.is_pre_gsp() { 2 } else { 0 });
            assert_eq!(ops.bar0.nwrites, 0);
        }
    }

    #[test]
    fn startdevice_gp102_posted_probe_is_logged_then_refused() {
        let mut adapter = GpuAdapter::new_added();
        let id = probe(&mut adapter, &GP102);
        let mut ops = Recorder::with_bar0(GP102_POSTED);
        assert_eq!(admit_or_refuse(&id, &mut ops), Err(NtStatus::NOT_SUPPORTED));
        assert_eq!(ops.calls, 1);
        assert_eq!(ops.probe_n, 2);
        assert_eq!(ops.bar0.nwrites, 0);
        assert_eq!(
            ops.probe_line(0),
            b"card: boot0=0x132000a1 post=0x00000002 posted=yes pmc=0x5c6cf1e1 \
fb=0x000000ba vram=11264MiB strap=0x00400080 r10ebb0=0x40210f02"
        );
    }
}
