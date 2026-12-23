//! The verbatim Linux functions and the kernel services they call, backed by the modelled device.
use crate::fixture::{Config, Device, Files, SCRATCH_BYTES as FIXTURE_SCRATCH_BYTES};
use core::ffi::c_void;
use core::ptr::NonNull;
use nv_rs_core::gp10x_firmware_file;
use nv_rs_core::gpu::{
    acr_inputs::{FLUSH_ADDRESS_REGISTER, FLUSH_ADDRESS_SHIFT, FLUSH_BYTES},
    gp107_acr::{AcrFirmware, StockLoad},
    gp107_pmu_init::Framebuffer,
    gp107_sec2::GP107_SEC2 as SEC2,
    gp107_wpr::{self, GraphicsFirmware, Sec2Firmware},
    legacy_hal::chip::ChipId,
};
use std::cell::RefCell;

thread_local! {
    pub static DEVICE: RefCell<Option<Device>> = const { RefCell::new(None) };
    pub static NOTES: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) };
    static FILES: RefCell<Files> = RefCell::new(Files::new());
}

pub fn device<T>(f: impl FnOnce(&mut Device) -> T) -> T {
    DEVICE.with(|d| f(d.borrow_mut().as_mut().expect("device")))
}

pub fn install(config: &Config) {
    DEVICE.with(|d| *d.borrow_mut() = Some(Device::new(config.clone())));
    NOTES.with(|n| n.borrow_mut().clear());
    FILES.with(|f| *f.borrow_mut() = Files::of(config.pair));
}

pub fn take_device() -> Device {
    DEVICE.with(|d| d.borrow_mut().take().expect("device"))
}

// ---- kernel services

unsafe fn nv_rs_bringup_note(_: *mut c_void, stage: u32, value: u32) {
    NOTES.with(|n| n.borrow_mut().push((stage, value)));
}
unsafe fn nv_rs_pci_bus_master(_: *mut c_void, enabled: bool) -> i32 {
    device(|d| d.bus_master(enabled)).err().unwrap_or(0)
}
unsafe fn nv_rs_pci_quiesce_dma(_: *mut c_void) -> i32 {
    device(Device::quiesce).err().unwrap_or(0)
}
// The register lease already excludes other users here; the Windows aperture takes its lock at
// the same place and the tests check that separately.
unsafe fn nv_rs_pci_pramin_lock(_: *mut c_void) {}
unsafe fn nv_rs_pci_pramin_unlock(_: *mut c_void) {}
unsafe fn nv_rs_os_busy_us(us: u32) {
    device(|d| d.delay(us));
}
unsafe fn nv_rs_os_schedule_tick() {
    device(|d| d.delay(1000));
}
unsafe fn nv_rs_rom_buffer_alloc(bytes: usize) -> *mut c_void {
    let mut words = vec![0u64; bytes.div_ceil(8) + 1].into_boxed_slice();
    words[0] = words.len() as u64;
    unsafe { Box::into_raw(words).cast::<u64>().add(1).cast() }
}
unsafe fn nv_rs_rom_buffer_free(buffer: *mut c_void) {
    unsafe {
        let start = buffer.cast::<u64>().sub(1);
        let words = *start as usize;
        drop(Box::from_raw(core::ptr::slice_from_raw_parts_mut(
            start, words,
        )));
    }
}

pub struct LockedGpuRegisters;
impl LockedGpuRegisters {
    fn read(&mut self, offset: u32) -> Result<u32, i32> {
        Ok(device(|d| d.read(offset)))
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), i32> {
        device(|d| d.write(offset, value));
        Ok(())
    }
    fn pci_token(&self) -> *mut c_void {
        core::ptr::without_provenance_mut(1)
    }
}

pub struct GpuLease;
impl GpuLease {
    unsafe fn lock_register_io(&self) -> Result<LockedGpuRegisters, i32> {
        Ok(LockedGpuRegisters)
    }
}

struct BackendError(i32);
struct Backing;
struct DeviceMapping {
    address: u64,
}
struct LinuxDma(u64);
impl LinuxDma {
    unsafe fn from_owned_pci(_: *mut c_void, bits: u32) -> Result<Self, BackendError> {
        assert_eq!(bits, 32);
        Ok(Self(0))
    }
    fn allocate(&mut self, bytes: u64, alignment: u64) -> Result<Backing, BackendError> {
        assert_eq!((bytes, alignment), (0x1000, 0x1000));
        self.0 = device(Device::allocate_page).map_err(BackendError)?;
        Ok(Backing)
    }
    fn map(&mut self, _: &Backing) -> Result<DeviceMapping, BackendError> {
        Ok(DeviceMapping { address: self.0 })
    }
    fn unmap(&mut self, _: &Backing, _: &DeviceMapping) -> Result<(), BackendError> {
        Ok(())
    }
    fn release(&mut self, _: &Backing) -> Result<(), BackendError> {
        device(|d| d.event(b'F'));
        Ok(())
    }
    fn close_in_place(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
}

struct FirmwareBytes(Vec<u8>);
impl FirmwareBytes {
    unsafe fn request(_: *mut c_void, path: &[u8]) -> Result<Self, i32> {
        let name = core::str::from_utf8(path)
            .unwrap()
            .strip_prefix("nvidia/gp104/")
            .and_then(|name| name.strip_suffix(".bin\0"))
            .unwrap();
        if name == "nvdec/scrubber" {
            let missing = device(|d| {
                d.event(b'B');
                d.config.scrubber_missing
            });
            if missing {
                return Err(-2);
            }
        }
        FILES.with(|files| {
            files
                .borrow()
                .by_name(name)
                .map(|b| Self(b.to_vec()))
                .ok_or(-2)
        })
    }
    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

// ---- parts of the PMU and graphics branches that the ACR functions name

mod pmu {
    pub struct SessionStorage;
    impl SessionStorage {
        pub fn allocate(_: super::Framebuffer) -> Result<Self, i32> {
            unreachable!()
        }
        pub fn get(&mut self) -> &mut Self {
            self
        }
        pub fn stop_runtime_clock(
            &mut self,
            _: &mut super::Aperture<'_>,
            _: &mut RuntimeClock,
        ) -> Result<(), i32> {
            unreachable!()
        }
        pub fn stop(&mut self, _: &mut super::Aperture<'_>) -> Result<(), i32> {
            unreachable!()
        }
    }
    pub struct RuntimeClock;
    pub struct ClockState;
    pub fn verify_clock_state(
        _: &mut super::LockedGpuRegisters,
        _: &ClockState,
    ) -> Result<(), nv_rs_abi::NvStatus> {
        unreachable!()
    }
    pub fn errno(_: nv_rs_abi::NvStatus) -> i32 {
        unreachable!()
    }
}
struct ScratchChannel;
impl ScratchChannel {
    fn stop(&self, _: &mut LockedGpuRegisters) -> Result<(), i32> {
        unreachable!()
    }
    fn restore_mmu(&self, _: &mut LockedGpuRegisters) -> Result<(), i32> {
        unreachable!()
    }
}
unsafe fn compose_pmu_shadow(
    _: *mut c_void,
    _: GraphicsFirmware<'_>,
    _: GraphicsFirmware<'_>,
    _: PmuFirmwareRegisters,
    _: u64,
) -> Result<ImageBuffer, i32> {
    unreachable!()
}
unsafe fn request_nvidia_acr(_: *mut c_void) -> Result<LoadUcode, i32> {
    unreachable!()
}
/// The Linux value covers the graphics scratch area; a small one keeps the traces short. The
/// port takes it as an argument.
const SCRATCH_BYTES: usize = FIXTURE_SCRATCH_BYTES as usize;
const GRAPHICS_LEAVES: u64 = 8;

include!("verbatim.rs");

// ---- drivers

use crate::fixture::{Codes, GRAPHICS_ENABLE, NOT_RUN};

fn code(result: Result<(), i32>) -> i32 {
    result.err().unwrap_or(0)
}

fn errno(error: Gp107ClockRunError) -> i32 {
    match error {
        Gp107ClockRunError::Fallback(error) | Gp107ClockRunError::Fatal(error) => error,
    }
}

/// Prepare, load, restore, with the apertures opened and closed as `run_runtime_inner` and
/// `stop` do it. The graphics start is reduced to its effect on the teardown.
pub fn cycle(config: &Config) -> Codes {
    let mut codes = Codes {
        prepare: NOT_RUN,
        load: NOT_RUN,
        restore: NOT_RUN,
    };
    let protected = config.shadow + u64::from(REGION_BYTES);
    let pci = core::ptr::without_provenance_mut(1);
    let firmware =
        match unsafe { prepare(ChipId::Gp104, pci, config.shadow, protected, config.debug) } {
            Ok(firmware) => firmware,
            Err(error) => {
                codes.prepare = error;
                return codes;
            }
        };
    let mut guard = LockedGpuRegisters;
    let mut aperture = match Aperture::open(&mut guard) {
        Ok(aperture) => aperture,
        Err(error) => {
            codes.prepare = error;
            return codes;
        }
    };
    let mut cycle = match ActiveAcrCycle::prepare(
        firmware,
        &mut aperture,
        config.shadow,
        config.fb_bytes,
        GpuLease,
        None,
    ) {
        Ok(cycle) => cycle,
        Err(error) => {
            codes.prepare = code(aperture.close().and(Err(errno(error))));
            return codes;
        }
    };
    codes.prepare = 0;
    if let Err(error) = cycle.load_acr(&mut aperture) {
        codes.load = error;
        let restored = cycle.restore(&mut aperture);
        codes.restore = code(aperture.close().and(restored));
        return codes;
    }
    codes.load = code(aperture.close());
    if codes.load != 0 {
        return codes;
    }
    if config.graphics {
        cycle.state.graphics_state = Some(GRAPHICS_ENABLE);
    }
    codes.restore = code((|| {
        let mut aperture = Aperture::open(&mut guard)?;
        let restored = cycle.restore(&mut aperture);
        aperture.close().and(restored)
    })());
    codes
}

/// The errno, the failure kind the function notes (0 when it did not get that far), and the
/// scrubber mailbox it notes.
pub fn scrub() -> (i32, u32, u32) {
    let result = code(unsafe { scrub_protected_video(&GpuLease, ChipId::Gp104) });
    let note = |stage| {
        NOTES.with(|n| {
            let notes = n.borrow();
            notes.iter().find(|n| n.0 == stage).map_or(0, |n| n.1)
        })
    };
    (result, note(0x4c47_0230), note(0x4c47_0231))
}

pub fn bounds() -> [(u64, u64); 2] {
    wpr_bounds(&mut LockedGpuRegisters).unwrap()
}

pub fn avoid(start: u64, end: u64) -> i32 {
    code(avoid_protected(&mut LockedGpuRegisters, start, end))
}

pub fn validate(acr: &AcrFirmware<'_>) -> bool {
    validate_acr_dma(acr).is_ok()
}

/// `gp10x_vpr_scrub::scrub` on one file, without the check whether it is required.
pub fn scrub_file(file: &[u8]) {
    let mut guard = LockedGpuRegisters;
    let mut io = ScrubIo {
        guard: &mut guard,
        error: -5,
    };
    let _ = nv_rs_core::gpu::gp10x_vpr_scrub::scrub(&mut io, file);
}
