//! Host-only harness: runs the verbatim Linux nvdriver aaeb3499 GR bring-up (see extract.py)
//! against the software model that the Windows tests also use, and writes what it did to
//! `out/gr_vectors.rs`.
#![allow(dead_code, unused_imports, unused_unsafe, clippy::all)]

#[path = "../../../src/nvidia/src/gpu/pascal/gr_model.rs"]
mod gr_model;

#[path = "verbatim/gp107_firmware.rs"]
mod gp107_firmware;
#[path = "verbatim/gp107_gr.rs"]
mod gp107_gr;

use core::ffi::c_void;
use std::cell::RefCell;

thread_local! {
    /// The device every access below goes to.
    pub static MODEL: RefCell<gr_model::Model> =
        RefCell::new(gr_model::Model::new(&gr_model::full_gp104()));
}

fn model<T>(access: impl FnOnce(&mut gr_model::Model) -> T) -> T {
    MODEL.with(|model| access(&mut model.borrow_mut()))
}

mod clock {
    pub struct LinuxClock;
    impl LinuxClock {
        pub fn monotonic_ns(&mut self) -> u64 {
            crate::model(|model| model.now_us() * 1000)
        }
    }
}

mod gpu {
    use nv_rs_abi::NvStatus;

    pub struct LockedGpuRegisters;
    impl LockedGpuRegisters {
        pub fn read(&mut self, register: u32) -> Result<u32, i32> {
            Ok(crate::model(|model| model.read(register)))
        }
        pub fn write(&mut self, register: u32, value: u32) -> Result<(), i32> {
            crate::model(|model| model.write(register, value));
            Ok(())
        }
        pub fn pci_token(&self) -> *mut core::ffi::c_void {
            1usize as *mut _
        }
    }
    impl nv_rs_core::gpu::registers::RegisterIo for LockedGpuRegisters {
        fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
            self.read(register).map_err(|_| NvStatus(0xffff))
        }
        fn write32(&mut self, register: u32, value: u32) -> Result<(), NvStatus> {
            self.write(register, value).map_err(|_| NvStatus(0xffff))
        }
    }
}

mod firmware_pack {
    /// Serves the synthetic tables under the file names Linux requests.
    pub struct FirmwareBytes(Vec<u8>);
    impl FirmwareBytes {
        pub unsafe fn request(_: *mut core::ffi::c_void, name: &[u8]) -> Result<Self, i32> {
            let name = core::str::from_utf8(name).unwrap();
            let tables = crate::gr_model::tables();
            Ok(Self(match name.rsplit('/').next().unwrap() {
                "sw_nonctx.bin\0" => tables.nonctx,
                "sw_ctx.bin\0" => tables.ctx,
                "sw_bundle_init.bin\0" => tables.bundle,
                "sw_method_init.bin\0" => tables.method,
                _ => return Err(-2),
            }))
        }
        pub fn bytes(&self) -> &[u8] {
            &self.0
        }
    }
}

// The OS services the verbatim code declares as C functions.

#[unsafe(no_mangle)]
extern "C" fn nv_rs_bringup_note(_: *mut c_void, _: u32, _: u32) {}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_os_busy_us(us: u32) {
    model(|model| model.delay(us));
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_os_schedule_tick() {
    model(|model| model.delay(1000));
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_pci_pramin_lock(_: *mut c_void) {
    model(|model| model.lock(b'L'));
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_pci_pramin_unlock(_: *mut c_void) {
    model(|model| model.lock(b'U'));
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_pci_bar1_bytes(_: *mut c_void, bytes: *mut u64) -> i32 {
    unsafe { *bytes = model(|model| model.bar1_bytes()) };
    0
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_pci_bar1_map(_: *mut c_void, offset: u64, bytes: u64) -> i32 {
    model(|model| model.bar1_map(offset, bytes)).map_or(-5, |()| 0)
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_pci_bar1_read32(_: *mut c_void, offset: u64, value: *mut u32) -> i32 {
    match model(|model| model.bar1_read(offset)) {
        Ok(read) => {
            unsafe { *value = read };
            0
        }
        Err(()) => -5,
    }
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_pci_bar1_write32(_: *mut c_void, offset: u64, value: u32) -> i32 {
    model(|model| model.bar1_write(offset, value)).map_or(-5, |()| 0)
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_pci_bar1_unmap(_: *mut c_void) {
    model(|model| model.bar1_unmap());
}

const HEADER: usize = 16;

/// Zeroed, like the kernel's; the size sits in front of the buffer.
#[unsafe(no_mangle)]
extern "C" fn nv_rs_rom_buffer_alloc(bytes: usize) -> *mut c_void {
    let layout = std::alloc::Layout::from_size_align(bytes + HEADER, 16).unwrap();
    unsafe {
        let base = std::alloc::alloc_zeroed(layout);
        base.cast::<usize>().write(bytes);
        base.add(HEADER).cast()
    }
}
#[unsafe(no_mangle)]
extern "C" fn nv_rs_rom_buffer_free(buffer: *mut c_void) {
    unsafe {
        let base = buffer.cast::<u8>().sub(HEADER);
        let bytes = base.cast::<usize>().read();
        let layout = std::alloc::Layout::from_size_align(bytes + HEADER, 16).unwrap();
        std::alloc::dealloc(base, layout);
    }
}

fn main() {
    let vectors = gp107_firmware::generate::vectors();
    let out = concat!(env!("CARGO_MANIFEST_DIR"), "/out");
    std::fs::create_dir_all(out).unwrap();
    std::fs::write(format!("{out}/gr_vectors.rs"), vectors).unwrap();
}
