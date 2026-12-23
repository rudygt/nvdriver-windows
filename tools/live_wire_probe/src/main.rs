//! Wave 14 user-mode live wire probe against stock NVIDIA Windows KMD (`nvlddmkm.sys`).
//!
//! Invokes `gdi32.dll` (`D3DKMTEnumAdapters2`, `D3DKMTCreateDevice`, `D3DKMTQueryAdapterInfo`,
//! `D3DKMTEscape`, `D3DKMTDestroyDevice`, `D3DKMTCloseAdapter`) and `\\.\NvAdminDevice`
//! (`IOCTL 0x08DE0004` adapter enumeration + `IOCTL 0x08DE0008` RM escape) for queries and temporary client checks
//! to verify `nv-win-abi` wire codecs byte-for-byte against live RTX 5090 silicon (`[O]`).

use core::ffi::c_void;
use core::mem::size_of;
use nv_win_abi::wddm::{
    esc_id, NvAdminIoctlHeader, NvlEscapeHeader, RmAlloc21, RmAllocInlineHeader,
    RmControlInlineHeader, IOCTL_NV_ADMIN_ENUM_ADAPTERS, IOCTL_NV_ADMIN_ESCAPE,
    NVL_ESC_CLIENT_SIGNATURE, NVL_ESC_HEADER_BYTES, NVL_ESC_SIGNATURE, NVL_ESC_VERSION_1_2,
    UMDRIVERPRIVATE_SIZE_621, UMDRIVERPRIVATE_VERSION_1_4,
};
use nv_win_abi::{RmFree, Wire};

type NtStatus = i32;
type Handle = *mut c_void;

const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;
const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const FILE_SHARE_READ: u32 = 0x0000_0001;
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
const OPEN_EXISTING: u32 = 3;

const NV01_ROOT_CLIENT: u32 = 0x0000_0041;
const NV01_DEVICE_0: u32 = 0x0000_0080;
const NV20_SUBDEVICE_0: u32 = 0x0000_2080;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3dkmtAdapterInfo {
    h_adapter: u32,
    luid_low: u32,
    luid_high: i32,
    num_of_sources: u32,
    b_present_move_regions_preferred: u32,
}

#[repr(C)]
struct D3dkmtEnumAdapters2 {
    num_adapters: u32,
    _pad: u32,
    p_adapters: *mut D3dkmtAdapterInfo,
}

#[repr(C)]
struct D3dkmtCreateDevice {
    /// x64 WDK `union { D3DKMT_HANDLE hAdapter; VOID* pAdapter; }` = 8 bytes!
    h_adapter: u64,
    flags: u32,
    h_device: u32,
    p_command_buffer: *mut c_void,
    command_buffer_size: u32,
    _pad1: u32,
    p_allocation_list: *mut c_void,
    allocation_list_size: u32,
    _pad2: u32,
    p_patch_location_list: *mut c_void,
    patch_location_list_size: u32,
    _pad3: u32,
}

#[repr(C)]
struct D3dkmtDestroyDevice {
    h_device: u32,
}

#[repr(C)]
struct D3dkmtQueryAdapterInfo {
    h_adapter: u32,
    r#type: u32,
    p_private_driver_data: *mut c_void,
    private_driver_data_size: u32,
    _pad: u32,
}

#[repr(C)]
struct D3dkmtEscape {
    h_adapter: u32,
    h_device: u32,
    r#type: u32,
    flags: u32,
    p_private_driver_data: *mut c_void,
    private_driver_data_size: u32,
    h_context: u32,
}

#[repr(C)]
struct D3dkmtCloseAdapter {
    h_adapter: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3dkmtPhysicalAdapterDeviceIds {
    physical_adapter_index: u32,
    vendor_id: u32,
    device_id: u32,
    sub_vendor_id: u32,
    sub_system_id: u32,
    revision_id: u32,
    bus_type: u32,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3dkmtNodeMetadata {
    node_ordinal_and_adapter_index: u32,
    engine_type: u32,
    friendly_name: [u16; 32],
    flags: u32,
    gpu_mmu_supported: u8,
    io_mmu_supported: u8,
    _pad: [u8; 2],
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn D3DKMTEnumAdapters2(p_enum: *mut D3dkmtEnumAdapters2) -> NtStatus;
    fn D3DKMTCreateDevice(p_data: *mut D3dkmtCreateDevice) -> NtStatus;
    fn D3DKMTDestroyDevice(p_data: *const D3dkmtDestroyDevice) -> NtStatus;
    fn D3DKMTQueryAdapterInfo(p_data: *mut D3dkmtQueryAdapterInfo) -> NtStatus;
    fn D3DKMTEscape(p_data: *const D3dkmtEscape) -> NtStatus;
    fn D3DKMTCloseAdapter(p_data: *const D3dkmtCloseAdapter) -> NtStatus;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: Handle,
    ) -> Handle;
    fn DeviceIoControl(
        h_device: Handle,
        dw_io_control_code: u32,
        lp_in_buffer: *mut c_void,
        n_in_buffer_size: u32,
        lp_out_buffer: *mut c_void,
        n_out_buffer_size: u32,
        lp_bytes_returned: *mut u32,
        lp_overlapped: *mut c_void,
    ) -> i32;
    fn CloseHandle(h_object: Handle) -> i32;
    fn GetLastError() -> u32;
}

fn query_adapter_info_raw(h_adapter: u32, qtype: u32, buf: &mut [u8]) -> NtStatus {
    let mut q = D3dkmtQueryAdapterInfo {
        h_adapter,
        r#type: qtype,
        p_private_driver_data: buf.as_mut_ptr().cast(),
        private_driver_data_size: buf.len() as u32,
        _pad: 0,
    };
    unsafe { D3DKMTQueryAdapterInfo(&mut q) }
}

fn send_escape(h_adapter: u32, h_device: u32, buf: &mut [u8]) -> NtStatus {
    let esc = D3dkmtEscape {
        h_adapter,
        h_device,
        r#type: 0, // D3DKMT_ESCAPE_DRIVERPRIVATE
        flags: 0,
        p_private_driver_data: buf.as_mut_ptr().cast(),
        private_driver_data_size: buf.len() as u32,
        h_context: 0,
    };
    unsafe { D3DKMTEscape(&esc) }
}

fn make_nvl_header(escape_id: u32, total_size: u32, context_id: u32) -> NvlEscapeHeader {
    NvlEscapeHeader {
        signature: NVL_ESC_SIGNATURE,
        version: NVL_ESC_VERSION_1_2,
        size: total_size,
        client_signature: NVL_ESC_CLIENT_SIGNATURE,
        escape_id,
        reserved0: [0; 3],
        context_id,
        reserved1: [0; 3],
    }
}

fn dump_nonzero_dwords(label: &str, data: &[u8], max_entries: usize) {
    println!("  {label} (len=0x{:x}, non-zero dwords):", data.len());
    let mut printed = 0usize;
    let mut total_nz = 0usize;
    for off in (0..data.len() & !3).step_by(4) {
        let v = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        if v != 0 {
            total_nz += 1;
            if printed < max_entries {
                println!("    +0x{off:04x}: 0x{v:08x} ({v})");
                printed += 1;
            }
        }
    }
    if total_nz > printed {
        println!("    ... ({total_nz} total non-zero dwords)");
    }
}

fn dump_ascii(label: &str, bytes: &[u8]) {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let s = String::from_utf8_lossy(&bytes[..end]);
    println!("    {label}: {s:?}");
}

fn send_admin_escape(h: Handle, adapter_id: u32, esc_buf: &mut [u8]) -> Result<u32, u32> {
    let mut ioctl_buf = vec![0u8; NvAdminIoctlHeader::SIZE + esc_buf.len()];
    NvAdminIoctlHeader {
        adapter_id,
        flags: 0,
        escape_size: esc_buf.len() as u32,
    }
    .encode(&mut ioctl_buf[..NvAdminIoctlHeader::SIZE])
    .unwrap();
    ioctl_buf[NvAdminIoctlHeader::SIZE..].copy_from_slice(esc_buf);

    let mut bytes_ret = 0u32;
    let ok = unsafe {
        DeviceIoControl(
            h,
            IOCTL_NV_ADMIN_ESCAPE,
            ioctl_buf.as_mut_ptr().cast(),
            ioctl_buf.len() as u32,
            ioctl_buf.as_mut_ptr().cast(),
            ioctl_buf.len() as u32,
            &mut bytes_ret,
            core::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(unsafe { GetLastError() });
    }
    esc_buf.copy_from_slice(&ioctl_buf[NvAdminIoctlHeader::SIZE..]);
    Ok(bytes_ret)
}

fn probe_admin_rm_control_inline(
    h: Handle,
    adapter_id: u32,
    h_client: u32,
    h_object: u32,
    cmd: u32,
    params_in: &[u8],
    name: &str,
) -> Option<Vec<u8>> {
    let total = NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE + params_in.len();
    let mut buf = vec![0u8; total];
    make_nvl_header(esc_id::RM_CONTROL_INLINE, total as u32, 0)
        .encode(&mut buf[..NVL_ESC_HEADER_BYTES])
        .ok()?;
    RmControlInlineHeader {
        h_client,
        h_object,
        cmd,
        params_size: params_in.len() as u32,
        status: 0,
    }
    .encode(&mut buf[NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE])
    .ok()?;
    buf[NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE..].copy_from_slice(params_in);

    match send_admin_escape(h, adapter_id, &mut buf) {
        Ok(ret) => {
            let hdr = NvlEscapeHeader::decode(&buf[..NVL_ESC_HEADER_BYTES]).ok()?;
            let ch = RmControlInlineHeader::decode(
                &buf[NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE],
            )
            .ok()?;
            let out_params = buf[NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE..].to_vec();
            println!(
                "  [NvAdmin] RM_CONTROL_INLINE 0x{cmd:08x} ({name}, {}B): ret={ret} hdr+0x2c={} rm_status=0x{:08x}",
                params_in.len(),
                hdr.reserved1[2],
                ch.status
            );
            if ch.status == 0 {
                dump_nonzero_dwords(name, &out_params, 20);
            }
            Some(out_params)
        }
        Err(e) => {
            println!("  [NvAdmin] RM_CONTROL_INLINE 0x{cmd:08x} ({name}) FAILED err={e}");
            None
        }
    }
}

fn probe_d3dkmt_rm_control_inline(
    h_adapter: u32,
    h_device: u32,
    h_client: u32,
    h_object: u32,
    cmd: u32,
    params_in: &[u8],
    name: &str,
) -> Option<Vec<u8>> {
    let total = NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE + params_in.len();
    let mut buf = vec![0u8; total];
    make_nvl_header(esc_id::RM_CONTROL_INLINE, total as u32, 0)
        .encode(&mut buf[..NVL_ESC_HEADER_BYTES])
        .ok()?;
    RmControlInlineHeader {
        h_client,
        h_object,
        cmd,
        params_size: params_in.len() as u32,
        status: 0,
    }
    .encode(&mut buf[NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE])
    .ok()?;
    buf[NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE..].copy_from_slice(params_in);

    let nt = send_escape(h_adapter, h_device, &mut buf);
    let hdr = NvlEscapeHeader::decode(&buf[..NVL_ESC_HEADER_BYTES]).ok()?;
    let ch = RmControlInlineHeader::decode(
        &buf[NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE],
    )
    .ok()?;
    let out_params = buf[NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE..].to_vec();
    println!(
        "  [D3DKMT] RM_CONTROL_INLINE 0x{cmd:08x} ({name}, {}B): nt=0x{:08x} hdr+0x2c={} rm_status=0x{:08x}",
        params_in.len(),
        nt as u32,
        hdr.reserved1[2],
        ch.status
    );
    if nt == 0 && ch.status == 0 {
        dump_nonzero_dwords(name, &out_params, 16);
    }
    Some(out_params)
}

mod compare;
mod identity;
mod selection;

fn open_admin() -> Handle {
    let path: Vec<u16> = "\\\\.\\NvAdminDevice\0".encode_utf16().collect();
    unsafe {
        CreateFileW(
            path.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            0,
            core::ptr::null_mut(),
        )
    }
}

fn enumerate(h: Handle, mode: u32) -> (i32, u32, [u8; 0x88]) {
    let mut in_buf = [0u8; 0x88];
    let mut out_buf = [0u8; 0x88];
    in_buf[0..4].copy_from_slice(&mode.to_le_bytes());
    let mut ret = 0u32;
    let ok = unsafe {
        DeviceIoControl(
            h,
            IOCTL_NV_ADMIN_ENUM_ADAPTERS,
            in_buf.as_mut_ptr().cast(),
            in_buf.len() as u32,
            out_buf.as_mut_ptr().cast(),
            out_buf.len() as u32,
            &mut ret,
            core::ptr::null_mut(),
        )
    };
    (ok, ret, out_buf)
}

fn probe_nv_admin_device() -> Option<u32> {
    println!(
        "\n=== [4] \\\\.\\NvAdminDevice (IOCTL 0x{IOCTL_NV_ADMIN_ENUM_ADAPTERS:08X} & 0x{IOCTL_NV_ADMIN_ESCAPE:08X}) ==="
    );
    let h = open_admin();
    if h == INVALID_HANDLE_VALUE || h.is_null() {
        println!(
            "  CreateFileW(\\\\.\\NvAdminDevice) failed: GetLastError={}",
            unsafe { GetLastError() }
        );
        return None;
    }

    // 1. Enumerate adapters via IOCTL 0x08DE0004 (0x88 B in / 0x88 B out)
    let mut found_adapter_id = None;
    for mode in [1u32, 2u32] {
        let (ok, ret, out_buf) = enumerate(h, mode);
        if ok != 0 {
            let count = u32::from_le_bytes(out_buf[4..8].try_into().unwrap());
            let first_id = u32::from_le_bytes(out_buf[8..12].try_into().unwrap());
            println!(
                "  IOCTL 0x08DE0004 (mode={mode}): ok={ok} ret={ret} count={count} first_adapter_id=0x{first_id:08x}"
            );
            dump_nonzero_dwords(&format!("enum_mode_{mode}"), &out_buf, 12);
            if count > 0 && found_adapter_id.is_none() {
                found_adapter_id = Some(first_id);
            }
        } else {
            println!("  IOCTL 0x08DE0004 (mode={mode}): failed err={}", unsafe {
                GetLastError()
            });
        }
    }

    let Some(adapter_id) = found_adapter_id else {
        unsafe { CloseHandle(h) };
        return None;
    };

    // 2. AllocRoot (0x05000003) via 0x08DE0008 with live adapter_id and non-null pAllocParms (&h_client_out)
    let mut h_client_out: u32 = 0;
    let esc_sz = NVL_ESC_HEADER_BYTES + RmAlloc21::SIZE;
    let mut abuf = vec![0u8; esc_sz];
    make_nvl_header(esc_id::RM_ALLOC_NVOS21, esc_sz as u32, 0)
        .encode(&mut abuf[..NVL_ESC_HEADER_BYTES])
        .unwrap();
    RmAlloc21 {
        h_root: 0,
        h_parent: 0,
        h_new: 0,
        class: NV01_ROOT_CLIENT,
        params: (&mut h_client_out as *mut u32) as u64,
        status: 0,
        _pad: 0,
    }
    .encode(&mut abuf[NVL_ESC_HEADER_BYTES..])
    .unwrap();

    match send_admin_escape(h, adapter_id, &mut abuf) {
        Ok(ret) => {
            let hdr = NvlEscapeHeader::decode(&abuf[..NVL_ESC_HEADER_BYTES]).unwrap();
            let ares = RmAlloc21::decode(&abuf[NVL_ESC_HEADER_BYTES..]).unwrap();
            println!(
                "  [NvAdmin] AllocRoot(adapter_id=0x{adapter_id:08x}): ret={ret} hdr+0x2c={} h_root=0x{:08x} h_new=0x{:08x} *params=0x{h_client_out:08x} status=0x{:08x}",
                hdr.reserved1[2], ares.h_root, ares.h_new, ares.status
            );
            let h_client = if h_client_out != 0 {
                h_client_out
            } else if ares.h_root != 0 {
                ares.h_root
            } else {
                ares.h_new
            };
            if ares.status == 0 && h_client != 0 {
                let attached = probe_admin_rm_control_inline(
                    h,
                    adapter_id,
                    h_client,
                    h_client,
                    0x0000_0201,
                    &[0u8; 128],
                    "GPU_GET_ATTACHED_IDS",
                );
                let gpu_id = attached
                    .as_ref()
                    .and_then(|v| v.get(0..4))
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .unwrap_or(0);
                println!("  [NvAdmin] Live gpu_id = 0x{gpu_id:08x}");

                let _ = probe_admin_rm_control_inline(
                    h,
                    adapter_id,
                    h_client,
                    h_client,
                    0x0000_01f0,
                    &[0u8; 4],
                    "SYSTEM_GET_FEATURES",
                );

                let _ = probe_admin_rm_control_inline(
                    h,
                    adapter_id,
                    h_client,
                    h_client,
                    0x0000_0214,
                    &[0u8; 384],
                    "GPU_GET_PROBED_IDS",
                );

                let mut id_info_v2 = [0u8; 32];
                id_info_v2[0..4].copy_from_slice(&gpu_id.to_le_bytes());
                let _ = probe_admin_rm_control_inline(
                    h,
                    adapter_id,
                    h_client,
                    h_client,
                    0x0000_0205,
                    &id_info_v2,
                    "GPU_GET_ID_INFO_V2",
                );

                // Alloc NV01_DEVICE_0 (0x80) via 0x0500002a (RM_ALLOC_INLINE, 56B NV0080_ALLOC_PARAMETERS)
                let h_dev = 0x0000_1001u32;
                let h_sub = 0x0000_2001u32;
                let dev_params = [0u8; 56];
                let d_sz = NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE + dev_params.len();
                let mut dbuf = vec![0u8; d_sz];
                make_nvl_header(esc_id::RM_ALLOC_INLINE, d_sz as u32, 0)
                    .encode(&mut dbuf[..NVL_ESC_HEADER_BYTES])
                    .unwrap();
                RmAllocInlineHeader {
                    h_root: h_client,
                    h_parent: h_client,
                    h_new: h_dev,
                    class: NV01_DEVICE_0,
                    params_size: dev_params.len() as u32,
                    status: 0,
                }
                .encode(
                    &mut dbuf
                        [NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE],
                )
                .unwrap();
                dbuf[NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE..]
                    .copy_from_slice(&dev_params);
                if send_admin_escape(h, adapter_id, &mut dbuf).is_ok() {
                    let dres = RmAllocInlineHeader::decode(
                        &dbuf[NVL_ESC_HEADER_BYTES
                            ..NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE],
                    )
                    .unwrap();
                    println!(
                        "  [NvAdmin] AllocDeviceInline(0x80, 56B): status=0x{:08x}",
                        dres.status
                    );
                    if dres.status == 0 {
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_dev,
                            0x0080_0280,
                            &[0u8; 4],
                            "NV0080_CTRL_CMD_GPU_GET_NUM_SUBDEVICES",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_dev,
                            0x0080_0289,
                            &[0u8; 8],
                            "NV0080_CTRL_CMD_GPU_GET_VIRTUALIZATION_MODE",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_dev,
                            0x0080_1713,
                            &[0u8; 2],
                            "NV0080_CTRL_CMD_FIFO_GET_CAPS_V2",
                        );
                    }
                }

                // Alloc NV20_SUBDEVICE_0 (0x2080) via 0x0500002a (RM_ALLOC_INLINE, 4B NV2080_ALLOC_PARAMETERS)
                let sub_params = [0u8; 4];
                let s_sz = NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE + sub_params.len();
                let mut sbuf = vec![0u8; s_sz];
                make_nvl_header(esc_id::RM_ALLOC_INLINE, s_sz as u32, 0)
                    .encode(&mut sbuf[..NVL_ESC_HEADER_BYTES])
                    .unwrap();
                RmAllocInlineHeader {
                    h_root: h_client,
                    h_parent: h_dev,
                    h_new: h_sub,
                    class: NV20_SUBDEVICE_0,
                    params_size: sub_params.len() as u32,
                    status: 0,
                }
                .encode(
                    &mut sbuf
                        [NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE],
                )
                .unwrap();
                sbuf[NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE..]
                    .copy_from_slice(&sub_params);
                if send_admin_escape(h, adapter_id, &mut sbuf).is_ok() {
                    let sres = RmAllocInlineHeader::decode(
                        &sbuf[NVL_ESC_HEADER_BYTES
                            ..NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE],
                    )
                    .unwrap();
                    println!(
                        "  [NvAdmin] AllocSubdeviceInline(0x2080, 4B): status=0x{:08x}",
                        sres.status
                    );
                    if sres.status == 0 {
                        // Read-only NV2080 controls (exact R620 struct sizes!)
                        if let Some(name_out) = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_0110,
                            &[0u8; 68],
                            "NV2080_CTRL_CMD_GPU_GET_NAME_STRING_68B",
                        ) {
                            dump_ascii("name_string[4..]", &name_out[4..]);
                        }
                        if let Some(short_out) = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_0111,
                            &[0u8; 64],
                            "NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING_64B",
                        ) {
                            dump_ascii("short_name[0..]", &short_out[..]);
                        }
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_0119,
                            &[0u8; 4],
                            "NV2080_CTRL_CMD_GPU_GET_SIMULATION_INFO",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_0142,
                            &[0u8; 4],
                            "NV2080_CTRL_CMD_GPU_GET_ID",
                        );
                        let mut gid_in = [0u8; 268];
                        gid_in[4..8].copy_from_slice(&1u32.to_le_bytes()); // flags = SHA1
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_014a,
                            &gid_in,
                            "NV2080_CTRL_CMD_GPU_GET_GID_INFO",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_1701,
                            &[0u8; 16],
                            "NV2080_CTRL_CMD_MC_GET_ARCH_INFO",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_1801,
                            &[0u8; 16],
                            "NV2080_CTRL_CMD_BUS_GET_PCI_INFO",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_1803,
                            &[0u8; 200],
                            "NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_182a,
                            &[0u8; 112],
                            "NV2080_CTRL_CMD_BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_2068,
                            &[0u8; 4],
                            "NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_3001,
                            &[0u8; 48],
                            "NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS",
                        );
                        let _ = probe_admin_rm_control_inline(
                            h,
                            adapter_id,
                            h_client,
                            h_sub,
                            0x2080_3601,
                            &[0u8; 72],
                            "NV2080_CTRL_CMD_GSP_GET_FEATURES",
                        );
                    }
                }

                // Clean RmFree
                let f_sz = NVL_ESC_HEADER_BYTES + RmFree::SIZE;
                let mut fbuf = vec![0u8; f_sz];
                make_nvl_header(esc_id::RM_FREE, f_sz as u32, 0)
                    .encode(&mut fbuf[..NVL_ESC_HEADER_BYTES])
                    .unwrap();
                RmFree {
                    h_root: h_client,
                    h_parent: h_client,
                    h_object: h_client,
                    status: 0,
                }
                .encode(&mut fbuf[NVL_ESC_HEADER_BYTES..])
                .unwrap();
                if let Ok(fret) = send_admin_escape(h, adapter_id, &mut fbuf) {
                    let fr = RmFree::decode(&fbuf[NVL_ESC_HEADER_BYTES..]).unwrap();
                    println!(
                        "  [NvAdmin] RmFree(0x{h_client:08x}): ret={fret} status=0x{:08x}",
                        fr.status
                    );
                }
            }
        }
        Err(e) => println!("  [NvAdmin] AllocRoot FAILED err={e}"),
    }

    unsafe { CloseHandle(h) };
    Some(adapter_id)
}

fn main() {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--compare-gb202")) {
        let rc = match compare::run() {
            Ok(n) => i32::from(n != 0),
            Err(e) => {
                eprintln!("Incomplete comparison. {e}");
                2
            }
        };
        std::process::exit(rc);
    }

    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let capture = args.first().is_some_and(|a| a == "--capture-identity");
    if capture {
        args.remove(0);
    }
    let opts = selection::Options::parse(args.iter().map(String::as_str));
    let result = if capture {
        opts.and_then(|o| match o.device {
            Some(device) if !o.list_only => identity::run(device),
            _ => Err("--capture-identity needs only --pci-id 10de:xxxx".into()),
        })
    } else {
        opts.and_then(run)
    };
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(2);
    }
}

fn run(opts: selection::Options) -> Result<(), String> {
    let mut enum_req = D3dkmtEnumAdapters2 {
        num_adapters: 0,
        _pad: 0,
        p_adapters: core::ptr::null_mut(),
    };
    let st = unsafe { D3DKMTEnumAdapters2(&mut enum_req) };
    if st != 0 || !(1..=64).contains(&enum_req.num_adapters) {
        return Err(format!(
            "invalid WDDM adapter count {} (status {st:#x})",
            enum_req.num_adapters
        ));
    }
    let mut adapters = vec![D3dkmtAdapterInfo::default(); enum_req.num_adapters as usize];
    enum_req.p_adapters = adapters.as_mut_ptr();
    let st = unsafe { D3DKMTEnumAdapters2(&mut enum_req) };
    let count = enum_req.num_adapters as usize;
    let result = if st == 0 && count <= adapters.len() {
        inspect(&adapters[..count], opts)
    } else {
        Err(format!(
            "D3DKMTEnumAdapters2(list) failed (status {st:#x}, count {count})"
        ))
    };
    // Enumeration opens handles even in inventory mode. Release them on selection errors too.
    for a in &adapters {
        if a.h_adapter != 0 {
            let close = D3dkmtCloseAdapter {
                h_adapter: a.h_adapter,
            };
            unsafe {
                let _ = D3DKMTCloseAdapter(&close);
            }
        }
    }
    result
}

fn inspect(adapters: &[D3dkmtAdapterInfo], opts: selection::Options) -> Result<(), String> {
    let mut inventory = Vec::with_capacity(adapters.len());
    for (index, a) in adapters.iter().enumerate() {
        if a.h_adapter == 0 {
            eprintln!("[{index}] missing adapter handle");
            inventory.push(None);
            continue;
        }
        let mut ids = D3dkmtPhysicalAdapterDeviceIds::default();
        let id_bytes = unsafe {
            core::slice::from_raw_parts_mut(
                (&mut ids as *mut D3dkmtPhysicalAdapterDeviceIds).cast::<u8>(),
                size_of::<D3dkmtPhysicalAdapterDeviceIds>(),
            )
        };
        let status = query_adapter_info_raw(a.h_adapter, 31, id_bytes);
        if status != 0 {
            eprintln!("[{index}] physical adapter IDs unavailable (status {status:#x})");
            inventory.push(None);
            continue;
        }
        println!(
            "[{index}] {:04x}:{:04x} subsystem={:04x}:{:04x} luid={:08x}{:08x}",
            ids.vendor_id,
            ids.device_id,
            ids.sub_vendor_id,
            ids.sub_system_id,
            a.luid_high,
            a.luid_low
        );
        inventory.push(Some((ids.vendor_id, ids.device_id)));
    }

    let Some(index) = opts.select(&inventory)? else {
        return Ok(());
    };
    let (_, device) = inventory[index].ok_or("missing selected adapter IDs")?;
    println!("Matched [{index}] 10de:{device:04x}");
    if opts.list_only {
        return Ok(());
    }

    // NvAdminDevice enumerates independently and currently picks its first adapter.
    // Never use that route to satisfy an explicit WDDM selection.
    if opts.device.is_none() {
        probe_nv_admin_device();
    }
    probe_wddm(adapters[index].h_adapter, device);
    Ok(())
}

fn probe_wddm(h_adapter: u32, detected_dev_id: u32) {
    let mut dev = D3dkmtCreateDevice {
        h_adapter: u64::from(h_adapter),
        flags: 0,
        h_device: 0,
        p_command_buffer: core::ptr::null_mut(),
        command_buffer_size: 0,
        _pad1: 0,
        p_allocation_list: core::ptr::null_mut(),
        allocation_list_size: 0,
        _pad2: 0,
        p_patch_location_list: core::ptr::null_mut(),
        patch_location_list_size: 0,
        _pad3: 0,
    };
    let st_dev = unsafe { D3DKMTCreateDevice(&mut dev) };
    let h_device = dev.h_device;
    println!(
        "\n=== [2] D3DKMTCreateDevice(0x{h_adapter:08x}) -> nt=0x{:08x}, hDevice=0x{h_device:08x} ===",
        st_dev as u32
    );

    // Query KMTQAITYPE_UMDRIVERNAME (1) & KMTQAITYPE_ADAPTERREGISTRYINFO (8)
    let mut umd_name = [0u8; 524]; // u32 version + 260 WCHAR
    let st_umd = query_adapter_info_raw(h_adapter, 1, &mut umd_name);
    if st_umd == 0 {
        let wchars: Vec<u16> = umd_name[4..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        let end = wchars.iter().position(|&c| c == 0).unwrap_or(wchars.len());
        println!(
            "  KMTQAITYPE_UMDRIVERNAME(v0): {:?}",
            String::from_utf16_lossy(&wchars[..end])
        );
    }

    // Re-test KMD & Common escapes with hDevice != 0
    println!("\n=== [3] D3DKMTEscape with hDevice=0x{h_device:08x} ===");
    for (label, esc_code, total_sz) in [
        ("KMD_ADAPTER_INFO", esc_id::KMD_ADAPTER_INFO, 0xc0usize),
        (
            "KMD_GET_DRIVER_VERSION",
            esc_id::KMD_GET_DRIVER_VERSION,
            0x54usize,
        ),
        (
            "KMD_QUERY_WDDM_CAPS",
            esc_id::KMD_QUERY_WDDM_CAPS,
            0x34usize,
        ),
        ("KMD_QUERY_TCC_MODE", esc_id::KMD_QUERY_TCC_MODE, 0x36usize),
        (
            "KMD_CUDA_QUERY_GPU_VA_CAPS",
            esc_id::KMD_CUDA_QUERY_GPU_VA_CAPS,
            0x38usize,
        ),
        (
            "KMD_CUDA_GET_P2P_CAPS",
            esc_id::KMD_CUDA_GET_P2P_CAPS,
            0x38usize,
        ),
        (
            "KMD_NVML_QUERY_POWER_STATE",
            esc_id::KMD_NVML_QUERY_POWER_STATE,
            0x36usize,
        ),
        (
            "KMD_NVML_GET_TELEMETRY",
            esc_id::KMD_NVML_GET_TELEMETRY,
            0x78usize,
        ),
        (
            "KMD_NVML_GET_UTILIZATION",
            esc_id::KMD_NVML_GET_UTILIZATION,
            0x50usize,
        ),
        (
            "COMMON_GET_PROCESS_ADAPTER_INFO",
            esc_id::COMMON_GET_PROCESS_ADAPTER_INFO,
            0xdcusize,
        ),
    ] {
        let mut buf = vec![0u8; total_sz];
        make_nvl_header(esc_code, total_sz as u32, 0)
            .encode(&mut buf[..NVL_ESC_HEADER_BYTES])
            .unwrap();
        let nt = send_escape(h_adapter, h_device, &mut buf);
        let hdr = NvlEscapeHeader::decode(&buf[..NVL_ESC_HEADER_BYTES]).unwrap();
        println!(
            "  {label} (0x{esc_code:08x}, 0x{total_sz:x} B): nt=0x{:08x} hdr+0x2c={}",
            nt as u32, hdr.reserved1[2]
        );
        if nt == 0
            && esc_code != esc_id::KMD_ADAPTER_INFO
            && esc_code != esc_id::KMD_GET_DRIVER_VERSION
        {
            dump_nonzero_dwords(label, &buf[NVL_ESC_HEADER_BYTES..], 12);
        }
    }

    // Test RM_ALLOC_INLINE (0x0500002a) over D3DKMTEscape (exact 621.01 nvcuda64.dll 0x1802844e0 sequence)
    for (mode_lbl, dev_h) in [("hDevice=0", 0u32), ("hDevice=valid", h_device)] {
        let sz = NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE + 4; // 0x4c
        let mut buf = vec![0u8; sz];
        make_nvl_header(esc_id::RM_ALLOC_INLINE, sz as u32, 0)
            .encode(&mut buf[..NVL_ESC_HEADER_BYTES])
            .unwrap();
        RmAllocInlineHeader {
            h_root: 0,
            h_parent: 0,
            h_new: 0,
            class: NV01_ROOT_CLIENT,
            params_size: 4,
            status: 0,
        }
        .encode(&mut buf[NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE])
        .unwrap();
        let nt = send_escape(h_adapter, dev_h, &mut buf);
        let hdr = NvlEscapeHeader::decode(&buf[..NVL_ESC_HEADER_BYTES]).unwrap();
        let ah = RmAllocInlineHeader::decode(
            &buf[NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE],
        )
        .unwrap();
        let inline_client = u32::from_le_bytes(
            buf[NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE..]
                .try_into()
                .unwrap(),
        );
        println!(
            "  [D3DKMT] RM_ALLOC_INLINE({mode_lbl}): nt=0x{:08x} hdr+0x2c={} status=0x{:08x} inline_client=0x{inline_client:08x}",
            nt as u32, hdr.reserved1[2], ah.status
        );
        if nt == 0 && ah.status == 0 && inline_client != 0 {
            let _ = probe_d3dkmt_rm_control_inline(
                h_adapter,
                dev_h,
                inline_client,
                inline_client,
                0x0000_0201,
                &[0u8; 128],
                &format!("GPU_GET_ATTACHED_IDS({mode_lbl})"),
            );
            // Clean RmFree with dev_h=0 AND dev_h=h_device
            let f_sz = NVL_ESC_HEADER_BYTES + RmFree::SIZE;
            let mut fbuf = vec![0u8; f_sz];
            make_nvl_header(esc_id::RM_FREE, f_sz as u32, 0)
                .encode(&mut fbuf[..NVL_ESC_HEADER_BYTES])
                .unwrap();
            RmFree {
                h_root: inline_client,
                h_parent: inline_client,
                h_object: inline_client,
                status: 0,
            }
            .encode(&mut fbuf[NVL_ESC_HEADER_BYTES..])
            .unwrap();
            let fnt = send_escape(h_adapter, dev_h, &mut fbuf);
            let fhdr = NvlEscapeHeader::decode(&fbuf[..NVL_ESC_HEADER_BYTES]).unwrap();
            let fr = RmFree::decode(&fbuf[NVL_ESC_HEADER_BYTES..]).unwrap();
            println!(
                "  [D3DKMT] RM_FREE({mode_lbl}, 0x{inline_client:08x}): nt=0x{:08x} hdr+0x2c={} rm_status=0x{:08x}",
                fnt as u32, fhdr.reserved1[2], fr.status
            );
        }
    }

    // Check UMDRIVERPRIVATE (0xCDF8) non-zero regions to discover exact offsets
    let mut ubuf = vec![0u8; UMDRIVERPRIVATE_SIZE_621];
    ubuf[0x00..0x04].copy_from_slice(&NVL_ESC_SIGNATURE.to_le_bytes());
    ubuf[0x04..0x08].copy_from_slice(&UMDRIVERPRIVATE_VERSION_1_4.to_le_bytes());
    ubuf[0x08..0x0C].copy_from_slice(&(UMDRIVERPRIVATE_SIZE_621 as u32).to_le_bytes());
    ubuf[0x0C..0x10].copy_from_slice(&NVL_ESC_CLIENT_SIGNATURE.to_le_bytes());
    if query_adapter_info_raw(h_adapter, 0, &mut ubuf) == 0 {
        println!("\n=== [5] UMDRIVERPRIVATE (0xCDF8) live 621.01 field scan ===");
        // Search for known values: 0x0600 (Board ID), 0x2b85 (PCI dev), 62101 (driver ver)
        for (label, needle) in [
            ("PCI_DEV_ID", detected_dev_id),
            ("PCI_VEN_DEV", (detected_dev_id << 16) | 0x10deu32),
            ("BOARD_ID_600", 0x0000_0600u32),
            ("DRV_VER_62101", 62101u32),
            ("ARCH_01B0", 0x0000_01b0u32),
            ("CHIP_01B2", 0x0000_01b2u32),
        ] {
            let mut hits = Vec::new();
            for off in (0..ubuf.len() & !3).step_by(4) {
                if u32::from_le_bytes(ubuf[off..off + 4].try_into().unwrap()) == needle {
                    hits.push(format!("0x{off:04x}"));
                }
            }
            println!("  {label} (0x{needle:x}): hits={hits:?}");
        }
    }

    if h_device != 0 {
        let destroy = D3dkmtDestroyDevice { h_device };
        unsafe {
            let _ = D3DKMTDestroyDevice(&destroy);
        }
    }
}
