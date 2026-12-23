//! Read-only RM identity capture for one explicitly selected NVIDIA GPU.
//!
//! `NvAdminDevice` enumerates on its own, so every candidate must report the requested PCI
//! device ID through `BUS_GET_PCI_INFO` before anything about it is printed. UUIDs, GPU IDs
//! and BAR addresses are never printed.
use super::*;

const CTRL: usize = NVL_ESC_HEADER_BYTES + RmControlInlineHeader::SIZE;
const ALLOC: usize = NVL_ESC_HEADER_BYTES + RmAllocInlineHeader::SIZE;

struct Client {
    admin: Handle,
    adapter: u32,
    root: u32,
}

impl Client {
    fn open(admin: Handle, adapter: u32) -> Result<Self, String> {
        let mut root = 0u32;
        let size = NVL_ESC_HEADER_BYTES + RmAlloc21::SIZE;
        let mut buf = vec![0u8; size];
        encode(
            &make_nvl_header(esc_id::RM_ALLOC_NVOS21, size as u32, 0),
            &mut buf,
        )?;
        let alloc = RmAlloc21 {
            h_root: 0,
            h_parent: 0,
            h_new: 0,
            class: NV01_ROOT_CLIENT,
            params: (&raw mut root) as u64,
            status: 0,
            _pad: 0,
        };
        encode(&alloc, &mut buf[NVL_ESC_HEADER_BYTES..])?;
        send_admin_escape(admin, adapter, &mut buf).map_err(|e| format!("root ioctl {e}"))?;
        let reply =
            RmAlloc21::decode(&buf[NVL_ESC_HEADER_BYTES..]).map_err(|e| format!("{e:?}"))?;
        // The driver stores the handle through `params`, which the compiler cannot see.
        let stored = unsafe { core::ptr::read_volatile(&raw const root) };
        let root = [stored, reply.h_root, reply.h_new]
            .into_iter()
            .find(|&h| h != 0)
            .unwrap_or(0);
        if reply.status != 0 || root == 0 {
            return Err(format!("root status {:#x}", reply.status));
        }
        Ok(Self {
            admin,
            adapter,
            root,
        })
    }

    fn alloc(&self, parent: u32, new: u32, class: u32, params: &[u8]) -> Result<(), String> {
        let size = ALLOC + params.len();
        let mut buf = vec![0u8; size];
        encode(
            &make_nvl_header(esc_id::RM_ALLOC_INLINE, size as u32, 0),
            &mut buf,
        )?;
        let head = RmAllocInlineHeader {
            h_root: self.root,
            h_parent: parent,
            h_new: new,
            class,
            params_size: params.len() as u32,
            status: 0,
        };
        encode(&head, &mut buf[NVL_ESC_HEADER_BYTES..])?;
        buf[ALLOC..].copy_from_slice(params);
        send_admin_escape(self.admin, self.adapter, &mut buf).map_err(|e| format!("ioctl {e}"))?;
        let reply = RmAllocInlineHeader::decode(&buf[NVL_ESC_HEADER_BYTES..ALLOC])
            .map_err(|e| format!("{e:?}"))?;
        if reply.status == 0 {
            Ok(())
        } else {
            Err(format!("class {class:#x} status {:#x}", reply.status))
        }
    }

    fn control(&self, object: u32, cmd: u32, params: &[u8]) -> Result<Vec<u8>, String> {
        let size = CTRL + params.len();
        let mut buf = vec![0u8; size];
        encode(
            &make_nvl_header(esc_id::RM_CONTROL_INLINE, size as u32, 0),
            &mut buf,
        )?;
        let head = RmControlInlineHeader {
            h_client: self.root,
            h_object: object,
            cmd,
            params_size: params.len() as u32,
            status: 0,
        };
        encode(&head, &mut buf[NVL_ESC_HEADER_BYTES..])?;
        buf[CTRL..].copy_from_slice(params);
        send_admin_escape(self.admin, self.adapter, &mut buf).map_err(|e| format!("ioctl {e}"))?;
        let reply = RmControlInlineHeader::decode(&buf[NVL_ESC_HEADER_BYTES..CTRL])
            .map_err(|e| format!("{e:?}"))?;
        if reply.status == 0 {
            Ok(buf.split_off(CTRL))
        } else {
            Err(format!("rm_status {:#x}", reply.status))
        }
    }
}

impl Drop for Client {
    /// Freeing the root also frees the devices and subdevices below it.
    fn drop(&mut self) {
        let size = NVL_ESC_HEADER_BYTES + RmFree::SIZE;
        let mut buf = vec![0u8; size];
        let free = RmFree {
            h_root: self.root,
            h_parent: self.root,
            h_object: self.root,
            status: 0,
        };
        let freed = encode(&make_nvl_header(esc_id::RM_FREE, size as u32, 0), &mut buf)
            .and_then(|()| encode(&free, &mut buf[NVL_ESC_HEADER_BYTES..]))
            .and_then(|()| {
                send_admin_escape(self.admin, self.adapter, &mut buf).map_err(|e| e.to_string())
            })
            .and_then(|_| {
                RmFree::decode(&buf[NVL_ESC_HEADER_BYTES..]).map_err(|e| format!("{e:?}"))
            });
        match freed {
            Ok(r) if r.status == 0 => {}
            Ok(r) => eprintln!("RmFree status {:#x}", r.status),
            Err(e) => eprintln!("RmFree failed: {e}"),
        }
    }
}

fn encode<T: Wire>(value: &T, out: &mut [u8]) -> Result<(), String> {
    value
        .encode(&mut out[..T::SIZE])
        .map_err(|e| format!("{e:?}"))
}

fn word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

/// `count` followed by that many words. A count beyond the buffer is an error.
fn counted(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let count = word(bytes, 0) as usize;
    if count > bytes.len() / 4 - 1 {
        return Err(format!("count {count} exceeds the reply"));
    }
    Ok((1..=count).map(|i| word(bytes, i)).collect())
}

fn is_requested(pci_info: &[u8], device: u32) -> bool {
    word(pci_info, 0) == (device << 16) | 0x10de
}

fn hex(words: &[u32]) -> String {
    let words: Vec<_> = words.iter().map(|w| format!("{w:#x}")).collect();
    words.join(" ")
}

fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn show(label: &str, size: usize, value: Result<String, String>) {
    match value {
        Ok(v) => println!("{label} size={size} {v}"),
        Err(e) => println!("{label} size={size} failed: {e}"),
    }
}

pub(super) fn run(device: u32) -> Result<(), String> {
    let admin = open_admin();
    if admin == INVALID_HANDLE_VALUE || admin.is_null() {
        return Err(format!("NvAdminDevice open failed: {}", unsafe {
            GetLastError()
        }));
    }
    let result = search(admin, device);
    unsafe { CloseHandle(admin) };
    result
}

fn search(admin: Handle, device: u32) -> Result<(), String> {
    let (ok, _, reply) = enumerate(admin, 1);
    if ok == 0 {
        return Err("NvAdminDevice enumeration failed".into());
    }
    let adapters = counted(&reply[4..])?;
    for (index, &adapter) in adapters.iter().enumerate() {
        match capture(admin, adapter, device) {
            Ok(true) => return Ok(()),
            Ok(false) => eprintln!("[{index}] no 10de:{device:04x} through this adapter"),
            Err(e) => eprintln!("[{index}] skipped: {e}"),
        }
    }
    Err(format!(
        "10de:{device:04x} not found on {} adapters",
        adapters.len()
    ))
}

/// Print the capture and return true if exactly one GPU reports the requested device ID.
fn capture(admin: Handle, adapter: u32, device: u32) -> Result<bool, String> {
    let rm = Client::open(admin, adapter)?;
    let attached = rm.control(rm.root, 0x0000_0201, &[0; 128])?;
    let mut found = None;
    for index in 0..attached.len() / 4 {
        let gpu = word(&attached, index);
        if gpu == u32::MAX {
            break;
        }
        let mut query = [0u8; 32];
        query[..4].copy_from_slice(&gpu.to_le_bytes());
        let info = rm.control(rm.root, 0x0000_0205, &query)?;
        let (dev, sub) = (0x1001 + index as u32, 0x2001 + index as u32);
        let mut device_params = [0u8; 56];
        device_params[..4].copy_from_slice(&info[8..12]); // deviceInstance
                                                          // A GPU owned by another adapter may refuse here. It is then simply not a match.
        let opened = rm
            .alloc(rm.root, dev, NV01_DEVICE_0, &device_params)
            .and_then(|()| rm.alloc(dev, sub, NV20_SUBDEVICE_0, &info[12..16]))
            .and_then(|()| rm.control(sub, 0x2080_1801, &[0; 16]));
        match opened {
            Ok(pci) if is_requested(&pci, device) => {
                if found.replace((dev, sub, pci)).is_some() {
                    return Err("more than one matching GPU".into());
                }
            }
            Ok(_) => {}
            Err(e) => eprintln!("GPU {index} not readable: {e}"),
        }
    }
    let Some((dev, sub, pci)) = found else {
        return Ok(false);
    };

    println!(
        "BUS_GET_PCI_INFO 0x20801801 size=16 device={:#010x} subsystem={:#010x} revision={:#x} ext={:#x}",
        word(&pci, 0),
        word(&pci, 1),
        word(&pci, 2),
        word(&pci, 3)
    );
    // R560 and R580 take 132 bytes, R610 and later take 68.
    for size in [132, 68] {
        let name = rm.control(sub, 0x2080_0110, &vec![0; size]);
        let done = name.is_ok();
        show(
            "GPU_GET_NAME_STRING 0x20800110",
            size,
            name.map(|v| text(&v[4..])),
        );
        if done {
            break;
        }
    }
    let words = |v: Vec<u8>| hex(&(0..v.len() / 4).map(|i| word(&v, i)).collect::<Vec<_>>());
    let list = |v: Vec<u8>| counted(&v).map(|w| format!("count={} {}", w.len(), hex(&w)));
    show(
        "GPU_GET_SHORT_NAME_STRING 0x20800111",
        64,
        rm.control(sub, 0x2080_0111, &[0; 64]).map(|v| text(&v)),
    );
    show(
        "MC_GET_ARCH_INFO 0x20801701",
        16,
        rm.control(sub, 0x2080_1701, &[0; 16]).map(words),
    );
    show(
        "BUS_GET_PCI_BAR_INFO 0x20801803",
        200,
        rm.control(sub, 0x2080_1803, &[0; 200]).map(|v| {
            let count = word(&v, 0).min(8) as usize;
            let sizes: Vec<_> = (0..count).map(|i| word(&v, 3 + i * 6)).collect();
            format!("count={count} size_mib={sizes:?}")
        }),
    );
    show(
        "GSP_GET_FEATURES 0x20803601",
        72,
        rm.control(sub, 0x2080_3601, &[0; 72])
            .map(|v| hex(&[word(&v, 0), word(&v, 1)])),
    );
    show(
        "GPU_GET_ENGINES_V2 0x20800170",
        340,
        rm.control(sub, 0x2080_0170, &[0; 340]).and_then(list),
    );
    show(
        "GPU_GET_CLASSLIST_V2 0x00800292",
        404,
        rm.control(dev, 0x0080_0292, &[0; 404]).and_then(list),
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn only_the_exact_nvidia_device_matches() {
        let info = |id| bytes(&[id, 0x85aa_1043, 0xa1, id >> 16]);
        assert!(is_requested(&info(0x1b80_10de), 0x1b80));
        assert!(!is_requested(&info(0x1bb3_10de), 0x1b80)); // Tesla P4, same chip
        assert!(!is_requested(&info(0x2705_10de), 0x1b80));
        assert!(!is_requested(&info(0x1b80_1002), 0x1b80));
    }

    #[test]
    fn counted_lists_stay_inside_the_reply() {
        assert_eq!(counted(&bytes(&[2, 7, 9, 0])), Ok(vec![7, 9]));
        assert_eq!(counted(&bytes(&[0, 7])), Ok(vec![]));
        assert_eq!(counted(&bytes(&[1, 7])), Ok(vec![7]));
        assert!(counted(&bytes(&[2, 7])).is_err());
    }
}
