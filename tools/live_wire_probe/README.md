# Checking WDDM adapter visibility

Use inventory mode before running a live probe on a multi-GPU system. From this directory in a Windows Rust environment, run

```powershell
cargo test --locked
cargo build --locked
.\target\debug\live-wire-probe.exe --list-adapters
.\target\debug\live-wire-probe.exe --list-adapters --pci-id 10de:1b80
$LASTEXITCODE
```

Inventory uses D3DKMTEnumAdapters2 and queries physical adapter index 0 on each WDDM adapter. It closes the adapter handles before exit. It never opens NvAdminDevice, creates a WDDM device or sends an escape. The printed index and LUID are for diagnostics within that run.

With a PCI filter, exit 0 means exactly one match. Exit 2 indicates a missing or ambiguous target, incomplete identity information, enumeration failure or invalid arguments. Two identical cards require a more specific selector than this tool supports. Without a filter, the list includes non-NVIDIA adapters and reports individual ID query failures.

If a card is missing, compare the WDDM inventory with Plug and Play.

```powershell
Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'" |
    Select-Object Name, ConfigManagerErrorCode, DeviceID
```

A GTX 1080 (10de:1b80) with Code 43 can appear in Plug and Play and be absent from WDDM. A successful inventory check establishes visibility only. Startup, CUDA compatibility and power control need separate testing.

## Recording a card's stock identity

```powershell
.\target\debug\live-wire-probe.exe --capture-identity --pci-id 10de:1b80
```

This opens NvAdminDevice and temporary RM client, device and subdevice objects, sends read-only queries and frees the client. It prints a GPU's details only after that GPU reports the requested PCI ID, and exits 2 otherwise. UUIDs, GPU IDs and BAR addresses are not printed.

## Live probe behavior

Keep `--list-adapters` for inventory checks. Omitting it enables the existing live device and escape tests. With an explicit PCI ID the live path uses only the matched WDDM handle and skips the independent NvAdmin enumeration. With no arguments the probe requires one visible NVIDIA WDDM adapter and retains the legacy NvAdmin path. A system with a missing GTX and one visible RTX can still select the RTX by default. Always specify the target PCI ID on a mixed system.

The separate `--compare-gb202` command retains its own selection and argument rules.
