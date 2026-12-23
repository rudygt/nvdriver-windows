//! The framebuffer's system-memory flush page (`SYS_MEMBAR` target).
//!
//! Linux: `ContextFlushPage` in nvdriver `src/nvidia/kernel/gp107_firmware.rs` at aaeb3499
//! (unchanged since c47cf337), with the register from `src/nvidia/src/gpu/acr_inputs.rs`. The
//! page must stay mapped from before ACR runs until GR and FIFO are torn down.
//!
//! The GPU writes to this page by DMA. Once [`ContextFlushPage::program`] ran, the page is
//! released only by a successful [`ContextFlushPage::restore`]. Dropping the value in any other
//! state leaks the page on purpose: a leaked page is harmless, a reused one is not.
#![forbid(unsafe_code)]

use super::{read_pri_status, Error};
use crate::gpu::MmioAccess;
use crate::platform::DmaPage;

/// `NV_PFB_NISO_FLUSH_SYSMEM_ADDR`: page address in units of 256 bytes.
pub const FLUSH_ADDRESS: u32 = 0x10_0c10;
const FLUSH_ADDRESS_SHIFT: u32 = 8;
pub const FLUSH_BYTES: u64 = 0x1000;
/// The PCI command register in the BAR0 configuration mirror.
pub const PCI_COMMAND: u32 = 0x8_8004;
const PCI_BUS_MASTER: u32 = 0x4;

/// PCI bus-master control of the adapter, implemented by the kernel glue (Linux
/// `nv_rs_pci_bus_master` and `nv_rs_pci_quiesce_dma`).
pub trait BusMaster {
    /// Sets or clears the bus-master enable bit.
    fn set_bus_master(&mut self, enabled: bool) -> Result<(), Error>;
    /// Stops all DMA of the device: clears bus mastering, confirms it reads back clear
    /// ([`Error::Io`] otherwise), waits until no PCIe transaction is pending
    /// ([`Error::Timeout`]) and confirms that. On success the device can no longer reach
    /// system memory.
    fn quiesce_dma(&mut self) -> Result<(), Error>;
}

/// The flush page, the register value it replaces, and whether bus mastering was on.
pub struct ContextFlushPage<P: DmaPage> {
    page: Option<P>,
    address: u32,
    previous_address: u32,
    mastering_was_enabled: bool,
    programmed: bool,
}

impl<P: DmaPage> ContextFlushPage<P> {
    /// Records the current state, then allocates the page. `allocate` returns one 4 KiB page
    /// below 4 GiB; a page that is not aligned, too short, at bus address 0 or above 4 GiB is
    /// refused. The page is zeroed. No register is written.
    pub fn allocate(
        io: &impl MmioAccess,
        allocate: impl FnOnce() -> Result<P, Error>,
    ) -> Result<Self, Error> {
        let previous_address = io.read32(FLUSH_ADDRESS);
        let mastering_was_enabled = read_pri_status(io, PCI_COMMAND)? & PCI_BUS_MASTER != 0;
        let mut page = allocate()?;
        let address = page.phys();
        if address == 0
            || !address.is_multiple_of(FLUSH_BYTES)
            || address
                .checked_add(FLUSH_BYTES)
                .is_none_or(|end| end > 1 << 32)
            || (page.bytes().len() as u64) < FLUSH_BYTES
        {
            return Err(Error::Invalid);
        }
        page.bytes_mut().fill(0);
        Ok(Self {
            page: Some(page),
            address: (address >> FLUSH_ADDRESS_SHIFT) as u32,
            previous_address,
            mastering_was_enabled,
            programmed: false,
        })
    }

    /// Points the framebuffer at the page and makes sure bus mastering is on.
    pub fn program(
        &mut self,
        io: &mut impl MmioAccess,
        bus: &mut impl BusMaster,
    ) -> Result<(), Error> {
        self.programmed = true;
        io.write32(FLUSH_ADDRESS, self.address);
        if io.read32(FLUSH_ADDRESS) != self.address {
            return Err(Error::Io);
        }
        if !self.mastering_was_enabled {
            bus.set_bus_master(true)?;
        }
        if read_pri_status(io, PCI_COMMAND)? & PCI_BUS_MASTER == 0 {
            return Err(Error::Io);
        }
        Ok(())
    }

    /// Stops DMA, puts the previous address back, releases the page, and turns bus mastering
    /// on again if it was on. Bus mastering is off in between, so every other DMA user of the
    /// device must have stopped. If the GPU may still reach the page it is kept and the call
    /// fails.
    pub fn restore(
        &mut self,
        io: &mut impl MmioAccess,
        bus: &mut impl BusMaster,
    ) -> Result<(), Error> {
        bus.quiesce_dma()?;
        io.write32(FLUSH_ADDRESS, self.previous_address);
        if io.read32(FLUSH_ADDRESS) != self.previous_address
            || read_pri_status(io, PCI_COMMAND)? & PCI_BUS_MASTER != 0
        {
            return Err(Error::Io);
        }
        self.programmed = false;
        self.page = None;
        if self.mastering_was_enabled {
            bus.set_bus_master(true)?;
            if read_pri_status(io, PCI_COMMAND)? & PCI_BUS_MASTER == 0 {
                return Err(Error::Io);
            }
        }
        Ok(())
    }
}

impl<P: DmaPage> Drop for ContextFlushPage<P> {
    fn drop(&mut self) {
        if self.programmed {
            core::mem::forget(self.page.take());
        }
    }
}
