//! GR engine setup outside and inside the context: the netlist's `sw_nonctx` registers and
//! topology before the context falcons start, then `sw_ctx`, the global buffers, `sw_bundle_init`
//! and `sw_method_init` into the live context that becomes the golden image.
//!
//! Linux: `NonContextInit` and `GoldenInit` in `src/nvidia/kernel/gp107_gr.rs` at aaeb3499
//! (nvdriver, MIT). Linux reads the four tables from `sw_*.bin` files; here they come from the
//! netlist through [`GrTables`], which applies the same acceptance checks. Register order, values
//! and the 2 s idle deadlines are unchanged; `gr_vectors.rs` holds the Linux traces (`[V]`).
#![forbid(unsafe_code)]

use super::gr_buffers::{chip_gr, Chip};
use super::gr_topology::Topology;
use super::{read_pri_status, Error, YIELD_US};
use crate::gpu::gr_netlist::GrTables;
use crate::gpu::MmioAccess;
use crate::platform::Clock;

/// `NV_PGRAPH_FIFO`: GR FIFO access.
pub const GR_FIFO: u32 = 0x40_0500;
/// Value of [`GR_FIFO`] with access on.
pub const GR_FIFO_ACCESS_ENABLED: u32 = 0x0001_0001;
const GR_STATUS: u32 = 0x40_060c;
const GR_ACTIVITY: u32 = 0x40_0700;
const HUB_MMU_CONTROL: u32 = 0x10_0c80;
const GPC_MMU_CONTROL: u32 = 0x41_8880;
const IDLE_TIMEOUT: u32 = 0x40_4154;
const BUNDLE_ADDRESS: u32 = 0x40_0200;
const BUNDLE_DATA: u32 = 0x40_0204;
const BUNDLE_CONTROL: u32 = 0x40_0208;
const METHOD_ADDRESS: u32 = 0x40_4488;
const METHOD_DATA: u32 = 0x40_448c;

/// How long GR may stay busy.
pub const IDLE_TIMEOUT_US: u64 = 2_000_000;

/// The chip and netlist tables that initialize GR.
#[derive(Clone, Copy, Debug)]
pub struct GrInit<'a> {
    chip: Chip,
    tables: &'a GrTables<'a>,
}

impl<'a> GrInit<'a> {
    pub fn new(chip: Chip, tables: &'a GrTables<'a>) -> Self {
        Self { chip, tables }
    }

    pub fn chip(&self) -> Chip {
        self.chip
    }

    /// Non-context setup. Run it right after GR leaves reset, with no channel able to address
    /// GR. Turns GR FIFO access off for the duration; on success it is on, on failure it is
    /// back at its previous value.
    #[inline(never)]
    pub fn initialize(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
    ) -> Result<Topology, Error> {
        let fifo_access = io.read32(GR_FIFO);
        io.write32(GR_FIFO, fifo_access & !GR_FIFO_ACCESS_ENABLED);
        let result = self.program(io, clock);
        if result.is_err() {
            io.write32(GR_FIFO, fifo_access);
        }
        result
    }

    fn program(&self, io: &mut impl MmioAccess, clock: &mut impl Clock) -> Result<Topology, Error> {
        let fb_mmu = io.read32(HUB_MMU_CONTROL);
        io.write32(GPC_MMU_CONTROL, fb_mmu & 0xf000_1fff);
        io.write32(0x41_8890, 0);
        io.write32(0x41_8894, 0);
        for (hub, gpc) in [
            (0x10_0cc8, 0x41_88b4),
            (0x10_0ccc, 0x41_88b8),
            (0x10_0cc4, 0x41_88b0),
        ] {
            let value = io.read32(hub);
            io.write32(gpc, value);
        }
        for row in self.tables.sw_nonctx() {
            io.write32(row.address, row.value);
        }

        let start = clock.now_us();
        loop {
            let _ = io.read32(GR_ACTIVITY);
            if read_pri_status(io, GR_STATUS)? & 1 == 0 {
                break;
            }
            if clock.now_us().wrapping_sub(start) >= IDLE_TIMEOUT_US {
                return Err(Error::Timeout);
            }
            clock.sleep_us(YIELD_US);
        }
        let topology = Topology::read(io, self.chip)?;
        topology.program_raster(io)?;
        io.write32(GR_FIFO, GR_FIFO_ACCESS_ENABLED);
        topology.initialize_exceptions(io)?;
        Ok(topology)
    }

    /// Context setup, run while the scratch context is bound and before the golden save.
    /// `buffer_base` is the virtual address of the global context buffers.
    #[inline(never)]
    pub fn initialize_context(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
        buffer_base: u64,
    ) -> Result<(), Error> {
        let topology = Topology::read(io, self.chip)?;
        for row in self.tables.sw_ctx() {
            io.write32(row.address, row.value);
        }
        wait_graphics(io, clock, GR_STATUS, 1)?;
        let saved_timeout = io.read32(IDLE_TIMEOUT);
        io.write32(IDLE_TIMEOUT, 0);
        let setup = self.program_context(io, clock, &topology, buffer_base);
        io.write32(IDLE_TIMEOUT, saved_timeout);
        setup?;

        let mut previous = None;
        for row in self.tables.sw_method_init() {
            if previous != Some(row.value) {
                io.write32(METHOD_DATA, row.value);
                previous = Some(row.value);
            }
            io.write32(METHOD_ADDRESS, 0x8000_0000 | row.address);
        }
        let value = io.read32(0x41_9a3c);
        io.write32(0x41_9a3c, value & !0x14);
        if chip_gr(self.chip).r408840 {
            let value = io.read32(0x40_8840);
            io.write32(0x40_8840, value & !3);
        }
        wait_graphics(io, clock, GR_STATUS, 1)?;

        if io.read32(0x40_6028) != topology.num_tpc_per_gpc()[0]
            || io.read32(0x40_8004) != (buffer_base >> 8) as u32
            || io.read32(0x40_8008) != 0x8000_0030
        {
            return Err(Error::Io);
        }
        Ok(())
    }

    fn program_context(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
        topology: &Topology,
        buffer_base: u64,
    ) -> Result<(), Error> {
        topology.program_context_buffers(io, buffer_base)?;
        topology.program_context_topology(io)?;
        wait_graphics(io, clock, GR_STATUS, 1)?;
        io.write32(BUNDLE_CONTROL, 0x8000_0000);
        let result = self.program_bundles(io, clock);
        io.write32(BUNDLE_CONTROL, 0);
        result
    }

    #[inline(never)]
    fn program_bundles(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
    ) -> Result<(), Error> {
        let mut previous = None;
        for row in self.tables.sw_bundle_init() {
            if previous != Some(row.value) {
                io.write32(BUNDLE_DATA, row.value);
                previous = Some(row.value);
            }
            io.write32(BUNDLE_ADDRESS, row.address);
            if row.address as u16 == 0xe100 {
                wait_graphics(io, clock, GR_STATUS, 1)?;
            }
            wait_graphics(io, clock, GR_ACTIVITY, 4)?;
        }
        Ok(())
    }
}

/// Polls `status` until its `busy` bits clear, at least once and for [`IDLE_TIMEOUT_US`].
#[inline(never)]
fn wait_graphics(
    io: &impl MmioAccess,
    clock: &mut impl Clock,
    status: u32,
    busy: u32,
) -> Result<(), Error> {
    let start = clock.now_us();
    loop {
        if read_pri_status(io, status)? & busy == 0 {
            return Ok(());
        }
        if clock.now_us().wrapping_sub(start) >= IDLE_TIMEOUT_US {
            return Err(Error::Timeout);
        }
        clock.sleep_us(YIELD_US);
    }
}
