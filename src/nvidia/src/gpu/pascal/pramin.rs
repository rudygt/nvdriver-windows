//! PRAMIN: CPU access to VRAM through the BAR0 window (`0x1700` selects a 64 KiB window,
//! data at `0x700000`).
//!
//! Linux: `gp107_firmware.rs:614-758` at c47cf337 (`PraminLockGuard`, `Aperture`,
//! `read_snapshot`, `write_image`, `check_image`). That path wrote every byte of the ACR, PMU
//! and GR bring-up images on the `[H]` GTX 1080 Ti runs (Linux). Register order is identical;
//! the replay tests compare it against the Linux functions (`pramin_vectors.rs`).
//!
//! One owner (risk R5 of the step-3 plan): `0x1700` is a single, device-global selector, so
//! every user must hold the same per-adapter lock while the window is moved and used. The core
//! cannot implement that lock, so the glue passes it in as [`PraminLock`] and the aperture holds
//! it through a [`PraminLockHolder`]:
//! - [`Aperture::open`] (exclusive) holds the lock from open until the aperture is closed or
//!   dropped. Linux holds its per-device register lease there instead; on Windows the explicit
//!   lock also excludes a later runtime user of the window.
//! - [`Aperture::open_shared`] takes the lock around each transaction and restores the window
//!   before releasing it, as Linux `open_shared` does with `pci->pramin_lock`.
//!
//! The lock is never held across a [`crate::platform::Clock`] wait by this module. Callers that
//! poll with an exclusive aperture open (the bring-up does) need a lock that can be held at
//! `PASSIVE_LEVEL` across waits (a guarded mutex, not a spin lock).
#![forbid(unsafe_code)]

use super::{read_pri_status, Error};
use crate::gpu::MmioAccess;

/// `NV_PBUS_BAR0_WINDOW`: VRAM window select, in 64 KiB units.
pub const PRAMIN_WINDOW: u32 = 0x1700;
/// First byte of the 64 KiB PRAMIN data window in BAR0.
pub const PRAMIN: u32 = 0x70_0000;

/// The per-adapter lock that serializes all users of [`PRAMIN_WINDOW`].
pub trait PraminLock {
    fn acquire(&mut self);
    fn release(&mut self);
}

/// Proof that the PRAMIN lock is held; releases it on drop (Linux `PraminLockGuard`).
pub struct PraminLockHolder<'a, L: PraminLock> {
    lock: &'a mut L,
}

impl<'a, L: PraminLock> PraminLockHolder<'a, L> {
    pub fn acquire(lock: &'a mut L) -> Self {
        lock.acquire();
        Self { lock }
    }
}

impl<L: PraminLock> Drop for PraminLockHolder<'_, L> {
    fn drop(&mut self) {
        self.lock.release();
    }
}

enum Mode<'a, L: PraminLock> {
    /// Lock held for the whole life of the aperture.
    Exclusive(#[allow(dead_code)] PraminLockHolder<'a, L>),
    /// Lock taken per transaction.
    Shared(&'a mut L),
    /// One transaction inside a shared aperture; the outer aperture holds the lock.
    Inner,
}

/// The PRAMIN window, owned for a sequence of VRAM accesses.
pub struct Aperture<'a, M: MmioAccess, L: PraminLock> {
    io: &'a mut M,
    mode: Mode<'a, L>,
    original: u32,
    window: Option<u32>,
    restore_failed: bool,
}

impl<'a, M: MmioAccess, L: PraminLock> Aperture<'a, M, L> {
    /// Takes the lock and records the current window so [`Aperture::close`] can restore it.
    pub fn open(io: &'a mut M, lock: &'a mut L) -> Result<Self, Error> {
        let holder = PraminLockHolder::acquire(lock);
        let original = read_pri_status(io, PRAMIN_WINDOW)?;
        Ok(Self {
            io,
            mode: Mode::Exclusive(holder),
            original,
            window: None,
            restore_failed: false,
        })
    }

    /// Runtime-shared aperture: does not hold the window across waits. Each transaction takes
    /// the lock, saves, selects and restores [`PRAMIN_WINDOW`], then releases the lock.
    pub fn open_shared(io: &'a mut M, lock: &'a mut L) -> Self {
        Self {
            io,
            mode: Mode::Shared(lock),
            original: 0,
            window: None,
            restore_failed: false,
        }
    }

    /// Register access outside the window (BAR0 registers) while the aperture is open.
    ///
    /// The caller may move [`PRAMIN_WINDOW`] through it, so the cached selector is dropped and
    /// the next VRAM access selects its window again.
    pub fn io(&mut self) -> &mut M {
        self.window = None;
        self.io
    }

    /// Runs `f` as one window transaction (see [`Aperture::open_shared`]); exclusive and inner
    /// apertures run it directly.
    pub fn with_pramin<T>(
        &mut self,
        f: impl FnOnce(&mut Aperture<'_, M, L>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let Mode::Shared(lock) = &mut self.mode else {
            return f(self);
        };
        let _held = PraminLockHolder::acquire(&mut **lock);
        let original = read_pri_status(self.io, PRAMIN_WINDOW)?;
        let mut inner: Aperture<'_, M, L> = Aperture {
            io: &mut *self.io,
            mode: Mode::Inner,
            original,
            window: None,
            restore_failed: false,
        };
        let res = f(&mut inner);
        let restored = inner.close();
        if restored.is_err() {
            self.restore_failed = true;
        }
        res.and_then(|val| restored.map(|()| val))
    }

    /// Selects the window holding `address` (re-selecting only when it changes) and returns
    /// the BAR0 register for it. A selector that does not read back is an error.
    fn register(&mut self, address: u64) -> Result<u32, Error> {
        let window = u32::try_from(address >> 16).map_err(|_| Error::Invalid)?;
        if self.window != Some(window) {
            self.window = None;
            self.io.write32(PRAMIN_WINDOW, window);
            if read_pri_status(self.io, PRAMIN_WINDOW)? != window {
                return Err(Error::Io);
            }
            self.window = Some(window);
        }
        Ok(PRAMIN + (address as u32 & 0xffff))
    }

    /// Reads the VRAM word at `address`.
    pub fn read(&mut self, address: u64) -> Result<u32, Error> {
        self.with_pramin(|ap| {
            let register = ap.register(address)?;
            Ok(ap.io.read32(register))
        })
    }

    /// Writes the VRAM word at `address`.
    pub fn write(&mut self, address: u64, value: u32) -> Result<(), Error> {
        self.with_pramin(|ap| {
            let register = ap.register(address)?;
            ap.io.write32(register, value);
            Ok(())
        })
    }

    /// Restores the window recorded at open and checks it read back, then releases the lock.
    /// A shared aperture reports whether any per-transaction restore failed.
    pub fn close(self) -> Result<(), Error> {
        if let Mode::Shared(_) = self.mode {
            return if self.restore_failed {
                Err(Error::Io)
            } else {
                Ok(())
            };
        }
        self.io.write32(PRAMIN_WINDOW, self.original);
        if self.io.read32(PRAMIN_WINDOW) != self.original {
            return Err(Error::Io);
        }
        Ok(())
    }
}

fn get_word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Copies VRAM `[address, address + bytes.len())` into `bytes`, one word at a time, in one
/// transaction. A trailing partial word is not read.
pub fn read_snapshot<M: MmioAccess, L: PraminLock>(
    aperture: &mut Aperture<'_, M, L>,
    address: u64,
    bytes: &mut [u8],
) -> Result<(), Error> {
    aperture.with_pramin(|ap| {
        for (index, word) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            word.copy_from_slice(&ap.read(address + index as u64 * 4)?.to_le_bytes());
        }
        Ok(())
    })
}

/// Writes `bytes` to VRAM at `address`, one word at a time, in one transaction. A trailing
/// partial word is not written.
pub fn write_image<M: MmioAccess, L: PraminLock>(
    aperture: &mut Aperture<'_, M, L>,
    address: u64,
    bytes: &[u8],
) -> Result<(), Error> {
    aperture.with_pramin(|ap| {
        for (index, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
            ap.write(address + index as u64 * 4, get_word(word))?;
        }
        Ok(())
    })
}

/// Reads VRAM back and fails with [`Error::Io`] at the first word that differs from `bytes`.
/// Each word is its own transaction on a shared aperture, as on Linux.
pub fn check_image<M: MmioAccess, L: PraminLock>(
    aperture: &mut Aperture<'_, M, L>,
    address: u64,
    bytes: &[u8],
) -> Result<(), Error> {
    for (index, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        if aperture.read(address + index as u64 * 4)? != get_word(word) {
            return Err(Error::Io);
        }
    }
    Ok(())
}
