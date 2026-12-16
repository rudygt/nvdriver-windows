//! Host-only harness: runs verbatim Linux nvdriver c47cf337 functions (see extract.py) against a
//! recording fake BAR0 and writes the register traces as `*_vectors.rs` for nvdriver-windows.
//!
//! Fake model (mirrored exactly by the Windows replay fake):
//! - reads pop the per-register script queue first, else return the stored value (default 0);
//! - writes store the value;
//! - `busy_us(n)` traces `D n` and advances time by n us; `schedule_tick` traces `D 1000` and
//!   advances 1000 us; the Linux monotonic clock is that virtual time;
//! - `pramin_lock`/`unlock` trace `L`/`U`.
#![allow(dead_code, unused_unsafe, clippy::all)]

mod body;

mod clock {
    pub struct LinuxClock;
    impl LinuxClock {
        pub fn monotonic_ns(&mut self) -> u64 {
            crate::body::FAKE.with(|x| x.borrow().now_us * 1000)
        }
    }
}

fn main() {
    body::main()
}

