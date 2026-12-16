//! Recording fake BAR0, clock and PRAMIN lock for replaying the Linux register vectors.
//!
//! It models the device exactly as the generating harness did
//! (`nvdriver-windows-pascal/pr2-harness`):
//! - a read pops the register's script queue first, else returns the stored value (default 0);
//! - a write stores the value;
//! - `sleep_us(n)` traces `D n` and advances the virtual time by n microseconds;
//! - lock acquire/release trace `L`/`U`.
extern crate std;

use crate::gpu::MmioAccess;
use crate::platform::Clock;
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::format;
use std::rc::Rc;
use std::vec::Vec;

/// Registers stored before the run, and per-register read scripts.
pub struct Fixture {
    pub init: &'static [(u32, u32)],
    pub scripts: &'static [(u32, &'static [u32])],
}

/// One traced event: `(kind, address_or_us, value)`. `Op(b'*', k, n)` means the previous
/// `k` events occur `n` times in total.
#[derive(Clone, Copy, Debug)]
pub struct Op(pub u8, pub u32, pub u32);

#[derive(Default)]
struct State {
    regs: BTreeMap<u32, u32>,
    scripts: BTreeMap<u32, VecDeque<u32>>,
    trace: Vec<(u8, u32, u32)>,
    now_us: u64,
}

/// Shared handle; clone it to get the BAR0, the clock and the lock views of one fake device.
#[derive(Clone, Default)]
pub struct Fake(Rc<RefCell<State>>);

impl Fake {
    pub fn new(fixture: &Fixture) -> Self {
        let fake = Self::default();
        {
            let mut state = fake.0.borrow_mut();
            for &(a, v) in fixture.init {
                state.regs.insert(a, v);
            }
            for &(a, v) in fixture.scripts {
                state.scripts.insert(a, v.iter().copied().collect());
            }
        }
        fake
    }

    pub fn take_trace(&self) -> Vec<(u8, u32, u32)> {
        core::mem::take(&mut self.0.borrow_mut().trace)
    }

    pub fn reg(&self, address: u32) -> u32 {
        *self.0.borrow().regs.get(&address).unwrap_or(&0)
    }
}

impl MmioAccess for Fake {
    fn read32(&self, offset: u32) -> u32 {
        let mut state = self.0.borrow_mut();
        let value = match state.scripts.get_mut(&offset).and_then(|q| q.pop_front()) {
            Some(v) => v,
            None => *state.regs.get(&offset).unwrap_or(&0),
        };
        state.trace.push((b'R', offset, value));
        value
    }

    fn write32(&mut self, offset: u32, value: u32) {
        let mut state = self.0.borrow_mut();
        state.regs.insert(offset, value);
        state.trace.push((b'W', offset, value));
    }
}

impl Clock for Fake {
    fn now_us(&mut self) -> u64 {
        self.0.borrow().now_us
    }

    fn sleep_us(&mut self, us: u32) {
        let mut state = self.0.borrow_mut();
        state.now_us += u64::from(us);
        state.trace.push((b'D', us, 0));
    }
}

impl super::pramin::PraminLock for Fake {
    fn acquire(&mut self) {
        self.0.borrow_mut().trace.push((b'L', 0, 0));
    }

    fn release(&mut self) {
        self.0.borrow_mut().trace.push((b'U', 0, 0));
    }
}

/// Expands the `*` repeat markers of a vector trace.
pub fn expand(ops: &[Op]) -> Vec<(u8, u32, u32)> {
    let mut out: Vec<(u8, u32, u32)> = Vec::new();
    for op in ops {
        if op.0 == b'*' {
            let k = op.1 as usize;
            let block: Vec<_> = out[out.len() - k..].to_vec();
            for _ in 1..op.2 {
                out.extend_from_slice(&block);
            }
        } else {
            out.push((op.0, op.1, op.2));
        }
    }
    out
}

/// Asserts that `actual` equals the expanded `expected`, reporting the first difference.
pub fn assert_trace(name: &str, actual: &[(u8, u32, u32)], expected: &[Op]) {
    let expected = expand(expected);
    let show = |e: Option<&(u8, u32, u32)>| match e {
        Some(&(k, a, v)) => format!("{} {a:#x} {v:#x}", k as char),
        None => "<end>".into(),
    };
    if let Some(index) =
        (0..actual.len().max(expected.len())).find(|&i| actual.get(i) != expected.get(i))
    {
        panic!(
            "{name}: trace differs at event {index}: got {}, Linux {} ({} vs {} events)",
            show(actual.get(index)),
            show(expected.get(index)),
            actual.len(),
            expected.len()
        );
    }
}
