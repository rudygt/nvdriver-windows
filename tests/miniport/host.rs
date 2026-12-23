//! Offline timing, pool, DMA, BAR and spinlock primitives for the miniport tests.
//! No entry point, driver imports, hardware, display or device file access.
use crate::nt::{KSpinLock, Kirql};
use core::sync::atomic::{AtomicUsize, Ordering};

// SAFETY: these names match the extern declarations in nt.rs. The test
// executable does not link ntoskrnl or hal. Each lock points to a valid,
// aligned, zero-initialized usize accessed atomically while the tests run.
#[unsafe(no_mangle)]
unsafe extern "system" fn KeAcquireSpinLockRaiseToDpc(lock: *mut KSpinLock) -> Kirql {
    let lock = unsafe { AtomicUsize::from_ptr(lock) };
    while lock.swap(1, Ordering::Acquire) != 0 {
        std::thread::yield_now();
    }
    0
}

#[unsafe(no_mangle)]
unsafe extern "system" fn KeReleaseSpinLock(lock: *mut KSpinLock, _: Kirql) {
    unsafe { AtomicUsize::from_ptr(lock) }.store(0, Ordering::Release);
}

#[unsafe(no_mangle)]
unsafe extern "system" fn KeQueryPerformanceCounter(frequency: *mut i64) -> i64 {
    if !frequency.is_null() {
        unsafe { frequency.write(10_000_000) };
    }
    TEST_TICKS.get()
}

pub type Event = (u8, usize, Kirql);
pub fn trace_event(op: u8, address: usize) {
    TRACE.with_borrow_mut(|t| {
        if let Some(v) = t {
            v.push((op, address, TEST_IRQL.get()))
        }
    });
}
pub fn trace_begin() {
    TRACE.with_borrow_mut(|t| *t = Some(std::vec::Vec::new()))
}
pub fn trace_end() -> std::vec::Vec<Event> {
    TRACE.with_borrow_mut(|t| t.take().unwrap())
}

std::thread_local! {
    static MAPPING: core::cell::Cell<(*mut u8, usize)> = const {core::cell::Cell::new((core::ptr::null_mut(),0))};
    static REPLIES: core::cell::Cell<Option<u32>> = const {core::cell::Cell::new(None)};
    static TRACE:core::cell::RefCell<Option<std::vec::Vec<Event>>>=const {core::cell::RefCell::new(None)};
    // Queue waits must advance only with reads from this fixture's thread.
    static INTERRUPT_TIME: core::cell::Cell<u64> = const {core::cell::Cell::new(0)};
    static TEST_TICKS: core::cell::Cell<i64> = const {core::cell::Cell::new(0)};
    static TEST_IRQL: core::cell::Cell<Kirql> = const {core::cell::Cell::new(0)};
    static FAIL_AT: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static BALANCE: core::cell::Cell<isize> = const { core::cell::Cell::new(0) };
    static WAITS: core::cell::RefCell<Option<std::vec::Vec<HostWait>>> = const { core::cell::RefCell::new(None) };
    static DELAY_EARLY: core::cell::Cell<i64> = const { core::cell::Cell::new(0) };
}

pub fn set_ticks(value: i64) {
    TEST_TICKS.set(value)
}

pub fn set_irql(value: Kirql) {
    TEST_IRQL.set(value)
}

pub fn fail_next_allocation() {
    fail_allocation(1)
}

pub fn fail_allocation(n: usize) {
    FAIL_AT.set(n)
}
pub fn pool_balance() -> isize {
    BALANCE.get()
}

// Allocate zeroed, 16-byte aligned test objects and remember their lengths.
// Only invoked by the callback tests, never linked into the kernel image.
#[unsafe(no_mangle)]
unsafe extern "system" fn ExAllocatePool2(_: u64, n: usize, _: u32) -> crate::nt::Pvoid {
    let nfail = FAIL_AT.get();
    FAIL_AT.set(nfail.saturating_sub(1));
    if nfail == 1 {
        return core::ptr::null_mut();
    }
    let Some(layout) = n
        .checked_add(16)
        .and_then(|size| std::alloc::Layout::from_size_align(size, 16).ok())
    else {
        return core::ptr::null_mut();
    };
    let p = unsafe { std::alloc::alloc_zeroed(layout) };
    if p.is_null() {
        return p.cast();
    }
    unsafe {
        BALANCE.set(BALANCE.get() + 1);
        p.cast::<usize>().write(layout.size());
        p.add(16).cast()
    }
}

#[unsafe(no_mangle)]
unsafe extern "system" fn ExFreePoolWithTag(ptr: crate::nt::Pvoid, _: u32) {
    let p = unsafe { ptr.cast::<u8>().sub(16) };
    let layout =
        std::alloc::Layout::from_size_align(unsafe { p.cast::<usize>().read() }, 16).unwrap();
    BALANCE.set(BALANCE.get() - 1);
    unsafe { std::alloc::dealloc(p, layout) };
}

#[unsafe(no_mangle)]
extern "system" fn KeQueryUnbiasedInterruptTime() -> u64 {
    // On this test thread only, publish each scripted response *after*
    // the corresponding command. A pre-existing response would correctly
    // be consumed by the unrelated-event drain during destruction.
    if let Some(limit) = REPLIES.get() {
        use nv_win_core::gpu::gsp_rpc::{
            NV_PGSP_QUEUE_HEAD_0 as HEAD, NV_PGSP_QUEUE_TAIL_0 as TAIL,
        };
        let (base, len) = MAPPING.get();
        if !base.is_null() && (HEAD.max(TAIL) as usize + 4) <= len {
            // SAFETY: these offsets refer to aligned words in this thread's
            // synthetic mapping. MmUnmapIoSpace disconnects it before free.
            unsafe {
                let head = base.add(HEAD as usize).cast::<u32>().read_volatile();
                let tail = base.add(TAIL as usize).cast::<u32>();
                if head <= limit && head == tail.read_volatile().wrapping_add(1) {
                    tail.write_volatile(head);
                }
            }
        }
    }
    INTERRUPT_TIME.replace(INTERRUPT_TIME.get().wrapping_add(10))
}

// Only the queue tests use these mappings. The addresses are synthetic
// identifiers and every read/write goes to ordinary test process memory.
#[unsafe(no_mangle)]
unsafe extern "system" fn RtlCmDecodeMemIoResource(
    desc: *const crate::nt::CmPartialResourceDescriptor,
    start: *mut u64,
) -> u64 {
    let d = unsafe { desc.read_unaligned() };
    if !start.is_null() {
        unsafe { start.write(d.start) }
    };
    let shift = if d.r#type == 7 {
        match d.flags & 0xe00 {
            0x200 => 8,
            0x400 => 16,
            0x800 => 32,
            _ => 0,
        }
    } else {
        0
    };
    u64::from(d.length) << shift
}

#[unsafe(no_mangle)]
unsafe extern "system" fn MmMapIoSpace(_: u64, n: usize, _: u32) -> crate::nt::Pvoid {
    let p = unsafe { ExAllocatePool2(0, n, 0) };
    MAPPING.set((p.cast(), n));
    REPLIES.set(None);
    p
}

pub fn script_reply_tail(last: Option<u32>) {
    REPLIES.set(last)
}

#[unsafe(no_mangle)]
unsafe extern "system" fn MmMapIoSpaceEx(_: u64, n: usize, _: u32) -> crate::nt::Pvoid {
    unsafe { ExAllocatePool2(0, n, 0) }
}

#[unsafe(no_mangle)]
unsafe extern "system" fn MmUnmapIoSpace(p: crate::nt::Pvoid, _: usize) {
    if MAPPING.get().0 == p.cast() {
        REPLIES.set(None);
        MAPPING.set((core::ptr::null_mut(), 0));
    }
    unsafe { ExFreePoolWithTag(p, 0) }
}

#[unsafe(no_mangle)]
unsafe extern "system" fn MmAllocateContiguousMemorySpecifyCache(
    n: usize,
    _: u64,
    _: u64,
    _: u64,
    _: u32,
) -> crate::nt::Pvoid {
    unsafe { ExAllocatePool2(0, n, 0) }
}

#[unsafe(no_mangle)]
unsafe extern "system" fn MmFreeContiguousMemorySpecifyCache(
    p: crate::nt::Pvoid,
    _: usize,
    _: u32,
) {
    unsafe { ExFreePoolWithTag(p, 0) }
}

#[unsafe(no_mangle)]
extern "system" fn MmGetPhysicalAddress(_: crate::nt::Pvoid) -> u64 {
    0x1000
}

#[unsafe(no_mangle)]
extern "system" fn KfRaiseIrql(level: Kirql) -> Kirql {
    assert!(level >= TEST_IRQL.get());
    TEST_IRQL.replace(level)
}
#[unsafe(no_mangle)]
extern "system" fn KeLowerIrql(previous: Kirql) {
    assert!(previous <= TEST_IRQL.get());
    TEST_IRQL.set(previous);
}
#[unsafe(no_mangle)]
extern "system" fn KeGetCurrentIrql() -> Kirql {
    TEST_IRQL.get()
}

#[unsafe(no_mangle)]
extern "system" fn KeStallExecutionProcessor(us: u32) {
    assert!(us <= 50, "stall of {us} us");
    record_wait(HostWait::Stall(us), i64::from(us) * 10);
}

#[unsafe(no_mangle)]
unsafe extern "system" fn KeDelayExecutionThread(
    _: i8,
    _: u8,
    interval: *const i64,
) -> crate::nt::NtStatusRaw {
    if WAITS.with_borrow(Option::is_some) {
        assert!(TEST_IRQL.get() <= crate::nt::APC_LEVEL);
        let interval = unsafe { interval.read() };
        assert!(interval < 0, "absolute delay");
        let early = DELAY_EARLY.replace(0);
        record_wait(HostWait::Delay(interval), -interval - early);
    }
    0
}

/// A processor stall in microseconds or a thread delay in (negative) 100 ns units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostWait {
    Stall(u32),
    Delay(i64),
}

// While a test records waits, they advance its 10 MHz performance counter.
fn record_wait(wait: HostWait, ticks: i64) {
    WAITS.with_borrow_mut(|waits| {
        if let Some(waits) = waits {
            waits.push(wait);
            TEST_TICKS.set(TEST_TICKS.get() + ticks);
        }
    });
}
/// Record this thread's waits. The first delay ends `early` counter ticks too soon.
pub fn waits_begin(early: i64) {
    DELAY_EARLY.set(early);
    WAITS.set(Some(std::vec::Vec::new()));
}
pub fn waits_end() -> std::vec::Vec<HostWait> {
    WAITS.take().unwrap()
}

#[unsafe(no_mangle)]
extern "system" fn PsGetCurrentProcessId() -> crate::nt::Handle {
    std::process::id() as usize as crate::nt::Handle
}

/// The number of installed process callbacks. The real call fails with
/// STATUS_INVALID_PARAMETER for a second install or an unknown removal.
pub static PROCESS_CALLBACKS: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
unsafe extern "system" fn PsSetCreateProcessNotifyRoutineEx(
    _: crate::nt::CreateProcessNotifyEx,
    remove: u8,
) -> crate::nt::NtStatusRaw {
    let from = usize::from(remove != 0);
    match PROCESS_CALLBACKS.compare_exchange(from, 1 - from, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => 0,
        Err(_) => 0xc000_000d_u32 as i32,
    }
}

// The fixture distinguishes the worker object from dispatcher mutexes.
#[unsafe(no_mangle)]
unsafe extern "system" fn KeInitializeMutex(m: crate::nt::Pvoid, level: u32) {
    debug_assert_eq!(level, 0);
    unsafe { m.cast::<usize>().write(0) };
}
#[unsafe(no_mangle)]
unsafe extern "system" fn KeWaitForSingleObject(
    m: crate::nt::Pvoid,
    reason: u32,
    mode: i8,
    alert: u8,
    timeout: *const i64,
) -> i32 {
    debug_assert_eq!((reason, mode, alert), (0, 0, 0));
    debug_assert!(timeout.is_null());
    if let Some(status) = worker::try_join(m) {
        return status;
    }
    trace_event(1, m as usize);
    let word = unsafe { AtomicUsize::from_ptr(m.cast()) };
    while word.swap(1, Ordering::Acquire) != 0 {
        std::thread::yield_now();
    }
    0
}
#[unsafe(no_mangle)]
unsafe extern "system" fn KeReleaseMutex(m: crate::nt::Pvoid, wait: u8) -> i32 {
    debug_assert_eq!(wait, 0);
    trace_event(2, m as usize);
    let old = unsafe { AtomicUsize::from_ptr(m.cast()) }.swap(0, Ordering::Release);
    debug_assert_eq!(old, 1);
    0
}

#[unsafe(no_mangle)]
unsafe extern "system" fn KeInitializeSpinLock(lock: *mut KSpinLock) {
    unsafe {
        lock.write(0);
    }
}
#[unsafe(no_mangle)]
unsafe extern "system" fn KeAcquireInStackQueuedSpinLock(
    lock: *mut KSpinLock,
    handle: *mut crate::nt::KLockQueueHandle,
) {
    unsafe {
        let old = TEST_IRQL.replace(crate::nt::DISPATCH_LEVEL);
        KeAcquireSpinLockRaiseToDpc(lock);
        handle.write(crate::nt::KLockQueueHandle {
            next: core::ptr::null_mut(),
            lock,
            old_irql: old,
        });
    }
    trace_event(3, lock as usize);
}
#[unsafe(no_mangle)]
unsafe extern "system" fn KeReleaseInStackQueuedSpinLock(handle: *mut crate::nt::KLockQueueHandle) {
    unsafe {
        trace_event(4, (*handle).lock as usize);
        KeReleaseSpinLock((*handle).lock, (*handle).old_irql);
        TEST_IRQL.set((*handle).old_irql);
    }
}

#[unsafe(no_mangle)]
unsafe extern "system" fn KeClearEvent(event: *mut crate::nt::KEvent) {
    assert!(TEST_IRQL.get() <= 2);
    trace_event(8, event as usize);
    unsafe { AtomicUsize::from_ptr(event.cast::<usize>()) }.store(0, Ordering::Release);
}

#[unsafe(no_mangle)]
unsafe extern "system" fn KeSetEvent(
    event: *mut crate::nt::KEvent,
    increment: i32,
    wait: u8,
) -> i32 {
    assert_eq!((increment, wait), (0, 0));
    assert!(TEST_IRQL.get() <= 2);
    trace_event(7, event as usize);
    // Model the notification bit only in the synthetic event storage.
    unsafe { AtomicUsize::from_ptr(event.cast::<usize>()) }.swap(1, Ordering::AcqRel) as i32
}

#[unsafe(no_mangle)]
unsafe extern "system" fn KeAcquireSpinLockAtDpcLevel(lock: *mut KSpinLock) {
    assert_eq!(TEST_IRQL.get(), 2);
    unsafe { KeAcquireSpinLockRaiseToDpc(lock) };
}

#[unsafe(no_mangle)]
unsafe extern "system" fn KeReleaseSpinLockFromDpcLevel(lock: *mut KSpinLock) {
    assert_eq!(TEST_IRQL.get(), 2);
    unsafe { KeReleaseSpinLock(lock, 2) };
}

#[path = "worker.rs"]
pub mod worker;

#[test]
fn unrelated_fixtures_cannot_expire_an_in_flight_wait() {
    let start = KeQueryUnbiasedInterruptTime();
    std::thread::spawn(|| {
        let first = KeQueryUnbiasedInterruptTime();
        for _ in 0..5000 {
            KeQueryUnbiasedInterruptTime();
        }
        assert_eq!(KeQueryUnbiasedInterruptTime() - first, 50_010);
    })
    .join()
    .unwrap();
    assert_eq!(KeQueryUnbiasedInterruptTime() - start, 10);
}
