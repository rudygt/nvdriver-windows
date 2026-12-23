//! Pascal bring-up services on the offline kernel primitives of `host.rs`.
use super::*;
use crate::host::{self, HostWait};
use nv_win_core::gpu::pascal::pramin::PraminLockHolder;

const MHZ10: u64 = 10_000_000;

#[test]
fn waits_split_at_the_stall_limit() {
    assert_eq!(next_wait(0, true), Wait::Done);
    assert_eq!(next_wait(0, false), Wait::Done);
    assert_eq!(next_wait(1, true), Wait::Stall(1));
    assert_eq!(next_wait(50, true), Wait::Stall(50));
    assert_eq!(next_wait(51, true), Wait::Stall(50));
    assert_eq!(next_wait(500, true), Wait::Stall(50));
    assert_eq!(next_wait(501, true), Wait::Delay(-5_010));
    assert_eq!(next_wait(u32::MAX, true), Wait::Delay(-42_949_672_950));
    // At DISPATCH_LEVEL nothing may block.
    assert_eq!(next_wait(u32::MAX, false), Wait::Stall(50));
}

#[test]
fn tick_conversions_round_so_that_waits_are_never_short() {
    assert_eq!(ticks_for(0, MHZ10), 0);
    assert_eq!(ticks_for(1, MHZ10), 10);
    // 3.579545 MHz (ACPI timer) and 24 MHz do not divide evenly.
    for frequency in [1, 3_579_545, MHZ10, 24_000_000, 3_000_000_000] {
        for us in [1, 7, 10, 999_999, 1_000_000, 1_000_001, u32::MAX] {
            let ticks = ticks_for(us, frequency);
            let exact = u128::from(us) * u128::from(frequency);
            assert_eq!(u128::from(ticks), exact.div_ceil(1_000_000));
            assert!(remaining_us(ticks, frequency) >= us);
        }
    }
    assert_eq!(remaining_us(0, MHZ10), 0);
    assert_eq!(remaining_us(1, MHZ10), 1);
    assert_eq!(remaining_us(11, MHZ10), 2);
    assert_eq!(remaining_us(u64::MAX, 1), u32::MAX);
    // No division by zero.
    assert_eq!(remaining_us(1, 0), 1_000_000);
}

#[test]
fn counter_time_does_not_overflow_after_a_long_uptime() {
    assert_eq!(counter_us(19, MHZ10), 1);
    // Ten years at 3 GHz: the plain product with 1e6 would not fit in 64 bits.
    let years = 10 * 365 * 86_400u64;
    assert_eq!(
        counter_us(years * 3_000_000_000, 3_000_000_000),
        years * 1_000_000
    );
    assert_eq!(counter_us(5, 0), 5_000_000);
}

#[test]
fn short_sleeps_stall_and_long_sleeps_yield() {
    let mut clock = WindowsClock;
    host::set_ticks(1_000_000);
    host::waits_begin(0);
    let start = clock.now_us();
    clock.sleep_us(0);
    clock.sleep_us(120);
    assert_eq!(clock.now_us() - start, 120);
    clock.sleep_us(1000);
    assert_eq!(clock.now_us() - start, 1120);
    use HostWait::{Delay, Stall};
    assert_eq!(
        host::waits_end(),
        [Stall(50), Stall(50), Stall(20), Delay(-10_000)]
    );
}

#[test]
fn a_delay_that_ends_early_is_topped_up() {
    let mut clock = WindowsClock;
    host::set_ticks(0);
    // 73.5 us too early: the rest is short enough to stall.
    host::waits_begin(735);
    clock.sleep_us(2000);
    use HostWait::{Delay, Stall};
    assert_eq!(host::waits_end(), [Delay(-20_000), Stall(50), Stall(24)]);
    assert!(clock.now_us() >= 2000);
    // 900 us too early: the rest is delayed again.
    host::set_ticks(0);
    host::waits_begin(9000);
    clock.sleep_us(2000);
    assert_eq!(host::waits_end(), [Delay(-20_000), Delay(-9_000)]);
}

#[test]
fn a_raised_caller_only_stalls() {
    host::set_ticks(0);
    host::set_irql(2);
    host::waits_begin(0);
    WindowsClock.sleep_us(1000);
    let waits = host::waits_end();
    host::set_irql(0);
    assert_eq!(waits, [HostWait::Stall(50); 20]);
}

#[test]
fn host_buffer_is_zeroed_and_freed() {
    let balance = host::pool_balance();
    {
        let mut buffer = PoolBuffer::zeroed(0x2_3456).unwrap();
        assert_eq!(host::pool_balance(), balance + 1);
        assert_eq!(buffer.as_bytes().len(), 0x2_3456);
        assert!(buffer.as_bytes().iter().all(|byte| *byte == 0));
        buffer.as_bytes_mut()[0x2_3455] = 7;
        assert_eq!(buffer.as_bytes()[0x2_3455], 7);
    }
    assert_eq!(host::pool_balance(), balance);
}

#[test]
fn host_buffer_failure_is_clean() {
    let balance = host::pool_balance();
    host::fail_next_allocation();
    assert!(matches!(PoolBuffer::zeroed(64), Err(AllocError)));
    assert!(PoolBuffer::zeroed(0).is_err());
    assert!(PoolBuffer::zeroed(usize::MAX).is_err());
    host::set_irql(3);
    let raised = PoolBuffer::zeroed(64).is_err();
    host::set_irql(0);
    assert!(raised);
    assert_eq!(host::pool_balance(), balance);
}

#[test]
fn a_dma_page_must_be_aligned_and_end_below_4_gib() {
    assert!(page_in_reach(0x1000));
    assert!(page_in_reach(0xffff_f000));
    for phys in [0, 0x1800, 0x1_0000_0000, 0x1_2345_6000, u64::MAX - 0xfff] {
        assert!(!page_in_reach(phys), "{phys:#x}");
    }
}

#[test]
fn dma_page_is_one_zeroed_page_freed_on_drop() {
    let balance = host::pool_balance();
    {
        let mut page = WindowsDmaPage::allocate().unwrap();
        assert_eq!(page.phys(), 0x1000); // the synthetic address of host.rs
        assert_eq!(page.bytes(), [0; 4096]);
        page.bytes_mut()[4095] = 1;
        assert_eq!(page.bytes()[4095], 1);
    }
    assert_eq!(host::pool_balance(), balance);
    host::fail_next_allocation();
    assert!(WindowsDmaPage::allocate().is_none());
    host::set_irql(1);
    let raised = WindowsDmaPage::allocate().is_none();
    host::set_irql(0);
    assert!(raised);
    assert_eq!(host::pool_balance(), balance);
}

#[test]
fn pramin_lock_takes_the_mutex_once_per_holder() {
    let mutex = PraminMutex::uninit();
    unsafe { mutex.init() };
    let mut lock = unsafe { PraminMutex::lock(&mutex) }.unwrap();
    host::trace_begin();
    {
        let _held = PraminLockHolder::acquire(&mut lock);
    }
    // A second acquire does not recurse into the KMUTEX, and one release frees it.
    lock.acquire();
    lock.acquire();
    lock.release();
    lock.release();
    let address = (&raw const mutex) as usize;
    assert_eq!(
        host::trace_end(),
        [
            (1, address, 0),
            (2, address, 0),
            (1, address, 0),
            (2, address, 0)
        ]
    );
    assert!(!lock.refused());
}

#[test]
fn pramin_lock_excludes_another_thread_and_is_released_on_drop() {
    let mutex = PraminMutex::uninit();
    unsafe { mutex.init() };
    let turns = core::sync::atomic::AtomicU32::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..500 {
                    let mut lock = unsafe { PraminMutex::lock(&mutex) }.unwrap();
                    lock.acquire();
                    // Not atomic as a whole: only the lock makes the count exact.
                    let n = turns.load(core::sync::atomic::Ordering::Relaxed);
                    std::hint::black_box(());
                    turns.store(n + 1, core::sync::atomic::Ordering::Relaxed);
                    drop(lock);
                }
            });
        }
    });
    assert_eq!(turns.into_inner(), 2000);
}

#[test]
fn pramin_lock_is_refused_above_passive_level() {
    let mutex = PraminMutex::uninit();
    unsafe { mutex.init() };
    let mut lock = unsafe { PraminMutex::lock(&mutex) }.unwrap();
    host::set_irql(2);
    let raised = unsafe { PraminMutex::lock(&mutex) }.is_none();
    lock.acquire();
    host::set_irql(0);
    assert!(raised);
    assert!(lock.refused());
    assert!(lock.held.is_none());
    assert!(unsafe { PraminMutex::lock(core::ptr::null()) }.is_none());
}

fn bar(size: u64) -> PciResourceBar {
    PciResourceBar {
        bar_index: 1,
        flags: 0,
        physical_address: 0xc000_0000,
        size,
    }
}

#[test]
fn bar1_ranges_are_whole_pages_inside_the_bar() {
    use Bar1Error::{Alignment, Range};
    let size = 0x1000_0000;
    let range = |offset, bytes| bar1_range(bar(size), offset, bytes);
    assert_eq!(range(0, 0x1000), Ok((0xc000_0000, 0x1000)));
    assert_eq!(range(size - 0x2000, 0x2000), Ok((0xcfff_e000, 0x2000)));
    assert_eq!(range(0, 0), Err(Range));
    assert_eq!(range(size, 0x1000), Err(Range));
    assert_eq!(range(size - 0x1000, 0x2000), Err(Range));
    assert_eq!(range(u64::MAX - 0xfff, 0x1000), Err(Range));
    assert_eq!(range(0x800, 0x1000), Err(Alignment));
    assert_eq!(range(0, 0x1004), Err(Alignment));
    let mut absent = bar(size);
    absent.physical_address = 0;
    assert_eq!(bar1_range(absent, 0, 0x1000), Err(Range));
    let mut wraps = bar(size);
    wraps.physical_address = u64::MAX - 0xfff;
    assert_eq!(bar1_range(wraps, 0, 0x2000), Err(Range));
}

#[test]
fn bar1_words_stay_inside_the_mapped_range() {
    use Bar1Error::{Alignment, Range};
    let word = |at| word_at(0x5000, 0x1000, at);
    assert_eq!(word(0x5000), Ok(0));
    assert_eq!(word(0x5ffc), Ok(0xffc));
    assert_eq!(word(0x4ffc), Err(Range));
    assert_eq!(word(0x6000), Err(Range));
    assert_eq!(word(0), Err(Range));
    assert_eq!(word(u64::MAX - 3), Err(Range));
    assert_eq!(word(0x5002), Err(Alignment));
}

#[test]
fn bar1_window_reads_back_and_unmaps() {
    let balance = host::pool_balance();
    let mut window = unsafe { Bar1Window::map(bar(0x10_0000), 0x3000, 0x2000) }.unwrap();
    assert_eq!(window.write32(0x4ffc, 0x1234_5678), Ok(()));
    assert_eq!(window.read32(0x4ffc), Ok(0x1234_5678));
    assert_eq!(window.read32(0x3000), Ok(0));
    assert_eq!(window.read32(0x5000), Err(Bar1Error::Range));
    assert_eq!(window.write32(0x2ffc, 1), Err(Bar1Error::Range));
    window.unmap();
    assert_eq!(host::pool_balance(), balance);

    host::fail_next_allocation();
    let failed = unsafe { Bar1Window::map(bar(0x10_0000), 0, 0x1000) };
    assert_eq!(failed.err(), Some(Bar1Error::Map));
    host::set_irql(1);
    let raised = unsafe { Bar1Window::map(bar(0x10_0000), 0, 0x1000) }.err();
    host::set_irql(0);
    assert_eq!(raised, Some(Bar1Error::Map));
    assert_eq!(host::pool_balance(), balance);
}
