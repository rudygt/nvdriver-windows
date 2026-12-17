//! Replays the Linux `Aperture` register traces (`pramin_vectors.rs`) against [`super::pramin`].
extern crate std;

use super::pramin::{check_image, read_snapshot, write_image, Aperture, PraminLock};
use super::pramin_vectors::APERTURE;
use super::replay::{assert_trace, Fake, Fixture, Op};
use super::Error;
use crate::gpu::MmioAccess;
use std::vec;
use std::vec::Vec;

/// One step of an aperture program.
pub enum Step {
    Read(u64),
    Write(u64, u32),
    /// Snapshot of `n` bytes; the result is the first word.
    Snapshot(u64, usize),
    WriteImage(u64, &'static [u8]),
    CheckImage(u64, &'static [u8]),
}

pub struct ApertureCase {
    pub name: &'static str,
    pub shared: bool,
    pub fixture: Fixture,
    pub steps: &'static [Step],
    /// Linux errno of the exclusive open (0 = opened).
    pub open: i32,
    /// Per step: the value read, 0 for success, or the Linux errno.
    pub results: &'static [i64],
    pub close: i32,
    pub trace: &'static [Op],
}

fn code(r: Result<i64, Error>) -> i64 {
    r.unwrap_or_else(|e| i64::from(e.errno()))
}

/// `(open errno, step results, close errno, trace, device)`.
type Run = (i32, Vec<i64>, i32, Vec<(u8, u32, u32)>, Fake);

fn run(case: &ApertureCase) -> Run {
    let fake = Fake::new(&case.fixture);
    let mut io = fake.clone();
    let mut lock = fake.clone();
    let mut aperture = if case.shared {
        Aperture::open_shared(&mut io, &mut lock)
    } else {
        match Aperture::open(&mut io, &mut lock) {
            Ok(a) => a,
            Err(e) => return (e.errno(), vec![], 0, fake.take_trace(), fake),
        }
    };
    let mut results = Vec::new();
    for step in case.steps {
        results.push(code(match *step {
            Step::Read(a) => aperture.read(a).map(i64::from),
            Step::Write(a, v) => aperture.write(a, v).map(|()| 0),
            Step::Snapshot(a, n) => {
                let mut buf = vec![0u8; n];
                read_snapshot(&mut aperture, a, &mut buf)
                    .map(|()| i64::from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])))
            }
            Step::WriteImage(a, b) => write_image(&mut aperture, a, b).map(|()| 0),
            Step::CheckImage(a, b) => check_image(&mut aperture, a, b).map(|()| 0),
        }));
    }
    let close = aperture.close().map_or_else(|e| e.errno(), |()| 0);
    (0, results, close, fake.take_trace(), fake)
}

#[test]
fn aperture_matches_the_linux_register_sequences() {
    assert!(APERTURE.len() >= 10);
    for case in APERTURE {
        let (open, results, close, trace, _) = run(case);
        assert_eq!(open, case.open, "{}: open", case.name);
        assert_eq!(results, case.results, "{}: step results", case.name);
        assert_eq!(close, case.close, "{}: close", case.name);
        // The exclusive Windows aperture holds the PRAMIN lock for its whole life (Linux
        // holds its register lease instead): exactly one L first and one U last.
        let trace = if case.shared {
            trace
        } else {
            assert_eq!(
                trace.first(),
                Some(&(b'L', 0, 0)),
                "{}: lock first",
                case.name
            );
            assert_eq!(
                trace.last(),
                Some(&(b'U', 0, 0)),
                "{}: unlock last",
                case.name
            );
            trace[1..trace.len() - 1].to_vec()
        };
        if !case.shared {
            assert!(
                !trace.iter().any(|e| e.0 == b'L' || e.0 == b'U'),
                "{}: lock events inside an exclusive aperture",
                case.name
            );
        }
        assert_trace(case.name, &trace, case.trace);
    }
}

#[derive(Default)]
struct CountingLock {
    held: bool,
    acquired: u32,
}

impl PraminLock for CountingLock {
    fn acquire(&mut self) {
        assert!(!self.held, "PRAMIN lock taken twice");
        self.held = true;
        self.acquired += 1;
    }
    fn release(&mut self) {
        assert!(self.held, "PRAMIN lock released while free");
        self.held = false;
    }
}

#[test]
fn exclusive_lock_is_released_on_every_exit_path() {
    // Failed open.
    let fake = Fake::new(&Fixture {
        init: &[(0x1700, 0xbadf_1100)],
        scripts: &[],
    });
    let mut io = fake.clone();
    let mut lock = CountingLock::default();
    assert_eq!(Aperture::open(&mut io, &mut lock).err(), Some(Error::Io));
    assert!(!lock.held);
    // Dropped without close: lock released, window left as is (Linux has no Drop either).
    let fake = Fake::new(&Fixture {
        init: &[(0x1700, 0x12)],
        scripts: &[],
    });
    let mut io = fake.clone();
    let mut lock = CountingLock::default();
    {
        let mut ap = Aperture::open(&mut io, &mut lock).unwrap();
        ap.write(0x1000_0000, 1).unwrap();
    }
    assert!(!lock.held);
    assert_eq!(fake.reg(0x1700), 0x1000);
}

#[test]
fn shared_aperture_takes_the_lock_per_transaction() {
    let fake = Fake::new(&Fixture {
        init: &[(0x1700, 0x12)],
        scripts: &[],
    });
    let mut io = fake.clone();
    let mut lock = CountingLock::default();
    {
        let mut ap = Aperture::open_shared(&mut io, &mut lock);
        ap.write(0x1000_0000, 1).unwrap();
        assert_eq!(ap.read(0x1000_0000), Ok(1));
        write_image(&mut ap, 0x1000_0010, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        ap.close().unwrap();
    }
    assert!(!lock.held);
    assert_eq!(lock.acquired, 3);
    assert_eq!(fake.reg(0x1700), 0x12);
}

#[test]
fn raw_io_access_drops_the_cached_window() {
    // Exclusive: a selector moved through `io()` is selected again before the next access.
    let fake = Fake::new(&Fixture {
        init: &[(0x1700, 0x12)],
        scripts: &[],
    });
    let mut io = fake.clone();
    let mut lock = CountingLock::default();
    {
        let mut ap = Aperture::open(&mut io, &mut lock).unwrap();
        ap.read(0x1_0000).unwrap();
        ap.io().write32(0x1700, 2);
        ap.write(0x1_0004, 0xabcd).unwrap();
        assert_eq!(fake.reg(0x1700), 1);
        ap.close().unwrap();
    }
    assert_eq!(fake.reg(0x1700), 0x12);
    // The same inside one shared transaction.
    let fake = Fake::new(&Fixture {
        init: &[(0x1700, 0x12)],
        scripts: &[],
    });
    let mut io = fake.clone();
    let mut lock = CountingLock::default();
    {
        let mut ap = Aperture::open_shared(&mut io, &mut lock);
        ap.with_pramin(|inner| {
            inner.read(0x1_0000)?;
            inner.io().write32(0x1700, 2);
            inner.write(0x1_0004, 0xabcd)?;
            assert_eq!(fake.reg(0x1700), 1);
            Ok(())
        })
        .unwrap();
        ap.close().unwrap();
    }
    assert_eq!(fake.reg(0x1700), 0x12);
}
