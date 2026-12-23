//! SEC2 command queue: asks the signed ACR firmware, which stays resident on SEC2, to load and
//! authenticate FECS and GPCCS from WPR.
//!
//! Linux: `src/nvidia/src/gpu/gp107_sec2.rs`, the bootstrap command and reply of
//! `gp107_acr.rs` and the SEC2 half of `verify_graphics_falcons` in
//! `src/nvidia/kernel/gp107_firmware.rs`, all at aaeb3499 (nvdriver, MIT). They follow Linux v6.8
//! Nouveau `nvkm/engine/sec2/gp102.c`, `nvkm/falcon/{cmdq,msgq}.c` and `include/nvfw/sec2.h`.
//!
//! aaeb3499 accepts a 32-byte ring where c47cf337 wanted at least 36 bytes; this follows
//! aaeb3499.
#![forbid(unsafe_code)]

use super::falcon::{start_falcon, SEC2};
use super::YIELD_US;
use crate::gpu::MmioAccess;
use crate::platform::Clock;

const EMEM_BASE: u32 = 0x100_0000;
const EMEM_BYTES: u32 = 0x1_0000;
const CMD_HEAD: u32 = SEC2 + 0xa00;
const CMD_TAIL: u32 = SEC2 + 0xa04;
const MSG_HEAD: u32 = SEC2 + 0xa30;
const MSG_TAIL: u32 = SEC2 + 0xa34;
const EMEM_CONTROL: u32 = SEC2 + 0xac0;
const EMEM_DATA: u32 = SEC2 + 0xac4;

/// Polls of [`YIELD_US`] each queue step gets.
pub const QUEUE_POLLS: u32 = 250;

/// The graphics falcons SEC2 bootstraps, by their ACR falcon id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphicsFalcon {
    Fecs = 2,
    Gpccs = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueError {
    /// A queue pointer, descriptor or init message is not what SEC2 publishes.
    Malformed,
    Timeout,
    /// The reply is not for the outstanding command.
    UnexpectedReply,
    /// The ACR refused the falcon with this status.
    Firmware(u32),
}

/// A queue failure with the SEC2 state read right after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sec2Failure {
    pub error: QueueError,
    pub cpuctl: u32,
    pub message_head: u32,
    pub message_tail: u32,
}

#[derive(Clone, Copy)]
struct Ring {
    start: u32,
    end: u32,
}

impl Ring {
    fn from_descriptor(entry: [u8; 8]) -> Result<Self, QueueError> {
        let start = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let size = u32::from(u16::from_le_bytes([entry[4], entry[5]]));
        let end = start.checked_add(size).ok_or(QueueError::Malformed)?;
        if entry[6] != 0
            || start < EMEM_BASE
            || end > EMEM_BASE + EMEM_BYTES
            || size < 32
            || (start | size) & 3 != 0
        {
            return Err(QueueError::Malformed);
        }
        Ok(Self { start, end })
    }

    fn contains(self, position: u32) -> bool {
        position >= self.start && position < self.end && position & 3 == 0
    }
}

/// `address` must be at or above [`EMEM_BASE`]; the callers checked it.
fn read_emem(io: &mut impl MmioAccess, address: u32, bytes: &mut [u8]) {
    io.write32(EMEM_CONTROL, (1 << 25) | (address - EMEM_BASE));
    for part in bytes.as_chunks_mut::<4>().0 {
        *part = io.read32(EMEM_DATA).to_le_bytes();
    }
}

fn write_emem(io: &mut impl MmioAccess, address: u32, bytes: &[u8]) {
    io.write32(EMEM_CONTROL, (1 << 24) | (address - EMEM_BASE));
    for part in bytes.as_chunks::<4>().0 {
        io.write32(EMEM_DATA, u32::from_le_bytes(*part));
    }
}

/// Bootstrap-falcon command: reset the falcon, interrupt on completion.
fn bootstrap_command(falcon: GraphicsFalcon, sequence: u8) -> [u8; 16] {
    let mut command = [0; 16];
    command[..4].copy_from_slice(&[8, 16, 3, sequence]);
    command[12..].copy_from_slice(&(falcon as u32).to_le_bytes());
    command
}

fn check_bootstrap_reply(
    reply: &[u8; 16],
    falcon: GraphicsFalcon,
    sequence: u8,
) -> Result<(), QueueError> {
    let word =
        |at: usize| u32::from_le_bytes([reply[at], reply[at + 1], reply[at + 2], reply[at + 3]]);
    if reply[0] != 8
        || reply[1] != 16
        || reply[3] != sequence
        || reply[4] != 0
        || word(12) != falcon as u32
    {
        return Err(QueueError::UnexpectedReply);
    }
    match word(8) {
        0 => Ok(()),
        status => Err(QueueError::Firmware(status)),
    }
}

struct Queues {
    command: Ring,
    message: Ring,
}

impl Queues {
    /// Waits for the init message and takes the two queue descriptors from it.
    fn initialize(
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
        polls: u32,
    ) -> Result<Self, QueueError> {
        for _ in 0..polls {
            let head = io.read32(MSG_HEAD);
            let tail = io.read32(MSG_TAIL);
            if head == tail {
                clock.sleep_us(YIELD_US);
                continue;
            }
            if tail < EMEM_BASE
                || tail & 3 != 0
                || head != tail.checked_add(32).ok_or(QueueError::Malformed)?
                || head > EMEM_BASE + EMEM_BYTES
            {
                return Err(QueueError::Malformed);
            }
            let mut init = [0u8; 32];
            read_emem(io, tail, &mut init);
            if init[0] != 1 || init[1] != 32 || init[4] != 0 || init[5] != 2 {
                return Err(QueueError::Malformed);
            }
            let descriptors = init.as_chunks::<8>().0;
            let first = Ring::from_descriptor(descriptors[1])?;
            let second = Ring::from_descriptor(descriptors[2])?;
            let (command, message) = match (init[15], init[23]) {
                (0, 1) => (first, second),
                (1, 0) => (second, first),
                _ => return Err(QueueError::Malformed),
            };
            if (command.start < message.end && message.start < command.end)
                || !message.contains(tail)
                || !message.contains(head)
            {
                return Err(QueueError::Malformed);
            }
            io.write32(MSG_TAIL, head);
            return Ok(Self { command, message });
        }
        Err(QueueError::Timeout)
    }

    fn send(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
        command: &[u8; 16],
        polls: u32,
    ) -> Result<(), QueueError> {
        for _ in 0..polls {
            let head = io.read32(CMD_HEAD);
            let tail = io.read32(CMD_TAIL);
            if !self.command.contains(head) || !self.command.contains(tail) {
                return Err(QueueError::Malformed);
            }
            let bytes = command.len() as u32;
            let address = if head < tail && tail - head > bytes
                || head >= tail && self.command.end - head >= bytes + 4
            {
                head
            } else if head >= tail && tail - self.command.start > bytes {
                // Rewind: tell SEC2 to continue at the start of the ring.
                write_emem(io, head, &[0, 4, 0, 0]);
                self.command.start
            } else {
                clock.sleep_us(YIELD_US);
                continue;
            };
            write_emem(io, address, command);
            io.write32(CMD_HEAD, address + bytes);
            return Ok(());
        }
        Err(QueueError::Timeout)
    }

    fn receive(
        &self,
        io: &mut impl MmioAccess,
        clock: &mut impl Clock,
        falcon: GraphicsFalcon,
        sequence: u8,
        polls: u32,
    ) -> Result<(), QueueError> {
        for _ in 0..polls {
            let head = io.read32(MSG_HEAD);
            let tail = io.read32(MSG_TAIL);
            if !self.message.contains(head) || !self.message.contains(tail) {
                return Err(QueueError::Malformed);
            }
            let position = if head < tail {
                self.message.start
            } else {
                tail
            };
            if head == position {
                clock.sleep_us(YIELD_US);
                continue;
            }
            let mut reply = [0u8; 16];
            if head - position < reply.len() as u32 {
                return Err(QueueError::Malformed);
            }
            read_emem(io, position, &mut reply);
            check_bootstrap_reply(&reply, falcon, sequence)?;
            io.write32(MSG_TAIL, position + reply.len() as u32);
            return Ok(());
        }
        Err(QueueError::Timeout)
    }
}

/// Bootstraps FECS, then GPCCS, over the queues of a running SEC2.
pub fn bootstrap_graphics(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
    polls: u32,
) -> Result<(), QueueError> {
    let queues = Queues::initialize(io, clock, polls)?;
    for (sequence, falcon) in [(0, GraphicsFalcon::Fecs), (1, GraphicsFalcon::Gpccs)] {
        queues.send(io, clock, &bootstrap_command(falcon, sequence), polls)?;
        queues.receive(io, clock, falcon, sequence, polls)?;
    }
    Ok(())
}

/// Starts SEC2, on which the ACR loader has just halted successfully, and bootstraps the
/// graphics falcons. After a failure the caller must reset SEC2 before using it again.
#[inline(never)]
pub fn start_and_bootstrap(
    io: &mut impl MmioAccess,
    clock: &mut impl Clock,
) -> Result<(), Sec2Failure> {
    io.write32(SEC2 + 0x014, u32::MAX);
    start_falcon(io, SEC2);
    bootstrap_graphics(io, clock, QUEUE_POLLS).map_err(|error| Sec2Failure {
        error,
        cpuctl: io.read32(SEC2 + 0x100),
        message_head: io.read32(MSG_HEAD),
        message_tail: io.read32(MSG_TAIL),
    })
}
