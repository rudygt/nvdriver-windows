//! Bounded whole-blob unpack for original packed firmware descriptors.
//!
//! Mirrors `nvdriver`'s `nv_rs_core::gpu::firmware_unpack` (same algorithm, same API names).
//! Original 017871/017875 selects raw DEFLATE (RFC 1951) with flag bit 0, using a 32 KiB
//! history window. All storage and the [`Workspace`] belong to the caller, so a kernel
//! caller can place them in non-paged pool instead of on its small stack. Decoded bytes
//! are NOT a signed-firmware compatibility, authentication or GPU-ready proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Empty,
    InputBounds,
    OutputBounds,
    InvalidBlock,
    InvalidTree,
    InvalidCode,
    InvalidRepeat,
    InvalidDistance,
    SizeMismatch,
    Budget,
    Alignment,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failure {
    pub kind: Kind,
    pub input_bits: usize,
    pub output_bytes: usize,
}
/// The record header is shared with [`super::firmware_pack`] (one type on both sides,
/// as in `nv_rs_core`, where the pack module imports it from here).
pub use super::firmware_pack::Header;
#[derive(Clone, Copy)]
pub enum Role {
    Primary,
    Metadata,
}
#[derive(Clone, Copy)]
pub struct Limits {
    pub max_output: usize,
    pub max_blocks: u32,
    pub max_symbols: u64,
}
#[derive(Debug)]
pub struct Decoded {
    bytes: usize,
    consumed: usize,
}
impl Decoded {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn input_consumed(&self) -> usize {
        self.consumed
    }
}
impl Header {
    /// Original 012101 roles: primary allocation rounds to 256; metadata must be
    /// word-sized. Overflow is rejected instead of reproducing unsafe wrapping.
    pub fn allocation_size(self, role: Role) -> Result<usize, Kind> {
        if self.decoded_size == 0 {
            return Err(Kind::Empty);
        }
        match role {
            Role::Primary => self
                .decoded_size
                .checked_add(255)
                .map(|n| (n & !255) as usize)
                .ok_or(Kind::OutputBounds),
            Role::Metadata => {
                if self.decoded_size & 3 != 0 {
                    Err(Kind::Alignment)
                } else {
                    Ok(self.decoded_size as usize)
                }
            }
        }
    }
}
struct Table<const N: usize> {
    count: [u16; 16],
    first: [u16; 16],
    offset: [u16; 16],
    symbols: [u16; N],
    bits: u8,
}
impl<const N: usize> Table<N> {
    const fn new() -> Self {
        Self {
            count: [0; 16],
            first: [0; 16],
            offset: [0; 16],
            symbols: [0; N],
            bits: 0,
        }
    }
    fn build(&mut self, lengths: &[u8]) -> Result<(), Kind> {
        if lengths.len() > N {
            return Err(Kind::InvalidTree);
        }
        self.count.fill(0);
        self.bits = 0;
        for &length in lengths {
            if length > 15 {
                return Err(Kind::InvalidTree);
            }
            if length != 0 {
                self.count[length as usize] += 1;
                self.bits = self.bits.max(length);
            }
        }
        let mut code = 0u32;
        let mut position = 0u16;
        for bits in 1..16 {
            code = (code + u32::from(self.count[bits - 1])) << 1;
            if code + u32::from(self.count[bits]) > 1u32 << bits {
                return Err(Kind::InvalidTree);
            }
            self.first[bits] = code as u16;
            self.offset[bits] = position;
            position += self.count[bits];
        }
        let mut next = self.offset;
        for (symbol, &length) in lengths.iter().enumerate() {
            if length != 0 {
                let i = next[length as usize] as usize;
                self.symbols[i] = symbol as u16;
                next[length as usize] += 1;
            }
        }
        Ok(())
    }
    /// zlib `inflate_table` rule for a built dynamic code: the set must be complete, or empty
    /// (a literal-only block has no distance codes). `single` also accepts one 1-bit code,
    /// which RFC 1951 allows for the literal/length and distance codes but not for the
    /// code-length code. Over-subscribed sets were already refused by [`Table::build`].
    fn complete(&self, single: bool) -> Result<(), Kind> {
        let mut space = 0u32;
        for (bits, &count) in self.count.iter().enumerate().skip(1) {
            space += u32::from(count) << (15 - bits);
        }
        if space == 0 || space == 1 << 15 || (single && self.bits == 1) {
            Ok(())
        } else {
            Err(Kind::InvalidTree)
        }
    }
    fn decode(&self, input: &mut Bits<'_>) -> Result<u16, Kind> {
        let mut code = 0u32;
        for bits in 1..=usize::from(self.bits) {
            code = (code << 1) | input.take(1)?;
            let first = u32::from(self.first[bits]);
            if code >= first && code - first < u32::from(self.count[bits]) {
                return Ok(self.symbols[usize::from(self.offset[bits]) + (code - first) as usize]);
            }
        }
        Err(Kind::InvalidCode)
    }
}
/// About 1.3 KiB; retain in caller/heap storage for kernel use, not a recursive
/// decoder frame. It contains no borrowed firmware or native allocation state.
/// Plain integer/array scratch storage. The all-zero bit pattern is valid and
/// equivalent to `new()`, including when supplied by a zeroing OS allocator.
/// Keep that initialization contract when extending this type.
pub struct Workspace {
    literal: Table<288>,
    distance: Table<32>,
    length_code: Table<19>,
    lengths: [u8; 320],
}
impl Workspace {
    pub const fn new() -> Self {
        Self {
            literal: Table::new(),
            distance: Table::new(),
            length_code: Table::new(),
            lengths: [0; 320],
        }
    }
}
impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}
struct Bits<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl Bits<'_> {
    fn take(&mut self, n: u8) -> Result<u32, Kind> {
        let mut value = 0;
        for bit in 0..n {
            let byte = *self.bytes.get(self.position / 8).ok_or(Kind::InputBounds)?;
            value |= u32::from((byte >> (self.position & 7)) & 1) << bit;
            self.position = self.position.checked_add(1).ok_or(Kind::InputBounds)?;
        }
        Ok(value)
    }
}
struct Decoder<'a, 'b> {
    input: Bits<'a>,
    output: &'b mut [u8],
    written: usize,
    limits: Limits,
    symbols: u64,
}
const ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
impl Decoder<'_, '_> {
    fn symbol(&mut self) -> Result<(), Kind> {
        if self.symbols >= self.limits.max_symbols {
            return Err(Kind::Budget);
        }
        self.symbols += 1;
        Ok(())
    }
    fn emit(&mut self, value: u8) -> Result<(), Kind> {
        *self
            .output
            .get_mut(self.written)
            .ok_or(Kind::OutputBounds)? = value;
        self.written += 1;
        Ok(())
    }
    fn tables(&mut self, workspace: &mut Workspace, dynamic: bool) -> Result<(), Kind> {
        if !dynamic {
            for (i, length) in workspace.lengths[..288].iter_mut().enumerate() {
                *length = match i {
                    0..=143 => 8,
                    144..=255 => 9,
                    256..=279 => 7,
                    _ => 8,
                };
            }
            workspace.lengths[288..320].fill(5);
            workspace.literal.build(&workspace.lengths[..288])?;
            workspace.distance.build(&workspace.lengths[288..320])?;
            return Ok(());
        }
        let literals = self.input.take(5)? as usize + 257;
        let distances = self.input.take(5)? as usize + 1;
        let codes = self.input.take(4)? as usize + 4;
        if literals > 286 {
            return Err(Kind::InvalidTree);
        }
        workspace.lengths[..19].fill(0);
        for &position in &ORDER[..codes] {
            workspace.lengths[position] = self.input.take(3)? as u8;
        }
        workspace.length_code.build(&workspace.lengths[..19])?;
        workspace.length_code.complete(false)?;
        let total = literals + distances;
        let mut index = 0;
        while index < total {
            let symbol = workspace.length_code.decode(&mut self.input)?;
            let (value, count) = match symbol {
                0..=15 => (symbol as u8, 1),
                16 => {
                    if index == 0 {
                        return Err(Kind::InvalidRepeat);
                    }
                    (
                        workspace.lengths[index - 1],
                        self.input.take(2)? as usize + 3,
                    )
                }
                17 => (0, self.input.take(3)? as usize + 3),
                18 => (0, self.input.take(7)? as usize + 11),
                _ => return Err(Kind::InvalidRepeat),
            };
            let end = index
                .checked_add(count)
                .filter(|n| *n <= total)
                .ok_or(Kind::InvalidRepeat)?;
            // Keep this bounded scalar write usable in a kernel build without
            // compiler-generated GOT calls to memory intrinsics.
            for byte in &mut workspace.lengths[index..end] {
                *byte = core::hint::black_box(value);
            }
            index = end;
        }
        if workspace.lengths[256] == 0 {
            return Err(Kind::InvalidTree);
        }
        workspace.literal.build(&workspace.lengths[..literals])?;
        workspace.literal.complete(true)?;
        workspace
            .distance
            .build(&workspace.lengths[literals..total])?;
        workspace.distance.complete(true)?;
        Ok(())
    }
    fn compressed(&mut self, workspace: &Workspace) -> Result<(), Kind> {
        loop {
            self.symbol()?;
            match workspace.literal.decode(&mut self.input)? {
                value @ 0..=255 => self.emit(value as u8)?,
                256 => return Ok(()),
                value @ 257..=285 => {
                    let index = usize::from(value - 257);
                    let length =
                        LENGTH_BASE[index] + self.input.take(LENGTH_EXTRA[index])? as usize;
                    let code = usize::from(workspace.distance.decode(&mut self.input)?);
                    if code >= 30 {
                        return Err(Kind::InvalidDistance);
                    }
                    let extra = if code < 4 { 0 } else { (code / 2 - 1) as u8 };
                    let distance = DISTANCE_BASE[code] + self.input.take(extra)? as usize;
                    if distance > self.written || distance > 32768 {
                        return Err(Kind::InvalidDistance);
                    }
                    if self
                        .written
                        .checked_add(length)
                        .filter(|end| *end <= self.output.len())
                        .is_none()
                    {
                        return Err(Kind::OutputBounds);
                    }
                    for _ in 0..length {
                        let value = self.output[self.written - distance];
                        self.emit(value)?;
                    }
                }
                _ => return Err(Kind::InvalidCode),
            }
        }
    }
    fn run(&mut self, workspace: &mut Workspace) -> Result<(), Kind> {
        for _ in 0..self.limits.max_blocks {
            let final_block = self.input.take(1)? != 0;
            match self.input.take(2)? {
                0 => {
                    self.input.position = self
                        .input
                        .position
                        .checked_add(7)
                        .ok_or(Kind::InputBounds)?
                        & !7;
                    let length = self.input.take(16)? as u16;
                    let inverse = self.input.take(16)? as u16;
                    if length != !inverse {
                        return Err(Kind::InvalidBlock);
                    }
                    for _ in 0..length {
                        self.symbol()?;
                        let value = self.input.take(8)? as u8;
                        self.emit(value)?;
                    }
                }
                1 => {
                    self.tables(workspace, false)?;
                    self.compressed(workspace)?;
                }
                2 => {
                    self.tables(workspace, true)?;
                    self.compressed(workspace)?;
                }
                _ => return Err(Kind::InvalidBlock),
            }
            if final_block {
                return Ok(());
            }
        }
        Err(Kind::Budget)
    }
}
/// Decode a complete bounded packed descriptor. Partial output survives errors
/// for owner cleanup, but only full success returns Decoded. Trailing container
/// bytes are not interpreted; input_consumed identifies the stream end.
pub fn unpack(
    header: Header,
    storage: &[u8],
    output: &mut [u8],
    workspace: &mut Workspace,
    limits: Limits,
) -> Result<Decoded, Failure> {
    let expected = header.decoded_size as usize;
    let fail = |kind| Failure {
        kind,
        input_bits: 0,
        output_bytes: 0,
    };
    if expected == 0 {
        return Err(fail(Kind::Empty));
    }
    if expected > limits.max_output || expected > output.len() {
        return Err(fail(Kind::OutputBounds));
    }
    if header.flags & 1 == 0 {
        let source = storage
            .get(..expected)
            .ok_or_else(|| fail(Kind::InputBounds))?;
        for (destination, value) in output[..expected].iter_mut().zip(source) {
            *destination = core::hint::black_box(*value);
        }
        return Ok(Decoded {
            bytes: expected,
            consumed: expected,
        });
    }
    let mut decoder = Decoder {
        input: Bits {
            bytes: storage,
            position: 0,
        },
        output: &mut output[..expected],
        written: 0,
        limits,
        symbols: 0,
    };
    let result = decoder.run(workspace).and({
        if decoder.written == expected {
            Ok(())
        } else {
            Err(Kind::SizeMismatch)
        }
    });
    match result {
        Ok(()) => Ok(Decoded {
            bytes: decoder.written,
            consumed: decoder.input.position.div_ceil(8),
        }),
        Err(kind) => Err(Failure {
            kind,
            input_bits: decoder.input.position,
            output_bytes: decoder.written,
        }),
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::boxed::Box;
    use std::vec;
    use std::vec::Vec;

    const LIMITS: Limits = Limits {
        max_output: 1 << 20,
        max_blocks: 64,
        max_symbols: 1 << 20,
    };

    // Raw DEFLATE vectors written by CPython's zlib (wbits -15, level 9; level 0 for stored).
    /// Fixed-Huffman block with back references: b"netlist netlist netlist".
    const FIXED: [u8; 12] = [
        0xcb, 0x4b, 0x2d, 0xc9, 0xc9, 0x2c, 0x2e, 0x51, 0xc8, 0x43, 0xa5, 0x01,
    ];
    /// Stored block: b"stored!".
    const STORED: [u8; 12] = [
        0x01, 0x07, 0x00, 0xf8, 0xff, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x64, 0x21,
    ];
    /// Dynamic-Huffman block over [`lcg_text`]`(32)`.
    const DYNAMIC: [u8; 30] = [
        0x0d, 0xc5, 0x21, 0x12, 0x00, 0x00, 0x08, 0xc3, 0xb0, 0xb7, 0x4e, 0x54, 0x60, 0x56, 0xc3,
        0xff, 0x0f, 0x4c, 0x92, 0x71, 0xb7, 0x08, 0x2f, 0xad, 0x4a, 0xe6, 0xc3, 0x4e, 0xd2, 0x03,
    ];

    // Hand-built dynamic blocks for the code-completeness rule (zlib `inflate_table`); each
    // one checked against CPython zlib, wbits -15. 'A' + (length 3, distance 1) = "AAAA".
    /// Sole distance code with one bit: valid, "AAAA".
    const DIST_ONE_BIT: [u8; 14] = [
        0x0d, 0xc0, 0x01, 0x09, 0x00, 0x00, 0x00, 0x80, 0xa0, 0x6d, 0xfe, 0x3f, 0x55, 0x5a,
    ];
    /// Same block, sole distance code with two bits: zlib "invalid distances set".
    const DIST_TWO_BIT: [u8; 15] = [
        0x0d, 0xc0, 0x01, 0x09, 0x00, 0x00, 0x00, 0x80, 0xa0, 0x6d, 0xfe, 0x3f, 0x55, 0x99, 0x00,
    ];
    /// Literal-only block, no distance codes: valid, "AAA".
    const NO_DISTANCE: [u8; 14] = [
        0x05, 0xc0, 0x01, 0x09, 0x00, 0x00, 0x00, 0x80, 0xa0, 0x6d, 0xfe, 0x3f, 0x25, 0x08,
    ];
    /// Literal/length code of two 2-bit codes: zlib "invalid literal/lengths set".
    const LITERAL_INCOMPLETE: [u8; 14] = [
        0x05, 0xc0, 0x01, 0x09, 0x00, 0x00, 0x00, 0x80, 0xa0, 0x6d, 0xfd, 0x3f, 0x15, 0x20,
    ];
    /// Stored "AB", then a final dynamic block whose only literal code is a 1-bit EOB: valid.
    const LITERAL_EOB_ONLY: [u8; 19] = [
        0x00, 0x02, 0x00, 0xfd, 0xff, 0x41, 0x42, 0x05, 0xc0, 0x01, 0x09, 0x00, 0x00, 0x00, 0x80,
        0xa0, 0xff, 0xaf, 0x05,
    ];
    /// Code-length code of three 2-bit codes: zlib "invalid code lengths set".
    const CODE_LENGTH_INCOMPLETE: [u8; 14] = [
        0x05, 0xc0, 0x01, 0x09, 0x00, 0x00, 0x00, 0x00, 0xa0, 0x6c, 0xf6, 0x2f, 0x25, 0x08,
    ];

    fn lcg_text(n: usize) -> Vec<u8> {
        let mut x: u32 = 1;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
                b"etaoin"[((x >> 16) % 6) as usize]
            })
            .collect()
    }

    fn deflated(decoded_size: u32) -> Header {
        Header {
            decoded_size,
            flags: 1,
        }
    }

    fn run(header: Header, storage: &[u8]) -> Result<Vec<u8>, Failure> {
        let mut output = vec![0u8; header.decoded_size as usize];
        let mut workspace = Box::new(Workspace::new());
        let decoded = unpack(header, storage, &mut output, &mut workspace, LIMITS)?;
        assert_eq!(decoded.bytes(), output.len());
        Ok(output)
    }

    #[test]
    fn decodes_fixed_stored_and_dynamic_blocks() {
        assert_eq!(
            run(deflated(23), &FIXED).unwrap(),
            b"netlist netlist netlist"
        );
        assert_eq!(run(deflated(7), &STORED).unwrap(), b"stored!");
        assert_eq!(run(deflated(32), &DYNAMIC).unwrap(), lcg_text(32));
    }

    #[test]
    fn dynamic_codes_must_be_complete() {
        assert_eq!(run(deflated(4), &DIST_ONE_BIT).unwrap(), b"AAAA");
        assert_eq!(run(deflated(3), &NO_DISTANCE).unwrap(), b"AAA");
        assert_eq!(run(deflated(2), &LITERAL_EOB_ONLY).unwrap(), b"AB");
        for (name, stream, size) in [
            ("distance", &DIST_TWO_BIT[..], 4),
            ("literal", &LITERAL_INCOMPLETE[..], 2),
            ("code length", &CODE_LENGTH_INCOMPLETE[..], 3),
        ] {
            assert_eq!(
                run(deflated(size), stream).unwrap_err().kind,
                Kind::InvalidTree,
                "{name}"
            );
        }
    }

    #[test]
    fn input_consumed_stops_at_the_stream_end() {
        // Trailing container bytes are not part of the stream.
        let mut storage = FIXED.to_vec();
        storage.extend_from_slice(&[0xa5; 8]);
        let mut output = [0u8; 23];
        let mut workspace = Box::new(Workspace::new());
        let done = unpack(deflated(23), &storage, &mut output, &mut workspace, LIMITS).unwrap();
        assert_eq!(done.input_consumed(), FIXED.len());
        let done = unpack(
            deflated(32),
            &DYNAMIC,
            &mut [0u8; 32],
            &mut workspace,
            LIMITS,
        )
        .unwrap();
        assert_eq!(done.input_consumed(), DYNAMIC.len());
    }

    #[test]
    fn stored_records_are_copied_verbatim() {
        let header = Header {
            decoded_size: 4,
            flags: 0x2,
        };
        assert_eq!(run(header, &[1, 2, 3, 4, 5]).unwrap(), [1, 2, 3, 4]);
        assert_eq!(run(header, &[1, 2, 3]).unwrap_err().kind, Kind::InputBounds);
    }

    #[test]
    fn rejects_wrong_sizes_truncation_and_budgets() {
        // Declared size larger or smaller than the stream decodes to.
        assert_eq!(
            run(deflated(24), &FIXED).unwrap_err().kind,
            Kind::SizeMismatch
        );
        assert_eq!(
            run(deflated(22), &FIXED).unwrap_err().kind,
            Kind::OutputBounds
        );
        // Truncated stream.
        assert_eq!(
            run(deflated(32), &DYNAMIC[..20]).unwrap_err().kind,
            Kind::InputBounds
        );
        // Empty header, caller buffer and limit checks happen before decoding.
        assert_eq!(run(deflated(0), &FIXED).unwrap_err().kind, Kind::Empty);
        let mut small = [0u8; 4];
        let mut workspace = Box::new(Workspace::new());
        let failure = unpack(deflated(23), &FIXED, &mut small, &mut workspace, LIMITS).unwrap_err();
        assert_eq!(failure.kind, Kind::OutputBounds);
        let tight = Limits {
            max_symbols: 3,
            ..LIMITS
        };
        let mut output = [0u8; 23];
        let failure = unpack(deflated(23), &FIXED, &mut output, &mut workspace, tight).unwrap_err();
        assert_eq!(failure.kind, Kind::Budget);
        // Block type 3 is reserved.
        assert_eq!(
            run(deflated(1), &[0x07]).unwrap_err().kind,
            Kind::InvalidBlock
        );
        // Stored block whose length and inverse disagree.
        let mut bad = STORED;
        bad[3] ^= 1;
        assert_eq!(run(deflated(7), &bad).unwrap_err().kind, Kind::InvalidBlock);
    }

    #[test]
    fn allocation_sizes_follow_the_original_roles() {
        assert_eq!(deflated(1).allocation_size(Role::Primary), Ok(256));
        assert_eq!(deflated(256).allocation_size(Role::Primary), Ok(256));
        assert_eq!(deflated(24).allocation_size(Role::Metadata), Ok(24));
        assert_eq!(
            deflated(26).allocation_size(Role::Metadata),
            Err(Kind::Alignment)
        );
        assert_eq!(
            deflated(u32::MAX).allocation_size(Role::Primary),
            Err(Kind::OutputBounds)
        );
        assert_eq!(deflated(0).allocation_size(Role::Primary), Err(Kind::Empty));
    }
}
