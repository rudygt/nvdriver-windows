//! The write-protected-region (WPR) shadow image that ACR verifies and copies: FECS, GPCCS
//! and SEC2 with their light-secure signatures, headers and boot descriptors.
//!
//! Linux: nvdriver `src/nvidia/src/gpu/gp107_wpr.rs` at aaeb3499 (`compose` and the graphics
//! and SEC2 clients), with the parts of `lsf_image.rs` (`Signature`) and `lsf_entry.rs`
//! (`Loader`, placement, headers, boot descriptor) that it uses. None of these files changed
//! since c47cf337. The Linux file cites Nouveau v6.8 `nvkm/subdev/acr/{gp102,lsfw}.c`,
//! `nvkm/engine/gr/gm200.c` and `nvkm/engine/sec2/gp102.c`. `wpr_vectors.rs` holds the Linux
//! results for synthetic files (`[V]`).
//!
//! Not ported: `compose_with_pmu`, `compose_pmu_clients` and `write_pmu_entry` (PMU, DPU and
//! NVDEC clients, segment-table entries, the 1 MiB region). They serve the signed-PMU clock
//! control and come with it.
//!
//! Layout of the image, offsets from its start:
//! - `0`: one 24-byte WPR header per client, then a `0xffff_ffff` terminator;
//! - from `0x300`, per client: a 240-byte LSB header on a 256-byte boundary, the client image
//!   on the next 4 KiB boundary, and 256 bytes holding an 84-byte boot descriptor.
//!
//! Composing the image authenticates nothing; ACR checks the signatures.
#![forbid(unsafe_code)]

use super::acr_image::REGION_ALIGNMENT;
use super::Error;

/// Falcon ids of the light-secure structures.
pub const FALCON_FECS: u32 = 2;
pub const FALCON_GPCCS: u32 = 3;
pub const FALCON_SEC2: u32 = 7;

const FIRST_LSB: u32 = 0x300;
const WPR_HEADER_BYTES: usize = 24;
const LSB_HEADER_BYTES: usize = 240;
const SIGNATURE_BYTES: usize = 192;
const BOOT_DESCRIPTOR_BYTES: usize = 84;
/// ACR on SEC2 starts the clients (`BootstrapOwner::Seven` on Linux).
const BOOTSTRAP_OWNER: u32 = 7;
const SEC2_EMEM_ARGUMENT: u32 = 0x100_0000;
const SEC2_UCODE_DMA: u32 = 6;

/// `gr/{fecs,gpccs}_{bl,inst,data,sig}.bin`.
#[derive(Clone, Copy)]
pub struct GraphicsFirmware<'a> {
    pub bootloader: &'a [u8],
    pub instructions: &'a [u8],
    pub data: &'a [u8],
    pub signature: &'a [u8],
}

/// `sec2/{desc,image,sig}-1.bin`.
#[derive(Clone, Copy)]
pub struct Sec2Firmware<'a> {
    pub descriptor: &'a [u8],
    pub image: &'a [u8],
    pub signature: &'a [u8],
}

/// Where a client's code and data lie in its image.
#[derive(Clone, Copy)]
struct Loader {
    bootloader_size: u32,
    bootloader_imem_offset: u32,
    app_start: u32,
    app_size: u32,
    app_entry: u32,
    code_offset: u32,
    code_size: u32,
    data_offset: u32,
    data_size: u32,
}

struct Client<'a> {
    id: u32,
    signature: &'a [u8],
    loader: Loader,
    /// Copied to the image start, the code offset and the data offset.
    parts: [&'a [u8]; 3],
    image_bytes: u32,
}

#[derive(Clone, Copy)]
struct Bootstrap {
    /// Started later, on request, instead of by ACR itself.
    lazy: bool,
    dma_context: u32,
    arguments: Option<u32>,
}

struct Placement {
    lsb: u32,
    image: u32,
    boot_descriptor: u32,
    next: u32,
}

const GRAPHICS_BOOT: Bootstrap = Bootstrap {
    lazy: true,
    dma_context: 0,
    arguments: None,
};
const SEC2_BOOT: Bootstrap = Bootstrap {
    lazy: false,
    dma_context: SEC2_UCODE_DMA,
    arguments: Some(SEC2_EMEM_ARGUMENT),
};

fn aligned(value: u32, alignment: u32) -> Result<u32, Error> {
    value
        .checked_next_multiple_of(alignment)
        .ok_or(Error::Invalid)
}

fn sum(a: u32, b: u32) -> Result<u32, Error> {
    a.checked_add(b).ok_or(Error::Invalid)
}

fn len_u32(bytes: &[u8]) -> Result<u32, Error> {
    u32::try_from(bytes.len()).map_err(|_| Error::Invalid)
}

fn bytes_at(input: &[u8], offset: usize, len: usize) -> Result<&[u8], Error> {
    input
        .get(offset..offset.checked_add(len).ok_or(Error::Invalid)?)
        .ok_or(Error::Invalid)
}

fn word(input: &[u8], offset: usize) -> Result<u32, Error> {
    let field = bytes_at(input, offset, 4)?;
    Ok(u32::from_le_bytes(
        field.try_into().map_err(|_| Error::Invalid)?,
    ))
}

fn store(output: &mut [u8], offset: usize, bytes: &[u8]) -> Result<(), Error> {
    let end = offset.checked_add(bytes.len()).ok_or(Error::Invalid)?;
    output
        .get_mut(offset..end)
        .ok_or(Error::Invalid)?
        .copy_from_slice(bytes);
    Ok(())
}

fn store_word(output: &mut [u8], offset: usize, value: u32) -> Result<(), Error> {
    store(output, offset, &value.to_le_bytes())
}

/// Accepts a 192-byte `lsf_signature_v1` for falcon `id` that carries a version: keys (64),
/// present flag and falcon id, `supports_versioning` at 76, version at 80, dependency count
/// (at most 11) at 84.
fn signed_for(signature: &[u8], id: u32) -> Result<&[u8], Error> {
    if signature.len() != SIGNATURE_BYTES
        || word(signature, 84)? > 11
        || word(signature, 72)? != id
        || word(signature, 76)? == 0
    {
        return Err(Error::Invalid);
    }
    Ok(signature)
}

fn graphics(input: GraphicsFirmware<'_>, id: u32) -> Result<Client<'_>, Error> {
    let descriptor = word(input.bootloader, 12)? as usize;
    let image_start = word(input.bootloader, 16)? as usize;
    let descriptor = bytes_at(input.bootloader, descriptor, 24)?;
    let bootloader_size = aligned(word(descriptor, 12)?, 256)?;
    if bootloader_size == 0
        || bootloader_size > word(input.bootloader, 20)?
        || input.instructions.is_empty()
        || input.data.is_empty()
    {
        return Err(Error::Invalid);
    }
    let bootloader = bytes_at(input.bootloader, image_start, bootloader_size as usize)?;
    let bootloader_imem_offset = word(descriptor, 0)?
        .checked_mul(256)
        .ok_or(Error::Invalid)?;
    let code_size = aligned(len_u32(input.instructions)?, 256)?;
    let data_size = aligned(len_u32(input.data)?, 256)?;
    let app_size = sum(code_size, data_size)?;
    Ok(Client {
        id,
        signature: signed_for(input.signature, id)?,
        loader: Loader {
            bootloader_size,
            bootloader_imem_offset,
            app_start: bootloader_size,
            app_size,
            app_entry: 0,
            code_offset: 0,
            code_size,
            data_offset: code_size,
            data_size,
        },
        parts: [bootloader, input.instructions, input.data],
        image_bytes: sum(bootloader_size, app_size)?,
    })
}

fn sec2(input: Sec2Firmware<'_>) -> Result<Client<'_>, Error> {
    let desc = input.descriptor;
    if desc.len() != word(desc, 0)? as usize || word(desc, 80)? != 0 {
        return Err(Error::Invalid);
    }
    let loader = Loader {
        bootloader_size: aligned(word(desc, 84)?, 256)?,
        bootloader_imem_offset: word(desc, 88)?,
        app_start: word(desc, 96)?,
        app_size: aligned(word(desc, 100)?, 256)?,
        app_entry: word(desc, 108)?,
        code_offset: word(desc, 116)?,
        code_size: word(desc, 120)?,
        data_offset: word(desc, 124)?,
        data_size: word(desc, 128)?,
    };
    let image_bytes = sum(loader.app_start, loader.app_size)?;
    if image_bytes as usize != input.image.len()
        || loader.app_start < loader.bootloader_size
        || (loader.app_start | loader.code_offset | loader.data_offset) & 255 != 0
        || sum(loader.code_offset, loader.code_size)? > loader.data_offset
        || sum(loader.data_offset, loader.data_size)? > loader.app_size
    {
        return Err(Error::Invalid);
    }
    Ok(Client {
        id: FALCON_SEC2,
        signature: signed_for(input.signature, FALCON_SEC2)?,
        loader,
        parts: [input.image, &[], &[]],
        image_bytes,
    })
}

/// Where a client whose records may start at `cursor` goes.
fn place(cursor: u32, image_bytes: u32) -> Result<Placement, Error> {
    let lsb = aligned(cursor, 256)?;
    let image = aligned(sum(lsb, LSB_HEADER_BYTES as u32)?, 4096)?;
    let boot_descriptor = aligned(sum(image, image_bytes)?, 256)?;
    Ok(Placement {
        lsb,
        image,
        boot_descriptor,
        next: sum(boot_descriptor, 256)?,
    })
}

/// The WPR header (table entry `index`) and the LSB header.
#[inline(never)]
fn write_headers(
    client: &Client<'_>,
    placement: &Placement,
    index: usize,
    lazy: bool,
    output: &mut [u8],
) -> Result<(), Error> {
    let loader = &client.loader;
    let version = word(client.signature, 80)?;
    for (field, value) in [
        client.id,
        placement.lsb,
        BOOTSTRAP_OWNER,
        u32::from(lazy),
        version,
        1,
    ]
    .into_iter()
    .enumerate()
    {
        store_word(output, index * WPR_HEADER_BYTES + field * 4, value)?;
    }
    let lsb = placement.lsb as usize;
    store(output, lsb, client.signature)?;
    let bootloader = aligned(loader.bootloader_size, 256)?;
    let code = aligned(loader.data_offset, 256)?;
    let data = aligned(loader.app_size, 256)?
        .checked_sub(code)
        .ok_or(Error::Invalid)?;
    for (field, value) in [
        placement.image,
        sum(bootloader, code)?,
        data,
        bootloader,
        loader.bootloader_imem_offset,
        placement.boot_descriptor,
        256,
        sum(loader.code_offset, loader.app_start)?,
        loader.code_size,
        sum(loader.data_offset, loader.app_start)?,
        loader.data_size,
        if client.id == FALCON_GPCCS { 8 } else { 0 },
    ]
    .into_iter()
    .enumerate()
    {
        store_word(output, lsb + SIGNATURE_BYTES + field * 4, value)?;
    }
    Ok(())
}

/// The boot descriptor, with the addresses the falcon sees once the region is protected.
#[inline(never)]
fn write_boot_descriptor(
    loader: &Loader,
    image_address: u64,
    boot: Bootstrap,
    output: &mut [u8],
) -> Result<(), Error> {
    if image_address & 255 != 0
        || (loader.app_start | loader.data_offset | loader.code_offset) & 255 != 0
    {
        return Err(Error::Invalid);
    }
    let code = image_address
        .checked_add(u64::from(loader.app_start))
        .ok_or(Error::Invalid)?;
    let data = code
        .checked_add(u64::from(loader.data_offset))
        .ok_or(Error::Invalid)?;
    let output = output
        .get_mut(..BOOT_DESCRIPTOR_BYTES)
        .ok_or(Error::Invalid)?;
    store_word(output, 0x20, boot.dma_context)?;
    store(output, 0x24, &code.to_le_bytes())?;
    store_word(output, 0x2c, loader.code_offset)?;
    store_word(output, 0x30, loader.code_size)?;
    store_word(output, 0x3c, loader.app_entry)?;
    store(output, 0x40, &data.to_le_bytes())?;
    store_word(output, 0x48, loader.data_size)?;
    if let Some(offset) = boot.arguments {
        store_word(output, 0x4c, 1)?;
        store_word(output, 0x50, offset)?;
    }
    Ok(())
}

/// Writes one client into the zeroed `output`; returns the cursor of the next one.
#[inline(never)]
fn write_client(
    client: &Client<'_>,
    cursor: u32,
    index: usize,
    wpr_address: u64,
    boot: Bootstrap,
    output: &mut [u8],
) -> Result<u32, Error> {
    let placement = place(cursor, client.image_bytes)?;
    write_headers(client, &placement, index, boot.lazy, output)?;
    let app = sum(placement.image, client.loader.app_start)?;
    for (offset, payload) in [
        placement.image,
        sum(app, client.loader.code_offset)?,
        sum(app, client.loader.data_offset)?,
    ]
    .into_iter()
    .zip(client.parts)
    {
        store(output, offset as usize, payload)?;
    }
    let image_address = wpr_address
        .checked_add(u64::from(placement.image))
        .ok_or(Error::Invalid)?;
    write_boot_descriptor(
        &client.loader,
        image_address,
        boot,
        output
            .get_mut(placement.boot_descriptor as usize..)
            .ok_or(Error::Invalid)?,
    )?;
    Ok(placement.next)
}

// Each parsed client lives in its own frame, so `compose` stays small.
#[inline(never)]
fn next_after_graphics(cursor: u32, input: GraphicsFirmware<'_>, id: u32) -> Result<u32, Error> {
    Ok(place(cursor, graphics(input, id)?.image_bytes)?.next)
}

#[inline(never)]
fn next_after_sec2(cursor: u32, input: Sec2Firmware<'_>) -> Result<u32, Error> {
    Ok(place(cursor, sec2(input)?.image_bytes)?.next)
}

#[inline(never)]
fn write_graphics(
    input: GraphicsFirmware<'_>,
    id: u32,
    cursor: u32,
    index: usize,
    wpr_address: u64,
    output: &mut [u8],
) -> Result<u32, Error> {
    let client = graphics(input, id)?;
    write_client(&client, cursor, index, wpr_address, GRAPHICS_BOOT, output)
}

#[inline(never)]
fn write_sec2(
    input: Sec2Firmware<'_>,
    cursor: u32,
    index: usize,
    wpr_address: u64,
    output: &mut [u8],
) -> Result<u32, Error> {
    let client = sec2(input)?;
    write_client(&client, cursor, index, wpr_address, SEC2_BOOT, output)
}

/// Composes the shadow image for the final protected address `wpr_address` (256 KiB aligned)
/// at the start of `output` and returns the region size, a multiple of 256 KiB. The shadow and
/// the protected region each take that many bytes of VRAM. Nothing is written on an error in
/// the inputs or when `output` is too small.
pub fn compose(
    fecs: GraphicsFirmware<'_>,
    gpccs: GraphicsFirmware<'_>,
    controller: Sec2Firmware<'_>,
    wpr_address: u64,
    output: &mut [u8],
) -> Result<u32, Error> {
    if wpr_address & (REGION_ALIGNMENT - 1) != 0 {
        return Err(Error::Invalid);
    }
    let next = next_after_graphics(FIRST_LSB, fecs, FALCON_FECS)?;
    let next = next_after_graphics(next, gpccs, FALCON_GPCCS)?;
    let next = next_after_sec2(next, controller)?;
    let region = aligned(next, REGION_ALIGNMENT as u32)?;
    wpr_address
        .checked_add(u64::from(region))
        .ok_or(Error::Invalid)?;
    let output = output.get_mut(..region as usize).ok_or(Error::Invalid)?;
    output.fill(0);
    let next = write_graphics(fecs, FALCON_FECS, FIRST_LSB, 0, wpr_address, output)?;
    let next = write_graphics(gpccs, FALCON_GPCCS, next, 1, wpr_address, output)?;
    write_sec2(controller, next, 2, wpr_address, output)?;
    store_word(output, 3 * WPR_HEADER_BYTES, u32::MAX)?;
    Ok(region)
}
