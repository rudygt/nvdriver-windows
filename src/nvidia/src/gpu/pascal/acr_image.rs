//! The heavy-secure ACR firmware files: container parsing, the load image with its region
//! descriptor, the unload image, and the DMEM descriptor of their bootloader.
//!
//! Linux: nvdriver `src/nvidia/src/gpu/gp107_acr.rs` at aaeb3499 (`AcrFirmware` and its helpers,
//! `StockLoad`; unchanged since c47cf337) and `validate_acr_dma` in
//! `src/nvidia/kernel/gp107_firmware.rs`. The Linux file cites Nouveau v6.8
//! `include/nvfw/{acr,fw,hs}.h`, `nvkm/falcon/fw.c` and `nvkm/subdev/acr/gp102.c`.
//! `acr_image_vectors.rs` holds the Linux results for synthetic files (`[V]`).
//!
//! Every Linux format error became `-EINVAL` in the kernel crate, so all of them are
//! [`Error::Invalid`] here. This module only reads and writes host buffers. Signatures are
//! selected and copied, not checked: the falcon checks them.
//!
//! Not ported: the SEC2 bootstrap command and reply of the same Linux file (graphics part).
#![forbid(unsafe_code)]

use super::falcon::MAX_DESCRIPTOR_BYTES;
use super::Error;
use core::ops::Range;

/// VRAM reserved for the ACR image that the falcon runs (Linux `ACR_CODE_BYTES`).
pub const ACR_CODE_BYTES: usize = 0x10000;
/// Alignment and granularity of the shadow and protected regions.
pub const REGION_ALIGNMENT: u64 = 0x40000;
/// Bytes of the region descriptor at the start of the load image's data segment.
const REGION_DESCRIPTOR_BYTES: usize = 0x23c;
const SIGNATURE_BYTES: usize = 16;

/// A parsed ACR load or unload image with its bootloader. Borrows the firmware files.
pub struct AcrFirmware<'a> {
    pub bootloader: &'a [u8],
    /// Falcon address the bootloader is tagged and started at.
    pub boot_address: u32,
    non_secure_code: Range<u32>,
    secure_code: Range<u32>,
    dmem: Range<u32>,
    image: &'a [u8],
    signature_offset: usize,
    production: &'a [u8],
    debug: &'a [u8],
    records: bool,
}

/// One ACR image as the R580 driver carries it, a load or an unload image, each record
/// unpacked. Records may come from different bundles. (Linux `StockLoad`, which it uses for the
/// default load image and only together with the PMU WPR image.)
#[derive(Clone, Copy)]
pub struct AcrRecords<'a> {
    /// Tag 0x23.
    pub image: &'a [u8],
    /// Tag 0x18: nine words, the load header of the linux-firmware file.
    pub layout: &'a [u8],
    /// Tag 0x3d.
    pub production: &'a [u8],
    /// Tag 0x39.
    pub debug: &'a [u8],
    /// Tag 0x3b.
    pub patch_location: &'a [u8],
    /// Tag 0x3a.
    pub patch_index: &'a [u8],
}

/// An ACR load or unload image. Segments, sizes and the signature slot come from its layout;
/// no particular image size is assumed beyond the limits of [`AcrFirmware::validate_dma`].
#[derive(Clone, Copy)]
pub enum AcrUcode<'a> {
    /// linux-firmware `acr/ucode_load.bin` or `acr/ucode_unload.bin`.
    File(&'a [u8]),
    Records(AcrRecords<'a>),
}

/// The bootloader of an ACR image.
#[derive(Clone, Copy)]
pub enum AcrBootloader<'a> {
    /// linux-firmware `acr/bl.bin` or `acr/unload_bl.bin`.
    File(&'a [u8]),
    /// The R580 records with tags 0x12 (24 bytes, the header of the file) and 0x23.
    Records { header: &'a [u8], image: &'a [u8] },
}

struct Container<'a> {
    header: &'a [u8],
    image: &'a [u8],
}

fn slice(data: &[u8], at: usize, size: usize) -> Result<&[u8], Error> {
    data.get(at..at.checked_add(size).ok_or(Error::Invalid)?)
        .ok_or(Error::Invalid)
}

fn u32_at(data: &[u8], offset: usize) -> Result<u32, Error> {
    let bytes = slice(data, offset, 4)?;
    Ok(u32::from_le_bytes(
        bytes.try_into().map_err(|_| Error::Invalid)?,
    ))
}

/// The `0x10de` firmware file container: magic, version 1, file size, header offset, image
/// offset, image size.
fn container(data: &[u8], header_len: usize) -> Result<Container<'_>, Error> {
    if u32_at(data, 0)? != 0x10de
        || u32_at(data, 4)? != 1
        || u32_at(data, 8)? as usize != data.len()
    {
        return Err(Error::Invalid);
    }
    Ok(Container {
        header: slice(data, u32_at(data, 12)? as usize, header_len)?,
        image: slice(data, u32_at(data, 16)? as usize, u32_at(data, 20)? as usize)?,
    })
}

fn segment(start: u32, len: u32, image_len: usize) -> Result<Range<u32>, Error> {
    let end = start.checked_add(len).ok_or(Error::Invalid)?;
    if len == 0 || end as usize > image_len {
        return Err(Error::Invalid);
    }
    Ok(start..end)
}

fn parse_bootloader(bootloader: AcrBootloader<'_>) -> Result<(&[u8], u32), Error> {
    let (header, image) = match bootloader {
        AcrBootloader::File(data) => {
            let boot = container(data, 24)?;
            (boot.header, boot.image)
        }
        AcrBootloader::Records { header, image } if header.len() == 24 => (header, image),
        AcrBootloader::Records { .. } => return Err(Error::Invalid),
    };
    let address = u32_at(header, 0)?.checked_mul(256).ok_or(Error::Invalid)?;
    let code = slice(
        image,
        u32_at(header, 8)? as usize,
        u32_at(header, 12)? as usize,
    )?;
    Ok((code, address))
}

/// The signature slot must lie inside the data segment.
fn check_signature_slot(offset: usize, dmem: &Range<u32>) -> Result<(), Error> {
    let end = offset.checked_add(SIGNATURE_BYTES).ok_or(Error::Invalid)?;
    if offset < dmem.start as usize || end > dmem.end as usize {
        return Err(Error::Invalid);
    }
    Ok(())
}

impl<'a> AcrFirmware<'a> {
    /// Parses an image and its bootloader; the two may have different forms.
    pub fn parse(ucode: AcrUcode<'a>, bootloader: AcrBootloader<'a>) -> Result<Self, Error> {
        match ucode {
            AcrUcode::File(file) => Self::parse_file(file, bootloader),
            AcrUcode::Records(records) => Self::parse_records(&records, bootloader),
        }
    }

    /// Linux `AcrFirmware::parse`.
    #[inline(never)]
    fn parse_file(ucode: &'a [u8], bootloader: AcrBootloader<'a>) -> Result<Self, Error> {
        let (bootloader, boot_address) = parse_bootloader(bootloader)?;
        let code = container(ucode, 32)?;
        let load = slice(
            ucode,
            u32_at(code.header, 24)? as usize,
            u32_at(code.header, 28)? as usize,
        )?;
        if u32_at(load, 16)? != 1
            || u32_at(code.header, 4)? as usize != SIGNATURE_BYTES
            || u32_at(code.header, 12)? as usize != SIGNATURE_BYTES
        {
            return Err(Error::Invalid);
        }
        let non_secure_code = segment(u32_at(load, 0)?, u32_at(load, 4)?, code.image.len())?;
        let secure_code = segment(u32_at(load, 20)?, u32_at(load, 24)?, code.image.len())?;
        let dmem = segment(u32_at(load, 8)?, u32_at(load, 12)?, code.image.len())?;
        let signature = |offset| {
            let index = u32_at(ucode, u32_at(code.header, 20)? as usize)?;
            let base = u32_at(code.header, offset)?
                .checked_add(index)
                .ok_or(Error::Invalid)?;
            slice(ucode, base as usize, SIGNATURE_BYTES)
        };
        let signature_offset = u32_at(ucode, u32_at(code.header, 16)? as usize)? as usize;
        check_signature_slot(signature_offset, &dmem)?;
        Ok(Self {
            bootloader,
            boot_address,
            non_secure_code,
            secure_code,
            dmem,
            image: code.image,
            signature_offset,
            production: signature(8)?,
            debug: signature(0)?,
            records: false,
        })
    }

    /// Linux `AcrFirmware::parse_stock_load`. The region descriptor (read mask 0xc, not 0xf)
    /// and the boot descriptor (two more zero words) differ from the linux-firmware form.
    #[inline(never)]
    fn parse_records(load: &AcrRecords<'a>, bootloader: AcrBootloader<'a>) -> Result<Self, Error> {
        if load.layout.len() != 36
            || load.production.len() != SIGNATURE_BYTES
            || load.debug.len() != SIGNATURE_BYTES
            || load.patch_location.len() != 4
            || load.patch_index.len() != 4
            || u32_at(load.layout, 16)? != 1
            || u32_at(load.patch_index, 0)? != 0
        {
            return Err(Error::Invalid);
        }
        let part = |offset, length| {
            segment(
                u32_at(load.layout, offset)?,
                u32_at(load.layout, length)?,
                load.image.len(),
            )
        };
        let non_secure_code = part(0, 4)?;
        let secure_code = part(20, 24)?;
        let dmem = part(8, 12)?;
        let signature_offset = u32_at(load.patch_location, 0)? as usize;
        check_signature_slot(signature_offset, &dmem)?;
        let (bootloader, boot_address) = parse_bootloader(bootloader)?;
        Ok(Self {
            bootloader,
            boot_address,
            non_secure_code,
            secure_code,
            dmem,
            image: load.image,
            signature_offset,
            production: load.production,
            debug: load.debug,
            records: true,
        })
    }

    pub fn non_secure_code(&self) -> Range<u32> {
        self.non_secure_code.clone()
    }

    pub fn secure_code(&self) -> Range<u32> {
        self.secure_code.clone()
    }

    pub fn dmem(&self) -> Range<u32> {
        self.dmem.clone()
    }

    pub fn image_size(&self) -> usize {
        self.image.len()
    }

    /// Checks that the image fits [`ACR_CODE_BYTES`], is whole words, and that the secure code
    /// stays inside it after the boot descriptor rounds its offset up to 256 bytes (Linux
    /// `validate_acr_dma`).
    pub fn validate_dma(&self) -> Result<(), Error> {
        let secure_bytes = self.secure_code.end - self.secure_code.start;
        let secure_end = self
            .secure_code
            .start
            .checked_next_multiple_of(0x100)
            .and_then(|offset| offset.checked_add(secure_bytes))
            .ok_or(Error::Invalid)?;
        let image_bytes = self.image.len();
        if image_bytes > ACR_CODE_BYTES
            || !image_bytes.is_multiple_of(4)
            || secure_end as usize > image_bytes
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    /// Writes the load image into the first [`Self::image_size`] bytes of `output`: the
    /// signed image, the signature for this device, and the region descriptor that tells ACR
    /// to copy `[shadow, shadow + size)` to `[protected, protected + size)` and lock it.
    pub fn prepare_load(
        &self,
        shadow: u64,
        protected: u64,
        size: u32,
        debug_device: bool,
        output: &mut [u8],
    ) -> Result<(), Error> {
        let end = protected
            .checked_add(u64::from(size))
            .ok_or(Error::Invalid)?;
        if size == 0
            || (shadow | protected | u64::from(size)) & (REGION_ALIGNMENT - 1) != 0
            || shadow.checked_add(u64::from(size)) != Some(protected)
            || end >> 8 > u64::from(u32::MAX)
        {
            return Err(Error::Invalid);
        }
        let offset = self.dmem.start as usize;
        let descriptor_end = offset
            .checked_add(REGION_DESCRIPTOR_BYTES)
            .ok_or(Error::Invalid)?;
        if descriptor_end > self.dmem.end as usize {
            return Err(Error::Invalid);
        }
        let fields = [
            (0x210, 1),
            (0x21c, 2),
            (0x220, (protected >> 8) as u32),
            (0x224, (end >> 8) as u32),
            (0x228, 1),
            (0x22c, if self.records { 0xc } else { 0xf }),
            (0x230, 0xc),
            (0x234, 2),
            (0x238, (shadow >> 8) as u32),
        ];
        let signature_end = self.signature_offset + self.production.len();
        if fields.iter().any(|&(field, _)| {
            let start = offset + field;
            self.signature_offset < start + 4 && start < signature_end
        }) {
            return Err(Error::Invalid);
        }
        let output = self.copy_signed_image(debug_device, output)?;
        let descriptor = output
            .get_mut(offset..descriptor_end)
            .ok_or(Error::Invalid)?;
        for (field, value) in fields {
            descriptor[field..field + 4].copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }

    /// Writes the unload image, otherwise unmodified, with the signature for this device.
    ///
    /// Linux ran only the linux-firmware image, whose data segment is the 0x100 bytes of the
    /// signature. The default R580 image of GP104 has 0x510 zero bytes in front of its
    /// signature, as if it expected a descriptor there like the load image; whether R580 fills
    /// them is not known, and nothing is written there.
    pub fn prepare_unload(&self, debug_device: bool, output: &mut [u8]) -> Result<(), Error> {
        self.copy_signed_image(debug_device, output).map(|_| ())
    }

    fn copy_signed_image<'b>(
        &self,
        debug_device: bool,
        output: &'b mut [u8],
    ) -> Result<&'b mut [u8], Error> {
        let output = output.get_mut(..self.image.len()).ok_or(Error::Invalid)?;
        output.copy_from_slice(self.image);
        let signature = if debug_device {
            self.debug
        } else {
            self.production
        };
        // The slot was checked against the data segment when the image was parsed.
        output
            .get_mut(self.signature_offset..self.signature_offset + signature.len())
            .ok_or(Error::Invalid)?
            .copy_from_slice(signature);
        Ok(output)
    }

    /// Size of [`Self::boot_descriptor`].
    pub const fn boot_descriptor_bytes(&self) -> usize {
        if self.records {
            MAX_DESCRIPTOR_BYTES
        } else {
            0x4c
        }
    }

    /// Writes the DMEM record the bootloader reads. `image_address` is the falcon virtual
    /// address of the prepared image ([`super::instance::CODE_VA`]). `output` must be exactly
    /// [`Self::boot_descriptor_bytes`] long.
    pub fn boot_descriptor(&self, image_address: u64, output: &mut [u8]) -> Result<(), Error> {
        if output.len() != self.boot_descriptor_bytes() || image_address & 0xff != 0 {
            return Err(Error::Invalid);
        }
        let data_address = image_address
            .checked_add(u64::from(self.dmem.start))
            .ok_or(Error::Invalid)?;
        let secure_offset = self
            .secure_code
            .start
            .checked_next_multiple_of(0x100)
            .ok_or(Error::Invalid)?;
        output.fill(0);
        for (offset, value) in [
            (32, 1),
            (36, image_address as u32),
            (40, (image_address >> 32) as u32),
            (44, self.non_secure_code.start),
            (48, self.non_secure_code.end - self.non_secure_code.start),
            (52, secure_offset),
            (56, self.secure_code.end - self.secure_code.start),
            (64, data_address as u32),
            (68, (data_address >> 32) as u32),
            (72, self.dmem.end - self.dmem.start),
        ] {
            output[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}
