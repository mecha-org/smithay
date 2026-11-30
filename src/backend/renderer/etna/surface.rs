//! Surfaces: a BO plus its 2D-core layout, the pixel-format table and dmabuf validation.

use std::sync::Arc;

use crate::{
    backend::allocator::{
        Buffer, Format, Fourcc, Modifier,
        dmabuf::{Dmabuf, DmabufFlags},
        format::FormatSet,
    },
    utils::{Buffer as BufferCoord, Rectangle},
};

use super::{
    EtnaError,
    cmd::{BoId, CmdBuf, SurfDesc, Tiling},
    device::{Bo, PREP_READ, PREP_WRITE},
    regs::{DE_FORMAT_A8R8G8B8, DE_FORMAT_X8R8G8B8, VIVS_DE_SRC_STRIDE_STRIDE__MASK},
};

/// Largest width or height the 2D core addresses.
pub(crate) const MAX_DIM: u32 = 8192;
/// Row alignment of the BOs this renderer allocates for memory imports.
pub(crate) const MEM_STRIDE_ALIGN: u32 = 64;
const BPP: u32 = 4;
/// Largest stride the 18-bit `DE_SRC_STRIDE` / `DE_DEST_STRIDE` fields hold.
pub(crate) const MAX_STRIDE: u32 = VIVS_DE_SRC_STRIDE_STRIDE__MASK;

/// Pixel formats the 2D core reads and writes in this renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PixFormat {
    Argb8888,
    Xrgb8888,
}

impl PixFormat {
    pub(crate) const ALL: [PixFormat; 2] = [PixFormat::Argb8888, PixFormat::Xrgb8888];

    pub(crate) fn from_fourcc(fourcc: Fourcc) -> Option<PixFormat> {
        match fourcc {
            Fourcc::Argb8888 => Some(PixFormat::Argb8888),
            Fourcc::Xrgb8888 => Some(PixFormat::Xrgb8888),
            _ => None,
        }
    }

    pub(crate) fn fourcc(self) -> Fourcc {
        match self {
            PixFormat::Argb8888 => Fourcc::Argb8888,
            PixFormat::Xrgb8888 => Fourcc::Xrgb8888,
        }
    }

    /// `DE_FORMAT_*` for the source and destination config registers.
    pub(crate) fn de_format(self) -> u32 {
        match self {
            PixFormat::Argb8888 => DE_FORMAT_A8R8G8B8,
            PixFormat::Xrgb8888 => DE_FORMAT_X8R8G8B8,
        }
    }

    pub(crate) fn has_alpha(self) -> bool {
        self == PixFormat::Argb8888
    }
}

fn tiling_of(modifier: Modifier) -> Option<Tiling> {
    match modifier {
        Modifier::Linear => Some(Tiling::Linear),
        Modifier::Vivante_tiled => Some(Tiling::Tiled),
        Modifier::Vivante_super_tiled => Some(Tiling::SuperTiled),
        _ => None,
    }
}

fn modifier_of(tiling: Tiling) -> Modifier {
    match tiling {
        Tiling::Linear => Modifier::Linear,
        Tiling::Tiled => Modifier::Vivante_tiled,
        Tiling::SuperTiled => Modifier::Vivante_super_tiled,
    }
}

/// Tile width and height in pixels.
fn tile_size(tiling: Tiling) -> (u32, u32) {
    match tiling {
        Tiling::Linear => (1, 1),
        Tiling::Tiled => (4, 4),
        Tiling::SuperTiled => (64, 64),
    }
}

/// The stride fits the stride registers and, for tiled layouts, is a whole number of tiles
/// (tile width × 4 bytes: 16 for `VIVANTE_TILED`, 256 for `VIVANTE_SUPER_TILED`).
fn check_stride(tiling: Tiling, stride: u32) -> Result<(), EtnaError> {
    if stride > MAX_STRIDE {
        return Err(EtnaError::BadLayout("stride above the 18-bit stride field"));
    }
    if !stride.is_multiple_of(tile_size(tiling).0 * BPP) {
        return Err(EtnaError::BadLayout("tiled stride not a whole number of tiles"));
    }
    Ok(())
}

/// Width and height as `u32`, both in `1..=MAX_DIM`.
pub(crate) fn check_size(width: i32, height: i32) -> Result<(u32, u32), EtnaError> {
    if width < 1 || height < 1 {
        return Err(EtnaError::BadLayout("empty buffer"));
    }
    if width as u32 > MAX_DIM || height as u32 > MAX_DIM {
        return Err(EtnaError::TooLarge);
    }
    Ok((width as u32, height as u32))
}

/// Check a dmabuf against everything the 2D core can address, before anything is imported.
/// The BO size is checked after import, with [`check_fits`].
pub(crate) fn validate_dmabuf(d: &Dmabuf) -> Result<(PixFormat, Tiling), EtnaError> {
    let Format { code, modifier } = d.format();
    let format = PixFormat::from_fourcc(code).ok_or(EtnaError::UnsupportedFormat(code))?;
    if d.num_planes() != 1 {
        return Err(EtnaError::BadLayout("not one plane"));
    }
    let tiling = tiling_of(modifier).ok_or(EtnaError::UnsupportedModifier(modifier.into()))?;
    // Y-inverted (phase 4) and interlaced buffers would be drawn wrongly: reject them.
    if d.flags()
        .intersects(DmabufFlags::Y_INVERT | DmabufFlags::INTERLACED | DmabufFlags::BOTTOM_FIRST)
    {
        return Err(EtnaError::Unsupported("y-inverted or interlaced dmabuf"));
    }
    let stride = d.strides().next().unwrap_or(0);
    let offset = d.offsets().next().unwrap_or(0);
    if !stride.is_multiple_of(4) || !offset.is_multiple_of(4) {
        return Err(EtnaError::BadLayout("stride or offset not a multiple of 4"));
    }
    // A tiled plane starts on a whole tile: 4×4 × 4 B for TILED, 64×64 × 4 B for SUPER_TILED.
    let (tw, th) = tile_size(tiling);
    if !offset.is_multiple_of(tw * th * BPP) {
        return Err(EtnaError::BadLayout("tiled offset not on a whole tile"));
    }
    check_stride(tiling, stride)?;
    let size = d.size();
    let (width, _) = check_size(size.w, size.h)?;
    if (stride as u64) < width as u64 * BPP as u64 {
        return Err(EtnaError::BadLayout("stride shorter than a row"));
    }
    Ok((format, tiling))
}

/// Check that a `width`×`height` plane at `offset`/`stride` lies inside a BO of `bo_size` bytes.
/// Tiled layouts are padded to whole tiles in both directions; the stride is the pixel-row stride.
pub(crate) fn check_fits(
    tiling: Tiling,
    width: u32,
    height: u32,
    offset: u32,
    stride: u32,
    bo_size: u32,
) -> Result<(), EtnaError> {
    check_stride(tiling, stride)?;
    let (tw, th) = tile_size(tiling);
    let (pw, ph) = (
        width.next_multiple_of(tw) as u64,
        height.next_multiple_of(th) as u64,
    );
    let stride = stride as u64;
    if stride < pw * BPP as u64 {
        return Err(EtnaError::BadLayout("stride shorter than the padded row"));
    }
    // Linear: the last row needs only its pixels; tiled: whole tile rows.
    let end = match tiling {
        Tiling::Linear => offset as u64 + stride * (ph - 1) + pw * BPP as u64,
        Tiling::Tiled | Tiling::SuperTiled => offset as u64 + stride * ph,
    };
    if end > bo_size as u64 {
        return Err(EtnaError::BadLayout("buffer smaller than its layout"));
    }
    Ok(())
}

fn format_set(tilings: &[Tiling]) -> FormatSet {
    PixFormat::ALL
        .iter()
        .flat_map(|f| {
            tilings.iter().map(|&t| Format {
                code: f.fourcc(),
                modifier: modifier_of(t),
            })
        })
        .collect()
}

/// Formats the renderer samples from: ARGB/XRGB in every layout it reads.
pub(crate) fn sampling_formats() -> FormatSet {
    format_set(&[Tiling::Linear, Tiling::Tiled, Tiling::SuperTiled])
}

/// Formats the renderer renders into: linear ARGB/XRGB.
pub(crate) fn target_formats() -> FormatSet {
    format_set(&[Tiling::Linear])
}

/// A BO plus the layout of the one plane in it.
#[derive(Debug)]
pub(crate) struct Surface {
    bo: Arc<Bo>,
    /// The layout; `bo` is a placeholder filled per [`CmdBuf`] by [`Surface::desc`].
    desc_tmpl: SurfDesc,
    fourcc: Fourcc,
    width: u32,
    height: u32,
    /// Whether the CPU may write the BO (our own allocations, never a client's dmabuf).
    writable: bool,
}

impl Surface {
    /// Wrap `bo`, checking that the plane fits it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        bo: Arc<Bo>,
        format: PixFormat,
        tiling: Tiling,
        width: u32,
        height: u32,
        offset: u32,
        stride: u32,
        writable: bool,
    ) -> Result<Surface, EtnaError> {
        check_fits(tiling, width, height, offset, stride, bo.size())?;
        Ok(Surface {
            bo,
            desc_tmpl: SurfDesc {
                bo: BoId(usize::MAX),
                offset,
                stride,
                width,
                height,
                format: format.de_format(),
                tiling,
                has_alpha: format.has_alpha(),
            },
            fourcc: format.fourcc(),
            width,
            height,
            writable,
        })
    }

    /// The layout with the BO registered in `cmd`.
    pub(crate) fn desc(&self, cmd: &mut CmdBuf) -> SurfDesc {
        SurfDesc {
            bo: cmd.add_bo(&self.bo),
            ..self.desc_tmpl
        }
    }

    pub(crate) fn fourcc(&self) -> Fourcc {
        self.fourcc
    }

    pub(crate) fn tiling(&self) -> Tiling {
        self.desc_tmpl.tiling
    }

    /// Whether the alpha channel is meaningful (ARGB) rather than undefined (XRGB).
    pub(crate) fn has_alpha(&self) -> bool {
        self.desc_tmpl.has_alpha
    }

    /// `(DE_FORMAT_*, has_alpha)`: how this surface's pixels read as a source.
    pub(crate) fn desc_format(&self) -> (u32, bool) {
        (self.desc_tmpl.format, self.desc_tmpl.has_alpha)
    }

    pub(crate) fn width(&self) -> u32 {
        self.width
    }

    pub(crate) fn height(&self) -> u32 {
        self.height
    }

    /// Read a linear surface back as `width * height` pixels (for the device tests).
    pub(crate) fn read_linear(&self) -> Result<Vec<u32>, EtnaError> {
        let all = Rectangle::from_size((self.width as i32, self.height as i32).into());
        Ok(self
            .read_region(all)?
            .chunks_exact(BPP as usize)
            .map(|p| u32::from_le_bytes(p.try_into().expect("4-byte chunk")))
            .collect())
    }

    /// Copy `region` of a linear surface out, row by row with no padding
    /// (`region.w * region.h * 4` bytes), after waiting for the GPU's last write to the BO.
    /// `region` must lie inside the surface.
    pub(crate) fn read_region(&self, region: Rectangle<i32, BufferCoord>) -> Result<Vec<u8>, EtnaError> {
        if self.desc_tmpl.tiling != Tiling::Linear {
            return Err(EtnaError::Unsupported("reading a tiled surface"));
        }
        let bounds = Rectangle::<i32, BufferCoord>::from_size((self.width as i32, self.height as i32).into());
        if region.size.w < 0 || region.size.h < 0 || !bounds.contains_rect(region) {
            return Err(EtnaError::BadLayout("region outside the surface"));
        }
        let bpp = BPP as usize;
        let (x, y, w, h) = (
            region.loc.x as usize,
            region.loc.y as usize,
            region.size.w as usize,
            region.size.h as usize,
        );
        let mut out = vec![0u8; w * h * bpp];
        if out.is_empty() {
            return Ok(out);
        }
        let src = self.bo.map();
        if src.is_null() {
            return Err(EtnaError::Device("etna_bo_map"));
        }
        self.bo.cpu_prep(PREP_READ)?;
        let (offset, stride) = (self.desc_tmpl.offset as usize, self.desc_tmpl.stride as usize);
        for (row, dst) in out.chunks_exact_mut(w * bpp).enumerate() {
            // SAFETY: the region lies inside the surface, which `check_fits` placed inside the
            // BO mapping; `dst` is `w * bpp` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(offset + (y + row) * stride + x * bpp),
                    dst.as_mut_ptr(),
                    w * bpp,
                );
            }
        }
        self.bo.cpu_fini();
        Ok(out)
    }

    /// Copy `rects` of a linear 32-bpp image into the same place in this surface.
    /// Rects are clipped to the surface; row `y` of the image starts at `src + y * src_stride`.
    /// Waits for the GPU to finish with the BO first.
    ///
    /// # Safety
    /// `src` must be valid for reads of `src_len` bytes for the duration of the call.
    pub(crate) unsafe fn write_rects(
        &self,
        src: *const u8,
        src_len: usize,
        src_stride: usize,
        rects: &[Rectangle<i32, BufferCoord>],
    ) -> Result<(), EtnaError> {
        if !self.writable || self.desc_tmpl.tiling != Tiling::Linear {
            return Err(EtnaError::Unsupported("CPU upload into an imported buffer"));
        }
        let bounds = Rectangle::<i32, BufferCoord>::from_size((self.width as i32, self.height as i32).into());
        let rects: Vec<_> = rects
            .iter()
            .filter_map(|r| r.intersection(bounds))
            .filter(|r| r.size.w > 0 && r.size.h > 0)
            .collect();
        let bpp = BPP as usize;
        for r in &rects {
            let (x, y, w, h) = (
                r.loc.x as usize,
                r.loc.y as usize,
                r.size.w as usize,
                r.size.h as usize,
            );
            if (y + h - 1) * src_stride + (x + w) * bpp > src_len || src_stride < (x + w) * bpp {
                return Err(EtnaError::BadLayout("memory image smaller than its size"));
            }
        }
        if rects.is_empty() {
            return Ok(());
        }
        let dst = self.bo.map();
        if dst.is_null() {
            return Err(EtnaError::Device("etna_bo_map"));
        }
        self.bo.cpu_prep(PREP_WRITE)?;
        let (offset, stride) = (self.desc_tmpl.offset as usize, self.desc_tmpl.stride as usize);
        for r in &rects {
            let (x, y, w, h) = (
                r.loc.x as usize,
                r.loc.y as usize,
                r.size.w as usize,
                r.size.h as usize,
            );
            for row in y..y + h {
                // SAFETY: the rect lies inside the surface, which `check_fits` placed inside the BO
                // mapping; the source range was checked against `src_len` above.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(row * src_stride + x * bpp),
                        dst.add(offset + row * stride + x * bpp),
                        w * bpp,
                    );
                }
            }
        }
        self.bo.cpu_fini();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::backend::allocator::dmabuf::DmabufFlags;

    const SUPER: Modifier = Modifier::Vivante_super_tiled;

    fn buf(fourcc: Fourcc, modifier: Modifier, planes: usize, w: i32, h: i32, stride: u32) -> Dmabuf {
        let fd = Arc::new(rustix::fs::memfd_create("etna-test", rustix::fs::MemfdFlags::CLOEXEC).unwrap());
        let mut b = Dmabuf::builder((w, h), fourcc, modifier, DmabufFlags::empty());
        for i in 0..planes {
            assert!(b.add_plane(fd.clone(), i as u32 * stride * h as u32, stride));
        }
        b.build().unwrap()
    }

    fn argb(modifier: Modifier) -> Dmabuf {
        buf(Fourcc::Argb8888, modifier, 1, 1080, 1240, 4352)
    }

    #[test]
    fn import_rejects_nv12() {
        let d = buf(Fourcc::Nv12, Modifier::Linear, 2, 64, 64, 64);
        assert!(matches!(
            validate_dmabuf(&d),
            Err(EtnaError::UnsupportedFormat(Fourcc::Nv12))
        ));
    }

    #[test]
    fn import_rejects_two_planes() {
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 2, 64, 64, 256);
        assert!(matches!(validate_dmabuf(&d), Err(EtnaError::BadLayout(_))));
    }

    #[test]
    fn import_rejects_invalid_modifier() {
        assert!(matches!(
            validate_dmabuf(&argb(Modifier::Invalid)),
            Err(EtnaError::UnsupportedModifier(_))
        ));
    }

    #[test]
    fn import_rejects_ts_modifier() {
        let vivante = 6u64 << 56;
        for m in [
            u64::from(Modifier::Vivante_split_super_tiled),
            u64::from(Modifier::Vivante_split_tiled),
            vivante | 1 | (1 << 48),             // TILED + TS_64_4
            vivante | 2 | (1 << 48),             // SUPER_TILED + TS_64_4
            vivante | 2 | (2 << 48),             // SUPER_TILED + TS_64_2
            vivante | 2 | (1 << 52) | (1 << 48), // with COMP_DEC400
        ] {
            assert!(
                matches!(
                    validate_dmabuf(&argb(Modifier::from(m))),
                    Err(EtnaError::UnsupportedModifier(x)) if x == m
                ),
                "{m:#x}"
            );
        }
    }

    #[test]
    fn import_rejects_odd_stride() {
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 1080, 64, 4322);
        assert!(matches!(validate_dmabuf(&d), Err(EtnaError::BadLayout(_))));
    }

    #[test]
    fn import_rejects_odd_offset() {
        let fd = Arc::new(rustix::fs::memfd_create("etna-test", rustix::fs::MemfdFlags::CLOEXEC).unwrap());
        let mut b = Dmabuf::builder((64, 64), Fourcc::Argb8888, Modifier::Linear, DmabufFlags::empty());
        b.add_plane(fd, 2, 256);
        assert!(matches!(
            validate_dmabuf(&b.build().unwrap()),
            Err(EtnaError::BadLayout(_))
        ));
    }

    #[test]
    fn import_rejects_short_stride() {
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 64, 64, 252);
        assert!(matches!(validate_dmabuf(&d), Err(EtnaError::BadLayout(_))));
    }

    #[test]
    fn import_rejects_8193_wide() {
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 8193, 16, 8193 * 4);
        assert!(matches!(validate_dmabuf(&d), Err(EtnaError::TooLarge)));
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 16, 8193, 64);
        assert!(matches!(validate_dmabuf(&d), Err(EtnaError::TooLarge)));
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 8192, 1, 8192 * 4);
        assert!(validate_dmabuf(&d).is_ok());
    }

    #[test]
    fn import_rejects_empty() {
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 0, 16, 64);
        assert!(validate_dmabuf(&d).is_err());
    }

    #[test]
    fn import_accepts_supertiled_argb() {
        assert_eq!(
            validate_dmabuf(&argb(SUPER)).unwrap(),
            (PixFormat::Argb8888, Tiling::SuperTiled)
        );
        let d = buf(Fourcc::Xrgb8888, Modifier::Vivante_tiled, 1, 64, 64, 256);
        assert_eq!(validate_dmabuf(&d).unwrap(), (PixFormat::Xrgb8888, Tiling::Tiled));
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 37, 5, 148);
        assert_eq!(
            validate_dmabuf(&d).unwrap(),
            (PixFormat::Argb8888, Tiling::Linear)
        );
    }

    #[test]
    fn tiled_layout_must_fit_padded_to_the_tile() {
        // Mesa's 1080x1240 super-tiled ARGB: stride 4352, 6 MiB.
        assert!(check_fits(Tiling::SuperTiled, 1080, 1240, 0, 4352, 6 << 20).is_ok());
        // 1240 rows pad to 1280: 4352 * 1280 bytes needed.
        assert!(check_fits(Tiling::SuperTiled, 1080, 1240, 0, 4352, 4352 * 1240).is_err());
        assert!(check_fits(Tiling::SuperTiled, 1080, 1240, 0, 4352, 4352 * 1280).is_ok());
        // The stride must cover the width padded to 64.
        assert!(check_fits(Tiling::SuperTiled, 1080, 64, 0, 4320, 6 << 20).is_err());
        // 4x4 tiles: 5 rows pad to 8.
        assert!(check_fits(Tiling::Tiled, 16, 5, 0, 64, 64 * 8).is_ok());
        assert!(check_fits(Tiling::Tiled, 16, 5, 0, 64, 64 * 8 - 4).is_err());
        assert!(check_fits(Tiling::Tiled, 18, 4, 0, 72, 1 << 20).is_err());
    }

    #[test]
    fn linear_layout_must_fit_including_offset() {
        assert!(check_fits(Tiling::Linear, 37, 5, 0, 148, 148 * 5).is_ok());
        // The last row needs only width * 4 bytes.
        assert!(check_fits(Tiling::Linear, 37, 5, 0, 256, 256 * 4 + 148).is_ok());
        assert!(check_fits(Tiling::Linear, 37, 5, 4, 256, 256 * 4 + 148).is_err());
        assert!(check_fits(Tiling::Linear, 8192, 8192, u32::MAX - 3, 32768, u32::MAX).is_err());
    }

    #[test]
    fn sampling_list_has_six_pairs_and_no_invalid() {
        let set = sampling_formats();
        let mut got: Vec<_> = set
            .iter()
            .map(|f| (f.code as u32, u64::from(f.modifier)))
            .collect();
        got.sort();
        let mut want = Vec::new();
        for code in [Fourcc::Argb8888, Fourcc::Xrgb8888] {
            for m in [
                Modifier::Linear,
                Modifier::Vivante_tiled,
                Modifier::Vivante_super_tiled,
            ] {
                want.push((code as u32, u64::from(m)));
            }
        }
        want.sort();
        assert_eq!(got, want);
    }

    #[test]
    fn render_list_is_linear_argb_xrgb() {
        let mut got: Vec<_> = target_formats().iter().map(|f| (f.code, f.modifier)).collect();
        got.sort_by_key(|(c, _)| *c as u32);
        assert_eq!(
            got,
            vec![
                (Fourcc::Argb8888, Modifier::Linear),
                (Fourcc::Xrgb8888, Modifier::Linear)
            ]
        );
    }

    #[test]
    fn import_rejects_y_invert_interlaced_bottom_first() {
        for flags in [
            DmabufFlags::Y_INVERT,
            DmabufFlags::INTERLACED,
            DmabufFlags::BOTTOM_FIRST,
        ] {
            let fd =
                Arc::new(rustix::fs::memfd_create("etna-test", rustix::fs::MemfdFlags::CLOEXEC).unwrap());
            let mut b = Dmabuf::builder((64, 64), Fourcc::Argb8888, Modifier::Linear, flags);
            b.add_plane(fd, 0, 256);
            assert!(
                matches!(
                    validate_dmabuf(&b.build().unwrap()),
                    Err(EtnaError::Unsupported(_))
                ),
                "{flags:?}"
            );
        }
    }

    #[test]
    fn import_rejects_stride_above_18_bits() {
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 64, 4, 0x40000);
        assert!(matches!(validate_dmabuf(&d), Err(EtnaError::BadLayout(_))));
        let d = buf(Fourcc::Argb8888, Modifier::Linear, 1, 64, 4, 0x3fffc);
        assert!(validate_dmabuf(&d).is_ok());
        // Every surface (import, bind, memory upload) goes through check_fits.
        assert!(check_fits(Tiling::Linear, 64, 4, 0, 0x40000, u32::MAX).is_err());
        assert!(check_fits(Tiling::Linear, 64, 4, 0, 0x3fffc, u32::MAX).is_ok());
    }

    fn with_offset(modifier: Modifier, offset: u32) -> Dmabuf {
        let fd = Arc::new(rustix::fs::memfd_create("etna-test", rustix::fs::MemfdFlags::CLOEXEC).unwrap());
        let mut b = Dmabuf::builder((128, 128), Fourcc::Argb8888, modifier, DmabufFlags::empty());
        assert!(b.add_plane(fd, offset, 512));
        b.build().unwrap()
    }

    #[test]
    fn import_rejects_misaligned_tiled_offset() {
        // VIVANTE_TILED: one 4x4 tile x 4 B = 64 bytes.
        let tiled = Modifier::Vivante_tiled;
        assert!(matches!(
            validate_dmabuf(&with_offset(tiled, 32)),
            Err(EtnaError::BadLayout(_))
        ));
        assert!(validate_dmabuf(&with_offset(tiled, 0)).is_ok());
        assert!(validate_dmabuf(&with_offset(tiled, 64)).is_ok());
        // VIVANTE_SUPER_TILED: one 64x64 super-tile x 4 B = 16384 bytes.
        assert!(matches!(
            validate_dmabuf(&with_offset(SUPER, 4096)),
            Err(EtnaError::BadLayout(_))
        ));
        assert!(validate_dmabuf(&with_offset(SUPER, 0)).is_ok());
        assert!(validate_dmabuf(&with_offset(SUPER, 16384)).is_ok());
        // LINEAR only needs 4-byte alignment.
        assert!(validate_dmabuf(&with_offset(Modifier::Linear, 32)).is_ok());
    }

    #[test]
    fn import_rejects_tiled_stride_not_whole_tiles() {
        // VIVANTE_TILED: 4 px x 4 B = 16-byte multiple.
        let d = buf(Fourcc::Argb8888, Modifier::Vivante_tiled, 1, 64, 64, 260);
        assert!(matches!(validate_dmabuf(&d), Err(EtnaError::BadLayout(_))));
        assert!(check_fits(Tiling::Tiled, 64, 64, 0, 260, 1 << 20).is_err());
        // VIVANTE_SUPER_TILED: 64 px x 4 B = 256-byte multiple.
        let d = buf(Fourcc::Argb8888, SUPER, 1, 1080, 1240, 4352 + 16);
        assert!(matches!(validate_dmabuf(&d), Err(EtnaError::BadLayout(_))));
        assert!(check_fits(Tiling::SuperTiled, 1080, 1240, 0, 4352 + 16, 8 << 20).is_err());
        // Mesa's 1080x1240 stride 4352 passes in both tiled layouts.
        assert!(
            validate_dmabuf(&buf(
                Fourcc::Argb8888,
                Modifier::Vivante_tiled,
                1,
                1080,
                1240,
                4352
            ))
            .is_ok()
        );
        assert!(validate_dmabuf(&argb(SUPER)).is_ok());
    }
}
