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
    cmd::{BoId, CmdBuf, PlaneDesc, SurfDesc, Tiling},
    device::{Bo, PREP_READ, PREP_WRITE},
    regs::{
        DE_FORMAT_A8R8G8B8, DE_FORMAT_NV12, DE_FORMAT_UYVY, DE_FORMAT_X8R8G8B8, DE_FORMAT_YUY2,
        DE_FORMAT_YV12, VIVS_DE_SRC_STRIDE_STRIDE__MASK,
    },
};

/// Largest width or height the 2D core addresses.
pub(crate) const MAX_DIM: u32 = 8192;
/// Row alignment of the BOs this renderer allocates for memory imports.
pub(crate) const MEM_STRIDE_ALIGN: u32 = 64;
const BPP: u32 = 4;
/// Largest stride the 18-bit `DE_SRC_STRIDE` / `DE_DEST_STRIDE` fields hold.
pub(crate) const MAX_STRIDE: u32 = VIVS_DE_SRC_STRIDE_STRIDE__MASK;

/// Pixel formats the 2D core reads and writes in this renderer. The YUV ones are LINEAR dmabuf
/// sources for the filter blit only: never a render target, never uploaded from memory, never
/// read back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PixFormat {
    Argb8888,
    Xrgb8888,
    /// Y plane, then interleaved U/V at half resolution in both directions.
    Nv12,
    /// I420: Y, U, V planes; chroma at half resolution in both directions.
    Yuv420,
    /// YV12: Y, V, U planes.
    Yvu420,
    /// Packed 4:2:2, Y0 U Y1 V.
    Yuyv,
    /// Packed 4:2:2, U Y0 V Y1.
    Uyvy,
}

impl PixFormat {
    /// The RGB formats: memory imports, offscreen buffers and render targets.
    pub(crate) const ALL: [PixFormat; 2] = [PixFormat::Argb8888, PixFormat::Xrgb8888];
    /// The YUV formats sampled from LINEAR dmabufs.
    const YUV: [PixFormat; 5] = [
        PixFormat::Nv12,
        PixFormat::Yuv420,
        PixFormat::Yvu420,
        PixFormat::Yuyv,
        PixFormat::Uyvy,
    ];

    /// An RGB format (see [`Self::ALL`]); `None` for YUV.
    pub(crate) fn from_fourcc(fourcc: Fourcc) -> Option<PixFormat> {
        match fourcc {
            Fourcc::Argb8888 => Some(PixFormat::Argb8888),
            Fourcc::Xrgb8888 => Some(PixFormat::Xrgb8888),
            _ => None,
        }
    }

    /// Any format the renderer samples from a dmabuf, YUV included.
    pub(crate) fn from_sampling_fourcc(fourcc: Fourcc) -> Option<PixFormat> {
        match fourcc {
            Fourcc::Nv12 => Some(PixFormat::Nv12),
            Fourcc::Yuv420 => Some(PixFormat::Yuv420),
            Fourcc::Yvu420 => Some(PixFormat::Yvu420),
            Fourcc::Yuyv => Some(PixFormat::Yuyv),
            Fourcc::Uyvy => Some(PixFormat::Uyvy),
            _ => PixFormat::from_fourcc(fourcc),
        }
    }

    pub(crate) fn fourcc(self) -> Fourcc {
        match self {
            PixFormat::Argb8888 => Fourcc::Argb8888,
            PixFormat::Xrgb8888 => Fourcc::Xrgb8888,
            PixFormat::Nv12 => Fourcc::Nv12,
            PixFormat::Yuv420 => Fourcc::Yuv420,
            PixFormat::Yvu420 => Fourcc::Yvu420,
            PixFormat::Yuyv => Fourcc::Yuyv,
            PixFormat::Uyvy => Fourcc::Uyvy,
        }
    }

    /// `DE_FORMAT_*` for the source and destination config registers.
    pub(crate) fn de_format(self) -> u32 {
        match self {
            PixFormat::Argb8888 => DE_FORMAT_A8R8G8B8,
            PixFormat::Xrgb8888 => DE_FORMAT_X8R8G8B8,
            PixFormat::Nv12 => DE_FORMAT_NV12,
            PixFormat::Yuv420 | PixFormat::Yvu420 => DE_FORMAT_YV12,
            PixFormat::Yuyv => DE_FORMAT_YUY2,
            PixFormat::Uyvy => DE_FORMAT_UYVY,
        }
    }

    /// Whether the alpha channel is meaningful. YUV is opaque.
    pub(crate) fn has_alpha(self) -> bool {
        self == PixFormat::Argb8888
    }

    pub(crate) fn is_yuv(self) -> bool {
        !matches!(self, PixFormat::Argb8888 | PixFormat::Xrgb8888)
    }

    /// Number of dmabuf planes.
    pub(crate) fn plane_count(self) -> usize {
        match self {
            PixFormat::Argb8888 | PixFormat::Xrgb8888 | PixFormat::Yuyv | PixFormat::Uyvy => 1,
            PixFormat::Nv12 => 2,
            PixFormat::Yuv420 | PixFormat::Yvu420 => 3,
        }
    }

    /// `(bytes per row, rows)` each dmabuf plane of a `width`×`height` image needs, in plane order.
    /// 4:2:0 chroma is `ceil(w/2)` × `ceil(h/2)` samples; NV12 interleaves U and V (2 bytes each).
    fn plane_extents(self, width: u32, height: u32) -> Vec<(u64, u64)> {
        let (w, h) = (width as u64, height as u64);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        match self {
            PixFormat::Argb8888 | PixFormat::Xrgb8888 => vec![(w * BPP as u64, h)],
            PixFormat::Yuyv | PixFormat::Uyvy => vec![(2 * w, h)],
            PixFormat::Nv12 => vec![(w, h), (2 * cw, ch)],
            PixFormat::Yuv420 | PixFormat::Yvu420 => vec![(w, h), (cw, ch), (cw, ch)],
        }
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
    let format = PixFormat::from_sampling_fourcc(code).ok_or(EtnaError::UnsupportedFormat(code))?;
    if format.is_yuv() {
        return validate_yuv(d, format);
    }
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

/// [`validate_dmabuf`] for a YUV format: LINEAR only, one plane per format plane, each stride
/// covering its row and the stride field, every stride and offset a multiple of 4 (more for
/// planar formats, see [`planar_alignment`]), at least
/// 2×2 (packed: an even width). The BO sizes are checked after import, with [`check_planes_fit`].
fn validate_yuv(d: &Dmabuf, format: PixFormat) -> Result<(PixFormat, Tiling), EtnaError> {
    let modifier = d.format().modifier;
    if modifier != Modifier::Linear {
        return Err(EtnaError::UnsupportedModifier(modifier.into()));
    }
    if d.num_planes() != format.plane_count() {
        return Err(EtnaError::BadLayout("wrong plane count for the YUV format"));
    }
    if d.flags()
        .intersects(DmabufFlags::Y_INVERT | DmabufFlags::INTERLACED | DmabufFlags::BOTTOM_FIRST)
    {
        return Err(EtnaError::Unsupported("y-inverted or interlaced dmabuf"));
    }
    let size = d.size();
    let (width, height) = check_size(size.w, size.h)?;
    if width < 2 || height < 2 {
        return Err(EtnaError::BadLayout("YUV buffer smaller than 2x2"));
    }
    if matches!(format, PixFormat::Yuyv | PixFormat::Uyvy) && !width.is_multiple_of(2) {
        return Err(EtnaError::BadLayout("packed 4:2:2 buffer of odd width"));
    }
    for (i, ((stride, offset), (row, _))) in d
        .strides()
        .zip(d.offsets())
        .zip(format.plane_extents(width, height))
        .enumerate()
    {
        if !stride.is_multiple_of(4) || !offset.is_multiple_of(4) {
            return Err(EtnaError::BadLayout("stride or offset not a multiple of 4"));
        }
        let (offset_align, stride_align) = planar_alignment(format, i);
        if !offset.is_multiple_of(offset_align) || !stride.is_multiple_of(stride_align) {
            return Err(EtnaError::BadLayout("YUV plane offset or stride misaligned"));
        }
        if stride > MAX_STRIDE {
            return Err(EtnaError::BadLayout("stride above the 18-bit stride field"));
        }
        if (stride as u64) < row {
            return Err(EtnaError::BadLayout("stride shorter than a row"));
        }
    }
    Ok((format, Tiling::Linear))
}

/// The `(offset, stride)` alignment the video rasterizer needs for DRM plane `plane` of a YUV
/// `format`, measured on the Comet's GC520L (phase 5): a planar Y plane starts 64-byte aligned
/// with an 8-aligned stride; NV12's UV plane is 8-aligned in both; I420/YV12 chroma planes start
/// 8-byte aligned (any 4-aligned stride). Packed 4:2:2 needs only the general 4. Anything less
/// draws wrong pixels (no hang). BOs are page aligned, so plane offsets stand for addresses.
fn planar_alignment(format: PixFormat, plane: usize) -> (u32, u32) {
    match (format, plane) {
        (PixFormat::Nv12 | PixFormat::Yuv420 | PixFormat::Yvu420, 0) => (64, 8),
        (PixFormat::Nv12, _) => (8, 8),
        (PixFormat::Yuv420 | PixFormat::Yvu420, _) => (8, 4),
        _ => (4, 4),
    }
}

/// Check that every plane of a LINEAR `width`×`height` image in `format` lies inside its BO:
/// `planes` is `(offset, stride, BO size)` per dmabuf plane, in plane order. Each plane's last
/// row needs only its own bytes, as in [`check_fits`].
pub(crate) fn check_planes_fit(
    format: PixFormat,
    width: u32,
    height: u32,
    planes: &[(u32, u32, u32)],
) -> Result<(), EtnaError> {
    if width == 0 || height == 0 {
        return Err(EtnaError::BadLayout("empty buffer"));
    }
    let extents = format.plane_extents(width, height);
    if planes.len() != extents.len() {
        return Err(EtnaError::BadLayout("wrong plane count for the format"));
    }
    for (&(offset, stride, bo_size), (row, rows)) in planes.iter().zip(extents) {
        if stride > MAX_STRIDE || (stride as u64) < row {
            return Err(EtnaError::BadLayout("stride shorter than a row"));
        }
        let end = offset as u64 + stride as u64 * (rows - 1) + row;
        if end > bo_size as u64 {
            return Err(EtnaError::BadLayout("buffer smaller than its layout"));
        }
    }
    Ok(())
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

fn format_set<'a>(formats: &'a [PixFormat], tilings: &'a [Tiling]) -> impl Iterator<Item = Format> + 'a {
    formats.iter().flat_map(move |f| {
        tilings.iter().map(move |&t| Format {
            code: f.fourcc(),
            modifier: modifier_of(t),
        })
    })
}

/// Formats the renderer samples from: ARGB/XRGB in every layout it reads, and the YUV formats
/// LINEAR only (the filter blit never reads a tiled source).
pub(crate) fn sampling_formats() -> FormatSet {
    format_set(
        &PixFormat::ALL,
        &[Tiling::Linear, Tiling::Tiled, Tiling::SuperTiled],
    )
    .chain(format_set(&PixFormat::YUV, &[Tiling::Linear]))
    .collect()
}

/// Formats the renderer renders into: linear ARGB/XRGB.
pub(crate) fn target_formats() -> FormatSet {
    format_set(&PixFormat::ALL, &[Tiling::Linear]).collect()
}

/// A chroma plane of a YUV surface: its BO (possibly the luma plane's), offset and stride.
type ChromaPlane = (Arc<Bo>, u32, u32);

/// A BO plus the layout of the plane in it; a planar YUV surface also holds its U and V planes.
#[derive(Debug)]
pub(crate) struct Surface {
    bo: Arc<Bo>,
    /// The U plane (NV12: interleaved UV), for [`SurfDesc::u`].
    u: Option<ChromaPlane>,
    /// The V plane (I420/YV12), for [`SurfDesc::v`].
    v: Option<ChromaPlane>,
    /// The layout; `bo` is a placeholder filled per [`CmdBuf`] by [`Surface::desc`].
    desc_tmpl: SurfDesc,
    fourcc: Fourcc,
    width: u32,
    height: u32,
    /// Whether the CPU may write the BO (our own allocations, never a client's dmabuf).
    writable: bool,
}

impl Surface {
    /// Wrap `bo`, checking that the plane fits it. RGB formats only (see [`Self::from_planes`]).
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
        if format.is_yuv() {
            return Err(EtnaError::Unsupported("a YUV surface needs its planes"));
        }
        check_fits(tiling, width, height, offset, stride, bo.size())?;
        Ok(Surface::assemble(
            format,
            tiling,
            width,
            height,
            (bo, offset, stride),
            None,
            None,
            writable,
        ))
    }

    /// A read-only surface from a validated dmabuf's planes, `(BO, offset, stride)` in dmabuf
    /// plane order, checking that every plane fits its BO. YUV420's U is plane 1, YVU420's
    /// plane 2.
    pub(crate) fn from_planes(
        format: PixFormat,
        tiling: Tiling,
        width: u32,
        height: u32,
        planes: Vec<(Arc<Bo>, u32, u32)>,
    ) -> Result<Surface, EtnaError> {
        if !format.is_yuv() {
            let mut planes = planes.into_iter();
            let (Some((bo, offset, stride)), None) = (planes.next(), planes.next()) else {
                return Err(EtnaError::BadLayout("not one plane"));
            };
            return Surface::new(bo, format, tiling, width, height, offset, stride, false);
        }
        if tiling != Tiling::Linear {
            return Err(EtnaError::UnsupportedModifier(modifier_of(tiling).into()));
        }
        let sizes: Vec<(u32, u32, u32)> = planes.iter().map(|(bo, o, s)| (*o, *s, bo.size())).collect();
        check_planes_fit(format, width, height, &sizes)?;
        let mut planes = planes.into_iter();
        let luma = planes.next().expect("check_planes_fit counted the planes");
        let (p1, p2) = (planes.next(), planes.next());
        let (u, v) = match format {
            PixFormat::Yvu420 => (p2, p1),
            _ => (p1, p2),
        };
        Ok(Surface::assemble(
            format, tiling, width, height, luma, u, v, false,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        format: PixFormat,
        tiling: Tiling,
        width: u32,
        height: u32,
        (bo, offset, stride): (Arc<Bo>, u32, u32),
        u: Option<ChromaPlane>,
        v: Option<ChromaPlane>,
        writable: bool,
    ) -> Surface {
        Surface {
            bo,
            u,
            v,
            desc_tmpl: SurfDesc {
                bo: BoId(usize::MAX),
                offset,
                stride,
                width,
                height,
                format: format.de_format(),
                tiling,
                has_alpha: format.has_alpha(),
                u: None,
                v: None,
            },
            fourcc: format.fourcc(),
            width,
            height,
            writable,
        }
    }

    /// The layout with the BOs (the surface's and its chroma planes') registered in `cmd`.
    pub(crate) fn desc(&self, cmd: &mut CmdBuf) -> SurfDesc {
        let bo = cmd.add_bo(&self.bo);
        let mut plane = |p: &Option<ChromaPlane>| {
            p.as_ref().map(|(bo, offset, stride)| PlaneDesc {
                bo: cmd.add_bo(bo),
                offset: *offset,
                stride: *stride,
            })
        };
        let (u, v) = (plane(&self.u), plane(&self.v));
        SurfDesc {
            bo,
            u,
            v,
            ..self.desc_tmpl
        }
    }

    /// Whether this is a YUV source (filter blit only, never read back or rendered to).
    pub(crate) fn is_yuv(&self) -> bool {
        self.desc_tmpl.is_yuv()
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

    pub(crate) fn width(&self) -> u32 {
        self.width
    }

    pub(crate) fn height(&self) -> u32 {
        self.height
    }

    /// Read a linear surface back as `width * height` pixels (for the device tests).
    #[cfg(feature = "renderer_test")]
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
        if self.is_yuv() {
            return Err(EtnaError::Unsupported("reading a YUV surface"));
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
        if !self.writable || self.desc_tmpl.tiling != Tiling::Linear || self.is_yuv() {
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
    fn import_rejects_p010() {
        let d = buf(Fourcc::P010, Modifier::Linear, 2, 64, 64, 128);
        assert!(matches!(
            validate_dmabuf(&d),
            Err(EtnaError::UnsupportedFormat(Fourcc::P010))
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

    // --- YUV (phase 5) -----------------------------------------------------------------------

    /// A `w`×`h` dmabuf with one `(offset, stride)` per plane, every plane in one memfd.
    fn yuv_buf(fourcc: Fourcc, modifier: Modifier, w: i32, h: i32, planes: &[(u32, u32)]) -> Dmabuf {
        let fd = Arc::new(rustix::fs::memfd_create("etna-test", rustix::fs::MemfdFlags::CLOEXEC).unwrap());
        let mut b = Dmabuf::builder((w, h), fourcc, modifier, DmabufFlags::empty());
        for &(offset, stride) in planes {
            assert!(b.add_plane(fd.clone(), offset, stride));
        }
        b.build().unwrap()
    }

    /// NV12 64×48, tightly packed: Y stride 64, UV at 64·48, UV stride 64.
    const NV12_64X48: [(u32, u32); 2] = [(0, 64), (64 * 48, 64)];
    /// I420/YV12 64×48: chroma stride 32, 24 rows each.
    const I420_64X48: [(u32, u32); 3] = [(0, 64), (64 * 48, 32), (64 * 48 + 32 * 24, 32)];

    #[test]
    fn yuv_sampling_list_is_linear_only() {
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
        for code in [
            Fourcc::Nv12,
            Fourcc::Yuv420,
            Fourcc::Yvu420,
            Fourcc::Yuyv,
            Fourcc::Uyvy,
        ] {
            want.push((code as u32, u64::from(Modifier::Linear)));
        }
        want.sort();
        assert_eq!(got.len(), 11);
        assert_eq!(got, want);
        assert!(set.iter().all(|f| f.modifier != Modifier::Invalid));
    }

    #[test]
    fn yuv_accepts_well_formed() {
        let ok = |fourcc, w, h, planes: &[(u32, u32)], want| {
            let d = yuv_buf(fourcc, Modifier::Linear, w, h, planes);
            assert_eq!(
                validate_dmabuf(&d).unwrap(),
                (want, Tiling::Linear),
                "{fourcc:?} {w}x{h}"
            );
        };
        ok(Fourcc::Nv12, 64, 48, &NV12_64X48, PixFormat::Nv12);
        ok(Fourcc::Yuv420, 64, 48, &I420_64X48, PixFormat::Yuv420);
        ok(Fourcc::Yvu420, 64, 48, &I420_64X48, PixFormat::Yvu420);
        ok(Fourcc::Yuyv, 64, 48, &[(0, 128)], PixFormat::Yuyv);
        ok(Fourcc::Uyvy, 64, 48, &[(0, 128)], PixFormat::Uyvy);
        // Odd NV12: 14 UV rows of 2·21 = 42 bytes, stride 48 (planar strides are 8-aligned).
        ok(Fourcc::Nv12, 41, 27, &[(0, 48), (48 * 27, 48)], PixFormat::Nv12);
    }

    #[test]
    fn yuv_rejects_wrong_plane_count() {
        for (fourcc, planes) in [
            (Fourcc::Nv12, &NV12_64X48[..1]),
            (Fourcc::Nv12, &I420_64X48[..]),
            (Fourcc::Yuv420, &NV12_64X48[..]),
            (Fourcc::Yuyv, &[(0, 128), (128 * 48, 128)][..]),
        ] {
            let d = yuv_buf(fourcc, Modifier::Linear, 64, 48, planes);
            assert!(
                matches!(validate_dmabuf(&d), Err(EtnaError::BadLayout(_))),
                "{fourcc:?} with {} planes",
                planes.len()
            );
        }
    }

    #[test]
    fn yuv_rejects_tiled() {
        let d = yuv_buf(Fourcc::Nv12, SUPER, 64, 48, &NV12_64X48);
        assert!(matches!(
            validate_dmabuf(&d),
            Err(EtnaError::UnsupportedModifier(m)) if m == u64::from(SUPER)
        ));
    }

    #[test]
    fn yuv_rejects_plane_outside_bo() {
        for (format, planes, rows) in [
            (PixFormat::Nv12, &NV12_64X48[..], &[48u32, 24][..]),
            (PixFormat::Yuv420, &I420_64X48[..], &[48, 24, 24][..]),
        ] {
            let exact: Vec<(u32, u32, u32)> = planes
                .iter()
                .zip(rows)
                .map(|(&(o, s), &r)| (o, s, o + s * r))
                .collect();
            assert!(check_planes_fit(format, 64, 48, &exact).is_ok(), "{format:?}");
            for k in 0..planes.len() {
                let mut short = exact.clone();
                short[k].2 -= 1;
                assert!(
                    matches!(
                        check_planes_fit(format, 64, 48, &short),
                        Err(EtnaError::BadLayout(_))
                    ),
                    "{format:?} plane {k}"
                );
            }
        }
        // Packed: 2 bytes per pixel.
        assert!(check_planes_fit(PixFormat::Yuyv, 64, 48, &[(0, 128, 128 * 48)]).is_ok());
        assert!(check_planes_fit(PixFormat::Yuyv, 64, 48, &[(0, 128, 128 * 48 - 1)]).is_err());
        // An offset near u32::MAX does not wrap.
        assert!(check_planes_fit(PixFormat::Yuyv, 64, 48, &[(u32::MAX - 3, 128, u32::MAX)]).is_err());
    }

    #[test]
    fn yuv_rejects_short_or_misaligned_stride() {
        for (fourcc, planes) in [
            (Fourcc::Nv12, &[(0, 60), (64 * 48, 64)][..]),
            (Fourcc::Nv12, &[(0, 64), (64 * 48, 66)][..]),
            (Fourcc::Yuyv, &[(0, 126)][..]),
        ] {
            let d = yuv_buf(fourcc, Modifier::Linear, 64, 48, planes);
            assert!(
                matches!(validate_dmabuf(&d), Err(EtnaError::BadLayout(_))),
                "{fourcc:?} {planes:?}"
            );
        }
    }

    #[test]
    fn yuv_not_importable_from_memory() {
        for fourcc in [
            Fourcc::Nv12,
            Fourcc::Yuv420,
            Fourcc::Yvu420,
            Fourcc::Yuyv,
            Fourcc::Uyvy,
        ] {
            assert_eq!(PixFormat::from_fourcc(fourcc), None, "{fourcc:?}");
            let pix = PixFormat::from_sampling_fourcc(fourcc).unwrap();
            assert!(pix.is_yuv() && !pix.has_alpha() && pix.fourcc() == fourcc);
        }
        // `mem_formats()` is `PixFormat::ALL`.
        assert!(PixFormat::ALL.iter().all(|f| !f.is_yuv()));
        assert_eq!(PixFormat::ALL.len(), 2);
    }

    /// The planar layout alignments measured on the Comet (phase 5 Task 2, device probe): the Y
    /// plane starts 64-byte aligned with an 8-aligned stride, NV12's UV plane is 8-aligned in
    /// offset and stride, I420/YV12 chroma planes 8-aligned in offset (stride 4 suffices);
    /// packed 4:2:2 needs only 4. Every rejected layout here drew wrong pixels (no hang).
    #[test]
    fn yuv_planar_alignment_measured_on_device() {
        let check = |fourcc, w, h, planes: &[(u32, u32)], accept: bool| {
            let d = yuv_buf(fourcc, Modifier::Linear, w, h, planes);
            let r = validate_dmabuf(&d);
            if accept {
                assert!(r.is_ok(), "{fourcc:?} {w}x{h} {planes:?}: {r:?}");
            } else {
                assert!(
                    matches!(r, Err(EtnaError::BadLayout(_))),
                    "{fourcc:?} {w}x{h} {planes:?}: {r:?}"
                );
            }
        };
        // Rejected: drew wrong on the device.
        check(Fourcc::Nv12, 64, 48, &[(0, 68), (68 * 48, 68)], false);
        check(Fourcc::Nv12, 64, 48, &[(0, 68), (68 * 48, 64)], false);
        check(Fourcc::Nv12, 64, 48, &[(0, 64), (64 * 48, 68)], false);
        check(Fourcc::Nv12, 64, 48, &[(0, 68), (68 * 48 + 4, 68)], false);
        check(Fourcc::Nv12, 64, 48, &[(0, 64), (64 * 48 + 4, 64)], false);
        check(Fourcc::Nv12, 648, 16, &[(0, 652), (652 * 16, 652)], false);
        check(Fourcc::Nv12, 41, 27, &[(0, 44), (44 * 27, 44)], false);
        check(Fourcc::Yuv420, 41, 27, &[(0, 44), (1188, 24), (1524, 24)], false);
        check(
            Fourcc::Yuv420,
            64,
            48,
            &[(0, 68), (68 * 48, 32), (68 * 48 + 768, 32)],
            false,
        );
        check(Fourcc::Yuv420, 64, 48, &[(0, 64), (3076, 32), (3848, 32)], false);
        check(Fourcc::Yuv420, 64, 48, &[(0, 64), (3072, 32), (3844, 32)], false);
        check(Fourcc::Yvu420, 64, 48, &[(0, 64), (3072, 32), (3844, 32)], false);
        for yo in [4, 8, 16, 32] {
            check(Fourcc::Nv12, 64, 48, &[(yo, 64), (8192, 64)], false);
            check(Fourcc::Yuv420, 64, 48, &[(yo, 64), (8192, 32), (8960, 32)], false);
        }
        // Accepted: bit-exact on the device.
        check(Fourcc::Nv12, 64, 48, &[(0, 72), (72 * 48, 72)], true);
        check(Fourcc::Nv12, 64, 48, &[(0, 72), (72 * 48 + 8, 72)], true);
        check(Fourcc::Nv12, 64, 48, &[(0, 64), (64 * 48 + 8, 64)], true);
        check(Fourcc::Nv12, 648, 16, &[(0, 648), (648 * 16, 648)], true);
        check(Fourcc::Nv12, 1080, 1240, &[(0, 1088), (1088 * 1248, 1088)], true);
        check(
            Fourcc::Yuv420,
            648,
            16,
            &[(0, 648), (10368, 324), (12960, 324)],
            true,
        );
        check(Fourcc::Yuv420, 41, 27, &[(0, 48), (1296, 24), (1632, 24)], true);
        check(Fourcc::Yuv420, 64, 48, &[(0, 64), (3080, 32), (3848, 32)], true);
        check(Fourcc::Yvu420, 64, 48, &[(0, 64), (3072, 36), (3936, 36)], true);
        for yo in [64, 128, 4096] {
            check(Fourcc::Nv12, 64, 48, &[(yo, 64), (8192, 64)], true);
            check(Fourcc::Yuv420, 64, 48, &[(yo, 64), (8192, 32), (8960, 32)], true);
        }
        for (yo, stride) in [(4, 128), (8, 132), (16, 136)] {
            check(Fourcc::Yuyv, 64, 48, &[(yo, stride)], true);
            check(Fourcc::Uyvy, 64, 48, &[(yo, stride)], true);
        }
    }
}
