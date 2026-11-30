//! Helpers for the etnaviv 2D device tests. On a machine without a 2D core
//! (or without libdrm_etnaviv) every helper returns `None` and the tests skip.
#![allow(dead_code)]

use smithay::backend::renderer::etna::{
    EtnaRenderer,
    test_support::{Device, find_2d_device},
};

/// Print the skip notice. Tests `return skip()` when there is no 2D core.
#[allow(clippy::disallowed_macros)] // the device runner greps for SKIP on stderr
pub fn skip() {
    eprintln!("SKIP: no 2D core");
}

/// A renderer on the first 2D core, or `None` when there is none.
pub fn renderer() -> Option<EtnaRenderer> {
    let (fd, _) = find_2d_device().expect("probe failed")?;
    Some(EtnaRenderer::new(fd).expect("EtnaRenderer::new"))
}

/// A raw device on the first 2D core, or `None` when there is none.
pub fn device() -> Option<Device> {
    let (fd, _) = find_2d_device().expect("probe failed")?;
    Some(Device::new(fd).expect("Device::new"))
}

#[cfg(feature = "backend_gbm")]
/// A GBM buffer of `fourcc` (linear) on the etnaviv render node, exported as a dmabuf.
/// The GBM bo itself is dropped; the dmabuf's fds keep the memory alive.
pub fn gbm_dmabuf(
    fourcc: smithay::backend::allocator::Fourcc,
    width: u32,
    height: u32,
) -> Result<smithay::backend::allocator::dmabuf::Dmabuf, String> {
    use smithay::backend::allocator::{
        Buffer, Modifier,
        dmabuf::{AsDmabuf, Dmabuf, DmabufFlags},
        gbm::{GbmAllocator, GbmBufferFlags, GbmDevice},
    };
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/dri/renderD128")
        .map_err(|e| e.to_string())?;
    let mut alloc = GbmAllocator::new(
        GbmDevice::new(file).map_err(|e| e.to_string())?,
        GbmBufferFlags::RENDERING,
    );
    let bo = alloc
        .create_buffer_with_flags(
            width,
            height,
            fourcc,
            &[Modifier::Linear],
            GbmBufferFlags::RENDERING | GbmBufferFlags::LINEAR,
        )
        .map_err(|e| e.to_string())?;
    let dmabuf = bo.export().map_err(|e| e.to_string())?;
    if dmabuf.format().modifier != Modifier::Invalid {
        return Ok(dmabuf);
    }
    // Without gbm_bo_create_with_modifiers2 the LINEAR-flag allocation reports an implicit
    // modifier; it is linear, so describe it as such.
    let mut b = Dmabuf::builder(dmabuf.size(), fourcc, Modifier::Linear, DmabufFlags::empty());
    for ((fd, offset), stride) in dmabuf.handles().zip(dmabuf.offsets()).zip(dmabuf.strides()) {
        b.add_plane(
            fd.try_clone_to_owned().map_err(|e| e.to_string())?,
            offset,
            stride,
        );
    }
    b.build().ok_or_else(|| "no planes".to_string())
}

// --- CPU references (ported from g2d-probe/src/img.c) ------------------------------------------

/// `ref_over_premul`: premultiplied OVER of `src` scaled by `global_alpha / 255` onto `dst`,
/// per channel, rounded.
pub fn over_premul(src: u32, dst: u32, global_alpha: u8) -> u32 {
    let k = global_alpha as f64 / 255.0;
    let inv = 1.0 - ((src >> 24) as f64 / 255.0) * k;
    let mut out = 0;
    for s in (0..32).step_by(8) {
        let v = ((src >> s) & 255) as f64 * k + ((dst >> s) & 255) as f64 * inv;
        out |= (v.round().clamp(0.0, 255.0) as u32) << s;
    }
    out
}

/// A `w`×`h` 32-bpp image, row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u32>,
}

impl Img {
    pub fn new(w: usize, h: usize, f: impl Fn(usize, usize) -> u32) -> Img {
        let px = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect();
        Img { w, h, px }
    }

    pub fn filled(w: usize, h: usize, c: u32) -> Img {
        Img::new(w, h, |_, _| c)
    }

    pub fn get(&self, x: usize, y: usize) -> u32 {
        self.px[y * self.w + x]
    }

    pub fn put(&mut self, x: usize, y: usize, c: u32) {
        self.px[y * self.w + x] = c;
    }

    pub fn bytes(&self) -> Vec<u8> {
        self.px.iter().flat_map(|p| p.to_le_bytes()).collect()
    }

    /// `ref_blend`: copy or blend `src` rect `(sx, sy, w, h)` to `(dx, dy)`, clipped to `self`.
    /// An XRGB source (`src_xrgb`) reads as opaque.
    #[allow(clippy::too_many_arguments)]
    pub fn blend_from(
        &mut self,
        src: &Img,
        src_xrgb: bool,
        (sx, sy, w, h): (i32, i32, i32, i32),
        (dx, dy): (i32, i32),
        global_alpha: u8,
        blend: bool,
    ) {
        for j in 0..h {
            for i in 0..w {
                let (tx, ty) = (dx + i, dy + j);
                if tx < 0 || ty < 0 || tx as usize >= self.w || ty as usize >= self.h {
                    continue;
                }
                let mut s = src.get((sx + i) as usize, (sy + j) as usize);
                if src_xrgb {
                    s |= 0xff00_0000;
                }
                let o = if blend {
                    over_premul(s, self.get(tx as usize, ty as usize), global_alpha)
                } else {
                    s
                };
                self.put(tx as usize, ty as usize, o);
            }
        }
    }
}

/// What a transformed blit of all of `src` with `t` writes: source pixel `p` lands at
/// `t.transform_rect_in(p, &src.size)` (never `transform_point_in`, which disagrees for
/// `Flipped90`/`Flipped270`).
pub fn ref_transform(src: &Img, t: smithay::utils::Transform) -> Img {
    use smithay::utils::{Physical, Rectangle, Size};
    let area: Size<i32, Physical> = (src.w as i32, src.h as i32).into();
    let size = t.transform_size(area);
    let mut out = Img::filled(size.w as usize, size.h as usize, 0);
    for y in 0..src.h {
        for x in 0..src.w {
            let r = t.transform_rect_in(
                Rectangle::<i32, Physical>::new((x as i32, y as i32).into(), (1, 1).into()),
                &area,
            );
            out.put(r.loc.x as usize, r.loc.y as usize, src.get(x, y));
        }
    }
    out
}

/// Rect `(x, y, w, h)` of a `w`×`h` area mapped by `t` (`transform_rect_in`).
pub fn transform_rect(
    t: smithay::utils::Transform,
    r: (i32, i32, i32, i32),
    area: (i32, i32),
) -> (i32, i32, i32, i32) {
    use smithay::utils::{Physical, Rectangle, Size};
    let area: Size<i32, Physical> = area.into();
    let o = t.transform_rect_in(
        Rectangle::<i32, Physical>::new((r.0, r.1).into(), (r.2, r.3).into()),
        &area,
    );
    (o.loc.x, o.loc.y, o.size.w, o.size.h)
}

/// The inverse of `t` under `transform_rect_in`. Not `Transform::invert`, which pairs
/// `Flipped90` with `Flipped270` (the `transform_point_in` view); as rect maps both are their
/// own inverse.
pub fn rect_inverse(t: smithay::utils::Transform) -> smithay::utils::Transform {
    use smithay::utils::Transform;
    match t {
        Transform::_90 => Transform::_270,
        Transform::_270 => Transform::_90,
        t => t,
    }
}

/// A `w`×`h` image with a distinct opaque colour per pixel (up to 2^24 pixels). [`palette`]
/// repeats every 256 entries; this multiplies the index by an odd constant mod 2^24, which is a
/// bijection, so neighbours still differ in every channel.
pub fn unique(w: usize, h: usize) -> Img {
    Img::new(w, h, |x, y| {
        0xff00_0000 | ((y * w + x) as u32).wrapping_mul(0x9e_3779) & 0xff_ffff
    })
}

/// Assert that `got` matches `want` within `tol` per channel wherever `check(x, y)` holds.
#[track_caller]
pub fn assert_close_where(got: &Img, want: &Img, tol: u8, what: &str, check: impl Fn(usize, usize) -> bool) {
    assert_eq!((got.w, got.h), (want.w, want.h), "{what}: size");
    let mut bad = 0usize;
    let mut first = None;
    let mut maxdiff = 0u32;
    for y in 0..got.h {
        for x in 0..got.w {
            if !check(x, y) {
                continue;
            }
            let (g, w) = (got.get(x, y), want.get(x, y));
            let d = (0..32)
                .step_by(8)
                .map(|s| (((g >> s) & 255) as i32 - ((w >> s) & 255) as i32).unsigned_abs())
                .max()
                .unwrap();
            maxdiff = maxdiff.max(d);
            if d > tol as u32 {
                bad += 1;
                first.get_or_insert((x, y, g, w));
            }
        }
    }
    if let Some((x, y, g, w)) = first {
        panic!(
            "{what}: {bad} pixels off by more than {tol} (max {maxdiff}); first ({x},{y}) got {g:#010x} want {w:#010x}"
        );
    }
}

#[track_caller]
pub fn assert_close(got: &Img, want: &Img, tol: u8, what: &str) {
    assert_close_where(got, want, tol, what, |_, _| true);
}

/// `n` distinct opaque colours whose channels are exact in 8 bits.
pub fn palette(n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| {
            let r = (i * 53 + 17) % 256;
            let g = (i * 97 + 101) % 256;
            let b = (i * 151 + 29) % 256;
            0xff00_0000 | r << 16 | g << 8 | b
        })
        .collect()
}

/// A `w`×`h` image of `nx`×`ny` solid blocks coloured from [`palette`].
pub fn blocks(w: usize, h: usize, nx: usize, ny: usize) -> Img {
    let pal = palette(nx * ny);
    Img::new(w, h, |x, y| pal[(y * ny / h) * nx + x * nx / w])
}

// --- dmabuf CPU access ------------------------------------------------------------------------

#[cfg(feature = "backend_gbm")]
pub fn read_dmabuf(d: &smithay::backend::allocator::dmabuf::Dmabuf) -> Img {
    use smithay::backend::allocator::{
        Buffer,
        dmabuf::{DmabufMappingMode, DmabufSyncFlags},
    };
    let size = d.size();
    let (w, h) = (size.w as usize, size.h as usize);
    let stride = d.strides().next().unwrap() as usize;
    let offset = d.offsets().next().unwrap() as usize;
    let map = d.map_plane(0, DmabufMappingMode::READ).expect("map_plane");
    d.sync_plane(0, DmabufSyncFlags::START | DmabufSyncFlags::READ)
        .expect("sync start");
    let base = map.ptr() as *const u8;
    assert!(offset + stride * (h - 1) + w * 4 <= map.length());
    // SAFETY: inside the mapping, checked above.
    let img = Img::new(w, h, |x, y| unsafe {
        (base.add(offset + y * stride + x * 4) as *const u32).read_unaligned()
    });
    d.sync_plane(0, DmabufSyncFlags::END | DmabufSyncFlags::READ)
        .expect("sync end");
    img
}

#[cfg(feature = "backend_gbm")]
pub fn write_dmabuf(d: &smithay::backend::allocator::dmabuf::Dmabuf, img: &Img) {
    use smithay::backend::allocator::{
        Buffer,
        dmabuf::{DmabufMappingMode, DmabufSyncFlags},
    };
    let size = d.size();
    assert_eq!((size.w as usize, size.h as usize), (img.w, img.h));
    let stride = d.strides().next().unwrap() as usize;
    let offset = d.offsets().next().unwrap() as usize;
    let map = d
        .map_plane(0, DmabufMappingMode::READ | DmabufMappingMode::WRITE)
        .expect("map_plane");
    d.sync_plane(0, DmabufSyncFlags::START | DmabufSyncFlags::WRITE)
        .expect("sync start");
    let base = map.ptr() as *mut u8;
    assert!(offset + stride * (img.h - 1) + img.w * 4 <= map.length());
    for y in 0..img.h {
        for x in 0..img.w {
            // SAFETY: inside the mapping, checked above.
            unsafe { (base.add(offset + y * stride + x * 4) as *mut u32).write_unaligned(img.get(x, y)) };
        }
    }
    d.sync_plane(0, DmabufSyncFlags::END | DmabufSyncFlags::WRITE)
        .expect("sync end");
}

/// A GBM buffer of `modifier` on renderD128 filled by smithay's GlesRenderer: each `(x, y, w,
/// h, argb)` is a GL clear. `Err` when GBM or EGL cannot provide it.
#[cfg(all(feature = "backend_gbm", feature = "renderer_gl"))]
pub fn gles_pattern(
    modifier: smithay::backend::allocator::Modifier,
    w: i32,
    h: i32,
    rects: &[(i32, i32, i32, i32, u32)],
) -> Result<smithay::backend::allocator::dmabuf::Dmabuf, String> {
    use smithay::backend::allocator::{
        Allocator, Buffer, Fourcc,
        dmabuf::AsDmabuf,
        gbm::{GbmAllocator, GbmBufferFlags, GbmDevice},
    };
    let e = |e: &dyn std::fmt::Display| e.to_string();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/dri/renderD128")
        .map_err(|x| e(&x))?;
    let fd = smithay::utils::DeviceFd::from(std::os::fd::OwnedFd::from(file));
    let gbm = GbmDevice::new(fd).map_err(|x| e(&x))?;
    let mut alloc = GbmAllocator::new(gbm, GbmBufferFlags::RENDERING);
    let bo = alloc
        .create_buffer(w as u32, h as u32, Fourcc::Argb8888, &[modifier])
        .map_err(|x| e(&x))?;
    if bo.format().modifier != modifier {
        return Err(format!("GBM gave {:?}, not {modifier:?}", bo.format().modifier));
    }
    let mut dmabuf = bo.export().map_err(|x| e(&x))?;
    gles_fill(&mut dmabuf, rects)?;
    Ok(dmabuf)
}

/// smithay's GlesRenderer on renderD128 (the 3D GPU), on a fresh EGL display and context.
#[cfg(all(feature = "backend_gbm", feature = "renderer_gl"))]
pub fn gles_renderer() -> Result<smithay::backend::renderer::gles::GlesRenderer, String> {
    use smithay::backend::{
        allocator::gbm::GbmDevice,
        egl::{EGLContext, EGLDisplay},
        renderer::gles::GlesRenderer,
    };
    let e = |e: &dyn std::fmt::Display| e.to_string();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/dri/renderD128")
        .map_err(|x| e(&x))?;
    let fd = smithay::utils::DeviceFd::from(std::os::fd::OwnedFd::from(file));
    let gbm = GbmDevice::new(fd).map_err(|x| e(&x))?;
    // SAFETY: the GBM device outlives the display (the display holds a clone).
    let display = unsafe { EGLDisplay::new(gbm.clone()) }.map_err(|x| e(&x))?;
    let ctx = EGLContext::new(&display).map_err(|x| e(&x))?;
    // SAFETY: a fresh context, current on this thread only.
    unsafe { GlesRenderer::new(ctx) }.map_err(|x| e(&x))
}

/// Render into `dmabuf` with smithay's GlesRenderer on renderD128: each `(x, y, w, h, argb)` is
/// a GL clear. Waits for the GPU. The same buffer can be redrawn, as a client would.
#[cfg(all(feature = "backend_gbm", feature = "renderer_gl"))]
pub fn gles_fill(
    dmabuf: &mut smithay::backend::allocator::dmabuf::Dmabuf,
    rects: &[(i32, i32, i32, i32, u32)],
) -> Result<(), String> {
    use smithay::{backend::allocator::Buffer, utils::Transform};
    let mut gles = gles_renderer()?;
    let size = dmabuf.size();
    let ops: Vec<SceneOp> = rects
        .iter()
        .map(|&(x, y, w, h, argb)| SceneOp::Clear {
            argb,
            rects: vec![(x, y, w, h)],
        })
        .collect();
    render_scene(
        &mut gles,
        dmabuf,
        (size.w, size.h).into(),
        Transform::Normal,
        &ops,
    )
    .map_err(|x| x.to_string())
}

/// One draw of a test scene. Rects are `(x, y, w, h)` in logical output coordinates (damage and
/// opaque regions relative to `dst`), colours premultiplied `0xAARRGGBB`.
#[derive(Debug, Clone)]
pub enum SceneOp {
    /// `Frame::clear` of `rects`.
    Clear {
        argb: u32,
        rects: Vec<(i32, i32, i32, i32)>,
    },
    /// `Frame::draw_solid`.
    Solid {
        dst: (i32, i32, i32, i32),
        damage: Vec<(i32, i32, i32, i32)>,
        argb: u32,
    },
    /// `Frame::render_texture_from_to` of `img`, imported with `ImportMem` as `fourcc`
    /// (ARGB8888 or XRGB8888).
    Texture {
        img: Img,
        fourcc: smithay::backend::allocator::Fourcc,
        src: (f64, f64, f64, f64),
        dst: (i32, i32, i32, i32),
        damage: Vec<(i32, i32, i32, i32)>,
        opaque: Vec<(i32, i32, i32, i32)>,
        transform: smithay::utils::Transform,
        alpha: f32,
    },
}

/// `argb` (premultiplied) as a colour.
pub fn color(argb: u32) -> smithay::backend::renderer::Color32F {
    let ch = |s: u32| ((argb >> s) & 255) as f32 / 255.0;
    smithay::backend::renderer::Color32F::new(ch(16), ch(8), ch(0), ch(24))
}

/// Render `ops` into `target` in one frame of `r` with output mode `mode` and output transform
/// `output`, then wait for it. Runs unchanged on the etna and the GLES renderer.
#[cfg(feature = "backend_gbm")]
pub fn render_scene<R>(
    r: &mut R,
    target: &mut smithay::backend::allocator::dmabuf::Dmabuf,
    mode: smithay::utils::Size<i32, smithay::utils::Physical>,
    output: smithay::utils::Transform,
    ops: &[SceneOp],
) -> Result<(), R::Error>
where
    R: smithay::backend::renderer::Renderer
        + smithay::backend::renderer::ImportMem
        + smithay::backend::renderer::Bind<smithay::backend::allocator::dmabuf::Dmabuf>,
{
    use smithay::{
        backend::renderer::Frame,
        utils::{Physical, Rectangle},
    };
    let rect =
        |(x, y, w, h): (i32, i32, i32, i32)| Rectangle::<i32, Physical>::new((x, y).into(), (w, h).into());
    let rects = |v: &[(i32, i32, i32, i32)]| v.iter().copied().map(rect).collect::<Vec<_>>();
    let mut textures = Vec::new();
    for op in ops {
        if let SceneOp::Texture { img, fourcc, .. } = op {
            textures.push(r.import_memory(
                &img.bytes(),
                *fourcc,
                (img.w as i32, img.h as i32).into(),
                false,
            )?);
        }
    }
    let sync = {
        let mut fb = r.bind(target)?;
        let mut frame = r.render(&mut fb, mode, output)?;
        let mut tex = textures.iter();
        for op in ops {
            match op {
                SceneOp::Clear { argb, rects: at } => frame.clear(color(*argb), &rects(at))?,
                SceneOp::Solid { dst, damage, argb } => {
                    frame.draw_solid(rect(*dst), &rects(damage), color(*argb))?
                }
                SceneOp::Texture {
                    src,
                    dst,
                    damage,
                    opaque,
                    transform,
                    alpha,
                    ..
                } => frame.render_texture_from_to(
                    tex.next().expect("imported above"),
                    Rectangle::new((src.0, src.1).into(), (src.2, src.3).into()),
                    rect(*dst),
                    &rects(damage),
                    &rects(opaque),
                    *transform,
                    *alpha,
                )?,
            }
        }
        frame.finish()?
    };
    // A fence wait only fails when interrupted; the readback after it would show it.
    let _ = sync.wait();
    Ok(())
}

/// Per-channel absolute differences of `a` and `b`: (mean over the pixels where `mask` holds,
/// max over all pixels).
pub fn diff_stats(a: &Img, b: &Img, mask: impl Fn(usize, usize) -> bool) -> (f64, u32) {
    assert_eq!((a.w, a.h), (b.w, b.h), "diff_stats: size");
    let (mut sum, mut n, mut max) = (0u64, 0u64, 0u32);
    for y in 0..a.h {
        for x in 0..a.w {
            let (p, q) = (a.get(x, y), b.get(x, y));
            for s in (0..32).step_by(8) {
                let d = (((p >> s) & 255) as i32 - ((q >> s) & 255) as i32).unsigned_abs();
                max = max.max(d);
                if mask(x, y) {
                    sum += d as u64;
                    n += 1;
                }
            }
        }
    }
    (if n == 0 { 0.0 } else { sum as f64 / n as f64 }, max)
}

/// The `(x, y, w, h, argb)` clears of [`blocks`]`(w, h, nx, ny)`.
pub fn block_rects(w: i32, h: i32, nx: i32, ny: i32) -> Vec<(i32, i32, i32, i32, u32)> {
    let pal = palette((nx * ny) as usize);
    let mut out = Vec::new();
    for by in 0..ny {
        for bx in 0..nx {
            // The same edges as `blocks`: pixel x is in block x * nx / w.
            let x0 = ceil_div(bx * w, nx);
            let x1 = ceil_div((bx + 1) * w, nx);
            let y0 = ceil_div(by * h, ny);
            let y1 = ceil_div((by + 1) * h, ny);
            out.push((x0, y0, x1 - x0, y1 - y0, pal[(by * nx + bx) as usize]));
        }
    }
    out
}

/// `ceil(a / b)` for `a >= 0`, `b > 0`.
pub fn ceil_div(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}

/// Positions of `n` destination samples along one axis, as the video rasterizer computes them:
/// 16.16 `pos = origin + i·step − 0x8000` (with `origin`/`step` as `CmdBuf::filter` programs
/// them), integer index `pos >> 16` and the phase truncated to its top 5 fraction bits.
/// `hw_positions` in `g2d-probe/src/img.c`.
fn hw_positions(x0: f64, w: f64, n: i32) -> Vec<(i32, f64)> {
    let step = (w * 65536.0 / n as f64).round() as i64;
    let origin = ((x0 + 0.5 * w / n as f64) * 65536.0).round() as i64;
    (0..n as i64)
        .map(|i| {
            let pos = origin + i * step - 0x8000;
            ((pos >> 16) as i32, ((pos & 0xffff) >> 11) as f64 / 32.0)
        })
        .collect()
}

/// `lerp_px`: per channel `a·(1 − f) + b·f`, rounded and clamped to 8 bits.
fn lerp_px(a: u32, b: u32, f: f64) -> u32 {
    let mut o = 0;
    for s in (0..32).step_by(8) {
        let v = ((a >> s) & 255) as f64 * (1.0 - f) + ((b >> s) & 255) as f64 * f;
        o |= (v.round().clamp(0.0, 255.0) as u32) << s;
    }
    o
}

/// `ref_scale_bilinear_hw`: what the GC520L's one-pass 3-tap bilinear filter blit writes when
/// `src_rect` (fractional, in source pixels) of `src` is scaled to `dst_w`×`dst_h`, with reads
/// clamped to the whole `src` (`VR_SOURCE_IMAGE` = the surface). Vertical pass first, into an
/// 8-bit intermediate row, then horizontal. Ported exactly from `g2d-probe/src/img.c`, which
/// phase 0 matched on hardware within 2–3 levels. For an XRGB source, pass the image with its
/// alpha already forced to 0xff (as the probe's `src_px` does).
pub fn ref_scale_bilinear_hw(src: &Img, src_rect: (f64, f64, f64, f64), dst_w: i32, dst_h: i32) -> Img {
    let (sx, sy, sw, sh) = src_rect;
    let (w, h) = (src.w as i32, src.h as i32);
    let src_px = |x: i32, y: i32| src.get(x.clamp(0, w - 1) as usize, y.clamp(0, h - 1) as usize);
    let vertical = sh != dst_h as f64 || sy != sy.floor();
    let ys: Vec<(i32, f64)> = if vertical {
        hw_positions(sy, sh, dst_h)
    } else {
        (0..dst_h).map(|j| (sy as i32 + j, 0.0)).collect()
    };
    let xs = hw_positions(sx, sw, dst_w);
    let mut out = Img::filled(dst_w as usize, dst_h as usize, 0);
    for (j, &(yi, yf)) in ys.iter().enumerate() {
        let row: Vec<u32> = (0..w)
            .map(|x| lerp_px(src_px(x, yi), src_px(x, yi + 1), yf))
            .collect();
        for (i, &(xi, xf)) in xs.iter().enumerate() {
            let a = row[xi.clamp(0, w - 1) as usize];
            let b = row[(xi + 1).clamp(0, w - 1) as usize];
            out.put(i, j, lerp_px(a, b, xf));
        }
    }
    out
}

/// The fade blend (`ref_blend` with blending on): premultiplied OVER of all of `src`, scaled by
/// `global_alpha / 255`, onto `dst` at `at`, clipped to `dst`.
pub fn ref_over_premul_alpha(dst: &mut Img, src: &Img, at: (i32, i32), global_alpha: u8) {
    let whole = (0, 0, src.w as i32, src.h as i32);
    dst.blend_from(src, false, whole, at, global_alpha, true);
}

/// `img` with every alpha byte forced to 0xff: how an XRGB source reads.
pub fn opaque(img: &Img) -> Img {
    Img {
        w: img.w,
        h: img.h,
        px: img.px.iter().map(|p| p | 0xff00_0000).collect(),
    }
}
