//! Helpers for the etnaviv 2D device tests. On a machine without a 2D core
//! (or without libdrm_etnaviv) every helper returns `None` and the tests skip.
#![cfg(all(feature = "renderer_etna", feature = "renderer_test"))]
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
    let core = find_2d_device().expect("probe failed")?;
    Some(EtnaRenderer::new(core.fd).expect("EtnaRenderer::new"))
}

/// A raw device on the first 2D core, or `None` when there is none.
pub fn device() -> Option<Device> {
    let core = find_2d_device().expect("probe failed")?;
    Some(Device::new(core.fd).expect("Device::new"))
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

/// The same memory and planes as `d` (fds duplicated), described as `fourcc`: e.g. an ARGB8888
/// buffer read as XRGB8888.
#[cfg(feature = "backend_gbm")]
pub fn with_fourcc(
    d: &smithay::backend::allocator::dmabuf::Dmabuf,
    fourcc: smithay::backend::allocator::Fourcc,
) -> smithay::backend::allocator::dmabuf::Dmabuf {
    use smithay::backend::allocator::{
        Buffer,
        dmabuf::{Dmabuf, DmabufFlags},
    };
    let mut b = Dmabuf::builder(d.size(), fourcc, d.format().modifier, DmabufFlags::empty());
    for ((fd, offset), stride) in d.handles().zip(d.offsets()).zip(d.strides()) {
        b.add_plane(fd.try_clone_to_owned().expect("dup dmabuf fd"), offset, stride);
    }
    b.build().expect("dmabuf planes")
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
    /// `Frame::render_texture_from_to` of `dmabuf`, imported with `ImportDma`.
    Dmabuf {
        dmabuf: smithay::backend::allocator::dmabuf::Dmabuf,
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
        + smithay::backend::renderer::ImportDma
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
        match op {
            SceneOp::Texture { img, fourcc, .. } => textures.push(r.import_memory(
                &img.bytes(),
                *fourcc,
                (img.w as i32, img.h as i32).into(),
                false,
            )?),
            SceneOp::Dmabuf { dmabuf, .. } => textures.push(r.import_dmabuf(dmabuf, None)?),
            _ => {}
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
                }
                | SceneOp::Dmabuf {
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

// --- YUV dmabufs (ported from g2d-probe/src/img.c) ---------------------------------------------

/// The plane layout of a LINEAR YUV dmabuf: per DRM plane its stride and offset (unused planes
/// 0). With `separate_bos` every plane lives in its own buffer (its offset into that buffer);
/// otherwise all planes share one buffer, as one fd.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YuvLayout {
    pub fourcc: smithay::backend::allocator::Fourcc,
    pub w: u32,
    pub h: u32,
    pub strides: [u32; 3],
    pub offsets: [u32; 3],
    pub separate_bos: bool,
}

fn align(v: u32, a: u32) -> u32 {
    v.div_ceil(a) * a
}

impl YuvLayout {
    /// The minimal strides the 2D core accepts (4-aligned; planar Y and NV12 UV strides
    /// 8-aligned, as measured on the Comet), the planes contiguous in one buffer (chroma planes
    /// starting 8-aligned).
    pub fn packed(fourcc: smithay::backend::allocator::Fourcc, w: u32, h: u32) -> YuvLayout {
        use smithay::backend::allocator::Fourcc;
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let (strides, offsets) = match fourcc {
            Fourcc::Nv12 => {
                let (ys, cs) = (align(w, 8), align(2 * cw, 8));
                ([ys, cs, 0], [0, ys * h, 0])
            }
            Fourcc::Yuv420 | Fourcc::Yvu420 => {
                let (ys, cs) = (align(w, 8), align(cw, 4));
                ([ys, cs, cs], [0, ys * h, align(ys * h + cs * ch, 8)])
            }
            Fourcc::Yuyv | Fourcc::Uyvy => ([align(2 * w, 4), 0, 0], [0, 0, 0]),
            f => panic!("not a YUV fourcc: {f:?}"),
        };
        YuvLayout {
            fourcc,
            w,
            h,
            strides,
            offsets,
            separate_bos: false,
        }
    }

    /// `(bytes per row, rows)` of each DRM plane.
    pub fn extents(&self) -> Vec<(u32, u32)> {
        use smithay::backend::allocator::Fourcc;
        let (cw, ch) = (self.w.div_ceil(2), self.h.div_ceil(2));
        match self.fourcc {
            Fourcc::Nv12 => vec![(self.w, self.h), (2 * cw, ch)],
            Fourcc::Yuv420 | Fourcc::Yvu420 => vec![(self.w, self.h), (cw, ch), (cw, ch)],
            _ => vec![(2 * self.w, self.h)],
        }
    }

    /// The byte just past each plane's last row: `offset + stride·(rows − 1) + row`.
    fn plane_ends(&self) -> Vec<u64> {
        self.extents()
            .iter()
            .enumerate()
            .map(|(i, &(row, rows))| {
                self.offsets[i] as u64 + self.strides[i] as u64 * (rows as u64 - 1) + row as u64
            })
            .collect()
    }
}

/// The size of the buffer behind `fd` (its end), as the kernel reports it.
fn fd_size(fd: std::os::fd::BorrowedFd<'_>) -> Result<u64, String> {
    use std::io::Seek;
    let mut f = std::fs::File::from(fd.try_clone_to_owned().map_err(|e| e.to_string())?);
    f.seek(std::io::SeekFrom::End(0)).map_err(|e| e.to_string())
}

/// A LINEAR ARGB8888 GBM buffer of at least `bytes` bytes (measured from offset 0 of its fd), as
/// its shared fd.
#[cfg(feature = "backend_gbm")]
fn argb_backing(bytes: u64) -> Result<std::sync::Arc<std::os::fd::OwnedFd>, String> {
    use smithay::backend::allocator::Fourcc;
    const W: u32 = 1024;
    let rows = bytes.div_ceil(W as u64 * 4).max(1) as u32;
    let d = gbm_dmabuf(Fourcc::Argb8888, W, rows)?;
    let fd = d.handles().next().ok_or("no planes")?;
    let size = fd_size(fd)?;
    if size < bytes {
        return Err(format!("GBM buffer of {size} bytes, {bytes} needed"));
    }
    Ok(std::sync::Arc::new(
        fd.try_clone_to_owned().map_err(|e| e.to_string())?,
    ))
}

/// A LINEAR YUV dmabuf with layout `l`, backed by LINEAR ARGB8888 GBM buffers large enough for
/// its planes (one shared by every plane, or one per plane with `separate_bos`).
#[cfg(feature = "backend_gbm")]
pub fn yuv_dmabuf(l: &YuvLayout) -> Result<smithay::backend::allocator::dmabuf::Dmabuf, String> {
    use smithay::backend::allocator::{
        Modifier,
        dmabuf::{Dmabuf, DmabufFlags},
    };
    let ends = l.plane_ends();
    let mut b = Dmabuf::builder(
        (l.w as i32, l.h as i32),
        l.fourcc,
        Modifier::Linear,
        DmabufFlags::empty(),
    );
    if l.separate_bos {
        for (i, &end) in ends.iter().enumerate() {
            b.add_plane(argb_backing(end)?, l.offsets[i], l.strides[i]);
        }
    } else {
        let fd = argb_backing(ends.iter().copied().max().unwrap())?;
        for i in 0..ends.len() {
            b.add_plane(fd.clone(), l.offsets[i], l.strides[i]);
        }
    }
    b.build().ok_or_else(|| "no planes".to_string())
}

/// The samples of a YUV image, per component plane: `y` is `w`×`h`; `u` and `v` are `cw`×`ch`
/// (4:2:0: half width and height, rounded up; 4:2:2: half width).
#[derive(Debug, Clone)]
pub struct YuvSamples {
    pub w: usize,
    pub h: usize,
    pub cw: usize,
    pub ch: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

fn is_packed(fourcc: smithay::backend::allocator::Fourcc) -> bool {
    use smithay::backend::allocator::Fourcc;
    matches!(fourcc, Fourcc::Yuyv | Fourcc::Uyvy)
}

impl YuvSamples {
    /// `f(x, y) -> (Y, U, V)`; chroma sample `(cx, cy)` takes U from `f` at its first covered
    /// pixel and V likewise, except packed 4:2:2, whose V comes from the pair's second pixel (as
    /// `image_fill_pattern` writes YUYV).
    fn new(l: &YuvLayout, f: impl Fn(usize, usize) -> (u8, u8, u8)) -> YuvSamples {
        let (w, h) = (l.w as usize, l.h as usize);
        let packed = is_packed(l.fourcc);
        let (cw, ch) = (w.div_ceil(2), if packed { h } else { h.div_ceil(2) });
        let y = (0..h)
            .flat_map(|j| (0..w).map(move |i| (i, j)))
            .map(|(i, j)| f(i, j).0)
            .collect();
        let (mut u, mut v) = (Vec::new(), Vec::new());
        for cy in 0..ch {
            for cx in 0..cw {
                let py = if packed { cy } else { 2 * cy };
                u.push(f(2 * cx, py).1);
                v.push(f(if packed { 2 * cx + 1 } else { 2 * cx }, py).2);
            }
        }

        YuvSamples {
            w,
            h,
            cw,
            ch,
            y,
            u,
            v,
        }
    }

    /// The image as the 2D core converts it: BT.601 limited, nearest chroma
    /// (`ref_yuv_image_to_xrgb` without chroma interpolation).
    pub fn to_xrgb(&self) -> Img {
        let vsub = self.ch != self.h;
        Img::new(self.w, self.h, |x, y| {
            let c = (if vsub { y / 2 } else { y }) * self.cw + x / 2;
            ref_yuv_to_xrgb(self.y[y * self.w + x], self.u[c], self.v[c])
        })
    }

    /// Whether U and V differ at every chroma sample.
    pub fn u_ne_v_everywhere(&self) -> bool {
        self.u.iter().zip(&self.v).all(|(u, v)| u != v)
    }
}

/// `ref_yuv_to_xrgb`, BT.601 limited range (the integer matrices the hardware is bit-exact to).
pub fn ref_yuv_to_xrgb(y: u8, u: u8, v: u8) -> u32 {
    let (a, b, c) = (y as i32 - 16, u as i32 - 128, v as i32 - 128);
    let r = (298 * a + 410 * c + 128) >> 8;
    let g = (298 * a - 101 * b - 209 * c + 128) >> 8;
    let bl = (298 * a + 519 * b + 128) >> 8;
    let cl = |v: i32| v.clamp(0, 255) as u32;
    0xff00_0000 | cl(r) << 16 | cl(g) << 8 | cl(bl)
}

/// `yuv_pattern_at` of a `w`×`h` image.
fn yuv_pattern_at(x: usize, y: usize, w: usize, h: usize, seed: u32) -> (u8, u8, u8) {
    let (x, y, w, h) = (x as u32, y as u32, w as u32, h as u32);
    let (wd, hd) = (if w > 1 { w - 1 } else { 1 }, if h > 1 { h - 1 } else { 1 });
    let yy = 16 + (x * 219 / wd + ((x >> 3) ^ (y >> 3) ^ seed) % 7) % 220;
    let u = 16 + (x + y + seed * 5) * 224 / (wd + hd + seed * 5 + 1);
    let v = 240 - (y * 224 / hd);
    (yy as u8, u as u8, v as u8)
}

/// The probe pattern of layout `l` with `seed`, with one change: V is moved 64 away from U
/// wherever they would be equal. U and V then differ at every sample, so a U/V plane swap
/// (YVU420 read as YUV420) changes every pixel.
pub fn yuv_pattern(l: &YuvLayout, seed: u32) -> YuvSamples {
    let (w, h) = (l.w as usize, l.h as usize);
    let mut s = YuvSamples::new(l, |x, y| yuv_pattern_at(x, y, w, h, seed));
    for (u, v) in s.u.iter().zip(s.v.iter_mut()) {
        if *v == *u {
            *v = if *u >= 128 { *u - 64 } else { *u + 64 };
        }
    }
    s
}

/// A smooth pattern (for comparisons against GLES, whose chroma is interpolated): luma a full
/// diagonal ramp, chroma gentle ramps around grey (U along x, V along y).
pub fn smooth_pattern(l: &YuvLayout) -> YuvSamples {
    let (w, h) = (l.w as usize, l.h as usize);
    YuvSamples::new(l, |x, y| {
        let yy = 16 + (x * 120 / (w - 1) + y * 99 / (h - 1));
        let u = 108 + x * 40 / (w - 1);
        let v = 148 - y * 40 / (h - 1);
        (yy as u8, u as u8, v as u8)
    })
}

/// Map the buffer behind plane `i` of `d` from offset 0 (plane offsets need not be page
/// aligned) and let `f` write it.
#[cfg(feature = "backend_gbm")]
fn with_plane_buffer(d: &smithay::backend::allocator::dmabuf::Dmabuf, i: usize, f: impl FnOnce(&mut [u8])) {
    use smithay::backend::allocator::{
        Fourcc, Modifier,
        dmabuf::{Dmabuf, DmabufFlags, DmabufMappingMode, DmabufSyncFlags},
    };
    let fd = d.handles().nth(i).expect("plane").try_clone_to_owned().unwrap();
    let mut b = Dmabuf::builder((1, 1), Fourcc::Argb8888, Modifier::Linear, DmabufFlags::empty());
    b.add_plane(fd, 0, 4);
    let whole = b.build().unwrap();
    let map = whole
        .map_plane(0, DmabufMappingMode::READ | DmabufMappingMode::WRITE)
        .expect("map_plane");
    whole
        .sync_plane(0, DmabufSyncFlags::START | DmabufSyncFlags::WRITE)
        .expect("sync start");
    // SAFETY: the whole mapping, writable, alive until `map` drops below.
    f(unsafe { std::slice::from_raw_parts_mut(map.ptr() as *mut u8, map.length()) });
    whole
        .sync_plane(0, DmabufSyncFlags::END | DmabufSyncFlags::WRITE)
        .expect("sync end");
}

/// Write `s` into `d`, laid out as `l`.
#[cfg(feature = "backend_gbm")]
pub fn write_samples(d: &smithay::backend::allocator::dmabuf::Dmabuf, l: &YuvLayout, s: &YuvSamples) {
    use smithay::backend::allocator::Fourcc;
    let (st, of) = (l.strides.map(|v| v as usize), l.offsets.map(|v| v as usize));
    let put = |i: usize, f: &dyn Fn(&mut dyn FnMut(usize, u8))| {
        with_plane_buffer(d, i, |m| f(&mut |at, b| m[of[i] + at] = b));
    };
    match l.fourcc {
        Fourcc::Yuyv | Fourcc::Uyvy => {
            let (yo, uo, vo) = if l.fourcc == Fourcc::Yuyv {
                (0, 1, 3)
            } else {
                (1, 0, 2)
            };
            put(0, &|w| {
                for y in 0..s.h {
                    for cx in 0..s.cw {
                        let at = y * st[0] + cx * 4;
                        w(at + yo, s.y[y * s.w + 2 * cx]);
                        w(at + yo + 2, s.y[y * s.w + 2 * cx + 1]);
                        w(at + uo, s.u[y * s.cw + cx]);
                        w(at + vo, s.v[y * s.cw + cx]);
                    }
                }
            });
        }
        f => {
            put(0, &|w| {
                for y in 0..s.h {
                    for x in 0..s.w {
                        w(y * st[0] + x, s.y[y * s.w + x]);
                    }
                }
            });
            let chroma = |i: usize, c: &[u8], step: usize, first: usize| {
                put(i, &|w| {
                    for cy in 0..s.ch {
                        for cx in 0..s.cw {
                            w(cy * st[i] + cx * step + first, c[cy * s.cw + cx]);
                        }
                    }
                });
            };
            match f {
                Fourcc::Nv12 => {
                    chroma(1, &s.u, 2, 0);
                    chroma(1, &s.v, 2, 1);
                }
                // DRM YUV420: plane 1 Cb (U), plane 2 Cr (V); YVU420 the other way round.
                Fourcc::Yuv420 => {
                    chroma(1, &s.u, 1, 0);
                    chroma(2, &s.v, 1, 0);
                }
                Fourcc::Yvu420 => {
                    chroma(1, &s.v, 1, 0);
                    chroma(2, &s.u, 1, 0);
                }
                f => panic!("not a YUV fourcc: {f:?}"),
            }
        }
    }
}

/// Write the probe pattern (`image_fill_pattern` of a YUV image, see [`yuv_pattern`]) with
/// `seed` into `d`, laid out as `l`.
#[cfg(feature = "backend_gbm")]
pub fn write_yuv(d: &smithay::backend::allocator::dmabuf::Dmabuf, l: &YuvLayout, seed: u32) {
    write_samples(d, l, &yuv_pattern(l, seed));
}

/// `ref_yuv_image_to_xrgb` of the probe pattern: BT.601 limited, nearest chroma.
pub fn ref_yuv(l: &YuvLayout, seed: u32) -> Img {
    yuv_pattern(l, seed).to_xrgb()
}

/// Write [`smooth_pattern`] into `d`, laid out as `l`; returns its CPU conversion.
#[cfg(feature = "backend_gbm")]
pub fn smooth_yuv(d: &smithay::backend::allocator::dmabuf::Dmabuf, l: &YuvLayout) -> Img {
    let s = smooth_pattern(l);
    write_samples(d, l, &s);
    s.to_xrgb()
}
