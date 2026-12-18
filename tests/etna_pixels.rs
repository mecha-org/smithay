//! Device tests for the etnaviv 2D renderer.
//!
//! They need the `renderer_etna` and `renderer_test` features (most also need `backend_gbm`,
//! `renderer_gl` and `wayland_frontend`) and a machine with an etnaviv 2D core and
//! libdrm_etnaviv; elsewhere every test prints `SKIP` and passes. To run them, cross-build the
//! test binary for the device and run it there one test at a time, e.g.:
//!
//! ```text
//! cargo test --test etna_pixels --no-default-features --target aarch64-unknown-linux-gnu \
//!     --features renderer_etna,renderer_test,wayland_frontend,renderer_gl,backend_gbm --no-run
//! # copy the printed binary to the device, then:
//! ./etna_pixels --test-threads=1
//! ```
//!
//! The expected values were measured on the i.MX8MP GC520L (rev 0x5341).
#![cfg(all(feature = "renderer_etna", feature = "renderer_test"))]

mod etna_util;

use std::path::PathBuf;

use smithay::{
    backend::{
        allocator::Fourcc,
        renderer::{
            ImportMem,
            etna::test_support::{
                self, Bo, CmdBuf, Device, GL_FLUSH_CACHE, GL_FLUSH_CACHE_PE2D, PREP_READ, PREP_WRITE,
                find_2d_device,
            },
            sync::Fence,
        },
    },
    utils::{Rectangle, Transform},
};

use etna_util::{Img, skip};

#[test]
fn probe_finds_gc520l_core() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let Some(core) = find_2d_device().unwrap() else {
        return skip();
    };
    assert_eq!(core.path, PathBuf::from("/dev/dri/renderD128"));
    assert_eq!((core.model, core.revision), (0x520, 0x5341));
    let dev = Device::new(core.fd).unwrap();
    assert_eq!((dev.core(), dev.model(), dev.revision()), (1, 0x520, 0x5341));
}

#[test]
fn renderer_records_its_render_node() {
    let Some(r) = etna_util::renderer() else {
        return skip();
    };
    let node = r.drm_node().expect("render node");
    assert_eq!(node.dev_path(), Some(PathBuf::from("/dev/dri/renderD128")));
}

#[test]
fn empty_submit_fence_signals_and_exports() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let mut dev = etna_util::device().unwrap();
    let mut cmd = CmdBuf::default();
    cmd.load_state(GL_FLUSH_CACHE, &[GL_FLUSH_CACHE_PE2D]);
    cmd.end_op();
    let fence = dev.submit(&cmd).unwrap();
    assert!(fence.wait().is_ok());
    assert!(fence.is_signaled());
    assert!(fence.is_exportable());
    assert!(fence.export().is_some());
}

#[test]
fn largest_submit_is_accepted() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let mut dev = etna_util::device().unwrap();
    let mut cmd = CmdBuf::default();
    while cmd.len() + 2 <= test_support::MAX_SUBMIT_WORDS {
        cmd.load_state(GL_FLUSH_CACHE, &[GL_FLUSH_CACHE_PE2D]);
        cmd.end_op();
    }
    assert!(cmd.len() + 2 > test_support::MAX_SUBMIT_WORDS);
    dev.submit(&cmd).unwrap().wait().unwrap();
}

#[test]
fn bo_alloc_map_roundtrip() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let dev = etna_util::device().unwrap();
    let bo = Bo::new(&dev, 4096).unwrap();
    assert!(bo.size() >= 4096);
    let map = bo.map();
    assert!(!map.is_null());
    bo.cpu_prep(PREP_WRITE).unwrap();
    unsafe { std::ptr::write_bytes(map, 0xa5, 4096) };
    bo.cpu_fini();
    bo.cpu_prep(PREP_READ).unwrap();
    assert_eq!(unsafe { *map.add(4095) }, 0xa5);
    bo.cpu_fini();
}

/// Tests that allocate their buffers with GBM.
#[cfg(feature = "backend_gbm")]
mod gbm {
    use std::sync::Arc;

    use smithay::backend::{
        allocator::{
            Buffer, Fourcc, Modifier,
            dmabuf::{Dmabuf, DmabufFlags},
        },
        renderer::{
            Bind, ImportDma, Renderer, Texture,
            etna::{EtnaError, test_support},
        },
    };

    use super::{etna_util, skip};

    #[test]
    fn import_dmabuf_rejects_p010_without_submitting() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        // NV12 is importable; P010 (10-bit) is not. Describe an ARGB allocation
        // as P010.
        let argb = etna_util::gbm_dmabuf(Fourcc::Argb8888, 64, 64).unwrap();
        let fd = Arc::new(argb.handles().next().unwrap().try_clone_to_owned().unwrap());
        let mut b = Dmabuf::builder((64, 64), Fourcc::P010, Modifier::Linear, DmabufFlags::empty());
        b.add_plane(fd.clone(), 0, 128);
        b.add_plane(fd, 128 * 64, 128);
        let p010 = b.build().unwrap();
        assert!(matches!(
            r.import_dmabuf(&p010, None),
            Err(EtnaError::UnsupportedFormat(Fourcc::P010))
        ));
        assert_eq!(test_support::dmabuf_cache_len(&r), 0);
    }

    #[test]
    fn caches_drop_dead_dmabufs() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut a = etna_util::gbm_dmabuf(Fourcc::Argb8888, 64, 64).unwrap();
        assert_eq!(a.format().modifier, Modifier::Linear);
        {
            let target = r.bind(&mut a).unwrap();
            assert_eq!((target.width(), target.height()), (64, 64));
        }
        let tex = r.import_dmabuf(&a, None).unwrap();
        // A second bind and import of the live buffer hit the caches.
        drop(r.bind(&mut a).unwrap());
        r.import_dmabuf(&a, None).unwrap();
        assert_eq!(test_support::target_cache_len(&r), 1);
        assert_eq!(test_support::dmabuf_cache_len(&r), 1);

        drop(a);
        r.cleanup_texture_cache().unwrap();
        assert_eq!(test_support::target_cache_len(&r), 0);
        assert_eq!(test_support::dmabuf_cache_len(&r), 0);
        // The texture handed out earlier stays usable after its cache entry is gone.
        assert_eq!(tex.width(), 64);

        // bind() also cleans up: a dead target does not survive the next bind.
        let mut b = etna_util::gbm_dmabuf(Fourcc::Xrgb8888, 32, 32).unwrap();
        drop(r.bind(&mut b).unwrap());
        let mut c = etna_util::gbm_dmabuf(Fourcc::Xrgb8888, 32, 32).unwrap();
        drop(b);
        drop(r.bind(&mut c).unwrap());
        assert_eq!(test_support::target_cache_len(&r), 1);
    }
}

#[test]
fn shm_style_update_memory_writes_only_region() {
    let Some(mut r) = etna_util::renderer() else {
        return skip();
    };
    const RED: u32 = 0xffff0000;
    const GREEN: u32 = 0xff00ff00;
    let px = |c: u32| -> Vec<u8> { std::iter::repeat_n(c.to_le_bytes(), 64 * 64).flatten().collect() };
    let tex = r
        .import_memory(&px(RED), Fourcc::Argb8888, (64, 64).into(), false)
        .unwrap();
    r.update_memory(&tex, &px(GREEN), Rectangle::new((4, 4).into(), (8, 8).into()))
        .unwrap();
    let pixels = test_support::read_texture(&tex).unwrap();
    for y in 0..64 {
        for x in 0..64 {
            let want = if (4..12).contains(&x) && (4..12).contains(&y) {
                GREEN
            } else {
                RED
            };
            assert_eq!(pixels[y * 64 + x], want, "pixel ({x},{y})");
        }
    }
    assert!(
        r.import_memory(&px(RED), Fourcc::Argb8888, (64, 64).into(), true)
            .is_err()
    );
    assert!(
        r.update_memory(&tex, &px(GREEN), Rectangle::new((60, 60).into(), (8, 8).into()))
            .is_err()
    );
}

/// Frame tests: render into GBM LINEAR targets, read back through the dmabuf mapping and
/// compare against the CPU references in `etna_util`.
#[cfg(feature = "backend_gbm")]
mod frame {
    use smithay::{
        backend::{
            allocator::{Fourcc, dmabuf::Dmabuf},
            renderer::{
                Bind, Color32F, Frame, ImportDma, ImportMem, Renderer,
                etna::{EtnaError, EtnaFrame, EtnaRenderer, EtnaTexture},
            },
        },
        utils::{Physical, Rectangle, Transform},
    };

    use super::{etna_util, skip};
    use etna_util::{Img, assert_close, assert_close_where, over_premul};

    pub(super) const W: usize = 333;
    pub(super) const H: usize = 211;
    pub(super) const SENTINEL: u32 = 0x5a3c_1e0f;

    pub(super) fn rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Physical> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    pub(super) fn inside(x: usize, y: usize, r: (i32, i32, i32, i32)) -> bool {
        let (x, y) = (x as i32, y as i32);
        x >= r.0 && y >= r.1 && x < r.0 + r.2 && y < r.1 + r.3
    }

    /// A LINEAR ARGB8888 GBM target filled with `init`.
    pub(super) fn target(init: &Img) -> Dmabuf {
        let t = etna_util::gbm_dmabuf(Fourcc::Argb8888, init.w as u32, init.h as u32).unwrap();
        etna_util::write_dmabuf(&t, init);
        t
    }

    /// Run one frame on `t`, wait for it, read the target back.
    pub(super) fn draw(
        r: &mut EtnaRenderer,
        t: &mut Dmabuf,
        f: impl FnOnce(&mut EtnaFrame<'_, '_>) -> Result<(), EtnaError>,
    ) -> Img {
        let size = {
            use smithay::backend::allocator::Buffer;
            t.size()
        };
        let sync = {
            let mut fb = r.bind(t).unwrap();
            let mut frame = r
                .render(&mut fb, (size.w, size.h).into(), Transform::Normal)
                .unwrap();
            f(&mut frame).unwrap();
            frame.finish().unwrap()
        };
        sync.wait().unwrap();
        etna_util::read_dmabuf(t)
    }

    pub(super) fn mem_texture(r: &mut EtnaRenderer, img: &Img, fourcc: Fourcc) -> EtnaTexture {
        r.import_memory(&img.bytes(), fourcc, (img.w as i32, img.h as i32).into(), false)
            .unwrap()
    }

    pub(super) fn full_src(img: &Img) -> Rectangle<f64, smithay::utils::Buffer> {
        Rectangle::from_size((img.w as f64, img.h as f64).into())
    }

    /// A gradient that is a valid opaque background.
    pub(super) fn gradient(w: usize, h: usize) -> Img {
        Img::new(w, h, |x, y| {
            0xff00_0000 | ((x * 255 / w) as u32) << 16 | ((y * 255 / h) as u32) << 8 | ((x + y) % 256) as u32
        })
    }

    /// Premultiplied ARGB with alpha 0, 64, 128 and 255 in vertical bands.
    pub(super) fn premul_pattern(w: usize, h: usize) -> Img {
        Img::new(w, h, |x, y| {
            let a = [0u32, 64, 128, 255][(x * 4 / w).min(3)];
            let c = |v: usize| (v as u32 % 256) * a / 255;
            a << 24 | c(x * 7 + y) << 16 | c(y * 3) << 8 | c(x ^ y)
        })
    }

    /// XRGB with garbage in the alpha byte.
    pub(super) fn xrgb_pattern(w: usize, h: usize) -> Img {
        Img::new(w, h, |x, y| {
            ((x * 13 + y * 7) as u32 % 256) << 24
                | ((x * 3) as u32 % 256) << 16
                | ((y * 5) as u32 % 256) << 8
                | ((x * y) as u32 % 256)
        })
    }

    /// Every output transform is accepted; the frame reports the logical size (as GLES does)
    /// and the transform.
    #[test]
    fn output_transform_reports_logical_size() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut t = target(&Img::filled(64, 32, 0));
        let mut fb = r.bind(&mut t).unwrap();
        for tr in crate::ALL_TRANSFORMS {
            let frame = r.render(&mut fb, (64, 32).into(), tr).unwrap();
            assert_eq!(frame.output_size(), tr.transform_size((64, 32).into()), "{tr:?}");
            assert_eq!(frame.transformation(), tr);
        }
    }

    #[test]
    fn clear_rects_exact() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut t = target(&Img::filled(W, H, SENTINEL));
        let rects = [
            (10, 10, 50, 40),
            (300, 200, 100, 100),
            (0, 0, 0, 5),
            (-5, 100, 20, 7),
        ];
        let got = draw(&mut r, &mut t, |f| {
            let at: Vec<_> = rects.iter().map(|&(x, y, w, h)| rect(x, y, w, h)).collect();
            f.clear(
                Color32F::new(51.0 / 255.0, 102.0 / 255.0, 153.0 / 255.0, 1.0),
                &at,
            )
        });
        let want = Img::new(W, H, |x, y| {
            if rects.iter().any(|&r| inside(x, y, r)) {
                0xff33_6699
            } else {
                SENTINEL
            }
        });
        assert_close(&got, &want, 0, "clear");
    }

    #[test]
    fn draw_solid_translucent_blends() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let blue = 0xff00_00ff;
        let mut t = target(&Img::filled(W, H, blue));
        let dst = (20, 30, 200, 100);
        // Damage is relative to dst: (10, 10, 50, 50) → (30, 40, 50, 50) on the target.
        let damage = (10, 10, 50, 50);
        let opaque_dst = (250, 150, 40, 40);
        let got = draw(&mut r, &mut t, |f| {
            f.draw_solid(
                rect(dst.0, dst.1, dst.2, dst.3),
                &[rect(damage.0, damage.1, damage.2, damage.3)],
                Color32F::new(0.5, 0.0, 0.0, 0.5),
            )?;
            f.draw_solid(
                rect(opaque_dst.0, opaque_dst.1, opaque_dst.2, opaque_dst.3),
                &[rect(0, 0, 40, 40)],
                Color32F::new(0.0, 1.0, 0.0, 1.0),
            )
        });
        let red = over_premul(0x8080_0000, blue, 255);
        let want = Img::new(W, H, |x, y| {
            if inside(x, y, (30, 40, 50, 50)) {
                red
            } else if inside(x, y, opaque_dst) {
                0xff00_ff00
            } else {
                blue
            }
        });
        assert_close(&got, &want, 1, "solid");
    }

    #[test]
    fn opaque_copy_xrgb_exact() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (tw, th) = (W + 68, H + 52);
        let mut t = target(&Img::filled(tw, th, SENTINEL));
        let src = xrgb_pattern(W, H);
        let tex = mem_texture(&mut r, &src, Fourcc::Xrgb8888);
        let got = draw(&mut r, &mut t, |f| {
            f.render_texture_from_to(
                &tex,
                full_src(&src),
                rect(17, 9, W as i32, H as i32),
                &[rect(0, 0, W as i32, H as i32)],
                &[],
                Transform::Normal,
                1.0,
            )
        });
        let mut want = Img::filled(tw, th, SENTINEL);
        want.blend_from(&src, true, (0, 0, W as i32, H as i32), (17, 9), 255, false);
        assert_close(&got, &want, 0, "xrgb copy");
    }

    #[test]
    fn blend_premultiplied_argb() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let bg = gradient(W, H);
        let mut t = target(&bg);
        let src = premul_pattern(W - 40, H - 30);
        let tex = mem_texture(&mut r, &src, Fourcc::Argb8888);
        let (sw, sh) = (src.w as i32, src.h as i32);
        let got = draw(&mut r, &mut t, |f| {
            f.render_texture_from_to(
                &tex,
                full_src(&src),
                rect(25, 11, sw, sh),
                &[rect(0, 0, sw, sh)],
                &[],
                Transform::Normal,
                1.0,
            )
        });
        let mut want = bg.clone();
        want.blend_from(&src, false, (0, 0, sw, sh), (25, 11), 255, true);
        assert_close(&got, &want, 1, "premultiplied blend");
    }

    #[test]
    fn global_alpha_fade_within_2() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let bg = gradient(W, H);
        let argb = premul_pattern(150, 90);
        let xrgb = xrgb_pattern(150, 90);
        let ta = mem_texture(&mut r, &argb, Fourcc::Argb8888);
        let tx = mem_texture(&mut r, &xrgb, Fourcc::Xrgb8888);
        for alpha in [0.25f32, 0.5, 0.75] {
            let ga = (alpha * 255.0).round() as u8;
            let mut t = target(&bg);
            let got = draw(&mut r, &mut t, |f| {
                for (tex, img, x) in [(&ta, &argb, 5), (&tx, &xrgb, 170)] {
                    f.render_texture_from_to(
                        tex,
                        full_src(img),
                        rect(x, 40, 150, 90),
                        &[rect(0, 0, 150, 90)],
                        // Opaque regions are ignored when fading.
                        &[rect(0, 0, 150, 90)],
                        Transform::Normal,
                        alpha,
                    )?;
                }
                Ok(())
            });
            let mut want = bg.clone();
            want.blend_from(&argb, false, (0, 0, 150, 90), (5, 40), ga, true);
            want.blend_from(&xrgb, true, (0, 0, 150, 90), (170, 40), ga, true);
            assert_close(&got, &want, 2, &format!("fade {alpha}"));
        }
    }

    #[test]
    fn damage_clip_leaves_outside_untouched() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut t = target(&Img::filled(W, H, SENTINEL));
        let src = premul_pattern(200, 150);
        let tex = mem_texture(&mut r, &src, Fourcc::Argb8888);
        let dst = (40, 30, 200, 150);
        // dst-relative; on the target they clip to (40,30,20,20) and (140,80,100,100).
        let damage = [
            rect(-10, -10, 30, 30),
            rect(100, 50, 200, 200),
            rect(50, 0, 0, 10),
            rect(-50, -50, 10, 10),
        ];
        // The right half is declared opaque: copied there, blended elsewhere.
        let opaque = [rect(100, 0, 100, 150)];
        let got = draw(&mut r, &mut t, |f| {
            f.render_texture_from_to(
                &tex,
                full_src(&src),
                rect(dst.0, dst.1, dst.2, dst.3),
                &damage,
                &opaque,
                Transform::Normal,
                1.0,
            )
        });
        let mut want = Img::filled(W, H, SENTINEL);
        for d in [(40, 30, 20, 20), (140, 80, 100, 100)] {
            let blend = d.0 < 140;
            want.blend_from(
                &src,
                false,
                (d.0 - 40, d.1 - 30, d.2, d.3),
                (d.0, d.1),
                255,
                blend,
            );
        }
        assert_close(&got, &want, 1, "damage clip");
    }

    #[test]
    fn copy_after_fade_not_scaled() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let bg = gradient(W, H);
        let a = premul_pattern(100, 80);
        let b = xrgb_pattern(100, 80);
        let ta = mem_texture(&mut r, &a, Fourcc::Argb8888);
        let tb = mem_texture(&mut r, &b, Fourcc::Xrgb8888);
        let fade = |f: &mut EtnaFrame<'_, '_>| {
            f.render_texture_from_to(
                &ta,
                full_src(&a),
                rect(10, 10, 100, 80),
                &[rect(0, 0, 100, 80)],
                &[],
                Transform::Normal,
                0.25,
            )
        };
        let copy = |f: &mut EtnaFrame<'_, '_>| {
            f.render_texture_from_to(
                &tb,
                full_src(&b),
                rect(150, 100, 100, 80),
                &[rect(0, 0, 100, 80)],
                &[],
                Transform::Normal,
                1.0,
            )
        };
        let copied = |x, y| inside(x, y, (150, 100, 100, 80));
        let mut want = bg.clone();
        want.blend_from(&b, true, (0, 0, 100, 80), (150, 100), 255, false);

        // In one frame (one submit)...
        let mut t = target(&bg);
        let got = draw(&mut r, &mut t, |f| {
            fade(f)?;
            copy(f)
        });
        assert_close_where(&got, &want, 0, "copy after fade, same submit", copied);
        // ...and across submits.
        let mut t = target(&bg);
        draw(&mut r, &mut t, fade);
        let got = draw(&mut r, &mut t, copy);
        assert_close_where(&got, &want, 0, "copy after fade, next submit", copied);
    }

    #[cfg(feature = "renderer_gl")]
    #[test]
    fn tiled_and_supertiled_sources_match_linear() {
        use smithay::backend::allocator::Modifier;
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (w, h) = (W as i32, H as i32);
        let pattern = etna_util::blocks(W, H, 4, 4);
        for modifier in [Modifier::Vivante_tiled, Modifier::Vivante_super_tiled] {
            let src = etna_util::gles_pattern(modifier, w, h, &etna_util::block_rects(w, h, 4, 4))
                .unwrap_or_else(|e| panic!("{modifier:?} source: {e}"));
            let tex = r.import_dmabuf(&src, None).unwrap();
            let mut t = target(&Img::filled(W, H, SENTINEL));
            let got = draw(&mut r, &mut t, |f| {
                f.render_texture_from_to(
                    &tex,
                    Rectangle::from_size((W as f64, H as f64).into()),
                    rect(0, 0, w, h),
                    &[rect(0, 0, w, h)],
                    &[],
                    Transform::Normal,
                    1.0,
                )
            });
            assert_close(&got, &pattern, 0, &format!("{modifier:?}"));
        }
    }

    #[cfg(feature = "renderer_gl")]
    #[test]
    fn scaled_from_supertiled_detiles_first() {
        use smithay::backend::allocator::Modifier;
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let src = etna_util::gles_pattern(
            Modifier::Vivante_super_tiled,
            200,
            200,
            &etna_util::block_rects(200, 200, 4, 4),
        )
        .unwrap();
        let tex = r.import_dmabuf(&src, None).unwrap();
        let mut t = target(&Img::filled(W, H, SENTINEL));
        let (dx, dy) = (30, 20);
        // Two damage rects: one filter window each.
        let damage = [rect(0, 0, 60, 100), rect(70, 10, 30, 30)];
        let mut got = Img::filled(1, 1, 0);
        // Twice: the second frame de-tiles again into a pooled scratch surface.
        for _ in 0..2 {
            got = draw(&mut r, &mut t, |f| {
                f.render_texture_from_to(
                    &tex,
                    Rectangle::from_size((200.0, 200.0).into()),
                    rect(dx, dy, 100, 100),
                    &damage,
                    &[],
                    Transform::Normal,
                    1.0,
                )
            });
        }
        // Filtered from the de-tiled copy: the hardware model of the same pattern, inside the
        // damage only.
        let f = etna_util::ref_scale_bilinear_hw(
            &etna_util::blocks(200, 200, 4, 4),
            (0.0, 0.0, 200.0, 200.0),
            100,
            100,
        );
        let want = Img::new(W, H, |x, y| {
            let (x, y) = (x as i32, y as i32);
            let in_damage = damage.iter().any(|d| {
                inside(
                    (x - dx) as usize,
                    (y - dy) as usize,
                    (d.loc.x, d.loc.y, d.size.w, d.size.h),
                )
            });
            if x >= dx && y >= dy && in_damage {
                f.get((x - dx) as usize, (y - dy) as usize)
            } else {
                SENTINEL
            }
        });
        assert_close(&got, &want, 3, "scaled super-tiled");
    }

    #[test]
    fn scaled_damage_and_offscreen_leading_edge() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        // 64×64 of 4×4 blocks, scaled 2× onto (-32,-32,128,128): the top-left quarter is off the
        // target, so the first visible pixel samples 16 source pixels in.
        let src = etna_util::blocks(64, 64, 4, 4);
        let tex = mem_texture(&mut r, &src, Fourcc::Argb8888);
        let mut t = target(&Img::filled(W, H, SENTINEL));
        let damage = [rect(32, 32, 50, 40), rect(100, 90, 30, 30)];
        let got = draw(&mut r, &mut t, |f| {
            f.render_texture_from_to(
                &tex,
                full_src(&src),
                rect(-32, -32, 128, 128),
                &damage,
                &[],
                Transform::Normal,
                1.0,
            )
        });
        let f = etna_util::ref_scale_bilinear_hw(&src, (0.0, 0.0, 64.0, 64.0), 128, 128);
        let on = |x: i32, y: i32| {
            damage.iter().any(|d| {
                inside(
                    (x + 32) as usize,
                    (y + 32) as usize,
                    (d.loc.x, d.loc.y, d.size.w, d.size.h),
                )
            })
        };
        let want = Img::new(W, H, |x, y| {
            let (x, y) = (x as i32, y as i32);
            if x < 96 && y < 96 && on(x, y) {
                f.get((x + 32) as usize, (y + 32) as usize)
            } else {
                SENTINEL
            }
        });
        assert_close(&got, &want, 3, "scaled damage + off-target leading edge");
    }

    #[test]
    fn texture_dropped_before_finish() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut t = target(&Img::filled(W, H, SENTINEL));
        let src = premul_pattern(120, 100);
        let dsrc = etna_util::gbm_dmabuf(Fourcc::Argb8888, 120, 100).unwrap();
        etna_util::write_dmabuf(&dsrc, &src);
        let dtex = r.import_dmabuf(&dsrc, None).unwrap();
        let mtex = mem_texture(&mut r, &src, Fourcc::Argb8888);
        let sync = {
            let mut fb = r.bind(&mut t).unwrap();
            let mut f = r
                .render(&mut fb, (W as i32, H as i32).into(), Transform::Normal)
                .unwrap();
            for (tex, x) in [(&dtex, 0), (&mtex, 150)] {
                f.render_texture_from_to(
                    tex,
                    full_src(&src),
                    rect(x, 0, 120, 100),
                    &[rect(0, 0, 120, 100)],
                    &[],
                    Transform::Normal,
                    1.0,
                )
                .unwrap();
            }
            drop(dtex);
            drop(dsrc);
            drop(mtex);
            f.finish().unwrap()
        };
        sync.wait().unwrap();
        r.cleanup_texture_cache().unwrap();
        let got = etna_util::read_dmabuf(&t);
        let mut want = Img::filled(W, H, SENTINEL);
        want.blend_from(&src, false, (0, 0, 120, 100), (0, 0), 255, true);
        want.blend_from(&src, false, (0, 0, 120, 100), (150, 0), 255, true);
        assert_close(&got, &want, 1, "dropped textures");
    }

    #[test]
    fn many_ops_split_submit() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let bg = gradient(W, H);
        let src = premul_pattern(16, 16);
        let tex = mem_texture(&mut r, &src, Fourcc::Argb8888);
        const N: i32 = 4000;
        let op = |f: &mut EtnaFrame<'_, '_>, i: i32| {
            f.render_texture_from_to(
                &tex,
                full_src(&src),
                rect((i * 37) % (W as i32 - 8), (i * 11) % (H as i32 - 8), 16, 16),
                &[rect(0, 0, 16, 16)],
                &[],
                Transform::Normal,
                0.5,
            )
        };
        let mut t = target(&bg);
        let one = draw(&mut r, &mut t, |f| (0..N).try_for_each(|i| op(f, i)));
        let mut t = target(&bg);
        let mut many = Img::filled(1, 1, 0);
        for i in 0..N {
            let size = (W as i32, H as i32);
            let mut fb = r.bind(&mut t).unwrap();
            let mut f = r.render(&mut fb, size.into(), Transform::Normal).unwrap();
            op(&mut f, i).unwrap();
            let sync = f.finish().unwrap();
            if i == N - 1 {
                sync.wait().unwrap();
                drop(fb);
                many = etna_util::read_dmabuf(&t);
            }
        }
        assert_ne!(one, bg, "nothing was drawn");
        assert_close(&one, &many, 0, "split submit vs one op per frame");
    }
}

/// Scaled and sub-pixel texture draws through the one-pass 3-tap filter blit, compared against
/// the hardware sampling model (`ref_scale_bilinear_hw`) within ±3 (±4 with a fade).
#[cfg(feature = "backend_gbm")]
mod filtered {
    use smithay::{
        backend::{
            allocator::{Fourcc, dmabuf::Dmabuf},
            renderer::{
                Bind, Frame, ImportDma, Renderer,
                etna::{EtnaRenderer, EtnaTexture, test_support},
            },
        },
        utils::{Buffer as BufferCoord, Physical, Rectangle, Transform},
    };

    use super::{
        etna_util,
        frame::{SENTINEL, draw, gradient, mem_texture, premul_pattern, rect, target},
        skip,
    };
    use etna_util::{Img, assert_close, assert_close_where, ref_scale_bilinear_hw};

    const TW: usize = 401;
    const TH: usize = 303;

    fn srcf(x: f64, y: f64, w: f64, h: f64) -> Rectangle<f64, BufferCoord> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    /// Opaque gradients with hard-edged 8×8 checks, so both smooth and edge filtering show.
    fn checks(w: usize, h: usize) -> Img {
        Img::new(w, h, |x, y| {
            let chk = if (x / 8 + y / 8) % 2 == 0 { 200 } else { 30 };
            0xff00_0000 | ((x * 255 / w) as u32) << 16 | ((y * 255 / h) as u32) << 8 | chk
        })
    }

    /// One frame drawing `tex`'s `src` onto `dst` with dst-relative `damage`.
    #[allow(clippy::too_many_arguments)]
    fn draw_one(
        r: &mut EtnaRenderer,
        t: &mut Dmabuf,
        tex: &EtnaTexture,
        src: (f64, f64, f64, f64),
        dst: (i32, i32, i32, i32),
        damage: &[Rectangle<i32, Physical>],
        opaque: &[Rectangle<i32, Physical>],
        alpha: f32,
    ) -> Img {
        draw(r, t, |f| {
            f.render_texture_from_to(
                tex,
                srcf(src.0, src.1, src.2, src.3),
                rect(dst.0, dst.1, dst.2, dst.3),
                damage,
                opaque,
                Transform::Normal,
                alpha,
            )
        })
    }

    /// `bg` with the model of `src` scaled to `dst` written over it: copied (`ga == None`) or
    /// blended with global alpha `ga`.
    fn model(
        bg: &Img,
        img: &Img,
        src: (f64, f64, f64, f64),
        dst: (i32, i32, i32, i32),
        ga: Option<u8>,
    ) -> Img {
        let f = ref_scale_bilinear_hw(img, src, dst.2, dst.3);
        let mut want = bg.clone();
        match ga {
            None => want.blend_from(&f, false, (0, 0, dst.2, dst.3), (dst.0, dst.1), 255, false),
            Some(a) => etna_util::ref_over_premul_alpha(&mut want, &f, (dst.0, dst.1), a),
        }
        want
    }

    /// Draw all of `img` (an ARGB memory texture) scaled by `s` at `(7, 5)` over a gradient and
    /// compare with the model.
    fn scaled_full(r: &mut EtnaRenderer, img: &Img, s: f64, what: &str) {
        let tex = mem_texture(r, img, Fourcc::Argb8888);
        let (dw, dh) = (
            (img.w as f64 * s).round() as i32,
            (img.h as f64 * s).round() as i32,
        );
        let dst = (7, 5, dw, dh);
        let src = (0.0, 0.0, img.w as f64, img.h as f64);
        let bg = gradient(TW, TH);
        let mut t = target(&bg);
        let got = draw_one(r, &mut t, &tex, src, dst, &[rect(0, 0, dw, dh)], &[], 1.0);
        let want = model(&bg, img, src, dst, Some(255));
        assert_close(
            &got,
            &want,
            3,
            &format!("{what} ×{s} ({}x{} -> {dw}x{dh})", img.w, img.h),
        );
    }

    #[test]
    fn filter_downscale_045_075_087() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        for s in [0.45, 0.75, 0.87] {
            scaled_full(&mut r, &checks(333, 211), s, "opaque");
            scaled_full(&mut r, &premul_pattern(251, 173), s, "premultiplied");
        }
    }

    #[test]
    fn filter_upscale_2x_3x() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        for s in [2.0, 3.0] {
            scaled_full(&mut r, &checks(61, 43), s, "opaque");
            scaled_full(&mut r, &premul_pattern(57, 41), s, "premultiplied");
        }
    }

    #[test]
    fn filter_extremes_025_and_4x() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        scaled_full(&mut r, &checks(333, 211), 0.25, "opaque");
        scaled_full(&mut r, &premul_pattern(333, 211), 0.25, "premultiplied");
        scaled_full(&mut r, &checks(51, 37), 4.0, "opaque");
        scaled_full(&mut r, &premul_pattern(51, 37), 4.0, "premultiplied");
    }

    // Scale probes beyond 0.25–4× (fix round 1): one test per scale so a hang is attributable.
    // Sizes keep both axes inside the one-pass guard (0.02–16×), so each is a single VR pass.
    #[test]
    fn probe_scale_down_015() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        scaled_full(&mut r, &checks(333, 211), 0.15, "opaque");
        scaled_full(&mut r, &premul_pattern(333, 211), 0.15, "premultiplied");
    }

    #[test]
    fn probe_scale_down_010() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        scaled_full(&mut r, &checks(333, 211), 0.1, "opaque");
        scaled_full(&mut r, &premul_pattern(333, 211), 0.1, "premultiplied");
    }

    #[test]
    fn probe_scale_down_005() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        scaled_full(&mut r, &checks(667, 421), 0.05, "opaque");
        scaled_full(&mut r, &premul_pattern(667, 421), 0.05, "premultiplied");
    }

    #[test]
    fn probe_scale_down_002() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        scaled_full(&mut r, &checks(1000, 600), 0.02, "opaque");
        scaled_full(&mut r, &premul_pattern(1000, 600), 0.02, "premultiplied");
    }

    #[test]
    fn probe_scale_up_8x() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        scaled_full(&mut r, &checks(41, 29), 8.0, "opaque");
        scaled_full(&mut r, &premul_pattern(41, 29), 8.0, "premultiplied");
    }

    #[test]
    fn probe_scale_up_16x() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        scaled_full(&mut r, &checks(21, 15), 16.0, "opaque");
        scaled_full(&mut r, &premul_pattern(21, 15), 16.0, "premultiplied");
    }

    /// Scales beyond the one-pass guard (0.02–16×) run as chained in-range passes through
    /// scratch surfaces: the model is the same chain of `ref_scale_bilinear_hw` passes, within
    /// ±3 per pass.
    #[test]
    fn filter_chained_beyond_guard() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let bg = gradient(TW, TH);
        // (source, final size, the intermediate size the chain must use)
        let cases = [
            (checks(999, 611), (10, 6), (125, 77)),         // 0.01
            (premul_pattern(999, 611), (10, 6), (125, 77)), // 0.01, translucent
            (checks(11, 7), (352, 224), (88, 56)),          // 32x
            (premul_pattern(11, 7), (352, 224), (88, 56)),  // 32x, translucent
            (checks(999, 61), (10, 61), (125, 61)),         // x 0.01, y 1:1
        ];
        for (img, (dw, dh), (iw, ih)) in cases {
            let tex = mem_texture(&mut r, &img, Fourcc::Argb8888);
            let src = (0.0, 0.0, img.w as f64, img.h as f64);
            let dst = (7, 5, dw, dh);
            let mut t = target(&bg);
            let got = draw_one(&mut r, &mut t, &tex, src, dst, &[rect(0, 0, dw, dh)], &[], 1.0);
            let mid = ref_scale_bilinear_hw(&img, src, iw, ih);
            let want = model(&bg, &mid, (0.0, 0.0, iw as f64, ih as f64), dst, Some(255));
            assert_close(
                &got,
                &want,
                // Two hardware passes, each within ±3 of its model pass (measured: ≤4).
                6,
                &format!("{}x{} -> {iw}x{ih} -> {dw}x{dh}", img.w, img.h),
            );
        }
    }

    /// A client-sized destination far above the core's 8192 px (final review I1): a 2×1000
    /// buffer shown at 42×10002, mostly off the target. x needs a chain (21×), y does not
    /// (10×); the intermediate must stay 16×1000, not 16×10002, and the frame must not fail.
    /// A draw that cannot be planned within 8192 px is skipped, leaving the target untouched.
    #[test]
    fn filter_huge_destination_bounded_or_skipped() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let img = checks(2, 1000);
        let tex = mem_texture(&mut r, &img, Fourcc::Argb8888);
        let src = (0.0, 0.0, 2.0, 1000.0);
        let bg = gradient(TW, TH);
        let dst = (5, -4000, 42, 10002);
        let mut t = target(&bg);
        let damage = [rect(0, 0, 42, 10002)];
        let got = draw_one(&mut r, &mut t, &tex, src, dst, &damage, &[], 1.0);
        let mid = ref_scale_bilinear_hw(&img, src, 16, 1000);
        let want = model(&bg, &mid, (0.0, 0.0, 16.0, 1000.0), dst, Some(255));
        // Two passes, ±3 each.
        assert_close(&got, &want, 6, "2x1000 -> 16x1000 -> 42x10002");

        // 1×1 at 42×100000: y would need a 32768-px intermediate; skipped, frame still fine.
        let one = Img::filled(1, 1, 0xff12_3456);
        let tex = mem_texture(&mut r, &one, Fourcc::Argb8888);
        let mut t = target(&bg);
        let dst = (5, -50_000, 42, 100_000);
        let got = draw_one(
            &mut r,
            &mut t,
            &tex,
            (0.0, 0.0, 1.0, 1.0),
            dst,
            &[rect(0, 0, 42, 100_000)],
            &[],
            1.0,
        );
        assert_close(&got, &bg, 0, "unplannable draw skipped");
    }

    #[test]
    fn filter_subpixel_crop_1to1() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let img = checks(151, 97);
        let tex = mem_texture(&mut r, &img, Fourcc::Argb8888);
        let bg = gradient(TW, TH);
        for src in [
            (3.5, 7.25, 100.0, 80.0),
            (3.5, 7.0, 100.0, 80.0),
            (3.0, 7.25, 100.0, 80.0),
        ] {
            let dst = (11, 13, 100, 80);
            let mut t = target(&bg);
            let got = draw_one(&mut r, &mut t, &tex, src, dst, &[rect(0, 0, 100, 80)], &[], 1.0);
            assert_close(
                &got,
                &model(&bg, &img, src, dst, Some(255)),
                3,
                &format!("crop {src:?}"),
            );
        }
    }

    #[test]
    fn filter_windows_seamless() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let img = premul_pattern(333, 211);
        let tex = mem_texture(&mut r, &img, Fourcc::Argb8888);
        let src = (1.5, 2.25, 300.0, 200.0);
        let dst = (10, 10, 180, 120);
        let bg = gradient(TW, TH);
        let mut t = target(&bg);
        let one = draw_one(&mut r, &mut t, &tex, src, dst, &[rect(0, 0, 180, 120)], &[], 1.0);
        let (xs, ys) = ([0, 23, 90, 131, 180], [0, 61, 120]);
        let mut windows = Vec::new();
        for j in 0..2 {
            for i in 0..4 {
                windows.push(rect(xs[i], ys[j], xs[i + 1] - xs[i], ys[j + 1] - ys[j]));
            }
        }
        assert_eq!(windows.len(), 8);
        let mut t = target(&bg);
        let eight = draw_one(&mut r, &mut t, &tex, src, dst, &windows, &[], 1.0);
        assert_close(&eight, &one, 0, "8 windows vs 1");
        assert_close(
            &one,
            &model(&bg, &img, src, dst, Some(255)),
            3,
            "1 window vs model",
        );
    }

    #[test]
    fn filter_texture_edge_clamps() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        // Distinct border rows and columns, so a wrong clamp (or a read past the edge) shows.
        let (w, h) = (41usize, 29usize);
        let img = Img::new(w, h, |x, y| match (x, y) {
            (_, 0) => 0xffff_0000,
            (_, y) if y == h - 1 => 0xff00_ff00,
            (0, _) => 0xff00_00ff,
            (x, _) if x == w - 1 => 0xffff_ffff,
            _ => checks(w, h).get(x, y),
        });
        let tex = mem_texture(&mut r, &img, Fourcc::Argb8888);
        let src = (0.0, 0.0, w as f64, h as f64);
        let bg = gradient(TW, TH);
        for (dw, dh) in [(103, 73), (29, 20)] {
            let dst = (20, 20, dw, dh);
            let mut t = target(&bg);
            let got = draw_one(&mut r, &mut t, &tex, src, dst, &[rect(0, 0, dw, dh)], &[], 1.0);
            let want = model(&bg, &img, src, dst, Some(255));
            let border = |x: usize, y: usize| {
                let (x, y) = (x as i32 - 20, y as i32 - 20);
                (x == 0 || y == 0 || x == dw - 1 || y == dh - 1)
                    && (0..dw).contains(&x)
                    && (0..dh).contains(&y)
            };
            assert_close_where(&got, &want, 3, &format!("edge rows/cols {dw}x{dh}"), border);
            assert_close(&got, &want, 3, &format!("full-texture {dw}x{dh}"));
        }
    }

    #[test]
    fn filter_fade_blend_matches_model() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let img = premul_pattern(301, 201);
        let tex = mem_texture(&mut r, &img, Fourcc::Argb8888);
        let src = (1.5, 2.25, 300.0, 200.0);
        let dst = (9, 6, 135, 90);
        let bg = gradient(TW, TH);
        let mut t = target(&bg);
        // Opaque regions are ignored when fading.
        let got = draw_one(
            &mut r,
            &mut t,
            &tex,
            src,
            dst,
            &[rect(0, 0, 135, 90)],
            &[rect(0, 0, 135, 90)],
            0.6,
        );
        assert_close(
            &got,
            &model(&bg, &img, src, dst, Some(153)),
            4,
            "fade 0.6 at 0.45",
        );
    }

    #[test]
    fn filter_xrgb_opaque() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        // X = 0x00 everywhere: only the format makes it opaque.
        let img = Img::new(201, 151, |x, y| {
            ((x * 3) as u32 % 256) << 16 | ((y * 5) as u32 % 256) << 8 | ((x ^ y) as u32 % 256)
        });
        let tex = mem_texture(&mut r, &img, Fourcc::Xrgb8888);
        let src = (0.0, 0.0, 201.0, 151.0);
        let dst = (4, 3, 151, 113);
        let bg = Img::filled(TW, TH, SENTINEL);
        let mut t = target(&bg);
        let got = draw_one(&mut r, &mut t, &tex, src, dst, &[rect(0, 0, 151, 113)], &[], 1.0);
        let want = model(&bg, &etna_util::opaque(&img), src, dst, None);
        assert_close(&got, &want, 3, "xrgb 0.75");
        for y in 3..3 + 113 {
            for x in 4..4 + 151 {
                assert_eq!(got.get(x, y) >> 24, 0xff, "alpha at ({x},{y})");
            }
        }
    }

    #[cfg(feature = "renderer_gl")]
    mod tiled {
        use smithay::backend::allocator::Modifier;

        use super::*;

        fn gles(modifier: Modifier, w: i32, h: i32, nx: i32, ny: i32) -> Dmabuf {
            etna_util::gles_pattern(modifier, w, h, &etna_util::block_rects(w, h, nx, ny))
                .unwrap_or_else(|e| panic!("{modifier:?} source: {e}"))
        }

        #[test]
        fn scaled_supertiled_follows_content() {
            let Some(mut r) = etna_util::renderer() else {
                return skip();
            };
            let (w, h) = (200, 150);
            let mut buf = gles(Modifier::Vivante_super_tiled, w, h, 4, 4);
            let src = (0.5, 0.25, 190.0, 140.0);
            let dst = (6, 4, 133, 98);
            let bg = Img::filled(TW, TH, SENTINEL);
            let mut t = target(&bg);
            let tex = r.import_dmabuf(&buf, None).unwrap();
            let got = draw_one(&mut r, &mut t, &tex, src, dst, &[rect(0, 0, 133, 98)], &[], 1.0);
            let a = etna_util::blocks(w as usize, h as usize, 4, 4);
            assert_close(
                &got,
                &model(&bg, &a, src, dst, Some(255)),
                3,
                "frame 1: pattern A",
            );

            // The client redraws into the same buffer; the import is cached.
            etna_util::gles_fill(&mut buf, &etna_util::block_rects(w, h, 5, 3)).unwrap();
            let tex = r.import_dmabuf(&buf, None).unwrap();
            let got = draw_one(&mut r, &mut t, &tex, src, dst, &[rect(0, 0, 133, 98)], &[], 1.0);
            let b = etna_util::blocks(w as usize, h as usize, 5, 3);
            assert_close(
                &got,
                &model(&bg, &b, src, dst, Some(255)),
                3,
                "frame 2: pattern B",
            );
        }

        #[test]
        fn scaled_tiled_matches_linear() {
            let Some(mut r) = etna_util::renderer() else {
                return skip();
            };
            let (w, h) = (333, 211);
            let img = etna_util::blocks(w as usize, h as usize, 7, 5);
            let linear = etna_util::gbm_dmabuf(Fourcc::Argb8888, w as u32, h as u32).unwrap();
            etna_util::write_dmabuf(&linear, &img);
            let lin_tex = r.import_dmabuf(&linear, None).unwrap();
            let bg = gradient(TW, TH);
            // All of it at 0.6, and an inner sub-pixel rect at 0.6 (de-tiled region only).
            let cases = [
                ((0.0, 0.0, 333.0, 211.0), (3, 4, 200, 127)),
                ((40.5, 21.25, 200.0, 150.0), (3, 4, 120, 90)),
            ];
            for (src, dst) in cases {
                let full = [rect(0, 0, dst.2, dst.3)];
                let mut t = target(&bg);
                let want = draw_one(&mut r, &mut t, &lin_tex, src, dst, &full, &[], 1.0);
                assert_close(
                    &want,
                    &model(&bg, &img, src, dst, Some(255)),
                    3,
                    &format!("linear {src:?} vs model"),
                );
                for modifier in [Modifier::Vivante_tiled, Modifier::Vivante_super_tiled] {
                    let buf = gles(modifier, w, h, 7, 5);
                    let tex = r.import_dmabuf(&buf, None).unwrap();
                    let mut t = target(&bg);
                    let got = draw_one(&mut r, &mut t, &tex, src, dst, &full, &[], 1.0);
                    assert_close(&got, &want, 0, &format!("{modifier:?} {src:?} vs linear"));
                }
            }
        }

        #[test]
        fn scratch_not_reused_before_fence() {
            let Some(mut r) = etna_util::renderer() else {
                return skip();
            };
            let (w, h) = (200, 150);
            let a_buf = gles(Modifier::Vivante_super_tiled, w, h, 4, 4);
            let b_buf = gles(Modifier::Vivante_super_tiled, w, h, 5, 3);
            let a = etna_util::blocks(w as usize, h as usize, 4, 4);
            let b = etna_util::blocks(w as usize, h as usize, 5, 3);
            let ta = r.import_dmabuf(&a_buf, None).unwrap();
            let tb = r.import_dmabuf(&b_buf, None).unwrap();
            let src = (0.5, 0.25, 190.0, 140.0);
            let dst = (6, 4, 133, 98);
            let bg = Img::filled(TW, TH, SENTINEL);
            let mut targets = [target(&bg), target(&bg), target(&bg)];
            // Three frames back to back, no waiting in between: A, B, A.
            let mut syncs = Vec::new();
            for (t, tex) in targets.iter_mut().zip([&ta, &tb, &ta]) {
                let mut fb = r.bind(t).unwrap();
                let mut f = r
                    .render(&mut fb, (TW as i32, TH as i32).into(), Transform::Normal)
                    .unwrap();
                f.render_texture_from_to(
                    tex,
                    srcf(src.0, src.1, src.2, src.3),
                    rect(dst.0, dst.1, dst.2, dst.3),
                    &[rect(0, 0, dst.2, dst.3)],
                    &[],
                    Transform::Normal,
                    1.0,
                )
                .unwrap();
                syncs.push(f.finish().unwrap());
            }
            assert!(test_support::scratch_len(&r) >= 1);
            for s in syncs {
                s.wait().unwrap();
            }
            for (i, (t, img)) in targets.iter().zip([&a, &b, &a]).enumerate() {
                let got = etna_util::read_dmabuf(t);
                assert_close(
                    &got,
                    &model(&bg, img, src, dst, Some(255)),
                    3,
                    &format!("frame {i}"),
                );
            }
        }

        #[test]
        fn scratch_pool_bounded() {
            let Some(mut r) = etna_util::renderer() else {
                return skip();
            };
            let big = (
                etna_util::blocks(200, 150, 4, 4),
                gles(Modifier::Vivante_super_tiled, 200, 150, 4, 4),
            );
            let small = (
                etna_util::blocks(96, 80, 3, 2),
                gles(Modifier::Vivante_super_tiled, 96, 80, 3, 2),
            );
            let texs = [
                r.import_dmabuf(&big.1, None).unwrap(),
                r.import_dmabuf(&small.1, None).unwrap(),
            ];
            let imgs = [&big.0, &small.0];
            // Six draws per frame into a 3×2 grid of cells: (texture, src, dst size).
            let draws: [(usize, (f64, f64, f64, f64), (i32, i32)); 6] = [
                (0, (0.0, 0.0, 200.0, 150.0), (120, 90)),
                (0, (10.5, 5.25, 150.0, 100.0), (100, 70)),
                (1, (0.0, 0.0, 96.0, 80.0), (60, 50)),
                (1, (2.5, 3.5, 80.0, 60.0), (120, 90)),
                (0, (50.0, 40.0, 100.0, 80.0), (110, 88)),
                (1, (0.25, 0.75, 95.0, 79.0), (41, 33)),
            ];
            let cell = |i: usize| ((i % 3) as i32 * 130 + 3, (i / 3) as i32 * 140 + 3);
            let bg = Img::filled(TW, TH, SENTINEL);
            let mut t = target(&bg);
            let mut last = None;
            for _ in 0..300 {
                let mut fb = r.bind(&mut t).unwrap();
                let mut f = r
                    .render(&mut fb, (TW as i32, TH as i32).into(), Transform::Normal)
                    .unwrap();
                for (i, &(k, src, (dw, dh))) in draws.iter().enumerate() {
                    let (x, y) = cell(i);
                    f.render_texture_from_to(
                        &texs[k],
                        srcf(src.0, src.1, src.2, src.3),
                        rect(x, y, dw, dh),
                        &[rect(0, 0, dw, dh)],
                        &[],
                        Transform::Normal,
                        1.0,
                    )
                    .unwrap();
                }
                last = Some(f.finish().unwrap());
                drop(fb);
                let n = test_support::scratch_len(&r);
                assert!(n <= 8, "scratch pool holds {n} surfaces");
            }
            last.unwrap().wait().unwrap();
            let got = etna_util::read_dmabuf(&t);
            let mut want = bg.clone();
            for (i, &(k, src, (dw, dh))) in draws.iter().enumerate() {
                let (x, y) = cell(i);
                want = model(&want, imgs[k], src, (x, y, dw, dh), Some(255));
            }
            assert_close(&got, &want, 3, "300 frames, last one");
        }
    }
}

/// Offscreen buffers, memory export and 1:1 blits (screen capture).
mod capture {
    use smithay::{
        backend::{
            allocator::Fourcc,
            renderer::{
                Bind, Blit, Color32F, ExportMem, Frame, ImportMem, Offscreen, Renderer, Texture,
                TextureFilter, TextureMapping,
                etna::{EtnaBuffer, EtnaError, EtnaRenderer},
            },
        },
        utils::{Buffer as BufferCoord, Physical, Rectangle, Transform},
    };

    use super::{etna_util, skip};
    use etna_util::{Img, assert_close};

    fn prect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Physical> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    fn brect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, BufferCoord> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    fn color(argb: u32) -> Color32F {
        let ch = |s: u32| ((argb >> s) & 255) as f32 / 255.0;
        Color32F::new(ch(16), ch(8), ch(0), ch(24))
    }

    fn pixels(bytes: &[u8], w: usize, h: usize) -> Img {
        assert_eq!(bytes.len(), w * h * 4, "mapping is tight");
        let px = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Img { w, h, px }
    }

    /// An opaque image whose every pixel is distinct.
    fn unique(w: usize, h: usize) -> Img {
        Img::new(w, h, |x, y| 0xff00_0000 | (x as u32) << 12 | y as u32)
    }

    /// An offscreen ARGB buffer holding `img`, drawn by the GPU (not yet waited for).
    fn offscreen_with(r: &mut EtnaRenderer, img: &Img) -> EtnaBuffer {
        let mut buf: EtnaBuffer =
            Offscreen::<EtnaBuffer>::create_buffer(r, Fourcc::Argb8888, (img.w as i32, img.h as i32).into())
                .unwrap();
        let tex = r
            .import_memory(
                &img.bytes(),
                Fourcc::Argb8888,
                (img.w as i32, img.h as i32).into(),
                false,
            )
            .unwrap();
        let (w, h) = (img.w as i32, img.h as i32);
        {
            let mut fb = r.bind(&mut buf).unwrap();
            let mut f = r.render(&mut fb, (w, h).into(), Transform::Normal).unwrap();
            f.render_texture_from_to(
                &tex,
                Rectangle::from_size((w as f64, h as f64).into()),
                prect(0, 0, w, h),
                &[prect(0, 0, w, h)],
                &[prect(0, 0, w, h)],
                Transform::Normal,
                1.0,
            )
            .unwrap();
            let _not_waited = f.finish().unwrap();
        }
        buf
    }

    #[test]
    fn offscreen_clear_then_copy_framebuffer() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (w, h) = (97, 61);
        let mut buf: EtnaBuffer =
            Offscreen::<EtnaBuffer>::create_buffer(&mut r, Fourcc::Argb8888, (w, h).into()).unwrap();
        assert_eq!(
            (buf.width(), buf.height(), buf.format()),
            (97, 61, Some(Fourcc::Argb8888))
        );
        let rects = [
            (0, 0, 97, 61, 0xff10_2030u32),
            (5, 7, 40, 30, 0xff33_6699),
            (30, 20, 67, 41, 0x8040_2010),
        ];
        let fb = {
            let mut fb = r.bind(&mut buf).unwrap();
            let mut f = r.render(&mut fb, (w, h).into(), Transform::Normal).unwrap();
            for &(x, y, rw, rh, c) in &rects {
                f.clear(color(c), &[prect(x, y, rw, rh)]).unwrap();
            }
            // Not waited for: copy_framebuffer must wait for the GPU itself.
            let _not_waited = f.finish().unwrap();
            fb
        };
        let mapping = r
            .copy_framebuffer(&fb, brect(0, 0, w, h), Fourcc::Argb8888)
            .unwrap();
        assert!(!mapping.flipped());
        assert_eq!(
            (
                mapping.width(),
                mapping.height(),
                TextureMapping::format(&mapping)
            ),
            (97, 61, Fourcc::Argb8888)
        );
        let got = pixels(r.map_texture(&mapping).unwrap(), w as usize, h as usize);
        let want = Img::new(w as usize, h as usize, |x, y| {
            let (x, y) = (x as i32, y as i32);
            rects
                .iter()
                .rev()
                .find(|&&(rx, ry, rw, rh, _)| x >= rx && y >= ry && x < rx + rw && y < ry + rh)
                .unwrap()
                .4
        });
        assert_close(&got, &want, 0, "offscreen clear");
        assert!(matches!(
            r.copy_framebuffer(&fb, brect(0, 0, w, h), Fourcc::Xrgb8888),
            Err(EtnaError::UnsupportedFormat(Fourcc::Xrgb8888))
        ));
        assert!(matches!(
            Offscreen::<EtnaBuffer>::create_buffer(&mut r, Fourcc::Nv12, (16, 16).into()),
            Err(EtnaError::UnsupportedFormat(Fourcc::Nv12))
        ));
    }

    #[test]
    fn copy_framebuffer_region_is_tight() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let img = unique(97, 61);
        let mut buf = offscreen_with(&mut r, &img);
        let fb = r.bind(&mut buf).unwrap();
        let (x0, y0, w, h) = (10, 5, 20, 7);
        let mapping = r
            .copy_framebuffer(&fb, brect(x0, y0, w, h), Fourcc::Argb8888)
            .unwrap();
        assert_eq!((mapping.width(), mapping.height()), (20, 7));
        let bytes = r.map_texture(&mapping).unwrap();
        assert_eq!(bytes.len(), 20 * 7 * 4);
        let got = pixels(bytes, w as usize, h as usize);
        let want = Img::new(w as usize, h as usize, |x, y| {
            img.get(x + x0 as usize, y + y0 as usize)
        });
        assert_close(&got, &want, 0, "region");
        // A region outside the framebuffer is an error, not a partial read.
        assert!(
            r.copy_framebuffer(&fb, brect(90, 0, 20, 7), Fourcc::Argb8888)
                .is_err()
        );
        assert!(
            r.copy_framebuffer(&fb, brect(-1, 0, 20, 7), Fourcc::Argb8888)
                .is_err()
        );

        // copy_texture reads LINEAR textures the same way.
        let tex = r
            .import_memory(&img.bytes(), Fourcc::Argb8888, (97, 61).into(), false)
            .unwrap();
        assert!(r.can_read_texture(&tex).unwrap());
        let mapping = r
            .copy_texture(&tex, brect(x0, y0, w, h), Fourcc::Argb8888)
            .unwrap();
        assert_close(
            &pixels(r.map_texture(&mapping).unwrap(), 20, 7),
            &want,
            0,
            "copy_texture",
        );
        assert!(matches!(
            r.copy_texture(&tex, brect(x0, y0, w, h), Fourcc::Xrgb8888),
            Err(EtnaError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn scaled_blit_is_rejected() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut a = offscreen_with(&mut r, &unique(64, 64));
        let mut b = offscreen_with(&mut r, &unique(64, 64));
        let fa = r.bind(&mut a).unwrap();
        let mut fb = r.bind(&mut b).unwrap();
        assert!(matches!(
            r.blit(
                &fa,
                &mut fb,
                prect(0, 0, 10, 10),
                prect(0, 0, 20, 20),
                TextureFilter::Linear
            ),
            Err(EtnaError::Unsupported("scaled blit"))
        ));
    }

    /// XRGB sources with X bytes 0x00 and mixed junk.
    fn xrgb_sources(w: usize, h: usize) -> [(&'static str, Img); 2] {
        let rgb = |x: usize, y: usize| {
            (((x * 3) as u32 % 256) << 16) | (((y * 5) as u32 % 256) << 8) | ((x ^ y) as u32 % 256)
        };
        [
            ("x=0x00", Img::new(w, h, rgb)),
            (
                "x=mixed",
                Img::new(w, h, move |x, y| {
                    [0x00u32, 0x01, 0x7f, 0x80, 0xfe, 0xff][(x + y) % 6] << 24 | rgb(x, y)
                }),
            ),
        ]
    }

    /// `src` copied into `dst` at `(dx, dy)` with alpha forced to 0xff.
    fn opaque_copy(dst: &mut Img, src: &Img, (sx, sy, w, h): (i32, i32, i32, i32), (dx, dy): (i32, i32)) {
        dst.blend_from(src, true, (sx, sy, w, h), (dx, dy), 255, false);
    }

    #[cfg(feature = "backend_gbm")]
    #[test]
    fn blit_xrgb_into_argb_is_opaque() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        const SENTINEL: u32 = 0x5a3c_1e0f;
        let (w, h) = (150usize, 90usize);
        for (what, img) in xrgb_sources(w, h) {
            let mut a = etna_util::gbm_dmabuf(Fourcc::Xrgb8888, w as u32, h as u32).unwrap();
            etna_util::write_dmabuf(&a, &img);
            let mut b = etna_util::gbm_dmabuf(Fourcc::Argb8888, w as u32, h as u32).unwrap();
            etna_util::write_dmabuf(&b, &Img::filled(w, h, SENTINEL));
            let (src, dst) = ((3, 4, 120, 70), (20, 10, 120, 70));
            let sync = {
                let fa = r.bind(&mut a).unwrap();
                let mut fb = r.bind(&mut b).unwrap();
                r.blit(
                    &fa,
                    &mut fb,
                    prect(src.0, src.1, src.2, src.3),
                    prect(dst.0, dst.1, dst.2, dst.3),
                    TextureFilter::Linear,
                )
                .unwrap()
            };
            sync.wait().unwrap();
            let mut want = Img::filled(w, h, SENTINEL);
            opaque_copy(&mut want, &img, src, (dst.0, dst.1));
            assert_close(
                &etna_util::read_dmabuf(&b),
                &want,
                0,
                &format!("xrgb->argb blit {what}"),
            );
        }
    }

    #[test]
    fn frame_copy_xrgb_into_argb_is_opaque() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (w, h) = (150i32, 90i32);
        for (what, img) in xrgb_sources(w as usize, h as usize) {
            let tex = r
                .import_memory(&img.bytes(), Fourcc::Xrgb8888, (w, h).into(), false)
                .unwrap();
            // Both draw plans: no opaque region, and the whole texture declared opaque.
            for opaque in [&[][..], &[prect(0, 0, w, h)][..]] {
                let mut buf: EtnaBuffer =
                    Offscreen::<EtnaBuffer>::create_buffer(&mut r, Fourcc::Argb8888, (w, h).into()).unwrap();
                let fb = {
                    let mut fb = r.bind(&mut buf).unwrap();
                    let mut f = r.render(&mut fb, (w, h).into(), Transform::Normal).unwrap();
                    f.clear(color(0x0000_0000), &[prect(0, 0, w, h)]).unwrap();
                    f.render_texture_from_to(
                        &tex,
                        Rectangle::from_size((w as f64, h as f64).into()),
                        prect(0, 0, w, h),
                        &[prect(0, 0, w, h)],
                        opaque,
                        Transform::Normal,
                        1.0,
                    )
                    .unwrap();
                    let _not_waited = f.finish().unwrap();
                    fb
                };
                let m = r
                    .copy_framebuffer(&fb, brect(0, 0, w, h), Fourcc::Argb8888)
                    .unwrap();
                let got = pixels(r.map_texture(&m).unwrap(), w as usize, h as usize);
                let mut want = Img::filled(w as usize, h as usize, 0);
                opaque_copy(&mut want, &img, (0, 0, w, h), (0, 0));
                assert_close(
                    &got,
                    &want,
                    0,
                    &format!("xrgb->argb frame {what}, opaque {}", opaque.len()),
                );
            }
        }
    }

    #[cfg(feature = "backend_gbm")]
    #[test]
    fn blit_between_dmabufs_1to1() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        const SENTINEL: u32 = 0x5a3c_1e0f;
        let (w, h) = (211usize, 133usize);
        let img = unique(w, h);
        let mut a = etna_util::gbm_dmabuf(Fourcc::Argb8888, w as u32, h as u32).unwrap();
        etna_util::write_dmabuf(&a, &img);
        let mut b = etna_util::gbm_dmabuf(Fourcc::Argb8888, w as u32, h as u32).unwrap();
        etna_util::write_dmabuf(&b, &Img::filled(w, h, SENTINEL));
        let (src, dst) = ((5, 7, 100, 60), (40, 30, 100, 60));
        let (sync, mapping) = {
            let fa = r.bind(&mut a).unwrap();
            let mut fb = r.bind(&mut b).unwrap();
            let sync = r
                .blit(
                    &fa,
                    &mut fb,
                    prect(src.0, src.1, src.2, src.3),
                    prect(dst.0, dst.1, dst.2, dst.3),
                    TextureFilter::Nearest,
                )
                .unwrap();
            // Not waited for: the readback waits for the blit itself.
            let mapping = r
                .copy_framebuffer(&fb, brect(0, 0, w as i32, h as i32), Fourcc::Argb8888)
                .unwrap();
            (sync, mapping)
        };
        let mut want = Img::filled(w, h, SENTINEL);
        want.blend_from(&img, false, src, (dst.0, dst.1), 255, false);
        let mapped = pixels(r.map_texture(&mapping).unwrap(), w, h);
        assert_close(&mapped, &want, 0, "blit via copy_framebuffer");
        sync.wait().unwrap();
        assert_close(&etna_util::read_dmabuf(&b), &want, 0, "blit via dmabuf");
        assert_close(&etna_util::read_dmabuf(&a), &img, 0, "blit source untouched");
    }
}

/// Upload `img` into a new BO sized for it.
fn bo_with(dev: &Device, img: &Img) -> std::sync::Arc<Bo> {
    let bytes = img.bytes();
    let bo = Bo::new(dev, bytes.len() as u32).unwrap();
    bo.cpu_prep(PREP_WRITE).unwrap();
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), bo.map(), bytes.len()) };
    bo.cpu_fini();
    std::sync::Arc::new(bo)
}

/// Read a `w`×`h` LINEAR ARGB8888 BO back.
fn read_bo(bo: &Bo, w: usize, h: usize) -> Img {
    bo.cpu_prep(PREP_READ).unwrap();
    let px = unsafe { std::slice::from_raw_parts(bo.map() as *const u32, w * h) }.to_vec();
    bo.cpu_fini();
    Img { w, h, px }
}

/// A VR filter op, a blit and another filter op in one submit: the VR ops' stall barrier keeps
/// the next op's state loads from racing the VR (review I1). Filtered parts match the hardware
/// sampling model, the blit premultiplied OVER, all within ±3.
#[test]
fn filter_blit_filter_in_one_submit() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let mut dev = etna_util::device().unwrap();
    let bg = 0xff20_2020;
    let (dw, dh) = (96usize, 64usize);
    // Opaque gradients with hard-edged 8×8 checks, so both smooth and edge filtering show.
    let a = Img::new(64, 48, |x, y| {
        let chk = if (x / 8 + y / 8) % 2 == 0 { 200 } else { 30 };
        0xff00_0000 | ((x * 4) as u32) << 16 | ((y * 5) as u32) << 8 | chk
    });
    // Premultiplied, translucent.
    let b = Img::new(24, 24, |x, y| {
        let al = 64 + ((x * 8 + y * 3) % 192) as u32;
        al << 24 | (al * x as u32 / 24) << 16 | (al * y as u32 / 24) << 8 | (al / 2)
    });
    let (a_bo, b_bo) = (bo_with(&dev, &a), bo_with(&dev, &b));
    let d_bo = bo_with(&dev, &Img::filled(dw, dh, bg));

    let mut cmd = CmdBuf::default();
    let d = test_support::linear_argb(&mut cmd, &d_bo, dw as u32, dh as u32);
    let sa = test_support::linear_argb(&mut cmd, &a_bo, 64, 48);
    let sb = test_support::linear_argb(&mut cmd, &b_bo, 24, 24);
    // 0.75: 64×48 -> 48×36 at (4, 4), drawn as two windows.
    let r1 = (4, 4, 48, 36);
    test_support::filter(
        &mut cmd,
        &d,
        &sa,
        None,
        (0.0, 0.0, 64.0, 48.0),
        r1,
        &[(4, 4, 48, 20), (4, 24, 48, 16)],
    );
    // Blended over the right part of it and beyond.
    test_support::blit(&mut cmd, &d, &sb, Some(200), (0, 0, 24, 24), (30, 20, 24, 24));
    // 2×: 16×12 from (8, 8) -> 32×24 at (58, 8).
    let r2 = (58, 8, 32, 24);
    test_support::filter(&mut cmd, &d, &sa, None, (8.0, 8.0, 16.0, 12.0), r2, &[r2]);
    assert!(cmd.len() <= test_support::MAX_SUBMIT_WORDS);
    dev.submit(&cmd).unwrap().wait().unwrap();
    let got = read_bo(&d_bo, dw, dh);

    let mut want = Img::filled(dw, dh, bg);
    let f1 = etna_util::ref_scale_bilinear_hw(&a, (0.0, 0.0, 64.0, 48.0), 48, 36);
    want.blend_from(&f1, false, (0, 0, 48, 36), (4, 4), 255, false);
    etna_util::ref_over_premul_alpha(&mut want, &b, (30, 20), 200);
    let f2 = etna_util::ref_scale_bilinear_hw(&a, (8.0, 8.0, 16.0, 12.0), 32, 24);
    want.blend_from(&f2, false, (0, 0, 32, 24), (58, 8), 255, false);
    etna_util::assert_close(&got, &want, 3, "filter -> blit -> filter");
}

// --- transformed 1:1 blits ------------------------------------------------------------------

const ALL_TRANSFORMS: [Transform; 8] = [
    Transform::Normal,
    Transform::_90,
    Transform::_180,
    Transform::_270,
    Transform::Flipped,
    Transform::Flipped90,
    Transform::Flipped180,
    Transform::Flipped270,
];

/// Alpha 0: never a colour of `etna_util::unique`, which is opaque.
const T_SENTINEL: u32 = 0x0012_3456;
/// Margin around the transformed image in the target, to catch writes outside its rect.
const T_MARGIN: i32 = 5;
const T_SRC: (i32, i32) = (37, 23);
/// Three disjoint damage rects of the 37×23 source.
const T_DAMAGE: [(i32, i32, i32, i32); 3] = [(0, 0, 10, 7), (12, 9, 20, 10), (33, 18, 4, 5)];

/// Size of the target for a `t`-transformed `T_SRC`: the transformed size plus the margins.
fn t_target(t: Transform) -> (usize, usize) {
    let (_, _, w, h) = etna_util::transform_rect(t, (0, 0, T_SRC.0, T_SRC.1), T_SRC);
    ((w + 2 * T_MARGIN) as usize, (h + 2 * T_MARGIN) as usize)
}

/// Blit source rects `rects` of a `T_SRC` source `src` into `dst` with `t`, the whole
/// transformed source placed at the margin.
fn emit_transformed(
    cmd: &mut CmdBuf,
    dst: &test_support::TestSurf,
    src: &test_support::TestSurf,
    global_alpha: Option<u8>,
    t: Transform,
    rects: &[(i32, i32, i32, i32)],
) {
    let pairs: Vec<_> = rects
        .iter()
        .map(|&r| {
            let (x, y, w, h) = etna_util::transform_rect(t, r, T_SRC);
            (r, (x + T_MARGIN, y + T_MARGIN, w, h))
        })
        .collect();
    test_support::blit_transformed(cmd, dst, src, global_alpha, t, &pairs);
}

/// `bg` with the parts of `ref_transform(src, t)` that `rects` (source rects) map to copied in
/// at the margin.
fn t_expected(bg: &Img, src: &Img, t: Transform, rects: &[(i32, i32, i32, i32)]) -> Img {
    let full = etna_util::ref_transform(src, t);
    let mut want = bg.clone();
    for &r in rects {
        let (x, y, w, h) = etna_util::transform_rect(t, r, T_SRC);
        want.blend_from(
            &full,
            false,
            (x, y, w, h),
            (x + T_MARGIN, y + T_MARGIN),
            255,
            false,
        );
    }
    want
}

/// The source rects whose `t`-transformed rects are 8 adjacent columns (or rows) of the
/// transformed `T_SRC`, checked against the CPU model's map.
fn t_strips(t: Transform, columns: bool) -> Vec<(i32, i32, i32, i32)> {
    let (_, _, dw, dh) = etna_util::transform_rect(t, (0, 0, T_SRC.0, T_SRC.1), T_SRC);
    let n = if columns { dw } else { dh };
    (0..8)
        .map(|i| {
            let (a, b) = (i * n / 8, (i + 1) * n / 8);
            let d = if columns {
                (a, 0, b - a, dh)
            } else {
                (0, a, dw, b - a)
            };
            let s = etna_util::transform_rect(etna_util::rect_inverse(t), d, (dw, dh));
            assert_eq!(etna_util::transform_rect(t, s, T_SRC), d, "{t:?}");
            s
        })
        .collect()
}

/// One submit of `rects` of `src` blitted with `t` onto a fresh copy of `bg`; the result.
fn t_run(
    dev: &mut Device,
    src: impl Fn(&mut CmdBuf) -> test_support::TestSurf,
    bg: &Img,
    global_alpha: Option<u8>,
    t: Transform,
    rects: &[(i32, i32, i32, i32)],
) -> Img {
    let d_bo = bo_with(dev, bg);
    let mut cmd = CmdBuf::default();
    let d = test_support::linear_argb(&mut cmd, &d_bo, bg.w as u32, bg.h as u32);
    let s = src(&mut cmd);
    emit_transformed(&mut cmd, &d, &s, global_alpha, t, rects);
    dev.submit(&cmd).unwrap().wait().unwrap();
    read_bo(&d_bo, bg.w, bg.h)
}

/// All 8 transforms of a unique-colour-per-pixel LINEAR source: the whole rect, then three
/// disjoint damage pairs, each bit-exact to the CPU model (`transform_rect_in` per pixel).
#[test]
fn transformed_blit_all_8_linear() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let mut dev = etna_util::device().unwrap();
    let img = etna_util::unique(T_SRC.0 as usize, T_SRC.1 as usize);
    let s_bo = bo_with(&dev, &img);
    let src = |c: &mut CmdBuf| test_support::linear_argb(c, &s_bo, T_SRC.0 as u32, T_SRC.1 as u32);
    for t in ALL_TRANSFORMS {
        let (tw, th) = t_target(t);
        let bg = Img::filled(tw, th, T_SENTINEL);
        let whole = [(0, 0, T_SRC.0, T_SRC.1)];
        // And 8 adjacent strips of the target, 8 pairs in one op.
        let strips = t_strips(t, true);
        for (what, rects) in [
            ("whole", &whole[..]),
            ("damage", &T_DAMAGE[..]),
            ("8 strips", &strips[..]),
        ] {
            let got = t_run(&mut dev, src, &bg, None, t, rects);
            let want = t_expected(&bg, &img, t, rects);
            etna_util::assert_close(&got, &want, 0, &format!("{t:?} {what}"));
        }
    }
}

/// The same image as TILED and SUPER_TILED (drawn by GLES), all 8 transforms, whole and
/// damage: bit-exact to the LINEAR result.
#[cfg(all(feature = "backend_gbm", feature = "renderer_gl"))]
#[test]
fn transformed_blit_tiled_sources() {
    use smithay::backend::{allocator::Modifier, renderer::ImportDma};
    let Some(mut r) = etna_util::renderer() else {
        return skip();
    };
    let img = etna_util::unique(T_SRC.0 as usize, T_SRC.1 as usize);
    let px_rects: Vec<_> = (0..img.h)
        .flat_map(|y| (0..img.w).map(move |x| (x, y)))
        .map(|(x, y)| (x as i32, y as i32, 1, 1, img.get(x, y)))
        .collect();
    let mut texs = Vec::new();
    let mut bufs = Vec::new();
    for modifier in [Modifier::Vivante_tiled, Modifier::Vivante_super_tiled] {
        let buf = etna_util::gles_pattern(modifier, T_SRC.0, T_SRC.1, &px_rects)
            .unwrap_or_else(|e| panic!("{modifier:?} source: {e}"));
        texs.push((modifier, r.import_dmabuf(&buf, None).unwrap()));
        bufs.push(buf);
    }
    let dev = test_support::renderer_device(&mut r);
    let s_bo = bo_with(dev, &img);
    let linear = |c: &mut CmdBuf| test_support::linear_argb(c, &s_bo, T_SRC.0 as u32, T_SRC.1 as u32);
    for t in ALL_TRANSFORMS {
        let (tw, th) = t_target(t);
        let bg = Img::filled(tw, th, T_SENTINEL);
        let whole = [(0, 0, T_SRC.0, T_SRC.1)];
        for (what, rects) in [("whole", &whole[..]), ("damage", &T_DAMAGE[..])] {
            let want = t_run(dev, linear, &bg, None, t, rects);
            etna_util::assert_close(
                &want,
                &t_expected(&bg, &img, t, rects),
                0,
                &format!("LINEAR {t:?} {what}"),
            );
            for (modifier, tex) in &texs {
                let got = t_run(dev, |c| test_support::texture_surf(c, tex), &bg, None, t, rects);
                etna_util::assert_close(&got, &want, 0, &format!("{modifier:?} {t:?} {what}"));
            }
        }
    }
}

/// A translucent premultiplied source blended OVER with global alpha 153, all 8 transforms:
/// within ±2 of the CPU OVER of the CPU-transformed source.
#[test]
fn transformed_blend_matches_model() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let mut dev = etna_util::device().unwrap();
    let u = etna_util::unique(T_SRC.0 as usize, T_SRC.1 as usize);
    let img = Img::new(u.w, u.h, |x, y| {
        let al = 40 + ((x * 7 + y * 13) % 200) as u32;
        let c = u.get(x, y);
        let ch = |s: u32| ((c >> s) & 255) * al / 255;
        al << 24 | ch(16) << 16 | ch(8) << 8 | ch(0)
    });
    let s_bo = bo_with(&dev, &img);
    let src = |c: &mut CmdBuf| test_support::linear_argb(c, &s_bo, T_SRC.0 as u32, T_SRC.1 as u32);
    for t in ALL_TRANSFORMS {
        let (tw, th) = t_target(t);
        let bg = Img::new(tw, th, |x, y| {
            0xff00_0000 | ((x * 5) as u32) << 16 | ((y * 7) as u32) << 8 | 0x40
        });
        let got = t_run(&mut dev, src, &bg, Some(153), t, &[(0, 0, T_SRC.0, T_SRC.1)]);
        let mut want = bg.clone();
        etna_util::ref_over_premul_alpha(
            &mut want,
            &etna_util::ref_transform(&img, t),
            (T_MARGIN, T_MARGIN),
            153,
        );
        etna_util::assert_close(&got, &want, 2, &format!("{t:?} OVER 153"));
    }
}

/// Mirrored draws of the target split into 8 adjacent strips (columns, then rows) are
/// bit-exact to the single-rect draw: no seams or artefacts between mirrored rects.
#[test]
fn mirrored_multi_rect_seamless() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let mut dev = etna_util::device().unwrap();
    let img = etna_util::unique(T_SRC.0 as usize, T_SRC.1 as usize);
    let s_bo = bo_with(&dev, &img);
    let src = |c: &mut CmdBuf| test_support::linear_argb(c, &s_bo, T_SRC.0 as u32, T_SRC.1 as u32);
    for t in [Transform::Flipped, Transform::Flipped90] {
        let (tw, th) = t_target(t);
        let bg = Img::filled(tw, th, T_SENTINEL);
        let whole = [(0, 0, T_SRC.0, T_SRC.1)];
        let single = t_run(&mut dev, src, &bg, None, t, &whole);
        etna_util::assert_close(
            &single,
            &t_expected(&bg, &img, t, &whole),
            0,
            &format!("{t:?} single"),
        );
        for columns in [true, false] {
            let rects = t_strips(t, columns);
            let got = t_run(&mut dev, src, &bg, None, t, &rects);
            etna_util::assert_close(&got, &single, 0, &format!("{t:?} 8 strips, columns {columns}"));
        }
    }
}

/// A `_90` draw, then a Normal blit, in one submit and across two: the Normal one is upright,
/// bit-exact (rotation state never leaks into the next op or job).
#[test]
fn rotation_does_not_leak() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let mut dev = etna_util::device().unwrap();
    let img = etna_util::unique(T_SRC.0 as usize, T_SRC.1 as usize);
    let s_bo = bo_with(&dev, &img);
    let whole = [(0, 0, T_SRC.0, T_SRC.1)];
    let (rw, rh) = t_target(Transform::_90);
    let rot_bg = Img::filled(rw, rh, T_SENTINEL);
    let (nw, nh) = t_target(Transform::Normal);
    let norm_bg = Img::filled(nw, nh, T_SENTINEL);
    let rot_want = t_expected(&rot_bg, &img, Transform::_90, &whole);
    let norm_want = t_expected(&norm_bg, &img, Transform::Normal, &whole);
    // (two submits, Normal first): the rotated op also starts cleanly after a plain blit.
    for (two_submits, normal_first) in [(false, false), (true, false), (false, true)] {
        let (rot_bo, norm_bo) = (bo_with(&dev, &rot_bg), bo_with(&dev, &norm_bg));
        let mut cmd = CmdBuf::default();
        let normal = |cmd: &mut CmdBuf| {
            let s = test_support::linear_argb(cmd, &s_bo, T_SRC.0 as u32, T_SRC.1 as u32);
            let norm_dst = test_support::linear_argb(cmd, &norm_bo, nw as u32, nh as u32);
            // Damage-sized pairs, so the plain blit is still drawing when the rotated op starts.
            for &r in &T_DAMAGE {
                test_support::blit(
                    cmd,
                    &norm_dst,
                    &s,
                    None,
                    r,
                    (r.0 + T_MARGIN, r.1 + T_MARGIN, r.2, r.3),
                );
            }
            test_support::blit(
                cmd,
                &norm_dst,
                &s,
                None,
                whole[0],
                (T_MARGIN, T_MARGIN, T_SRC.0, T_SRC.1),
            );
        };
        if normal_first {
            normal(&mut cmd);
        }
        let s = test_support::linear_argb(&mut cmd, &s_bo, T_SRC.0 as u32, T_SRC.1 as u32);
        let rd = test_support::linear_argb(&mut cmd, &rot_bo, rw as u32, rh as u32);
        emit_transformed(&mut cmd, &rd, &s, None, Transform::_90, &T_DAMAGE);
        emit_transformed(&mut cmd, &rd, &s, None, Transform::_90, &whole);
        if two_submits {
            dev.submit(&cmd).unwrap().wait().unwrap();
            cmd = CmdBuf::default();
        }
        if !normal_first {
            normal(&mut cmd);
        }
        dev.submit(&cmd).unwrap().wait().unwrap();
        let what = match (two_submits, normal_first) {
            (true, _) => "two submits",
            (false, false) => "one submit",
            (false, true) => "one submit, Normal first",
        };
        etna_util::assert_close(&read_bo(&rot_bo, rw, rh), &rot_want, 0, &format!("_90, {what}"));
        etna_util::assert_close(
            &read_bo(&norm_bo, nw, nh),
            &norm_want,
            0,
            &format!("Normal after _90, {what}"),
        );
    }
}

// --- the hardware sampling model (host-only, no 2D core needed) -----------------------------

#[test]
fn ref_hw_identity_is_exact() {
    let img = Img::new(7, 5, |x, y| {
        0x8000_0000 | (x as u32 * 37) << 16 | (y as u32 * 51) << 8 | ((x * y) as u32 * 11)
    });
    // 1:1 with an integer origin samples whole pixels at phase 0: the input comes back.
    assert_eq!(
        etna_util::ref_scale_bilinear_hw(&img, (0.0, 0.0, 7.0, 5.0), 7, 5),
        img
    );
    let crop = Img::new(4, 3, |x, y| img.get(x + 2, y + 1));
    assert_eq!(
        etna_util::ref_scale_bilinear_hw(&img, (2.0, 1.0, 4.0, 3.0), 4, 3),
        crop
    );
}

#[test]
fn ref_hw_truncates_phase() {
    let grey = |v: u32| 0xff00_0000 | v << 16 | v << 8 | v;
    // A 3-px ramp scaled ×3: step round(65536/3) = 21845, origin round(65536/6) = 10923, so
    // pos_i = 21845·(i − 1). The phase keeps its top 5 bits: (pos & 0xffff) >> 11, over 32.
    //   i: 0     1  2      3      4      5      6      7      8
    //   x: -1    0  0      0      0      1      1      1      2
    //   f: 21/32 0  10/32  21/32  31/32  10/32  21/32  31/32  10/32
    // Ideal bilinear would give 33, 67, 100, 133, 167 at i = 2..6; the truncated phase is
    // 31.25, 65.625, 96.875, 131.25, 165.625 (rounded), with x clamped at both ends.
    let want = [0, 0, 31, 66, 97, 131, 166, 197, 200].map(grey);
    let ramp = [0, 100, 200].map(grey);
    let row = Img::new(3, 1, |x, _| ramp[x]);
    let got = etna_util::ref_scale_bilinear_hw(&row, (0.0, 0.0, 3.0, 1.0), 9, 1);
    assert_eq!(got.px, want);
    // The same along y, through the vertical pass.
    let col = Img::new(1, 3, |_, y| ramp[y]);
    let got = etna_util::ref_scale_bilinear_hw(&col, (0.0, 0.0, 1.0, 3.0), 1, 9);
    assert_eq!(got.px, want);
}

#[test]
fn ref_hw_fade_blend_is_premultiplied_over() {
    let mut dst = Img::filled(3, 2, 0xff20_4060);
    let src = Img::filled(2, 1, 0x8040_0000);
    etna_util::ref_over_premul_alpha(&mut dst, &src, (1, 1), 128);
    assert_eq!(dst.get(0, 0), 0xff20_4060);
    assert_eq!(dst.get(0, 1), 0xff20_4060);
    // k = 128/255, inv = 1 − (128/255)·k: a = 128k + 255·inv, r = 64k + 32·inv, ...
    let k = 128.0 / 255.0;
    let inv = 1.0 - 128.0 / 255.0 * k;
    let ch = |s: f64, d: f64| (s * k + d * inv).round() as u32;
    let want = ch(128.0, 255.0) << 24 | ch(64.0, 32.0) << 16 | ch(0.0, 64.0) << 8 | ch(0.0, 96.0);
    assert_eq!(dst.get(1, 1), want);
    assert_eq!(dst.get(2, 1), want);
}

// --- transforms in the frame, against GLES ----------------------------------------------------

#[cfg(all(feature = "backend_gbm", feature = "renderer_gl"))]
mod transforms {
    use smithay::{
        backend::{
            allocator::{Fourcc, Modifier, dmabuf::Dmabuf},
            renderer::{
                Bind, Frame, ImportDma, Renderer,
                etna::{EtnaRenderer, EtnaTexture, test_support},
                gles::GlesRenderer,
            },
        },
        utils::{Physical, Rectangle, Size, Transform},
    };

    use super::{ALL_TRANSFORMS, etna_util, skip};
    use etna_util::{Img, SceneOp, assert_close, diff_stats, render_scene};

    /// The output mode (framebuffer size) of the GLES comparisons: non-square.
    const MODE: (i32, i32) = (64, 40);
    const BG: u32 = 0xff20_3040;
    /// A 1:1 scene against GLES: within 1 everywhere except the framebuffer rect `fade` of a
    /// fade blend (global alpha < 1), where it is 2. Fades differ by 2 already untransformed
    /// (Normal/Normal: the GC520L's blend rounding differs by up to ±2, measured on rev 0x5341).
    #[track_caller]
    fn assert_gles_1to1(got: &Img, want: &Img, fade: (i32, i32, i32, i32), what: &str) {
        etna_util::assert_close_where(got, want, 1, what, |x, y| !inside(x, y, fade));
        etna_util::assert_close_where(got, want, 2, &format!("{what} (fade)"), |x, y| inside(x, y, fade));
    }

    /// Premultiplied, a distinct colour per pixel and four alpha levels.
    fn premul_unique(w: usize, h: usize) -> Img {
        let u = etna_util::unique(w, h);
        Img::new(w, h, |x, y| {
            let a = [255u32, 200, 128, 64][(x + 2 * y) % 4];
            let p = u.get(x, y);
            let c = |s: u32| ((p >> s) & 255) * a / 255;
            a << 24 | c(16) << 16 | c(8) << 8 | c(0)
        })
    }

    /// Opaque and smooth (bilinear differences stay small), different along x and y.
    fn smooth(w: usize, h: usize) -> Img {
        Img::new(w, h, |x, y| {
            0xff00_0000
                | ((x * 255 / (w - 1)) as u32) << 16
                | ((y * 255 / (h - 1)) as u32) << 8
                | ((x * y * 255) / ((w - 1) * (h - 1))) as u32
        })
    }

    /// XRGB with garbage in the alpha byte.
    fn xrgb(w: usize, h: usize) -> Img {
        let u = etna_util::unique(w, h);
        Img::new(w, h, |x, y| {
            ((x * 37 + y * 11) as u32 % 256) << 24 | (u.get(x, y) & 0xff_ffff)
        })
    }

    fn logical(output: Transform, mode: (i32, i32)) -> (i32, i32) {
        let s = output.transform_size(Size::<i32, Physical>::from(mode));
        (s.w, s.h)
    }

    fn clear_all(output: Transform, mode: (i32, i32)) -> SceneOp {
        let (w, h) = logical(output, mode);
        SceneOp::Clear {
            argb: BG,
            rects: vec![(0, 0, w, h)],
        }
    }

    /// `ops` on a fresh LINEAR ARGB `mode` target of `r`, read back.
    fn scene<R>(r: &mut R, mode: (i32, i32), output: Transform, ops: &[SceneOp]) -> Img
    where
        R: Renderer + smithay::backend::renderer::ImportMem + ImportDma + Bind<Dmabuf>,
    {
        let mut t = etna_util::gbm_dmabuf(Fourcc::Argb8888, mode.0 as u32, mode.1 as u32).unwrap();
        etna_util::write_dmabuf(&t, &Img::filled(mode.0 as usize, mode.1 as usize, 0x0012_3456));
        render_scene(r, &mut t, mode.into(), output, ops).unwrap_or_else(|e| panic!("render_scene: {e:?}"));
        etna_util::read_dmabuf(&t)
    }

    fn gles() -> GlesRenderer {
        etna_util::gles_renderer().expect("GlesRenderer on renderD128")
    }

    /// The framebuffer rect of logical rect `r` under output transform `output`.
    fn fb_rect(output: Transform, mode: (i32, i32), r: (i32, i32, i32, i32)) -> (i32, i32, i32, i32) {
        etna_util::transform_rect(output, r, logical(output, mode))
    }

    fn inside(x: usize, y: usize, r: (i32, i32, i32, i32)) -> bool {
        let (x, y) = (x as i32, y as i32);
        x >= r.0 && y >= r.1 && x < r.0 + r.2 && y < r.1 + r.3
    }

    #[allow(clippy::disallowed_macros)] // measured diffs go to the report
    fn log(what: &str, mean: f64, max: u32) {
        eprintln!("GLESDIFF {what}: mean {mean:.3} max {max}");
    }

    /// Logical dst size of a buffer-orientation `size` shown with buffer transform `bt`.
    fn shown(bt: Transform, size: (i32, i32)) -> (i32, i32) {
        let s = bt.transform_size(Size::<i32, Physical>::from(size));
        (s.w, s.h)
    }

    /// All 8 output transforms of a mixed scene: within 1 of GLES everywhere.
    #[test]
    fn frame_output_transforms_match_gles() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut g = gles();
        for output in ALL_TRANSFORMS {
            let ops = [
                clear_all(output, MODE),
                SceneOp::Solid {
                    dst: (2, 3, 20, 11),
                    damage: vec![(0, 0, 20, 11)],
                    argb: 0xff10_c080,
                },
                SceneOp::Solid {
                    dst: (10, 8, 17, 25),
                    damage: vec![(0, 0, 17, 25)],
                    argb: 0x8040_2010,
                },
                SceneOp::Texture {
                    img: premul_unique(19, 13),
                    fourcc: Fourcc::Argb8888,
                    src: (0.0, 0.0, 19.0, 13.0),
                    dst: (5, 20, 19, 13),
                    damage: vec![(0, 0, 8, 13), (10, 2, 9, 6)],
                    opaque: vec![],
                    transform: Transform::Normal,
                    alpha: 1.0,
                },
                SceneOp::Texture {
                    img: xrgb(15, 9),
                    fourcc: Fourcc::Xrgb8888,
                    src: (0.0, 0.0, 15.0, 9.0),
                    dst: (22, 26, 15, 9),
                    damage: vec![(0, 0, 15, 9)],
                    opaque: vec![],
                    transform: Transform::Normal,
                    alpha: 0.6,
                },
            ];
            let got = scene(&mut r, MODE, output, &ops);
            let want = scene(&mut g, MODE, output, &ops);
            let (mean, max) = diff_stats(&got, &want, |_, _| true);
            log(&format!("output {output:?}"), mean, max);
            let fade = fb_rect(output, MODE, (22, 26, 15, 9));
            assert_gles_1to1(&got, &want, fade, &format!("output {output:?}"));
        }
    }

    /// All 8 buffer transforms × output {Normal, _90}, 1:1 with partial damage and an opaque
    /// region: within 1 of GLES.
    #[test]
    fn frame_buffer_transforms_match_gles() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut g = gles();
        for output in [Transform::Normal, Transform::_90] {
            for bt in ALL_TRANSFORMS {
                let (dw, dh) = shown(bt, (19, 13));
                let ops = [
                    clear_all(output, MODE),
                    SceneOp::Texture {
                        img: premul_unique(19, 13),
                        fourcc: Fourcc::Argb8888,
                        src: (0.0, 0.0, 19.0, 13.0),
                        dst: (6, 5, dw, dh),
                        damage: vec![(0, 0, dw, 5), (3, 6, dw - 5, dh - 6)],
                        opaque: vec![(2, 2, 6, 4)],
                        transform: bt,
                        alpha: 1.0,
                    },
                    SceneOp::Texture {
                        img: xrgb(11, 7),
                        fourcc: Fourcc::Xrgb8888,
                        src: (2.0, 1.0, 9.0, 6.0),
                        dst: (16, 26, shown(bt, (9, 6)).0, shown(bt, (9, 6)).1),
                        damage: vec![(0, 0, 9, 9)],
                        opaque: vec![],
                        transform: bt,
                        alpha: 0.6,
                    },
                ];
                let got = scene(&mut r, MODE, output, &ops);
                let want = scene(&mut g, MODE, output, &ops);
                let what = format!("buffer {bt:?} output {output:?}");
                let (mean, max) = diff_stats(&got, &want, |_, _| true);
                log(&what, mean, max);
                let (fw, fh) = shown(bt, (9, 6));
                assert_gles_1to1(&got, &want, fb_rect(output, MODE, (16, 26, fw, fh)), &what);
            }
        }
    }

    /// Scale 0.73 and 2.18 with a sub-pixel source, src and buffer-orientation dst size.
    const SCALED: [((f64, f64, f64, f64), (i32, i32)); 2] = [
        ((0.5, 1.25, 49.5, 33.25), (36, 24)),
        ((10.25, 6.5, 16.5, 11.25), (36, 25)),
    ];

    /// All 8 buffer transforms × output {Normal, Flipped270}, scaled: mean ≤ 1.5 (over the
    /// draw) and max ≤ 16 per channel against GLES.
    #[test]
    fn frame_scaled_transforms_match_gles() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut g = gles();
        for output in [Transform::Normal, Transform::Flipped270] {
            for bt in ALL_TRANSFORMS {
                for (k, &(src, size)) in SCALED.iter().enumerate() {
                    let (dw, dh) = shown(bt, size);
                    let dst = (3, 4, dw, dh);
                    let ops = [
                        clear_all(output, MODE),
                        SceneOp::Texture {
                            img: smooth(52, 36),
                            fourcc: Fourcc::Argb8888,
                            src,
                            dst,
                            damage: vec![(0, 0, dw, dh)],
                            opaque: vec![],
                            transform: bt,
                            alpha: if k == 0 { 1.0 } else { 0.8 },
                        },
                    ];
                    let got = scene(&mut r, MODE, output, &ops);
                    let want = scene(&mut g, MODE, output, &ops);
                    let area = fb_rect(output, MODE, dst);
                    let (mean, max) = diff_stats(&got, &want, |x, y| inside(x, y, area));
                    let what = format!("scaled {size:?} buffer {bt:?} output {output:?}");
                    log(&what, mean, max);
                    assert!(mean <= 1.5 && max <= 16, "{what}: mean {mean:.3} max {max}");
                }
            }
        }
    }

    /// For all 8 effective transforms (output `e`, buffer Normal, so the draw's effective
    /// transform is `e`): a scaled draw is bit-exact to the same draw done Normal at the
    /// pre-image size, then rotated on the CPU.
    #[test]
    fn transformed_scaled_equals_rotated_normal() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let img = smooth(52, 36);
        for e in ALL_TRANSFORMS {
            for &(src, size) in &SCALED {
                let tex = |dst: (i32, i32, i32, i32)| SceneOp::Texture {
                    img: img.clone(),
                    fourcc: Fourcc::Argb8888,
                    src,
                    dst,
                    damage: vec![(0, 0, dst.2, dst.3)],
                    opaque: vec![(0, 0, dst.2, dst.3)],
                    transform: Transform::Normal,
                    alpha: 1.0,
                };
                let normal = scene(
                    &mut r,
                    size,
                    Transform::Normal,
                    &[clear_all(Transform::Normal, size), tex((0, 0, size.0, size.1))],
                );
                let rotated = etna_util::ref_transform(&normal, e);
                let dst = (2, 3, size.0, size.1);
                let got = scene(&mut r, MODE, e, &[clear_all(e, MODE), tex(dst)]);
                let area = fb_rect(e, MODE, dst);
                let mut want = got.clone();
                want.blend_from(
                    &rotated,
                    false,
                    (0, 0, area.2, area.3),
                    (area.0, area.1),
                    255,
                    false,
                );
                assert_close(&got, &want, 0, &format!("{e:?} {size:?}"));
                // And nothing outside the draw.
                assert!(
                    (0..got.h).all(|y| (0..got.w).all(|x| inside(x, y, area) || got.get(x, y) == BG)),
                    "{e:?} {size:?}: writes outside the draw"
                );
            }
        }
    }

    /// `_90` at scale 2.18 with the damage split into 6 windows: bit-exact to one window,
    /// copied and blended; the one-window draw at the scaled bar against GLES. A smooth
    /// source, so a window sampling from a shifted origin still shows as a bit difference.
    #[test]
    fn transformed_scaled_windows_seamless() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (src, size) = SCALED[1];
        let (dw, dh) = shown(Transform::_90, size);
        let six: Vec<_> = [(0, 8), (8, 17), (17, dw)]
            .into_iter()
            .flat_map(|(x0, x1)| [(0, 18), (18, dh)].map(|(y0, y1)| (x0, y0, x1 - x0, y1 - y0)))
            .collect();
        let mut g = gles();
        for (alpha, opaque) in [(1.0, vec![(0, 0, dw, dh)]), (0.7, vec![])] {
            let ops = |damage: Vec<(i32, i32, i32, i32)>| {
                [
                    clear_all(Transform::Normal, MODE),
                    SceneOp::Texture {
                        img: smooth(52, 36),
                        fourcc: Fourcc::Argb8888,
                        src,
                        dst: (5, 2, dw, dh),
                        damage,
                        opaque: opaque.clone(),
                        transform: Transform::_90,
                        alpha,
                    },
                ]
            };
            let one = scene(&mut r, MODE, Transform::Normal, &ops(vec![(0, 0, dw, dh)]));
            let split = scene(&mut r, MODE, Transform::Normal, &ops(six.clone()));
            let gl = scene(&mut g, MODE, Transform::Normal, &ops(vec![(0, 0, dw, dh)]));
            let (mean, max) = diff_stats(&one, &gl, |x, y| inside(x, y, (5, 2, dw, dh)));
            log(&format!("seamless alpha {alpha}"), mean, max);
            assert!(
                mean <= 1.5 && max <= 16,
                "alpha {alpha} vs GLES: mean {mean:.3} max {max}"
            );
            assert_close(&split, &one, 0, &format!("alpha {alpha}: 6 windows vs 1"));
        }
    }

    /// `_90`, a 64×64 texture on a 1000×1000 dst at (−900, −900) (15.6×, one pass), 16×16 of it
    /// damaged on screen: drawn, matching GLES at the scaled bar, and the scratch it used no
    /// larger than the damage (plus the pool's 64 px alignment).
    #[test]
    fn transformed_huge_dst_bounded() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut g = gles();
        let ops = [
            clear_all(Transform::Normal, MODE),
            SceneOp::Texture {
                img: smooth(64, 64),
                fourcc: Fourcc::Argb8888,
                src: (0.0, 0.0, 64.0, 64.0),
                dst: (-900, -900, 1000, 1000),
                damage: vec![(908, 908, 16, 16)],
                opaque: vec![],
                transform: Transform::_90,
                alpha: 1.0,
            },
        ];
        let got = scene(&mut r, MODE, Transform::Normal, &ops);
        let want = scene(&mut g, MODE, Transform::Normal, &ops);
        let area = (8, 8, 16, 16);
        assert!(
            (0..got.h).all(|y| (0..got.w).all(|x| inside(x, y, area) != (got.get(x, y) == BG))),
            "drawn inside the damage only"
        );
        let (mean, max) = diff_stats(&got, &want, |x, y| inside(x, y, area));
        log("huge dst", mean, max);
        assert!(mean <= 1.5 && max <= 16, "huge dst: mean {mean:.3} max {max}");
        let (w, h) = test_support::scratch_max_size(&r);
        assert!(w <= 64 && h <= 64, "scratch {w}x{h} for a 16x16 damage");
    }

    /// Draw `tex`'s `src` onto logical `dst` with buffer transform `bt` (output Normal) over
    /// `BG` on a fresh `mode` target.
    fn draw_tex(
        r: &mut EtnaRenderer,
        tex: &EtnaTexture,
        mode: (i32, i32),
        src: (f64, f64, f64, f64),
        dst: (i32, i32, i32, i32),
        bt: Transform,
    ) -> Img {
        let mut t = etna_util::gbm_dmabuf(Fourcc::Argb8888, mode.0 as u32, mode.1 as u32).unwrap();
        let sync = {
            let mut fb = r.bind(&mut t).unwrap();
            let mut f = r.render(&mut fb, mode.into(), Transform::Normal).unwrap();
            let rect = |(x, y, w, h): (i32, i32, i32, i32)| {
                Rectangle::<i32, Physical>::new((x, y).into(), (w, h).into())
            };
            f.clear(etna_util::color(BG), &[rect((0, 0, mode.0, mode.1))])
                .unwrap();
            f.render_texture_from_to(
                tex,
                Rectangle::new((src.0, src.1).into(), (src.2, src.3).into()),
                rect(dst),
                &[rect((0, 0, dst.2, dst.3))],
                &[],
                bt,
                1.0,
            )
            .unwrap();
            f.finish().unwrap()
        };
        sync.wait().unwrap();
        etna_util::read_dmabuf(&t)
    }

    /// SUPER_TILED and TILED sources with `_270`, 1:1 and at 0.73: bit-exact to LINEAR.
    #[test]
    fn transformed_tiled_source_matches_linear() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (w, h) = (61, 43);
        let img = etna_util::blocks(w as usize, h as usize, 7, 5);
        let linear = etna_util::gbm_dmabuf(Fourcc::Argb8888, w as u32, h as u32).unwrap();
        etna_util::write_dmabuf(&linear, &img);
        let lin = r.import_dmabuf(&linear, None).unwrap();
        let bt = Transform::_270;
        let cases = [
            ((3.0, 2.0, 40.0, 30.0), (4, 5, 30, 40)),
            ((0.5, 1.25, 59.5, 41.25), (50, 6, 30, 43)),
        ];
        let mode = (90, 60);
        for (src, dst) in cases {
            let want = draw_tex(&mut r, &lin, mode, src, dst, bt);
            assert!(want.px.iter().any(|&p| p != BG), "{src:?}: nothing drawn");
            if src.2 as i32 == dst.3 {
                // 1:1 the LINEAR draw is an exact rotation of opaque pixels: it equals GLES
                // drawing the same sub-image (so the rotation itself is checked, not only
                // LINEAR against tiled).
                let sub = Img::new(src.2 as usize, src.3 as usize, |x, y| {
                    img.get(x + src.0 as usize, y + src.1 as usize)
                });
                let gl = {
                    let mut g = gles();
                    scene(
                        &mut g,
                        mode,
                        Transform::Normal,
                        &[
                            SceneOp::Clear {
                                argb: BG,
                                rects: vec![(0, 0, mode.0, mode.1)],
                            },
                            SceneOp::Texture {
                                img: sub,
                                fourcc: Fourcc::Argb8888,
                                src: (0.0, 0.0, src.2, src.3),
                                dst,
                                damage: vec![(0, 0, dst.2, dst.3)],
                                opaque: vec![],
                                transform: bt,
                                alpha: 1.0,
                            },
                        ],
                    )
                };
                assert_close(&want, &gl, 0, "LINEAR 1:1 _270 vs GLES");
            }
            for modifier in [Modifier::Vivante_tiled, Modifier::Vivante_super_tiled] {
                let buf = etna_util::gles_pattern(modifier, w, h, &etna_util::block_rects(w, h, 7, 5))
                    .unwrap_or_else(|e| panic!("{modifier:?} source: {e}"));
                let tex = r.import_dmabuf(&buf, None).unwrap();
                let got = draw_tex(&mut r, &tex, mode, src, dst, bt);
                assert_close(&got, &want, 0, &format!("{modifier:?} {src:?} vs LINEAR"));
            }
        }
    }
}

// --- YUV textures: always drawn through the filter blit -------------------------------------

#[cfg(all(feature = "backend_gbm", feature = "renderer_gl"))]
mod yuv {
    use smithay::{
        backend::{
            allocator::{Fourcc, dmabuf::Dmabuf},
            renderer::{Bind, ExportMem, ImportDma, ImportMem, Renderer, etna::EtnaError},
        },
        utils::{Physical, Rectangle, Size, Transform},
    };

    use super::{ALL_TRANSFORMS, etna_util, skip};
    use etna_util::{Img, SceneOp, YuvLayout, assert_close, render_scene};

    /// What the target holds before a draw (alpha 0, so an untouched pixel never passes for a
    /// drawn one).
    const SENTINEL: u32 = 0x0012_3456;
    /// The default target size.
    const MODE: (i32, i32) = (96, 64);

    /// `ops` on a fresh LINEAR XRGB `mode` target (filled with [`SENTINEL`]) of `r` with output
    /// transform `output`, read back.
    fn run<R>(r: &mut R, mode: (i32, i32), output: Transform, ops: &[SceneOp]) -> Result<Img, R::Error>
    where
        R: Renderer + ImportMem + ImportDma + Bind<Dmabuf>,
    {
        let mut t = etna_util::gbm_dmabuf(Fourcc::Xrgb8888, mode.0 as u32, mode.1 as u32).unwrap();
        etna_util::write_dmabuf(&t, &Img::filled(mode.0 as usize, mode.1 as usize, SENTINEL));
        render_scene(r, &mut t, mode.into(), output, ops)?;
        Ok(etna_util::read_dmabuf(&t))
    }

    #[track_caller]
    fn scene<R>(r: &mut R, mode: (i32, i32), output: Transform, ops: &[SceneOp]) -> Img
    where
        R: Renderer + ImportMem + ImportDma + Bind<Dmabuf>,
    {
        run(r, mode, output, ops).unwrap_or_else(|e| panic!("render_scene: {e:?}"))
    }

    /// A draw of `src` of `d` onto `dst`, damaged and opaque everywhere.
    fn draw(d: &Dmabuf, src: (f64, f64, f64, f64), dst: (i32, i32, i32, i32), alpha: f32) -> SceneOp {
        SceneOp::Dmabuf {
            dmabuf: d.clone(),
            src,
            dst,
            damage: vec![(0, 0, dst.2, dst.3)],
            opaque: vec![(0, 0, dst.2, dst.3)],
            transform: Transform::Normal,
            alpha,
        }
    }

    fn whole(l: &YuvLayout) -> (f64, f64, f64, f64) {
        (0.0, 0.0, l.w as f64, l.h as f64)
    }

    /// A YUV dmabuf of layout `l` holding the test pattern with `seed`.
    fn source(l: &YuvLayout, seed: u32) -> Dmabuf {
        let d = etna_util::yuv_dmabuf(l).unwrap_or_else(|e| panic!("{l:?}: {e}"));
        etna_util::write_yuv(&d, l, seed);
        d
    }

    /// A `mode` image of [`SENTINEL`] with `img` at `at`.
    fn on_sentinel(mode: (i32, i32), img: &Img, at: (i32, i32)) -> Img {
        let mut out = Img::filled(mode.0 as usize, mode.1 as usize, SENTINEL);
        out.blend_from(img, false, (0, 0, img.w as i32, img.h as i32), at, 255, false);
        out
    }

    fn crop(img: &Img, (x, y, w, h): (i32, i32, i32, i32)) -> Img {
        Img::new(w as usize, h as usize, |i, j| {
            img.get(x as usize + i, y as usize + j)
        })
    }

    fn logical(output: Transform, mode: (i32, i32)) -> (i32, i32) {
        let s = output.transform_size(Size::<i32, Physical>::from(mode));
        (s.w, s.h)
    }

    #[allow(clippy::disallowed_macros)] // the runner's output carries the numbers for the report
    fn log(tag: &str, what: &str, msg: &str) {
        eprintln!("{tag} {what}: {msg}");
    }

    /// Draw all of `l` (test pattern, `seed`) 1:1 at `at` onto a `mode` target and check it
    /// bit-exact (alpha 0xff included) against the CPU model, nothing written around it.
    #[track_caller]
    fn assert_1to1(
        r: &mut smithay::backend::renderer::etna::EtnaRenderer,
        l: &YuvLayout,
        seed: u32,
        mode: (i32, i32),
        at: (i32, i32),
    ) -> Img {
        let d = source(l, seed);
        let got = scene(
            r,
            mode,
            Transform::Normal,
            &[draw(&d, whole(l), (at.0, at.1, l.w as i32, l.h as i32), 1.0)],
        );
        let want = on_sentinel(mode, &etna_util::ref_yuv(l, seed), at);
        assert_close(&got, &want, 0, &format!("{l:?}"));
        got
    }

    /// Every accepted fourcc, 1:1: bit-exact to the CPU model. The pattern has U != V at every
    /// chroma sample (asserted), so a YVU420 drawn with its U and V planes swapped would fail.
    #[test]
    fn yuv_1to1_bit_exact_all_formats() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let cases = [
            (Fourcc::Nv12, 64, 48),
            (Fourcc::Yuv420, 64, 48),
            (Fourcc::Yvu420, 64, 48),
            (Fourcc::Yuyv, 64, 48),
            (Fourcc::Uyvy, 64, 48),
            (Fourcc::Nv12, 41, 27),
            (Fourcc::Yuv420, 41, 27),
            (Fourcc::Yvu420, 41, 27),
        ];
        for (i, (f, w, h)) in cases.into_iter().enumerate() {
            let l = YuvLayout::packed(f, w, h);
            let seed = i as u32 + 1;
            assert!(
                etna_util::yuv_pattern(&l, seed).u_ne_v_everywhere(),
                "{l:?}: U == V somewhere"
            );
            assert_1to1(&mut r, &l, seed, MODE, (16, 8));
        }
    }

    /// NV12 strides and UV offset aligned to 8 but not 16; YUV420 (Y stride 648, 8 but not 16)
    /// chroma strides aligned to 4 or 16 but not 32: each bit-exact. The 4-aligned NV12 cases
    /// (Y stride 68, UV offset 68·48 + 4) drew wrong on the device, so the import refuses them
    /// (pinned on the host by `yuv_planar_alignment_measured_on_device`).
    #[test]
    fn yuv_layouts() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let nv12 = |strides: [u32; 3], offsets: [u32; 3]| YuvLayout {
            fourcc: Fourcc::Nv12,
            w: 64,
            h: 48,
            strides,
            offsets,
            separate_bos: false,
        };
        let yuv420 = |cs: u32| YuvLayout {
            fourcc: Fourcc::Yuv420,
            w: 648,
            h: 16,
            strides: [648, cs, cs],
            offsets: [0, 648 * 16, 648 * 16 + cs * 8],
            separate_bos: false,
        };
        for l in [
            nv12([68, 68, 0], [0, 68 * 48, 0]),
            nv12([68, 68, 0], [0, 68 * 48 + 4, 0]),
        ] {
            let d = etna_util::yuv_dmabuf(&l).unwrap();
            let res = r.import_dmabuf(&d, None);
            assert!(
                matches!(res, Err(EtnaError::BadLayout(_))),
                "{l:?}: {:?}",
                res.err()
            );
        }
        let cases = [
            (
                "NV12 Y stride 72",
                nv12([72, 72, 0], [0, 72 * 48, 0]),
                (16, 8),
                MODE,
            ),
            (
                "NV12 UV offset 72*48+8",
                nv12([72, 72, 0], [0, 72 * 48 + 8, 0]),
                (16, 8),
                MODE,
            ),
            ("YUV420 chroma stride 324", yuv420(324), (0, 0), (648, 16)),
            ("YUV420 chroma stride 336", yuv420(336), (0, 0), (648, 16)),
        ];
        for (what, l, at, mode) in cases {
            log(
                "YUVLAYOUT",
                what,
                &format!("strides {:?} offsets {:?}", l.strides, l.offsets),
            );
            assert_1to1(&mut r, &l, 3, mode, at);
        }
    }

    /// The Hantro decoder's NV12: rows padded to 1088 bytes, the UV plane after 1248 (16-row
    /// padded) rows, one fd. Drawn 1:1 into a 1080x1240 target: bit-exact.
    #[test]
    fn yuv_layouts_hantro_like() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let l = YuvLayout {
            fourcc: Fourcc::Nv12,
            w: 1080,
            h: 1240,
            strides: [1088, 1088, 0],
            offsets: [0, 1088 * 1248, 0],
            separate_bos: false,
        };
        assert_1to1(&mut r, &l, 5, (1080, 1240), (0, 0));
    }

    /// NV12 with Y and UV in two GBM buffers: bit-exact to the same image in one buffer.
    #[test]
    fn yuv_planes_in_separate_bos() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let one = YuvLayout::packed(Fourcc::Nv12, 64, 48);
        let two = YuvLayout {
            offsets: [0, 0, 0],
            separate_bos: true,
            ..one
        };
        let a = assert_1to1(&mut r, &one, 7, MODE, (16, 8));
        let b = assert_1to1(&mut r, &two, 7, MODE, (16, 8));
        assert_close(&b, &a, 0, "two BOs vs one");
    }

    /// NV12 3840 wide, 1:1 into a 3840x32 target: bit-exact.
    #[test]
    fn yuv_wide_source() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let l = YuvLayout::packed(Fourcc::Nv12, 3840, 32);
        assert_1to1(&mut r, &l, 9, (3840, 32), (0, 0));
    }

    /// NV12 and YUV420 128x96 at 0.5x and 1.5x (onto a 200x150 target): within 3 of the
    /// filter's scale model applied to the CPU-converted image.
    #[test]
    fn yuv_scaled_matches_model() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mode = (200, 150);
        for f in [Fourcc::Nv12, Fourcc::Yuv420] {
            let l = YuvLayout::packed(f, 128, 96);
            let d = source(&l, 11);
            let img = etna_util::ref_yuv(&l, 11);
            for (dw, dh) in [(64, 48), (192, 144)] {
                let got = scene(
                    &mut r,
                    mode,
                    Transform::Normal,
                    &[draw(&d, whole(&l), (4, 3, dw, dh), 1.0)],
                );
                let scaled = etna_util::ref_scale_bilinear_hw(&img, whole(&l), dw, dh);
                assert_close(
                    &got,
                    &on_sentinel(mode, &scaled, (4, 3)),
                    3,
                    &format!("{f:?} {dw}x{dh}"),
                );
            }
        }
    }

    /// NV12 37x23 (odd, non-square) 1:1 under all 8 transforms: bit-exact to the CPU-transformed
    /// model. A 0.5x draw under _90: bit-exact to the Normal draw rotated on the CPU.
    #[test]
    fn yuv_transformed() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let l = YuvLayout::packed(Fourcc::Nv12, 37, 23);
        let d = source(&l, 13);
        let img = etna_util::ref_yuv(&l, 13);
        let dst = (2, 3, 37, 23);
        for e in ALL_TRANSFORMS {
            let got = scene(&mut r, MODE, e, &[draw(&d, whole(&l), dst, 1.0)]);
            let area = etna_util::transform_rect(e, dst, logical(e, MODE));
            let want = on_sentinel(MODE, &etna_util::ref_transform(&img, e), (area.0, area.1));
            assert_close(&got, &want, 0, &format!("{e:?}"));
        }
        let (src, dst) = ((0.0, 0.0, 36.0, 22.0), (2, 3, 18, 11));
        let normal = scene(&mut r, MODE, Transform::Normal, &[draw(&d, src, dst, 1.0)]);
        let rotated = etna_util::ref_transform(&crop(&normal, dst), Transform::_90);
        let got = scene(&mut r, MODE, Transform::_90, &[draw(&d, src, dst, 1.0)]);
        let area = etna_util::transform_rect(Transform::_90, dst, logical(Transform::_90, MODE));
        assert_close(
            &got,
            &on_sentinel(MODE, &rotated, (area.0, area.1)),
            0,
            "0.5x _90",
        );
    }

    /// NV12 faded (alpha 0.6) over an opaque background: within 2 of the CPU OVER of the
    /// CPU-converted image (1:1), within 3 when also scaled 1.5x.
    #[test]
    fn yuv_fade_matches_model() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        const BG: u32 = 0xff33_6699;
        let bg = SceneOp::Clear {
            argb: BG,
            rects: vec![(0, 0, MODE.0, MODE.1)],
        };
        let fade = |img: &Img, at: (i32, i32)| {
            let mut want = Img::filled(MODE.0 as usize, MODE.1 as usize, BG);
            etna_util::ref_over_premul_alpha(&mut want, img, at, 153);
            want
        };
        let l = YuvLayout::packed(Fourcc::Nv12, 64, 48);
        let d = source(&l, 15);
        let got = scene(
            &mut r,
            MODE,
            Transform::Normal,
            &[bg.clone(), draw(&d, whole(&l), (16, 8, 64, 48), 0.6)],
        );
        assert_close(
            &got,
            &fade(&etna_util::ref_yuv(&l, 15), (16, 8)),
            2,
            "1:1 alpha 0.6",
        );

        let l = YuvLayout::packed(Fourcc::Nv12, 64, 40);
        let d = source(&l, 17);
        let got = scene(
            &mut r,
            MODE,
            Transform::Normal,
            &[bg, draw(&d, whole(&l), (0, 2, 96, 60), 0.6)],
        );
        let scaled = etna_util::ref_scale_bilinear_hw(&etna_util::ref_yuv(&l, 17), whole(&l), 96, 60);
        assert_close(&got, &fade(&scaled, (0, 2)), 3, "1.5x alpha 0.6");
    }

    /// NV12 at 0.75x drawn through 6 damage strips: bit-exact to the single-window draw.
    #[test]
    fn yuv_damage_windows_seamless() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let l = YuvLayout::packed(Fourcc::Nv12, 128, 80);
        let d = source(&l, 19);
        let dst = (0, 2, 96, 60);
        let one = scene(&mut r, MODE, Transform::Normal, &[draw(&d, whole(&l), dst, 1.0)]);
        let strips = SceneOp::Dmabuf {
            dmabuf: d.clone(),
            src: whole(&l),
            dst,
            damage: (0..6).map(|i| (i * 16, 0, 16, 60)).collect(),
            opaque: vec![(0, 0, 96, 60)],
            transform: Transform::Normal,
            alpha: 1.0,
        };
        let got = scene(&mut r, MODE, Transform::Normal, &[strips]);
        assert_close(&got, &one, 0, "6 strips vs one window");
        // And the single window is the scaled model (not the sentinel).
        let scaled = etna_util::ref_scale_bilinear_hw(&etna_util::ref_yuv(&l, 19), whole(&l), 96, 60);
        assert_close(&one, &on_sentinel(MODE, &scaled, (0, 2)), 3, "0.75x");
    }

    /// An imported NV12 texture cannot be read back: `can_read_texture` is false and
    /// `copy_texture` an `Unsupported` error.
    #[test]
    fn yuv_texture_is_not_readable() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let l = YuvLayout::packed(Fourcc::Nv12, 64, 48);
        let d = source(&l, 21);
        let tex = r.import_dmabuf(&d, None).expect("import NV12");
        assert!(!r.can_read_texture(&tex).unwrap());
        let res = r.copy_texture(&tex, Rectangle::from_size((64, 48).into()), Fourcc::Argb8888);
        assert!(matches!(res, Err(EtnaError::Unsupported(_))), "{:?}", res.err());
    }

    /// Smooth NV12 and YUV420 at 1:1 and 0.5×, etna against GLES on RGB (the target is XRGB):
    /// mean ≤ 1.5 and max ≤ 16 (GLES interpolates chroma, the 2D core takes the nearest sample).
    /// The etna side is checked against the CPU model in any case. GLES is a reference only
    /// where it can import the buffer and itself meets the same bar against the CPU model;
    /// otherwise the reason is printed and only the etna side is checked. (Measured on the
    /// i.MX8MP with Mesa's GLES driver: it draws NV12 wrong, even a uniform colour, while its
    /// YUV420 is within 1 of the BT.601 model.)
    #[test]
    fn yuv_matches_gles() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let mut g = etna_util::gles_renderer().expect("GlesRenderer on renderD128");
        let mut compared = 0;
        for f in [Fourcc::Nv12, Fourcc::Yuv420] {
            let l = YuvLayout::packed(f, 64, 48);
            let d = etna_util::yuv_dmabuf(&l).unwrap();
            let img = etna_util::smooth_yuv(&d, &l);
            for (dw, dh) in [(64, 48), (32, 24)] {
                let dst = (16, 8, dw, dh);
                let what = format!("{f:?} {dw}x{dh}");
                let ops = [draw(&d, whole(&l), dst, 1.0)];
                let etna = scene(&mut r, MODE, Transform::Normal, &ops);
                let model = if dw == 64 {
                    on_sentinel(MODE, &img, (16, 8))
                } else {
                    on_sentinel(
                        MODE,
                        &etna_util::ref_scale_bilinear_hw(&img, whole(&l), dw, dh),
                        (16, 8),
                    )
                };
                assert_close(
                    &etna,
                    &model,
                    if dw == 64 { 0 } else { 3 },
                    &format!("{what} vs CPU model"),
                );
                let inside = |x: usize, y: usize| {
                    let (x, y) = (x as i32, y as i32);
                    x >= dst.0 && y >= dst.1 && x < dst.0 + dst.2 && y < dst.1 + dst.3
                };
                let gles = match run(&mut g, MODE, Transform::Normal, &ops) {
                    Err(e) => {
                        log(
                            "YUVGLES",
                            &what,
                            &format!("GLES cannot draw it: {e:?}; etna checked against the CPU model only"),
                        );
                        continue;
                    }
                    Ok(gles) => etna_util::opaque(&gles),
                };
                let (gmean, gmax) = etna_util::diff_stats(&gles, &etna_util::opaque(&model), inside);
                if gmean > 1.5 || gmax > 16 {
                    log(
                        "YUVGLES",
                        &what,
                        &format!(
                            "GLES itself is off the BT.601 model (mean {gmean:.3} max {gmax}); etna checked against the CPU model only"
                        ),
                    );
                    continue;
                }
                let (mean, max) = etna_util::diff_stats(&etna_util::opaque(&etna), &gles, inside);
                log(
                    "YUVGLES",
                    &what,
                    &format!(
                        "etna vs GLES mean {mean:.3} max {max} (GLES vs model mean {gmean:.3} max {gmax})"
                    ),
                );
                assert!(
                    mean <= 1.5 && max <= 16,
                    "{what}: mean {mean:.3} max {max} against GLES"
                );
                compared += 1;
            }
        }
        // GLES is a usable reference for YUV420 on the i.MX8MP: at least those draws compared.
        assert!(compared >= 2, "only {compared} draws compared against GLES");
    }
}

// --- Filter paths and capture primitives ------------------------------------------------------
// Chained, XRGB, tiled-fade, mixed copy/blend and transformed filter paths, and the capture
// primitives (`Offscreen`, `Blit`, `ExportMem`) in both target formats.

#[cfg(all(feature = "backend_gbm", feature = "renderer_gl"))]
mod coverage {
    use smithay::{
        backend::{
            allocator::{Fourcc, Modifier},
            renderer::{
                Bind, Blit, ExportMem, Frame, Offscreen, Renderer, Texture, TextureFilter, TextureMapping,
                etna::{EtnaBuffer, EtnaError, EtnaRenderer, test_support},
            },
        },
        utils::{Buffer as BufferCoord, Physical, Rectangle, Size, Transform},
    };

    use super::{etna_util, skip};
    use etna_util::{
        Img, SceneOp, YuvLayout, assert_close, assert_close_where, diff_stats, ref_scale_bilinear_hw,
        render_scene,
    };

    /// What a target holds before a draw: alpha 0, so an untouched pixel never passes for a
    /// drawn one.
    const SENTINEL: u32 = 0x0012_3456;
    const BG: u32 = 0xff20_3040;
    /// The chained draw: a 2000×8 source onto 4×8 (x at 0.002, beyond one pass's 0.02).
    const CHAIN_SRC: (usize, usize) = (2000, 8);
    const CHAIN_DST: (i32, i32, i32, i32) = (2, 3, 4, 8);
    /// Non-square, and large enough for `CHAIN_DST` under every output transform.
    const CHAIN_MODE: (i32, i32) = (16, 12);

    /// `ops` on a fresh LINEAR ARGB `mode` target filled with [`SENTINEL`], read back.
    #[track_caller]
    fn scene(r: &mut EtnaRenderer, mode: (i32, i32), output: Transform, ops: &[SceneOp]) -> Img {
        let mut t = etna_util::gbm_dmabuf(Fourcc::Argb8888, mode.0 as u32, mode.1 as u32).unwrap();
        etna_util::write_dmabuf(&t, &Img::filled(mode.0 as usize, mode.1 as usize, SENTINEL));
        render_scene(r, &mut t, mode.into(), output, ops).unwrap_or_else(|e| panic!("render_scene: {e:?}"));
        etna_util::read_dmabuf(&t)
    }

    fn logical(output: Transform, mode: (i32, i32)) -> (i32, i32) {
        let s = output.transform_size(Size::<i32, Physical>::from(mode));
        (s.w, s.h)
    }

    fn clear_all(output: Transform, mode: (i32, i32)) -> SceneOp {
        let (w, h) = logical(output, mode);
        SceneOp::Clear {
            argb: BG,
            rects: vec![(0, 0, w, h)],
        }
    }

    fn whole(img: &Img) -> (f64, f64, f64, f64) {
        (0.0, 0.0, img.w as f64, img.h as f64)
    }

    /// A draw of all of `img` (imported as `fourcc`) onto `dst`, damaged everywhere.
    fn texture(
        img: &Img,
        fourcc: Fourcc,
        dst: (i32, i32, i32, i32),
        opaque: Vec<(i32, i32, i32, i32)>,
        alpha: f32,
    ) -> SceneOp {
        SceneOp::Texture {
            img: img.clone(),
            fourcc,
            src: whole(img),
            dst,
            damage: vec![(0, 0, dst.2, dst.3)],
            opaque,
            transform: Transform::Normal,
            alpha,
        }
    }

    fn inside(x: usize, y: usize, r: (i32, i32, i32, i32)) -> bool {
        let (x, y) = (x as i32, y as i32);
        x >= r.0 && y >= r.1 && x < r.0 + r.2 && y < r.1 + r.3
    }

    /// `base` with `img` written (not blended) at `at`.
    fn placed(base: &Img, img: &Img, at: (i32, i32)) -> Img {
        let mut out = base.clone();
        out.blend_from(img, false, (0, 0, img.w as i32, img.h as i32), at, 255, false);
        out
    }

    /// `img` filtered through `chain` then onto `dst_w`×`dst_h`, each pass modelled on the
    /// previous pass's model output (the hardware's intermediates are 8-bit ARGB scratch).
    fn chain_model(img: &Img, chain: &[(i32, i32)], dst_w: i32, dst_h: i32) -> Img {
        let mut cur = img.clone();
        for &(w, h) in chain.iter().chain([(dst_w, dst_h)].iter()) {
            cur = ref_scale_bilinear_hw(&cur, whole(&cur), w, h);
        }
        cur
    }

    #[track_caller]
    fn assert_alpha_ff(img: &Img, area: (i32, i32, i32, i32), what: &str) {
        for y in area.1..area.1 + area.3 {
            for x in area.0..area.0 + area.2 {
                let p = img.get(x as usize, y as usize);
                assert_eq!(p >> 24, 0xff, "{what}: alpha at ({x},{y}) is {p:#010x}");
            }
        }
    }

    /// Per-channel absolute differences of `a` and `b` inside `area`: (mean, max).
    fn stats_in(a: &Img, b: &Img, area: (i32, i32, i32, i32)) -> (f64, u32) {
        let crop = |img: &Img| {
            Img::new(area.2 as usize, area.3 as usize, |x, y| {
                img.get(x + area.0 as usize, y + area.1 as usize)
            })
        };
        diff_stats(&crop(a), &crop(b), |_, _| true)
    }

    #[allow(clippy::disallowed_macros)] // measured diffs go to the report
    fn log(what: &str, msg: &str) {
        eprintln!("COVERAGE {what}: {msg}");
    }

    /// Premultiplied and translucent (alpha 64–255 along x), colour along x and y, and blue
    /// 50-px bands so the 1/8 passes have edges to filter.
    fn chain_source() -> Img {
        let (w, h) = CHAIN_SRC;
        Img::new(w, h, |x, y| {
            let a = 64 + (x * 191 / (w - 1)) as u32;
            let c = |v: usize| v as u32 * a / 255;
            a << 24 | c(x * 255 / (w - 1)) << 16 | c(y * 255 / (h - 1)) << 8 | c((x / 50 + y) % 2 * 200 + 30)
        })
    }

    /// The chain the 2000×8 → 4×8 draw takes, asserted to have at least two intermediates.
    fn chain() -> Vec<(i32, i32)> {
        let (sw, sh) = CHAIN_SRC;
        let chain = test_support::filter_chain(sw as f64, sh as f64, CHAIN_DST.2, CHAIN_DST.3)
            .expect("2000x8 -> 4x8 is plannable");
        assert!(chain.len() >= 2, "expected >= 2 intermediates, got {chain:?}");
        chain
    }

    /// A translucent 2000×8 ARGB source onto 4×8, blended: three passes (two scratch
    /// intermediates), within 3 per pass of the model applied pass by pass.
    #[test]
    fn chain_three_pass() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let chain = chain();
        let img = chain_source();
        let got = scene(
            &mut r,
            CHAIN_MODE,
            Transform::Normal,
            &[
                clear_all(Transform::Normal, CHAIN_MODE),
                texture(&img, Fourcc::Argb8888, CHAIN_DST, vec![], 1.0),
            ],
        );
        let scaled = chain_model(&img, &chain, CHAIN_DST.2, CHAIN_DST.3);
        let mut want = Img::filled(CHAIN_MODE.0 as usize, CHAIN_MODE.1 as usize, BG);
        etna_util::ref_over_premul_alpha(&mut want, &scaled, (CHAIN_DST.0, CHAIN_DST.1), 255);
        let passes = chain.len() + 1;
        let (mean, max) = stats_in(&got, &want, CHAIN_DST);
        log(
            "chain_three_pass",
            &format!("chain {chain:?}, {passes} passes: mean {mean:.3} max {max}"),
        );
        assert_close(&got, &want, 3 * passes as u8, &format!("chain {chain:?}"));
    }

    /// The same chained draw from an XRGB source whose X byte is 0: alpha 0xff everywhere it
    /// drew, and bit-exact to the same RGB drawn from an opaque ARGB source.
    #[test]
    fn chain_xrgb_opaque() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        chain();
        let (w, h) = CHAIN_SRC;
        let rgb = Img::new(w, h, |x, y| {
            ((x * 255 / (w - 1)) as u32) << 16
                | ((y * 255 / (h - 1)) as u32) << 8
                | ((x / 50 + y) % 2 * 200 + 30) as u32
        });
        let argb = etna_util::opaque(&rgb);
        let full = vec![(0, 0, CHAIN_DST.2, CHAIN_DST.3)];
        // No clear: the SENTINEL's alpha 0 shows any pixel written without alpha 0xff.
        let xrgb = scene(
            &mut r,
            CHAIN_MODE,
            Transform::Normal,
            &[texture(&rgb, Fourcc::Xrgb8888, CHAIN_DST, full.clone(), 1.0)],
        );
        let opaque = scene(
            &mut r,
            CHAIN_MODE,
            Transform::Normal,
            &[texture(&argb, Fourcc::Argb8888, CHAIN_DST, full, 1.0)],
        );
        assert_alpha_ff(&xrgb, CHAIN_DST, "xrgb chain");
        assert_close(&xrgb, &opaque, 0, "xrgb chain vs argb-opaque chain");
    }

    /// A SUPER_TILED XRGB source (X = 0, drawn by GLES) at 0.75× faded to 0.6: bit-exact to
    /// the same draw from a LINEAR XRGB copy, and within 4 of the fade model.
    #[test]
    fn tiled_xrgb_fade() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (w, h) = (160, 120);
        let rects: Vec<_> = etna_util::block_rects(w, h, 5, 4)
            .into_iter()
            .map(|(x, y, bw, bh, c)| (x, y, bw, bh, c & 0x00ff_ffff))
            .collect();
        let tiled = etna_util::gles_pattern(Modifier::Vivante_super_tiled, w, h, &rects)
            .unwrap_or_else(|e| panic!("super-tiled source: {e}"));
        let blocks = etna_util::blocks(w as usize, h as usize, 5, 4);
        let img = Img::new(blocks.w, blocks.h, |x, y| blocks.get(x, y) & 0x00ff_ffff);
        // GLES really wrote X = 0: read as ARGB and copied 1:1, it shows alpha 0.
        let raw = scene(
            &mut r,
            (w, h),
            Transform::Normal,
            &[SceneOp::Dmabuf {
                dmabuf: tiled.clone(),
                src: (0.0, 0.0, w as f64, h as f64),
                dst: (0, 0, w, h),
                damage: vec![(0, 0, w, h)],
                opaque: vec![(0, 0, w, h)],
                transform: Transform::Normal,
                alpha: 1.0,
            }],
        );
        assert_close(&raw, &img, 0, "super-tiled source holds X = 0");
        let tiled = etna_util::with_fourcc(&tiled, Fourcc::Xrgb8888);
        let linear = etna_util::gbm_dmabuf(Fourcc::Xrgb8888, w as u32, h as u32).unwrap();
        etna_util::write_dmabuf(&linear, &img);
        let mode = (140, 100);
        let dst = (5, 4, 120, 90);
        let draw = |r: &mut EtnaRenderer, d: &smithay::backend::allocator::dmabuf::Dmabuf| {
            scene(
                r,
                mode,
                Transform::Normal,
                &[
                    clear_all(Transform::Normal, mode),
                    SceneOp::Dmabuf {
                        dmabuf: d.clone(),
                        src: (0.0, 0.0, w as f64, h as f64),
                        dst,
                        damage: vec![(0, 0, dst.2, dst.3)],
                        opaque: vec![],
                        transform: Transform::Normal,
                        alpha: 0.6,
                    },
                ],
            )
        };
        let want = draw(&mut r, &linear);
        let got = draw(&mut r, &tiled);
        assert_close(&got, &want, 0, "super-tiled xrgb fade vs linear");
        let scaled = ref_scale_bilinear_hw(&etna_util::opaque(&img), whole(&img), dst.2, dst.3);
        let mut model = Img::filled(mode.0 as usize, mode.1 as usize, BG);
        etna_util::ref_over_premul_alpha(&mut model, &scaled, (dst.0, dst.1), 153);
        let (mean, max) = stats_in(&want, &model, dst);
        log(
            "tiled_xrgb_fade",
            &format!("linear vs model: mean {mean:.3} max {max}"),
        );
        assert_close(&want, &model, 4, "linear xrgb fade vs model");
    }

    /// A translucent ARGB source at 1.5× with an opaque region over the left half of dst: the
    /// left half copied (bit-exact to the copy-only draw), the right half blended (within 3 of
    /// the OVER model, and bit-exact to the blend-only draw), so no seam column between them.
    #[test]
    fn scaled_mixed_copy_blend() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let img = Img::new(80, 60, |x, y| {
            let a = 60 + (x * 120 / 79 + y * 60 / 59) as u32;
            let c = |v: usize| (v as u32 % 256) * a / 255;
            a << 24 | c(x * 3 + y) << 16 | c(y * 4) << 8 | c(255 - x * 2)
        });
        let mode = (130, 100);
        let dst = (4, 3, 120, 90);
        let draw = |r: &mut EtnaRenderer, opaque: Vec<(i32, i32, i32, i32)>| {
            scene(
                r,
                mode,
                Transform::Normal,
                &[
                    clear_all(Transform::Normal, mode),
                    texture(&img, Fourcc::Argb8888, dst, opaque, 1.0),
                ],
            )
        };
        let mixed = draw(&mut r, vec![(0, 0, 60, 90)]);
        let copy_only = draw(&mut r, vec![(0, 0, 120, 90)]);
        let blend_only = draw(&mut r, vec![]);
        let (left, right) = ((4, 3, 60, 90), (64, 3, 60, 90));

        let scaled = ref_scale_bilinear_hw(&img, whole(&img), dst.2, dst.3);
        let bg = Img::filled(mode.0 as usize, mode.1 as usize, BG);
        let copy_model = placed(&bg, &scaled, (dst.0, dst.1));
        let mut over_model = bg.clone();
        etna_util::ref_over_premul_alpha(&mut over_model, &scaled, (dst.0, dst.1), 255);

        assert_close_where(&mixed, &copy_only, 0, "left half vs copy-only", |x, y| {
            inside(x, y, left)
        });
        assert_close_where(&mixed, &blend_only, 0, "right half vs blend-only", |x, y| {
            inside(x, y, right)
        });
        let (mean, max) = stats_in(&mixed, &over_model, right);
        log(
            "scaled_mixed_copy_blend",
            &format!("right half vs over model: mean {mean:.3} max {max}"),
        );
        assert_close_where(&mixed, &over_model, 3, "right half vs over model", |x, y| {
            inside(x, y, right)
        });
        assert_close_where(&mixed, &copy_model, 3, "left half vs copy model", |x, y| {
            inside(x, y, left)
        });
        assert_close_where(&mixed, &bg, 0, "outside dst", |x, y| !inside(x, y, dst));
    }

    /// XRGB (X = 0) at 0.5× under `_90`: alpha 0xff everywhere it drew, and bit-exact to the
    /// `Normal` draw rotated on the CPU.
    #[test]
    fn xrgb_filter_rotate_opaque() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let rgb = Img::new(90, 70, |x, y| {
            ((x * 3) as u32 % 256) << 16 | ((y * 5) as u32 % 256) << 8 | ((x ^ y) as u32 % 256)
        });
        let size = (45, 35);
        // No clear: the SENTINEL's alpha 0 shows any pixel written without alpha 0xff.
        let normal = scene(
            &mut r,
            size,
            Transform::Normal,
            &[texture(
                &rgb,
                Fourcc::Xrgb8888,
                (0, 0, size.0, size.1),
                vec![],
                1.0,
            )],
        );
        assert_alpha_ff(&normal, (0, 0, size.0, size.1), "Normal");
        let t = Transform::_90;
        let mode = (50, 60);
        let dst = (2, 3, size.0, size.1);
        let got = scene(
            &mut r,
            mode,
            t,
            &[texture(&rgb, Fourcc::Xrgb8888, dst, vec![], 1.0)],
        );
        let area = etna_util::transform_rect(t, dst, logical(t, mode));
        let bg = Img::filled(mode.0 as usize, mode.1 as usize, SENTINEL);
        let want = placed(&bg, &etna_util::ref_transform(&normal, t), (area.0, area.1));
        assert_alpha_ff(&got, area, "_90");
        assert_close(&got, &want, 0, "_90 vs rotated Normal");
    }

    /// The `chain_three_pass` draw under `Flipped90`: bit-exact to the `Normal` chained draw
    /// rotated on the CPU.
    #[test]
    fn chain_transformed() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        chain();
        let img = chain_source();
        let size = (CHAIN_DST.2, CHAIN_DST.3);
        let normal = scene(
            &mut r,
            size,
            Transform::Normal,
            &[
                clear_all(Transform::Normal, size),
                texture(&img, Fourcc::Argb8888, (0, 0, size.0, size.1), vec![], 1.0),
            ],
        );
        let t = Transform::Flipped90;
        let got = scene(
            &mut r,
            CHAIN_MODE,
            t,
            &[
                clear_all(t, CHAIN_MODE),
                texture(&img, Fourcc::Argb8888, CHAIN_DST, vec![], 1.0),
            ],
        );
        let area = etna_util::transform_rect(t, CHAIN_DST, logical(t, CHAIN_MODE));
        let bg = Img::filled(CHAIN_MODE.0 as usize, CHAIN_MODE.1 as usize, BG);
        let want = placed(&bg, &etna_util::ref_transform(&normal, t), (area.0, area.1));
        assert_close(&got, &want, 0, "Flipped90 chain vs rotated Normal");
    }

    /// An NV12 2000×8 source onto 4×8: the chain's first pass converts YUV to RGB, the later
    /// ones read ARGB scratch. Within 3 per pass of the model applied pass by pass to the CPU
    /// conversion; alpha 0xff everywhere it drew.
    #[test]
    fn yuv_chain_device() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let chain = chain();
        let (w, h) = CHAIN_SRC;
        let l = YuvLayout::packed(Fourcc::Nv12, w as u32, h as u32);
        let d = etna_util::yuv_dmabuf(&l).unwrap_or_else(|e| panic!("{l:?}: {e}"));
        etna_util::write_yuv(&d, &l, 17);
        let img = etna_util::ref_yuv(&l, 17);
        let got = scene(
            &mut r,
            CHAIN_MODE,
            Transform::Normal,
            &[SceneOp::Dmabuf {
                dmabuf: d,
                src: whole(&img),
                dst: CHAIN_DST,
                damage: vec![(0, 0, CHAIN_DST.2, CHAIN_DST.3)],
                opaque: vec![],
                transform: Transform::Normal,
                alpha: 1.0,
            }],
        );
        let scaled = chain_model(&img, &chain, CHAIN_DST.2, CHAIN_DST.3);
        let bg = Img::filled(CHAIN_MODE.0 as usize, CHAIN_MODE.1 as usize, SENTINEL);
        let want = placed(&bg, &scaled, (CHAIN_DST.0, CHAIN_DST.1));
        let passes = chain.len() + 1;
        let (mean, max) = stats_in(&got, &want, CHAIN_DST);
        log(
            "yuv_chain_device",
            &format!("chain {chain:?}, {passes} passes: mean {mean:.3} max {max}"),
        );
        assert_alpha_ff(&got, CHAIN_DST, "nv12 chain");
        assert_close(&got, &want, 3 * passes as u8, &format!("nv12 chain {chain:?}"));
    }

    fn prect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Physical> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    fn brect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, BufferCoord> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    /// Mapped bytes as a `w`×`h` image, asserting the rows are tightly packed (`w·4`).
    #[track_caller]
    fn tight_pixels(bytes: &[u8], w: usize, h: usize, what: &str) -> Img {
        assert_eq!(
            bytes.len(),
            w * h * 4,
            "{what}: mapping is not {w}x{h} tightly packed"
        );
        let px = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Img { w, h, px }
    }

    /// An XRGB LINEAR dmabuf framebuffer holding X = 0, blitted whole into an ARGB `Offscreen`
    /// buffer and read with `copy_framebuffer` as ARGB8888: alpha 0xff everywhere, RGB exact.
    #[test]
    fn blit_xrgb_into_argb_is_opaque() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (w, h) = (97, 61);
        let u = etna_util::unique(w as usize, h as usize);
        let img = Img::new(u.w, u.h, |x, y| u.get(x, y) & 0x00ff_ffff);
        let mut a = etna_util::gbm_dmabuf(Fourcc::Xrgb8888, w as u32, h as u32).unwrap();
        etna_util::write_dmabuf(&a, &img);
        let mut buf: EtnaBuffer =
            Offscreen::<EtnaBuffer>::create_buffer(&mut r, Fourcc::Argb8888, (w, h).into()).unwrap();
        let mapping = {
            let fa = r.bind(&mut a).unwrap();
            let mut fb = r.bind(&mut buf).unwrap();
            // Not waited for: copy_framebuffer waits for the blit itself.
            let _sync = r
                .blit(
                    &fa,
                    &mut fb,
                    prect(0, 0, w, h),
                    prect(0, 0, w, h),
                    TextureFilter::Nearest,
                )
                .unwrap();
            r.copy_framebuffer(&fb, brect(0, 0, w, h), Fourcc::Argb8888)
                .unwrap()
        };
        assert_eq!(TextureMapping::format(&mapping), Fourcc::Argb8888);
        let got = tight_pixels(
            r.map_texture(&mapping).unwrap(),
            w as usize,
            h as usize,
            "blit capture",
        );
        assert_close(&got, &etna_util::opaque(&img), 0, "xrgb -> argb offscreen blit");
    }

    /// `Offscreen` buffers of ARGB8888 and XRGB8888, 97×61 (a stride with padding): cleared,
    /// one opaque and one translucent solid drawn, then `copy_framebuffer` of the whole buffer
    /// and of a 13×7 region at (5, 3) (which sees the background and both solids). Bytes match
    /// the model, rows are tightly packed, and the other format is refused.
    #[test]
    fn offscreen_capture_formats() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        let (w, h) = (97, 61);
        let opaque = ((8, 5, 40, 30), 0xff33_6699u32);
        let translucent = ((14, 8, 60, 35), 0x8040_2010u32);
        let region = (5, 3, 13, 7);
        let want = Img::new(w as usize, h as usize, |x, y| {
            let mut p = BG;
            if inside(x, y, opaque.0) {
                p = opaque.1;
            }
            if inside(x, y, translucent.0) {
                p = etna_util::over_premul(translucent.1, p, 255);
            }
            p
        });
        for (fourcc, other) in [
            (Fourcc::Argb8888, Fourcc::Xrgb8888),
            (Fourcc::Xrgb8888, Fourcc::Argb8888),
        ] {
            let mut buf: EtnaBuffer =
                Offscreen::<EtnaBuffer>::create_buffer(&mut r, fourcc, (w, h).into()).unwrap();
            let fb = {
                let mut fb = r.bind(&mut buf).unwrap();
                let mut f = r.render(&mut fb, (w, h).into(), Transform::Normal).unwrap();
                f.clear(etna_util::color(BG), &[prect(0, 0, w, h)]).unwrap();
                for ((x, y, rw, rh), c) in [opaque, translucent] {
                    f.draw_solid(prect(x, y, rw, rh), &[prect(0, 0, rw, rh)], etna_util::color(c))
                        .unwrap();
                }
                // Not waited for: copy_framebuffer waits for the GPU itself.
                let _not_waited = f.finish().unwrap();
                fb
            };
            let m = r.copy_framebuffer(&fb, brect(0, 0, w, h), fourcc).unwrap();
            assert_eq!(
                (m.width(), m.height(), TextureMapping::format(&m)),
                (w as u32, h as u32, fourcc)
            );
            let all = tight_pixels(
                r.map_texture(&m).unwrap(),
                w as usize,
                h as usize,
                &format!("{fourcc:?} whole"),
            );
            // The translucent solid's OVER rounds within 1 (`draw_solid_translucent_blends`).
            assert_close(&all, &want, 1, &format!("{fourcc:?} whole buffer"));
            assert_close_where(
                &all,
                &want,
                0,
                &format!("{fourcc:?} outside the blend"),
                |x, y| !inside(x, y, translucent.0),
            );

            let (rx, ry, rw, rh) = region;
            let m = r.copy_framebuffer(&fb, brect(rx, ry, rw, rh), fourcc).unwrap();
            assert_eq!((m.width(), m.height()), (rw as u32, rh as u32));
            let part = tight_pixels(
                r.map_texture(&m).unwrap(),
                rw as usize,
                rh as usize,
                &format!("{fourcc:?} region"),
            );
            let crop = Img::new(rw as usize, rh as usize, |x, y| {
                all.get(x + rx as usize, y + ry as usize)
            });
            assert_close(&part, &crop, 0, &format!("{fourcc:?} region vs whole"));
            let seen: std::collections::HashSet<u32> = part.px.iter().copied().collect();
            assert!(
                seen.len() >= 3,
                "{fourcc:?} region sees bg and both solids: {seen:x?}"
            );

            assert!(
                matches!(
                    r.copy_framebuffer(&fb, brect(0, 0, w, h), other),
                    Err(EtnaError::UnsupportedFormat(f)) if f == other
                ),
                "{fourcc:?} buffer read as {other:?}"
            );
        }
    }
}
