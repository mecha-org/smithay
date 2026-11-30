//! Device tests for the etnaviv 2D renderer. They run on the Comet through
//! `bench/g2d/run-etna-tests.sh` and skip on machines without a 2D core.
#![cfg(feature = "renderer_etna")]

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
    utils::Rectangle,
};

use etna_util::skip;

#[test]
fn probe_finds_gc520l_core() {
    let Some(_r) = etna_util::renderer() else {
        return skip();
    };
    let Some((fd, path)) = find_2d_device().unwrap() else {
        return skip();
    };
    let dev = Device::new(fd).unwrap();
    assert_eq!(path, PathBuf::from("/dev/dri/renderD128"));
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
    fn import_dmabuf_rejects_nv12_without_submitting() {
        let Some(mut r) = etna_util::renderer() else {
            return skip();
        };
        // etnaviv's GBM may not allocate NV12; then describe an ARGB allocation as NV12.
        let nv12 = etna_util::gbm_dmabuf(Fourcc::Nv12, 64, 64).unwrap_or_else(|_| {
            let argb = etna_util::gbm_dmabuf(Fourcc::Argb8888, 64, 64).unwrap();
            let fd = Arc::new(argb.handles().next().unwrap().try_clone_to_owned().unwrap());
            let mut b = Dmabuf::builder((64, 64), Fourcc::Nv12, Modifier::Linear, DmabufFlags::empty());
            b.add_plane(fd.clone(), 0, 64);
            b.add_plane(fd, 64 * 64, 64);
            b.build().unwrap()
        });
        assert!(matches!(
            r.import_dmabuf(&nv12, None),
            Err(EtnaError::UnsupportedFormat(Fourcc::Nv12))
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
