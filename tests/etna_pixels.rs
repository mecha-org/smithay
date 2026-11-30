//! Device tests for the etnaviv 2D renderer. They run on the Comet through
//! `bench/g2d/run-etna-tests.sh` and skip on machines without a 2D core.
#![cfg(feature = "renderer_etna")]

mod etna_util;

use std::path::PathBuf;

use smithay::backend::renderer::{
    etna::test_support::{
        Bo, CmdBuf, Device, GL_FLUSH_CACHE, GL_FLUSH_CACHE_PE2D, PREP_READ, PREP_WRITE, find_2d_device,
    },
    sync::Fence,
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
