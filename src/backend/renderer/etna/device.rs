//! The 2D core: probe, device/pipe/stream, buffer objects and submit.

use std::{
    fs::OpenOptions,
    os::{
        fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
        unix::fs::OpenOptionsExt,
    },
    path::PathBuf,
    ptr::{self, NonNull},
};

use tracing::{debug, warn};

use super::{
    EtnaError,
    cmd::CmdBuf,
    fence::SyncFileFence,
    ffi::{self, Lib},
};

/// Command stream size in 32-bit words.
pub(crate) const STREAM_WORDS: u32 = 0x10000;
/// Words libdrm keeps free at the end of a stream for the kernel's LINK.
const END_CLEARANCE: u32 = 2;
/// Cores probed per render node.
const MAX_CORES: u32 = 4;

/// `etna_bo_cpu_prep` for reading.
pub const PREP_READ: u32 = ffi::DRM_ETNA_PREP_READ;
/// `etna_bo_cpu_prep` for writing.
pub const PREP_WRITE: u32 = ffi::DRM_ETNA_PREP_WRITE;

/// Borrowed fd that speaks the DRM basic ioctls (for the driver name).
struct DrmFd<'a>(BorrowedFd<'a>);
impl AsFd for DrmFd<'_> {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0
    }
}
impl drm::Device for DrmFd<'_> {}

fn is_etnaviv(fd: BorrowedFd<'_>) -> bool {
    use drm::Device as _;
    DrmFd(fd)
        .get_driver()
        .map(|d| d.name() == "etnaviv")
        .unwrap_or(false)
}

/// First core of `dev` with the 2D pipe and without the 3D pipe; the same rule as g2d-probe `g2d_open`.
/// Returns the core index and its `etna_gpu`, which the caller owns.
fn probe_core(lib: &Lib, dev: *mut ffi::etna_device) -> Result<Option<(u32, *mut ffi::etna_gpu)>, EtnaError> {
    for core in 0..MAX_CORES {
        // SAFETY: dev is a live etna_device.
        let gpu = unsafe { (lib.etna_gpu_new)(dev, core) };
        if gpu.is_null() {
            break; // no such core
        }
        let mut f0 = 0u64;
        // SAFETY: gpu is live; f0 outlives the call.
        let ret = unsafe { (lib.etna_gpu_get_param)(gpu, ffi::ETNA_GPU_FEATURES_0, &mut f0) };
        if ret != 0 {
            unsafe { (lib.etna_gpu_del)(gpu) };
            return Err(EtnaError::Device("etna_gpu_get_param(FEATURES_0)"));
        }
        if f0 & ffi::CHIP_FEATURES_PIPE_2D != 0 && f0 & ffi::CHIP_FEATURES_PIPE_3D == 0 {
            return Ok(Some((core, gpu)));
        }
        unsafe { (lib.etna_gpu_del)(gpu) };
    }
    Ok(None)
}

fn render_nodes() -> Vec<PathBuf> {
    let Ok(dir) = std::fs::read_dir("/dev/dri") else {
        return Vec::new();
    };
    let mut nodes: Vec<(u32, PathBuf)> = dir
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name();
            let n = name.to_str()?.strip_prefix("renderD")?.parse().ok()?;
            Some((n, e.path()))
        })
        .collect();
    nodes.sort();
    nodes.into_iter().map(|(_, p)| p).collect()
}

/// Find the first etnaviv render node with a 2D-only core.
///
/// Returns `Ok(None)` when libdrm_etnaviv is missing or no node has such a core,
/// and `Err` only for unexpected ioctl failures.
pub fn find_2d_device() -> Result<Option<(OwnedFd, PathBuf)>, EtnaError> {
    let lib = match ffi::lib() {
        Ok(lib) => lib,
        Err(err) => {
            debug!(?err, "etnaviv 2D renderer unavailable");
            return Ok(None);
        }
    };
    for path in render_nodes() {
        let Ok(file) = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(rustix::fs::OFlags::CLOEXEC.bits() as i32)
            .open(&path)
        else {
            continue;
        };
        let fd = OwnedFd::from(file);
        if !is_etnaviv(fd.as_fd()) {
            continue;
        }
        // SAFETY: fd is a valid etnaviv render node; the dup is owned by the etna_device.
        let dev = unsafe { (lib.etna_device_new_dup)(fd.as_raw_fd()) };
        if dev.is_null() {
            return Err(EtnaError::Device("etna_device_new"));
        }
        let found = probe_core(lib, dev);
        if let Ok(Some((_, gpu))) = found {
            unsafe { (lib.etna_gpu_del)(gpu) };
        }
        unsafe { (lib.etna_device_del)(dev) };
        if found?.is_some() {
            return Ok(Some((fd, path)));
        }
    }
    Ok(None)
}

/// An etnaviv 2D core with its pipe and command stream.
#[derive(Debug)]
pub struct Device {
    lib: &'static Lib,
    fd: OwnedFd,
    dev: *mut ffi::etna_device,
    gpu: *mut ffi::etna_gpu,
    pipe: *mut ffi::etna_pipe,
    stream: *mut ffi::etna_cmd_stream,
    core: u32,
    model: u32,
    revision: u32,
    features: [u64; 7],
}

// SAFETY: the libdrm objects are only touched through `&mut self` (stream) or
// libdrm's own table lock (bo/device refcounts); nothing is thread-local.
unsafe impl Send for Device {}

impl Device {
    /// Open the first 2D-only core of the etnaviv render node `fd`.
    pub fn new(fd: OwnedFd) -> Result<Device, EtnaError> {
        let lib = ffi::lib()?;
        let mut d = Device {
            lib,
            fd,
            dev: ptr::null_mut(),
            gpu: ptr::null_mut(),
            pipe: ptr::null_mut(),
            stream: ptr::null_mut(),
            core: 0,
            model: 0,
            revision: 0,
            features: [0; 7],
        };
        // SAFETY: the etna_device owns a dup of fd, so its lifetime is independent of `d.fd`.
        d.dev = unsafe { (lib.etna_device_new_dup)(d.fd.as_raw_fd()) };
        if d.dev.is_null() {
            return Err(EtnaError::Device("etna_device_new"));
        }
        let (core, gpu) = probe_core(lib, d.dev)?.ok_or(EtnaError::NoCore)?;
        d.core = core;
        d.gpu = gpu;
        let param = |p| {
            let mut v = 0u64;
            // SAFETY: gpu is live.
            match unsafe { (lib.etna_gpu_get_param)(gpu, p, &mut v) } {
                0 => Ok(v),
                _ => Err(EtnaError::Device("etna_gpu_get_param")),
            }
        };
        d.model = param(ffi::ETNA_GPU_MODEL)? as u32;
        d.revision = param(ffi::ETNA_GPU_REVISION)? as u32;
        for (i, f) in d.features.iter_mut().enumerate() {
            *f = param(ffi::ETNA_GPU_FEATURES_0 + i as i32)?;
        }
        // SAFETY: gpu is live.
        d.pipe = unsafe { (lib.etna_pipe_new)(gpu, ffi::ETNA_PIPE_2D) };
        if d.pipe.is_null() {
            return Err(EtnaError::Device("etna_pipe_new"));
        }
        // SAFETY: pipe is live; no reset callback.
        d.stream = unsafe { (lib.etna_cmd_stream_new)(d.pipe, STREAM_WORDS, None, ptr::null_mut()) };
        if d.stream.is_null() {
            return Err(EtnaError::Device("etna_cmd_stream_new"));
        }
        debug!(
            core = d.core,
            model = format_args!("{:#x}", d.model),
            revision = format_args!("{:#x}", d.revision),
            "etnaviv 2D core"
        );
        Ok(d)
    }

    /// The render node fd.
    pub fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// Core index on the render node.
    pub fn core(&self) -> u32 {
        self.core
    }

    /// `ETNA_GPU_MODEL`, e.g. `0x520`.
    pub fn model(&self) -> u32 {
        self.model
    }

    /// `ETNA_GPU_REVISION`, e.g. `0x5341`.
    pub fn revision(&self) -> u32 {
        self.revision
    }

    /// `ETNA_GPU_FEATURES_0..=6`.
    pub fn features(&self) -> &[u64; 7] {
        &self.features
    }

    /// Copy `cmd` into the stream, patch its relocations and submit it to the 2D pipe.
    /// Never passes an in-fence; returns the job's `sync_file` out-fence.
    pub fn submit(&mut self, cmd: &CmdBuf) -> Result<SyncFileFence, EtnaError> {
        let lib = self.lib;
        if cmd.words.is_empty() {
            return Err(EtnaError::Unsupported("empty command buffer"));
        }
        if cmd.words.len() > (STREAM_WORDS - END_CLEARANCE) as usize {
            return Err(EtnaError::TooLarge);
        }
        let mut prev = None;
        for r in &cmd.relocs {
            if r.word >= cmd.words.len() || r.bo.0 >= cmd.bos.len() || prev.is_some_and(|p| r.word <= p) {
                return Err(EtnaError::Unsupported("bad relocation"));
            }
            prev = Some(r.word);
        }

        // SAFETY: stream is live and STREAM_WORDS long; offset is 0 after every flush.
        let stream = unsafe { &mut *self.stream };
        debug_assert_eq!(stream.offset, 0);
        let mut relocs = cmd.relocs.iter().peekable();
        for (i, &w) in cmd.words.iter().enumerate() {
            stream.offset = i as u32;
            match relocs.next_if(|r| r.word == i) {
                Some(r) => {
                    let reloc = ffi::etna_reloc {
                        bo: cmd.bos[r.bo.0].ptr.as_ptr(),
                        flags: ffi::ETNA_RELOC_READ | if r.write { ffi::ETNA_RELOC_WRITE } else { 0 },
                        offset: r.offset,
                    };
                    // SAFETY: emits the placeholder word at `offset` and records the bo; the bo is kept
                    // alive by `cmd` for the duration of this call and by the kernel afterwards.
                    unsafe { (lib.etna_cmd_stream_reloc)(self.stream, &reloc) };
                }
                // SAFETY: i < STREAM_WORDS.
                None => unsafe { *stream.buffer.add(i) = w },
            }
        }
        stream.offset = cmd.words.len() as u32;

        let mut out: i32 = -1;
        // SAFETY: stream is live; out outlives the call.
        unsafe { (lib.etna_cmd_stream_flush2)(self.stream, -1, &mut out) };
        // libdrm reports a failed submit only by leaving req.fence_fd at 0, so an fd 0 must be checked.
        if out < 0 || (out == 0 && !is_sync_file(out)) {
            warn!(out, "etnaviv submit failed");
            return Err(EtnaError::Submit(out));
        }
        // SAFETY: on success the kernel handed us a fresh sync_file fd.
        Ok(SyncFileFence(unsafe { OwnedFd::from_raw_fd(out) }))
    }
}

fn is_sync_file(fd: i32) -> bool {
    std::fs::read_link(format!("/proc/self/fd/{fd}"))
        .map(|p| p.as_os_str() == "anon_inode:sync_file")
        .unwrap_or(false)
}

impl Drop for Device {
    fn drop(&mut self) {
        let lib = self.lib;
        // SAFETY: each pointer is either null or owned by us; children go before parents.
        unsafe {
            if !self.stream.is_null() {
                (lib.etna_cmd_stream_del)(self.stream);
            }
            if !self.pipe.is_null() {
                (lib.etna_pipe_del)(self.pipe);
            }
            if !self.gpu.is_null() {
                (lib.etna_gpu_del)(self.gpu);
            }
            if !self.dev.is_null() {
                (lib.etna_device_del)(self.dev);
            }
        }
    }
}

/// An etnaviv buffer object. Holds its own reference on the etna_device.
#[derive(Debug)]
pub struct Bo {
    lib: &'static Lib,
    ptr: NonNull<ffi::etna_bo>,
    size: u32,
}

// SAFETY: libdrm_etnaviv serialises bo refcounting and the handle table with its table lock.
unsafe impl Send for Bo {}
unsafe impl Sync for Bo {}

impl Bo {
    fn wrap(lib: &'static Lib, ptr: *mut ffi::etna_bo, what: &'static str) -> Result<Bo, EtnaError> {
        let ptr = NonNull::new(ptr).ok_or(EtnaError::Device(what))?;
        // SAFETY: ptr is a live bo.
        let size = unsafe { (lib.etna_bo_size)(ptr.as_ptr()) };
        Ok(Bo { lib, ptr, size })
    }

    /// Allocate a write-combined BO of at least `size` bytes.
    pub fn new(dev: &Device, size: u32) -> Result<Bo, EtnaError> {
        // SAFETY: dev.dev is live.
        let ptr = unsafe { (dev.lib.etna_bo_new)(dev.dev, size, ffi::DRM_ETNA_GEM_CACHE_WC) };
        Self::wrap(dev.lib, ptr, "etna_bo_new")
    }

    /// Import a dmabuf. Importing the same buffer twice yields the same GEM object.
    pub fn from_dmabuf(dev: &Device, fd: BorrowedFd<'_>) -> Result<Bo, EtnaError> {
        // SAFETY: dev.dev is live; libdrm does not take ownership of fd.
        let ptr = unsafe { (dev.lib.etna_bo_from_dmabuf)(dev.dev, fd.as_raw_fd()) };
        Self::wrap(dev.lib, ptr, "etna_bo_from_dmabuf")
    }

    /// CPU mapping of the whole BO, or null if mapping failed.
    pub fn map(&self) -> *mut u8 {
        // SAFETY: ptr is live; libdrm caches the mapping for the BO's lifetime.
        unsafe { (self.lib.etna_bo_map)(self.ptr.as_ptr()) as *mut u8 }
    }

    /// Wait for the GPU and start CPU access ([`PREP_READ`] / [`PREP_WRITE`]).
    pub fn cpu_prep(&self, op: u32) -> Result<(), EtnaError> {
        // SAFETY: ptr is live.
        match unsafe { (self.lib.etna_bo_cpu_prep)(self.ptr.as_ptr(), op) } {
            0 => Ok(()),
            _ => Err(EtnaError::Device("etna_bo_cpu_prep")),
        }
    }

    /// End CPU access.
    pub fn cpu_fini(&self) {
        // SAFETY: ptr is live.
        unsafe { (self.lib.etna_bo_cpu_fini)(self.ptr.as_ptr()) }
    }

    /// Size in bytes.
    pub fn size(&self) -> u32 {
        self.size
    }
}

impl Drop for Bo {
    fn drop(&mut self) {
        // SAFETY: we own one reference.
        unsafe { (self.lib.etna_bo_del)(self.ptr.as_ptr()) }
    }
}
