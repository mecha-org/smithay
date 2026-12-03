//! A bounded pool of LINEAR ARGB8888 scratch surfaces: the de-tile target for filter blits from
//! tiled sources (the filter must never read tiled memory).
//!
//! A surface is handed out at most once per frame and again only after the fence of the frame
//! that last used it has signalled (checked without blocking); otherwise a new one is allocated.
//! [`ScratchPool::trim`] drops surfaces unused for [`IDLE_FRAMES`] frames and caps the pool at
//! [`MAX_ENTRIES`] surfaces or [`MAX_BYTES`], least recently used first. Dropping a surface a
//! submitted job still reads is safe: the kernel holds the BO until the job retires.

use std::sync::Arc;

use crate::backend::renderer::sync::SyncPoint;

use super::{
    EtnaError,
    cmd::Tiling,
    device::{Bo, Device},
    surface::{MAX_DIM, PixFormat, Surface},
};

/// Scratch sizes round up to multiples of this many pixels, so nearby sizes share surfaces.
const SIZE_ALIGN: u32 = 64;
/// Frames a surface may sit unused before [`ScratchPool::trim`] drops it.
pub(crate) const IDLE_FRAMES: u64 = 120;
/// Most surfaces the pool keeps.
pub(crate) const MAX_ENTRIES: usize = 8;
/// Most bytes the pool keeps.
pub(crate) const MAX_BYTES: u64 = 64 << 20;

#[derive(Debug)]
enum State {
    /// Handed out in the current frame; not yet submitted.
    Acquired,
    /// Read by a submitted frame that signals this fence when done.
    Submitted(SyncPoint),
}

#[derive(Debug)]
struct Entry<T> {
    item: T,
    width: u32,
    height: u32,
    bytes: u64,
    state: State,
    /// [`ScratchPool::frame`] when last handed out.
    last_used: u64,
}

impl<T> Entry<T> {
    fn is_free(&self) -> bool {
        match &self.state {
            State::Acquired => false,
            State::Submitted(fence) => fence.is_reached(),
        }
    }
}

/// The scratch pool; `T` is the pooled item (a [`Surface`] in the renderer, a stand-in in the
/// unit tests).
#[derive(Debug)]
pub(crate) struct ScratchPool<T = Arc<Surface>> {
    entries: Vec<Entry<T>>,
    /// Frames ended so far.
    frame: u64,
}

impl<T> Default for ScratchPool<T> {
    fn default() -> Self {
        ScratchPool {
            entries: Vec::new(),
            frame: 0,
        }
    }
}

impl<T: Clone> ScratchPool<T> {
    /// An item of at least `width`×`height`: the smallest free one that fits, or a new one of
    /// the size rounded up to [`SIZE_ALIGN`] from `alloc(width, height) -> (item, bytes)`.
    /// [`EtnaError::TooLarge`] for a side above [`MAX_DIM`], without allocating.
    pub(crate) fn acquire_with(
        &mut self,
        width: u32,
        height: u32,
        alloc: impl FnOnce(u32, u32) -> Result<(T, u64), EtnaError>,
    ) -> Result<T, EtnaError> {
        // Nothing above the 2D core's 8192 px reaches the allocator (or, through a surface,
        // the VR): the caller skips the draw.
        if width > MAX_DIM || height > MAX_DIM {
            return Err(EtnaError::TooLarge);
        }
        let (w, h) = (
            width.max(1).next_multiple_of(SIZE_ALIGN),
            height.max(1).next_multiple_of(SIZE_ALIGN),
        );
        let frame = self.frame;
        if let Some(e) = self
            .entries
            .iter_mut()
            .filter(|e| e.width >= w && e.height >= h && e.is_free())
            .min_by_key(|e| e.bytes)
        {
            e.state = State::Acquired;
            e.last_used = frame;
            return Ok(e.item.clone());
        }
        let (item, bytes) = alloc(w, h)?;
        self.entries.push(Entry {
            item: item.clone(),
            width: w,
            height: h,
            bytes,
            state: State::Acquired,
            last_used: frame,
        });
        Ok(item)
    }

    /// Tag everything handed out this frame with the frame's `fence`, then [`Self::trim`].
    pub(crate) fn end_frame(&mut self, fence: &SyncPoint) {
        for e in &mut self.entries {
            if matches!(e.state, State::Acquired) {
                e.state = State::Submitted(fence.clone());
            }
        }
        self.frame += 1;
        self.trim();
    }

    /// The frame's submit failed: forget what it acquired (a partial submit may still read it).
    pub(crate) fn abandon_frame(&mut self) {
        self.entries.retain(|e| !matches!(e.state, State::Acquired));
        self.frame += 1;
        self.trim();
    }

    /// Drop items unused for [`IDLE_FRAMES`] frames, then keep the most recently used ones that
    /// fit in [`MAX_ENTRIES`] items and [`MAX_BYTES`], skipping any that would overflow the bytes.
    pub(crate) fn trim(&mut self) {
        let frame = self.frame;
        self.entries.retain(|e| frame - e.last_used < IDLE_FRAMES);
        self.entries.sort_by_key(|e| std::cmp::Reverse(e.last_used));
        // An item that does not fit the budget is dropped; older, smaller ones may still fit.
        let (mut bytes, mut keep) = (0, 0);
        self.entries.retain(|e| {
            if keep == MAX_ENTRIES || bytes + e.bytes > MAX_BYTES {
                return false;
            }
            bytes += e.bytes;
            keep += 1;
            true
        });
    }

    /// Items in the pool.
    #[cfg(any(test, feature = "renderer_test"))]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// The largest width and the largest height of the items in the pool (`(0, 0)` if empty).
    #[cfg(feature = "renderer_test")]
    pub(crate) fn max_size(&self) -> (u32, u32) {
        self.entries
            .iter()
            .fold((0, 0), |(w, h), e| (w.max(e.width), h.max(e.height)))
    }

    /// Bytes in the pool.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }
}

impl ScratchPool<Arc<Surface>> {
    /// A LINEAR ARGB8888 surface of at least `width`×`height` on `dev` (see
    /// [`Self::acquire_with`]).
    pub(crate) fn acquire(
        &mut self,
        dev: &Device,
        width: u32,
        height: u32,
    ) -> Result<Arc<Surface>, EtnaError> {
        self.acquire_with(width, height, |w, h| {
            // `w` is a multiple of 64 px, so the stride is 256-byte aligned.
            let stride = w * 4;
            let bo = Arc::new(Bo::new(dev, stride * h)?);
            let bytes = bo.size() as u64;
            let s = Surface::new(bo, PixFormat::Argb8888, Tiling::Linear, w, h, 0, stride, true)?;
            Ok((Arc::new(s), bytes))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::backend::renderer::sync::{Fence, Interrupted};

    /// A fence that never signals.
    #[derive(Debug)]
    struct Pending;

    impl Fence for Pending {
        fn is_signaled(&self) -> bool {
            false
        }
        fn wait(&self) -> Result<(), Interrupted> {
            Err(Interrupted)
        }
        fn is_exportable(&self) -> bool {
            false
        }
        fn export(&self) -> Option<std::os::fd::OwnedFd> {
            None
        }
    }

    /// Items are ids; `alloc` hands out the next one and charges `w * h * 4` bytes.
    fn acquire(pool: &mut ScratchPool<u32>, next: &AtomicU32, w: u32, h: u32) -> u32 {
        pool.acquire_with(w, h, |w, h| {
            Ok((next.fetch_add(1, Ordering::Relaxed), w as u64 * h as u64 * 4))
        })
        .unwrap()
    }

    #[test]
    fn scratch_pool_reuses_after_fence() {
        let next = AtomicU32::new(0);
        let mut pool = ScratchPool::<u32>::default();
        let a = acquire(&mut pool, &next, 100, 50);
        // Not again in the same frame.
        let b = acquire(&mut pool, &next, 100, 50);
        assert_ne!(a, b);
        pool.end_frame(&SyncPoint::signaled());
        // Signalled: the same items come back, a smaller request reuses a bigger one.
        let c = acquire(&mut pool, &next, 64, 10);
        let d = acquire(&mut pool, &next, 128, 64);
        assert_eq!(
            [c, d].iter().filter(|x| [a, b].contains(x)).count(),
            2,
            "{a} {b} -> {c} {d}"
        );
        assert_eq!(pool.len(), 2);
        // Unsignalled: new items.
        pool.end_frame(&SyncPoint::from(Pending));
        let e = acquire(&mut pool, &next, 100, 50);
        assert!(![a, b].contains(&e));
        assert_eq!(pool.len(), 3);
        // Too small an item is not reused.
        pool.end_frame(&SyncPoint::signaled());
        let f = acquire(&mut pool, &next, 129, 50);
        assert!(![a, b, e].contains(&f));
    }

    #[test]
    fn scratch_pool_rounds_sizes_to_64() {
        let mut pool = ScratchPool::<(u32, u32)>::default();
        let got = pool
            .acquire_with(65, 1, |w, h| Ok(((w, h), w as u64 * h as u64 * 4)))
            .unwrap();
        assert_eq!(got, (128, 64));
    }

    #[test]
    fn scratch_pool_trims() {
        let next = AtomicU32::new(0);
        let mut pool = ScratchPool::<u32>::default();
        for _ in 0..3 {
            acquire(&mut pool, &next, 64, 64);
        }
        pool.end_frame(&SyncPoint::signaled());
        assert_eq!(pool.len(), 3);
        for _ in 0..200 {
            pool.end_frame(&SyncPoint::signaled());
        }
        assert_eq!(pool.len(), 0, "unused for 200 frames");

        // At most 8 items...
        for _ in 0..12 {
            acquire(&mut pool, &next, 64, 64);
        }
        pool.end_frame(&SyncPoint::from(Pending));
        assert_eq!(pool.len(), MAX_ENTRIES);
        // ...and at most 64 MiB (16 MiB each).
        let mut pool = ScratchPool::<u32>::default();
        for _ in 0..5 {
            acquire(&mut pool, &next, 2048, 2048);
        }
        pool.end_frame(&SyncPoint::from(Pending));
        assert_eq!(pool.len(), 4);
        assert!(pool.bytes() <= MAX_BYTES);
        // Least recently used goes first.
        let mut pool = ScratchPool::<u32>::default();
        let old = acquire(&mut pool, &next, 64, 64);
        pool.end_frame(&SyncPoint::signaled());
        let mut fresh = Vec::new();
        for _ in 0..MAX_ENTRIES {
            fresh.push(acquire(&mut pool, &next, 128, 128));
        }
        pool.end_frame(&SyncPoint::signaled());
        assert_eq!(pool.len(), MAX_ENTRIES);
        let kept: Vec<u32> = pool.entries.iter().map(|e| e.item).collect();
        assert!(!kept.contains(&old), "{kept:?}");
        // cleanup_texture_cache's trim also ages out idle items.
        pool.frame += IDLE_FRAMES;
        pool.trim();
        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn scratch_trim_keeps_smaller_after_oversized() {
        let next = AtomicU32::new(0);
        let mut pool = ScratchPool::<u32>::default();
        for _ in 0..3 {
            acquire(&mut pool, &next, 64, 64);
        }
        pool.end_frame(&SyncPoint::from(Pending));
        // The most recent item alone is over the byte budget: it goes, the older small ones stay.
        pool.acquire_with(64, 64, |_, _| Ok((99, MAX_BYTES + 1))).unwrap();
        pool.end_frame(&SyncPoint::from(Pending));
        assert_eq!(pool.len(), 3);
        assert!(pool.entries.iter().all(|e| e.item != 99));
    }

    #[test]
    fn scratch_pool_abandon_forgets_acquired() {
        let next = AtomicU32::new(0);
        let mut pool = ScratchPool::<u32>::default();
        let a = acquire(&mut pool, &next, 64, 64);
        pool.abandon_frame();
        assert_eq!(pool.len(), 0);
        let b = acquire(&mut pool, &next, 64, 64);
        assert_ne!(a, b);
    }

    #[test]
    fn scratch_pool_refuses_oversize() {
        let mut pool = ScratchPool::<u32>::default();
        for (w, h) in [(8193, 1), (1, 8193), (16, 10002), (70_000, 1)] {
            let got = pool.acquire_with(w, h, |_, _| panic!("allocated {w}x{h}"));
            assert!(matches!(got, Err(EtnaError::TooLarge)), "{w}x{h}: {got:?}");
        }
        assert_eq!(pool.len(), 0);
        assert!(pool.acquire_with(8192, 8192, |_, _| Ok((7, 1))).is_ok());
    }
}
