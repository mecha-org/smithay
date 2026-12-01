//! Pure geometry for texture draws: damage clipping, src↔dst mapping, the opaque split, the
//! filtered/unscaled decision and the de-tile region. No FFI, no device.
//!
//! All rectangles here are in target (absolute physical) coordinates; the frame translates
//! smithay's dst-relative damage and opaque regions before calling in.

use crate::utils::{Buffer as BufferCoord, Physical, Rectangle, Size, Transform};

use super::{cmd::Rect, surface::MAX_DIM};

/// How one `render_texture_from_to` turns into 2D-core ops.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DrawPlan {
    /// 1:1: `(src rect, dst rect)` pairs, copied or blended, ready for
    /// `CmdBuf::blit_transformed` with `transform` (`dst.size == transform.transform_size(src.size)`).
    /// Every src rect lies inside the texture: a source larger than it is trimmed to it.
    Unscaled {
        copy: Vec<(Rect, Rect)>,
        blend: Vec<(Rect, Rect)>,
        alpha: u8,
        transform: Transform,
    },
    /// Bilinear filter blit of `src` (`x, y, w, h` in source pixels, fractional, inside the
    /// texture) onto `dst` through `transform`, writing only inside the windows (damage ∩
    /// `dst`, framebuffer coordinates), copied or blended. For a scaled or sub-pixel source.
    /// `src` and `dst` are trimmed to what the texture covers ([`trim_to_texture`]).
    Filtered {
        src: (f64, f64, f64, f64),
        dst: Rect,
        copy_windows: Vec<Rect>,
        blend_windows: Vec<Rect>,
        alpha: u8,
        transform: Transform,
    },
    /// Nothing visible to draw.
    Nothing,
}

/// Source and destination sizes this close count as 1:1, and a source origin this close to a
/// whole pixel as integer.
const UNSCALED_EPS: f64 = 1e-3;

/// Source pixels the de-tile copies beyond the source rect on each side: the 3-tap filter reads
/// up to one pixel past the sample position, which lies up to half a pixel outside the rect.
const DETILE_MARGIN: i64 = 2;

fn to_rect(r: Rectangle<i32, Physical>) -> Rect {
    Rect::new(r.loc.x, r.loc.y, r.size.w, r.size.h)
}

fn non_empty(r: &Rectangle<i32, Physical>) -> bool {
    r.size.w > 0 && r.size.h > 0
}

/// `alpha` in `0..=1` as a byte, rounded.
pub(crate) fn alpha_u8(alpha: f32) -> u8 {
    (alpha.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The inverse of `t` under the rect form (`transform_rect_in`): `_90` and `_270` swap, every
/// other transform is its own inverse. Not `Transform::invert`, which also swaps `Flipped90` and
/// `Flipped270` (the point form's inverse).
pub(crate) fn rect_inverse(t: Transform) -> Transform {
    match t {
        Transform::_90 => Transform::_270,
        Transform::_270 => Transform::_90,
        t => t,
    }
}

/// A logical-space rect `r` of an output with transform `t` and logical size `logical`, in
/// framebuffer coordinates (as Pixman maps it).
pub(crate) fn output_rect(
    r: Rectangle<i32, Physical>,
    t: Transform,
    logical: Size<i32, Physical>,
) -> Rectangle<i32, Physical> {
    t.transform_rect_in(r, &logical)
}

/// The transform a texture draw applies to the buffer, from its buffer transform and the
/// output transform: Pixman's table, keyed by `(src_transform.invert(), output_transform)`
/// (Pixman's own convention; GLES on the device is the final authority).
pub(crate) fn effective_transform(src_transform: Transform, output_transform: Transform) -> Transform {
    use Transform as T;
    match (src_transform.invert(), output_transform) {
        (T::Normal, o) => o,

        (T::_90, T::Normal) => T::_270,
        (T::_90, T::_90) => T::Normal,
        (T::_90, T::_180) => T::_90,
        (T::_90, T::_270) => T::_180,
        (T::_90, T::Flipped) => T::Flipped90,
        (T::_90, T::Flipped90) => T::Flipped180,
        (T::_90, T::Flipped180) => T::Flipped270,
        (T::_90, T::Flipped270) => T::Flipped,

        (T::_180, T::Normal) => T::_180,
        (T::_180, T::_90) => T::_270,
        (T::_180, T::_180) => T::Normal,
        (T::_180, T::_270) => T::_90,
        (T::_180, T::Flipped) => T::Flipped180,
        (T::_180, T::Flipped90) => T::Flipped270,
        (T::_180, T::Flipped180) => T::Flipped,
        (T::_180, T::Flipped270) => T::Flipped90,

        (T::_270, T::Normal) => T::_90,
        (T::_270, T::_90) => T::_180,
        (T::_270, T::_180) => T::_270,
        (T::_270, T::_270) => T::Normal,
        (T::_270, T::Flipped) => T::Flipped270,
        (T::_270, T::Flipped90) => T::Flipped,
        (T::_270, T::Flipped180) => T::Flipped90,
        (T::_270, T::Flipped270) => T::Flipped180,

        (T::Flipped, T::Normal) => T::Flipped,
        (T::Flipped, T::_90) => T::Flipped90,
        (T::Flipped, T::_180) => T::Flipped180,
        (T::Flipped, T::_270) => T::Flipped270,
        (T::Flipped, T::Flipped) => T::Normal,
        (T::Flipped, T::Flipped90) => T::_90,
        (T::Flipped, T::Flipped180) => T::_180,
        (T::Flipped, T::Flipped270) => T::_270,

        (T::Flipped90, T::Normal) => T::Flipped90,
        (T::Flipped90, T::_90) => T::Flipped180,
        (T::Flipped90, T::_180) => T::Flipped270,
        (T::Flipped90, T::_270) => T::Flipped,
        (T::Flipped90, T::Flipped) => T::_270,
        (T::Flipped90, T::Flipped90) => T::Normal,
        (T::Flipped90, T::Flipped180) => T::_90,
        (T::Flipped90, T::Flipped270) => T::_180,

        (T::Flipped180, T::Normal) => T::Flipped180,
        (T::Flipped180, T::_90) => T::Flipped270,
        (T::Flipped180, T::_180) => T::Flipped,
        (T::Flipped180, T::_270) => T::Flipped90,
        (T::Flipped180, T::Flipped) => T::_180,
        (T::Flipped180, T::Flipped90) => T::_270,
        (T::Flipped180, T::Flipped180) => T::Normal,
        (T::Flipped180, T::Flipped270) => T::_90,

        (T::Flipped270, T::Normal) => T::Flipped270,
        (T::Flipped270, T::_90) => T::Flipped,
        (T::Flipped270, T::_180) => T::Flipped90,
        (T::Flipped270, T::_270) => T::Flipped180,
        (T::Flipped270, T::Flipped) => T::_90,
        (T::Flipped270, T::Flipped90) => T::_180,
        (T::Flipped270, T::Flipped180) => T::_270,
        (T::Flipped270, T::Flipped270) => T::Normal,
    }
}

/// Where the framebuffer `window` (inside `dst`) comes from when `dst` shows its source through
/// `t`: a rect in `dst`'s buffer-orientation space, of size `rect_inverse(t).transform_size(dst
/// size)` and origin 0. The inverse of the blit mapping (`transform_rect_in`, never the point form).
pub(crate) fn pre_image(window: Rect, dst: Rect, t: Transform) -> Rect {
    let w: Rectangle<i32, Physical> = Rectangle::new(
        (window.x - dst.x, window.y - dst.y).into(),
        (window.w, window.h).into(),
    );
    to_rect(rect_inverse(t).transform_rect_in(w, &(dst.w, dst.h).into()))
}

/// Margin for float noise in [`trim_to_texture`]'s pixel counts.
const TRIM_EPS: f64 = 1e-9;

/// One axis of [`trim_to_texture`]: the kept destination pixels `i0..i1` and the source span
/// `(x, w)` that maps exactly onto them.
fn trim_axis(x0: f64, w: f64, dst: i32, tex: i32) -> Option<(f64, f64, i32, i32)> {
    let step = w / dst as f64;
    let tex = tex as f64;
    // Destination pixel i covers [x0 + i·step, x0 + (i+1)·step] of the source.
    // - Near side: keep the pixels whose footprint starts at >= 0, so the kept source rect
    //   starts at >= 0 by construction. The VR origin register is unsigned, and the first pass
    //   of a chained downscale samples at a smaller step than the last, so the first sample
    //   centre alone being >= 0 would not do.
    // - Far side: keep the pixels whose footprint starts inside the texture. One whose sample
    //   centre lies a little past the edge is drawn edge-clamped (the filter clamps to the
    //   de-tile region, itself clamped to the texture), as phase 3 and GLES do.
    let lo = (-x0 / step - TRIM_EPS).ceil().max(0.0);
    let hi = ((tex - x0) / step - TRIM_EPS).ceil().min(dst as f64);
    if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
        return None;
    }
    let (i0, i1) = (lo as i32, hi as i32);
    let start = if i0 == 0 {
        x0
    } else {
        (x0 + i0 as f64 * step).max(0.0)
    };
    let end = if i1 == dst { x0 + w } else { x0 + i1 as f64 * step };
    Some((start, end - start, i0, i1))
}

/// Trim a filter blit of `src` onto a `dst_w`×`dst_h` destination (both in buffer orientation)
/// to the part the `tex` texture covers, per axis (`step = src_w / dst_w`, destination pixel
/// `i` covering source `[x0 + i·step, x0 + (i+1)·step]`): on the near side keep the pixels whose
/// footprint starts at `>= 0` (so the returned origin is `>= 0` by construction), on the far side
/// those whose footprint starts before `tex_w` (sample centres up to half a step past the edge
/// draw edge-clamped). Returns the source rect that maps exactly onto the kept sub-rect (same
/// step, so the kept pixels sample exactly as before) and the sub-rect (relative to the
/// destination); `None` if nothing is left. A source inside the texture comes back unchanged.
pub(crate) fn trim_to_texture(
    src: (f64, f64, f64, f64),
    dst_w: i32,
    dst_h: i32,
    tex: Size<i32, BufferCoord>,
) -> Option<((f64, f64, f64, f64), Rect)> {
    if dst_w <= 0 || dst_h <= 0 || !(src.2 > 0.0 && src.3 > 0.0) {
        return None;
    }
    let (x, w, i0, i1) = trim_axis(src.0, src.2, dst_w, tex.w)?;
    let (y, h, j0, j1) = trim_axis(src.1, src.3, dst_h, tex.h)?;
    Some(((x, y, w, h), Rect::new(i0, j0, i1 - i0, j1 - j0)))
}

/// Plan drawing `src` of a `tex_size` texture onto `dst`, limited to `damage`.
///
/// `dst`, `damage` and `opaque` are in framebuffer coordinates (not relative to `dst`), and
/// `transform` is the effective transform ([`effective_transform`]): the source shows on `dst`
/// as `transform` maps it. Damage is clipped to `dst`; empty results are dropped. With
/// `alpha == 1`, regions where the texture is known to be opaque (no alpha channel, or inside
/// `opaque`) are copied, the rest blended; with `alpha < 1` everything blends.
///
/// With `force_filter` (a YUV texture, which only the filter blit can read) a 1:1 draw is
/// planned as [`DrawPlan::Filtered`] too, with the same source, destination, windows, alpha and
/// transform.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_texture_draw(
    src: Rectangle<f64, BufferCoord>,
    tex_size: Size<i32, BufferCoord>,
    dst: Rectangle<i32, Physical>,
    damage: &[Rectangle<i32, Physical>],
    opaque: &[Rectangle<i32, Physical>],
    alpha: f32,
    tex_has_alpha: bool,
    transform: Transform,
    force_filter: bool,
) -> DrawPlan {
    let a = alpha_u8(alpha);
    let src_ok = src.loc.x.is_finite()
        && src.loc.y.is_finite()
        && src.size.w.is_finite()
        && src.size.h.is_finite()
        && src.size.w > 0.0
        && src.size.h > 0.0;
    if a == 0 || !src_ok || !non_empty(&dst) || tex_size.w <= 0 || tex_size.h <= 0 {
        return DrawPlan::Nothing;
    }
    let damage: Vec<Rectangle<i32, Physical>> = damage
        .iter()
        .filter(|d| non_empty(d))
        .filter_map(|d| d.intersection(dst))
        .filter(non_empty)
        .collect();
    if damage.is_empty() {
        return DrawPlan::Nothing;
    }

    let (copy, blend) = if a == 255 && !tex_has_alpha {
        (damage, Vec::new())
    } else if a < 255 || opaque.is_empty() {
        (Vec::new(), damage)
    } else {
        let blend = Rectangle::subtract_rects_many(damage.iter().copied(), opaque.iter().copied());
        let copy = Rectangle::subtract_rects_many(damage, blend.iter().copied());
        (copy, blend)
    };
    let copy: Vec<Rect> = copy.into_iter().filter(non_empty).map(to_rect).collect();
    let blend: Vec<Rect> = blend.into_iter().filter(non_empty).map(to_rect).collect();

    // dst's size in buffer orientation: what the source must measure to be 1:1.
    let pre = rect_inverse(transform).transform_size(dst.size);
    let whole = |v: f64| (v - v.round()).abs() < UNSCALED_EPS;
    let unscaled = (src.size.w - pre.w as f64).abs() < UNSCALED_EPS
        && (src.size.h - pre.h as f64).abs() < UNSCALED_EPS
        && whole(src.loc.x)
        && whole(src.loc.y);
    let dst_rect = to_rect(dst);
    if unscaled && !force_filter {
        // Integer source origin, moved inside the texture where the size allows; a source
        // larger than the texture keeps its origin and is trimmed to it below.
        let clamp = |v: f64, len: i32, tex: i32| {
            let v = v.round() as i32;
            if len <= tex { v.clamp(0, tex - len) } else { v }
        };
        let sx = clamp(src.loc.x, pre.w, tex_size.w);
        let sy = clamp(src.loc.y, pre.h, tex_size.h);
        // Only the destination pixels whose source lies in the texture are drawn: the kept
        // source part, relative to the source origin, mapped to the framebuffer.
        let Some(kept) = Rect::new(sx, sy, pre.w, pre.h).intersect(&Rect::new(0, 0, tex_size.w, tex_size.h))
        else {
            return DrawPlan::Nothing;
        };
        let sub = transform.transform_rect_in(
            Rectangle::<i32, Physical>::new((kept.x - sx, kept.y - sy).into(), (kept.w, kept.h).into()),
            &pre,
        );
        let sub = Rect::new(
            dst_rect.x + sub.loc.x,
            dst_rect.y + sub.loc.y,
            sub.size.w,
            sub.size.h,
        );
        let pairs = |rects: Vec<Rect>| -> Vec<(Rect, Rect)> {
            rects
                .iter()
                .filter_map(|w| w.intersect(&sub))
                .map(|w| {
                    let p = pre_image(w, dst_rect, transform);
                    (Rect::new(sx + p.x, sy + p.y, p.w, p.h), w)
                })
                .collect()
        };
        let (copy, blend) = (pairs(copy), pairs(blend));
        if copy.is_empty() && blend.is_empty() {
            return DrawPlan::Nothing;
        }
        return DrawPlan::Unscaled {
            copy,
            blend,
            alpha: a,
            transform,
        };
    }

    // Only the destination pixels the texture covers are drawn (see `trim_to_texture`); the
    // trimmed sub-rect is in buffer orientation, mapped back to the framebuffer.
    let Some((src, sub)) = trim_to_texture(
        (src.loc.x, src.loc.y, src.size.w, src.size.h),
        pre.w,
        pre.h,
        tex_size,
    ) else {
        return DrawPlan::Nothing;
    };
    let sub = transform.transform_rect_in(
        Rectangle::<i32, Physical>::new((sub.x, sub.y).into(), (sub.w, sub.h).into()),
        &pre,
    );
    let dst = Rect::new(
        dst_rect.x + sub.loc.x,
        dst_rect.y + sub.loc.y,
        sub.size.w,
        sub.size.h,
    );
    let clip = |rects: Vec<Rect>| -> Vec<Rect> { rects.iter().filter_map(|w| w.intersect(&dst)).collect() };
    let (copy_windows, blend_windows) = (clip(copy), clip(blend));
    if copy_windows.is_empty() && blend_windows.is_empty() {
        return DrawPlan::Nothing;
    }
    DrawPlan::Filtered {
        src,
        dst,
        copy_windows,
        blend_windows,
        alpha: a,
        transform,
    }
}

/// The part of a `tex_size` texture a filter blit of `src` (`x, y, w, h`) reads: `src` grown to
/// whole pixels plus [`DETILE_MARGIN`] on each side, clamped to the texture and never empty.
/// Where it is clamped the filter's own clamp to this region is the texture-edge clamp.
pub(crate) fn detile_region(src: (f64, f64, f64, f64), tex_size: Size<i32, BufferCoord>) -> Rect {
    let (tw, th) = (tex_size.w.max(1) as i64, tex_size.h.max(1) as i64);
    let axis = |lo: f64, len: f64, tex: i64| {
        let a = (lo.floor() as i64 - DETILE_MARGIN).clamp(0, tex - 1);
        let b = ((lo + len).ceil() as i64 + DETILE_MARGIN).clamp(a + 1, tex);
        (a as i32, (b - a) as i32)
    };
    let (x, w) = axis(src.0, src.2, tw);
    let (y, h) = axis(src.1, src.3, th);
    Rect::new(x, y, w, h)
}

/// Smallest per-axis scale (destination / source) the filter blit runs in one pass: the
/// smallest measured on the GC520L (no hang, model match within ±3).
pub(crate) const MIN_FILTER_SCALE: f64 = 0.02;
/// Largest per-axis scale the filter blit runs in one pass, likewise measured.
pub(crate) const MAX_FILTER_SCALE: f64 = 16.0;
/// Per-pass scale of the intermediate passes of a chained downscale.
const CHAIN_DOWN: f64 = 0.125;
/// Per-pass scale of the intermediate passes of a chained upscale.
const CHAIN_UP: f64 = 8.0;
/// Largest intermediate surface of a chain, in pixels (64 MiB at 4 bytes).
const MAX_CHAIN_PIXELS: i64 = 4096 * 4096;
/// Most intermediate passes of a chain (8192 px down to 1 takes 5).
const MAX_CHAIN_PASSES: usize = 8;

/// Whether scaling `src_len` source pixels onto `dst_len` is a scale one filter pass may run.
pub(crate) fn scale_in_range(src_len: f64, dst_len: i32) -> bool {
    let s = dst_len as f64 / src_len;
    (MIN_FILTER_SCALE..=MAX_FILTER_SCALE).contains(&s)
}

/// Intermediate lengths that take one axis from `src_len` to `dst_len` in passes that are all
/// in range: none when the scale is in range already, `None` when no such chain exists (a
/// source under 1/16 px, or too many passes).
fn chain_axis(src_len: f64, dst_len: i32) -> Option<Vec<i32>> {
    let mut out = Vec::new();
    let mut cur = src_len;
    while !scale_in_range(cur, dst_len) {
        if out.len() == MAX_CHAIN_PASSES {
            return None;
        }
        let next = if (dst_len as f64) < cur {
            (cur * CHAIN_DOWN).ceil()
        } else {
            (cur * CHAIN_UP).floor().max(1.0)
        };
        if !scale_in_range(cur, next as i32) {
            return None;
        }
        out.push(next as i32);
        cur = next;
    }
    Some(out)
}

/// One axis's lengths through `n` intermediate passes, from `src_len` to `dst_len`.
/// - `early`: its own chain, then the destination length (scaled as soon as possible).
/// - `late`: the whole-pixel source length, then its chain from there (scaled as late as
///   possible), which keeps a growing axis small in the intermediates.
fn axis_candidates(src_len: f64, dst_len: i32, chain: &[i32], n: usize) -> Vec<Vec<i32>> {
    let mut out = Vec::new();
    let mut early = chain.to_vec();
    early.resize(n, dst_len);
    out.push(early);
    let whole = src_len.round().max(1.0);
    if whole <= i32::MAX as f64 {
        if let Some(tail) = chain_axis(whole, dst_len) {
            if tail.len() <= n {
                let mut late = vec![whole as i32; n - tail.len()];
                late.extend(tail);
                out.push(late);
            }
        }
    }
    out
}

/// The intermediate surface sizes of a filter blit of a `src_w`×`src_h` source onto
/// `dst_w`×`dst_h`, so that every pass scales each axis within
/// [`MIN_FILTER_SCALE`]..=[`MAX_FILTER_SCALE`] and every intermediate has both sides within
/// [`MAX_DIM`] and at most [`MAX_CHAIN_PIXELS`]. Empty for a single pass. An axis that needs
/// fewer passes is copied 1:1 for the rest, at its destination or its source size, whichever
/// gives the smaller intermediates. `None` when no such chain exists: the draw must be skipped.
/// `dst_w`/`dst_h` come from the client's viewport destination and are not bounded.
pub(crate) fn filter_chain(src_w: f64, src_h: f64, dst_w: i32, dst_h: i32) -> Option<Vec<(i32, i32)>> {
    let xs = chain_axis(src_w, dst_w)?;
    let ys = chain_axis(src_h, dst_h)?;
    let n = xs.len().max(ys.len());
    if n == 0 {
        return Some(Vec::new());
    }
    let valid = |chain: &[(i32, i32)]| {
        let fits = |&(w, h): &(i32, i32)| {
            (1..=MAX_DIM as i32).contains(&w)
                && (1..=MAX_DIM as i32).contains(&h)
                && w as i64 * h as i64 <= MAX_CHAIN_PIXELS
        };
        let mut cur = (src_w, src_h);
        let mut in_range = true;
        for &(w, h) in chain.iter().chain(std::iter::once(&(dst_w, dst_h))) {
            in_range &= scale_in_range(cur.0, w) && scale_in_range(cur.1, h);
            cur = (w as f64, h as f64);
        }
        in_range && chain.iter().all(fits)
    };
    let mut best: Option<(i64, Vec<(i32, i32)>)> = None;
    for cx in axis_candidates(src_w, dst_w, &xs, n) {
        for cy in axis_candidates(src_h, dst_h, &ys, n) {
            let chain: Vec<(i32, i32)> = cx.iter().copied().zip(cy.iter().copied()).collect();
            if !valid(&chain) {
                continue;
            }
            let pixels = chain.iter().map(|&(w, h)| w as i64 * h as i64).sum();
            if best.as_ref().is_none_or(|(p, _)| pixels < *p) {
                best = Some((pixels, chain));
            }
        }
    }
    best.map(|(_, chain)| chain)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Physical> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    fn srcf(x: f64, y: f64, w: f64, h: f64) -> Rectangle<f64, BufferCoord> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    fn tex(w: i32, h: i32) -> Size<i32, BufferCoord> {
        (w, h).into()
    }

    fn area(rects: &[Rect]) -> i64 {
        rects.iter().map(|r| r.w as i64 * r.h as i64).sum()
    }

    fn covers(rects: &[Rect], x: i32, y: i32) -> usize {
        rects
            .iter()
            .filter(|r| x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h)
            .count()
    }

    fn unscaled(p: DrawPlan) -> (Vec<(Rect, Rect)>, Vec<(Rect, Rect)>, u8) {
        match p {
            DrawPlan::Unscaled {
                copy,
                blend,
                alpha,
                transform: Transform::Normal,
            } => (copy, blend, alpha),
            p => panic!("expected Unscaled, got {p:?}"),
        }
    }

    #[test]
    fn damage_clip_drops_outside_and_empty() {
        let damage = [r(-10, -10, 5, 5), r(0, 0, 0, 4), r(50, 50, 20, 20)];
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 20.0, 20.0),
            tex(20, 20),
            r(40, 40, 20, 20),
            &damage,
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        let (copy, blend, _) = unscaled(p);
        assert!(blend.is_empty());
        assert_eq!(copy, vec![(Rect::new(10, 10, 10, 10), Rect::new(50, 50, 10, 10))]);
    }

    #[test]
    fn damage_clip_partial_overlap_maps_src() {
        let p = plan_texture_draw(
            srcf(3.0, 7.0, 20.0, 20.0),
            tex(64, 64),
            r(100, 100, 20, 20),
            &[r(110, 90, 30, 15)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        let (copy, blend, _) = unscaled(p);
        assert!(blend.is_empty());
        assert_eq!(copy, vec![(Rect::new(13, 7, 10, 5), Rect::new(110, 100, 10, 5))]);
    }

    #[test]
    fn xrgb_alpha_one_is_all_copy() {
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 30.0, 30.0),
            tex(30, 30),
            r(0, 0, 30, 30),
            &[r(0, 0, 30, 30)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        let (copy, blend, alpha) = unscaled(p);
        assert_eq!(alpha, 255);
        assert!(blend.is_empty());
        assert_eq!(copy, vec![(Rect::new(0, 0, 30, 30), Rect::new(0, 0, 30, 30))]);
    }

    #[test]
    fn argb_opaque_region_splits_copy_and_blend() {
        let dst = r(10, 20, 40, 30);
        let damage = [r(0, 0, 100, 100)];
        // Left half opaque.
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 40.0, 30.0),
            tex(40, 30),
            dst,
            &damage,
            &[r(10, 20, 20, 30)],
            1.0,
            true,
            Transform::Normal,
            false,
        );
        let (copy, blend, _) = unscaled(p);
        let copy_d: Vec<Rect> = copy.iter().map(|p| p.1).collect();
        let blend_d: Vec<Rect> = blend.iter().map(|p| p.1).collect();
        assert!(!copy_d.is_empty() && !blend_d.is_empty());
        assert_eq!(area(&copy_d) + area(&blend_d), 40 * 30);
        for y in 15..55 {
            for x in 5..55 {
                let inside = (10..50).contains(&x) && (20..50).contains(&y);
                let (c, b) = (covers(&copy_d, x, y), covers(&blend_d, x, y));
                assert_eq!(c + b, inside as usize, "({x},{y}) covered {c}+{b}");
                if inside {
                    assert_eq!(c == 1, x < 30, "({x},{y}) copy={c}");
                }
            }
        }
        for (s, d) in copy.iter().chain(&blend) {
            assert_eq!((s.x, s.y, s.w, s.h), (d.x - 10, d.y - 20, d.w, d.h));
        }
    }

    #[test]
    fn alpha_below_one_ignores_opaque_regions() {
        for has_alpha in [true, false] {
            let p = plan_texture_draw(
                srcf(0.0, 0.0, 40.0, 30.0),
                tex(40, 30),
                r(0, 0, 40, 30),
                &[r(0, 0, 40, 30)],
                &[r(0, 0, 40, 30)],
                0.5,
                has_alpha,
                Transform::Normal,
                false,
            );
            let (copy, blend, alpha) = unscaled(p);
            assert!(copy.is_empty());
            assert_eq!(blend, vec![(Rect::new(0, 0, 40, 30), Rect::new(0, 0, 40, 30))]);
            assert_eq!(alpha, 128);
        }
    }

    fn filtered(p: DrawPlan) -> ((f64, f64, f64, f64), Rect, Vec<Rect>, Vec<Rect>, u8) {
        match p {
            DrawPlan::Filtered {
                src,
                dst,
                copy_windows,
                blend_windows,
                alpha,
                transform: Transform::Normal,
            } => (src, dst, copy_windows, blend_windows, alpha),
            p => panic!("expected Filtered, got {p:?}"),
        }
    }

    #[test]
    fn fractional_origin_at_1to1_is_filtered() {
        let p = plan_texture_draw(
            srcf(2.5, 3.0, 10.0, 10.0),
            tex(64, 64),
            r(0, 0, 10, 10),
            &[r(0, 0, 10, 10)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        let (src, dst, copy, blend, alpha) = filtered(p);
        assert_eq!(src, (2.5, 3.0, 10.0, 10.0));
        assert_eq!(dst, Rect::new(0, 0, 10, 10));
        assert_eq!(copy, vec![Rect::new(0, 0, 10, 10)]);
        assert!(blend.is_empty());
        assert_eq!(alpha, 255);
        // Fractional y alone also filters.
        let p = plan_texture_draw(
            srcf(2.0, 3.25, 10.0, 10.0),
            tex(64, 64),
            r(0, 0, 10, 10),
            &[r(0, 0, 10, 10)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        filtered(p);
    }

    #[test]
    fn integer_1to1_stays_unscaled() {
        // Within 1e-3 of whole pixels and of 1:1 counts as integer 1:1.
        let p = plan_texture_draw(
            srcf(2.0004, 3.9996, 10.0004, 9.9996),
            tex(64, 64),
            r(0, 0, 10, 10),
            &[r(0, 0, 10, 10)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        let (copy, _, _) = unscaled(p);
        assert_eq!(copy, vec![(Rect::new(2, 4, 10, 10), Rect::new(0, 0, 10, 10))]);
    }

    #[test]
    fn size_mismatch_is_filtered() {
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 20.0, 20.0),
            tex(20, 20),
            r(0, 0, 10, 20),
            &[r(0, 0, 10, 20)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        filtered(p);
        // Just past the 1e-3 tolerance on one axis.
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 10.0, 10.002),
            tex(20, 20),
            r(0, 0, 10, 10),
            &[r(0, 0, 10, 10)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        filtered(p);
    }

    #[test]
    fn filtered_windows_are_damage_in_dst() {
        let damage = [r(0, 0, 5, 5), r(8, 8, 10, 10), r(100, 100, 4, 4), r(3, 3, 0, 9)];
        let p = plan_texture_draw(
            srcf(0.5, 0.25, 20.0, 20.0),
            tex(21, 21),
            r(0, 0, 10, 10),
            &damage,
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        let (src, dst, copy, blend, alpha) = filtered(p);
        assert_eq!(src, (0.5, 0.25, 20.0, 20.0));
        assert_eq!(dst, Rect::new(0, 0, 10, 10));
        assert_eq!(copy, vec![Rect::new(0, 0, 5, 5), Rect::new(8, 8, 2, 2)]);
        assert!(blend.is_empty());
        assert_eq!(alpha, 255);

        // ARGB with an opaque left half: split into copy and blend windows, as for 1:1.
        let dst = r(10, 20, 40, 30);
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 80.0, 60.0),
            tex(80, 60),
            dst,
            &[r(0, 0, 100, 100)],
            &[r(10, 20, 20, 30)],
            1.0,
            true,
            Transform::Normal,
            false,
        );
        let (_, d, copy, blend, _) = filtered(p);
        assert_eq!(d, Rect::new(10, 20, 40, 30));
        assert_eq!(area(&copy) + area(&blend), 40 * 30);
        for y in 15..55 {
            for x in 5..55 {
                let inside = (10..50).contains(&x) && (20..50).contains(&y);
                let (c, b) = (covers(&copy, x, y), covers(&blend, x, y));
                assert_eq!(c + b, inside as usize, "({x},{y}) covered {c}+{b}");
                if inside {
                    assert_eq!(c == 1, x < 30, "({x},{y}) copy={c}");
                }
            }
        }

        // A fade blends everything.
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 80.0, 60.0),
            tex(80, 60),
            dst,
            &[r(0, 0, 100, 100)],
            &[r(10, 20, 40, 30)],
            0.6,
            false,
            Transform::Normal,
            false,
        );
        let (_, _, copy, blend, alpha) = filtered(p);
        assert!(copy.is_empty());
        assert_eq!(blend, vec![Rect::new(10, 20, 40, 30)]);
        assert_eq!(alpha, 153);
    }

    #[test]
    fn detile_region_pads_two_and_clamps() {
        // Inside the texture: floor - 2 .. ceil + 2.
        assert_eq!(
            detile_region((10.5, 20.25, 30.0, 40.5), tex(200, 200)),
            Rect::new(8, 18, 35, 45)
        );
        // At the texture edges the region is clamped.
        assert_eq!(
            detile_region((0.0, 1.0, 64.0, 63.0), tex(64, 64)),
            Rect::new(0, 0, 64, 64)
        );
        // A source rect hanging off the texture still yields a non-empty region inside it.
        assert_eq!(
            detile_region((-50.0, 70.0, 10.0, 10.0), tex(64, 64)),
            Rect::new(0, 63, 1, 1)
        );
    }

    #[test]
    fn filter_scale_guard_is_the_measured_range() {
        assert!(scale_in_range(100.0, 2)); // 0.02
        assert!(!scale_in_range(100.0, 1)); // 0.01
        assert!(scale_in_range(10.0, 160)); // 16
        assert!(!scale_in_range(10.0, 161));
        assert!(scale_in_range(333.0, 333));
        assert_eq!(filter_chain(333.0, 211.0, 7, 5), Some(vec![]));
        assert_eq!(filter_chain(21.0, 15.0, 336, 240), Some(vec![]));
    }

    #[test]
    fn filter_chain_steps_within_range() {
        // 0.01: one pass at 1/8, then the rest.
        assert_eq!(filter_chain(999.0, 611.0, 10, 6), Some(vec![(125, 77)]));
        // 8192 -> 1: four 1/8 passes, the last 16 -> 1 at 0.0625.
        assert_eq!(
            filter_chain(8192.0, 8192.0, 1, 1),
            Some(vec![(1024, 1024), (128, 128), (16, 16)])
        );
        // 32x up: 8x first, then 4x.
        assert_eq!(filter_chain(11.0, 7.0, 352, 224), Some(vec![(88, 56)]));
        // One axis in range: it scales in the first pass and is copied 1:1 after.
        assert_eq!(filter_chain(999.0, 61.0, 10, 61), Some(vec![(125, 61)]));
        assert_eq!(
            filter_chain(8192.0, 100.0, 1, 10),
            Some(vec![(1024, 10), (128, 10), (16, 10)])
        );
        // Every pass of every chain is in range on both axes.
        for (sw, sh, dw, dh) in [
            (8192.0, 8192.0, 1, 1),
            (3.5, 2.25, 4000, 3000),
            (1.0, 1.0, 1080, 1240),
            (0.0625, 1.0, 1, 1),
            (1080.0, 1240.0, 3, 2),
            (999.5, 611.25, 10, 6),
        ] {
            let chain = filter_chain(sw, sh, dw, dh).unwrap();
            let mut cur = (sw, sh);
            for &(w, h) in chain.iter().chain([(dw, dh)].iter()) {
                assert!(
                    scale_in_range(cur.0, w) && scale_in_range(cur.1, h),
                    "{sw}x{sh} -> {dw}x{dh}: pass {cur:?} -> {w}x{h} out of range ({chain:?})"
                );
                cur = (w as f64, h as f64);
            }
        }
    }

    #[test]
    fn filter_chain_refuses_what_it_cannot_do_in_range() {
        // Under 1/16 source pixel: even 1 px is more than 16x.
        assert_eq!(filter_chain(0.05, 10.0, 1, 10), None);
        // An upscale whose intermediate would exceed 4096x4096.
        assert_eq!(filter_chain(1.0, 1.0, 100_000, 100_000), None);
    }

    #[test]
    fn filter_chain_bounds_every_side_to_max_dim() {
        // 2x1000 shown at 42x10002: x needs a chain (21x), y does not (10x). Scaling y in the
        // first pass would make a 16x10002 intermediate; it is scaled in the last pass instead.
        let chain = filter_chain(2.0, 1000.0, 42, 10002).unwrap();
        assert_eq!(chain, vec![(16, 1000)]);
        // An in-range axis takes the smaller of its two sizes in the intermediates: the
        // destination when it shrinks, the (whole-pixel) source when it grows.
        assert_eq!(filter_chain(2.0, 1000.0, 42, 500), Some(vec![(16, 500)]));
        assert_eq!(filter_chain(2.0, 100.0, 42, 300), Some(vec![(16, 100)]));
        assert_eq!(filter_chain(1000.0, 1.0, 100_000, 3), Some(vec![(8000, 1)]));
        // A chained axis that would pass 8192 cannot be drawn in range: skip.
        assert_eq!(filter_chain(1000.0, 1.0, 200_000, 3), None);
        assert_eq!(filter_chain(1.0, 1.0, 42, 100_000), None);
        // Every intermediate side of every chain is within MAX_DIM.
        for (sw, sh, dw, dh) in [
            (2.0, 1000.0, 42, 10002),
            (1000.0, 1.0, 100_000, 3),
            (8192.0, 3.0, 1, 50),
            (0.5, 8000.0, 9, 65000),
        ] {
            if let Some(chain) = filter_chain(sw, sh, dw, dh) {
                for &(w, h) in &chain {
                    assert!(
                        (1..=MAX_DIM as i32).contains(&w) && (1..=MAX_DIM as i32).contains(&h),
                        "{sw}x{sh} -> {dw}x{dh}: {chain:?}"
                    );
                }
            }
        }
    }

    const ALL: [Transform; 8] = [
        Transform::Normal,
        Transform::_90,
        Transform::_180,
        Transform::_270,
        Transform::Flipped,
        Transform::Flipped90,
        Transform::Flipped180,
        Transform::Flipped270,
    ];

    #[test]
    fn rect_inverse_undoes_the_rect_form() {
        let area: Size<i32, Physical> = (37, 23).into();
        let rects = [r(0, 0, 1, 1), r(3, 5, 7, 2), r(36, 22, 1, 1), r(10, 0, 27, 23)];
        for t in ALL {
            for &rr in &rects {
                let fwd = t.transform_rect_in(rr, &area);
                let back = rect_inverse(t).transform_rect_in(fwd, &t.transform_size(area));
                assert_eq!(back, rr, "{t:?} {rr:?}");
            }
        }
    }

    #[test]
    fn output_rect_90_example() {
        assert_eq!(
            output_rect(r(0, 0, 10, 5), Transform::_90, (40, 64).into()),
            r(59, 0, 5, 10)
        );
    }

    #[test]
    fn output_rect_covers_framebuffer() {
        let mode: Size<i32, Physical> = (64, 40).into();
        for t in ALL {
            let logical = t.transform_size(mode);
            assert_eq!(
                output_rect(Rectangle::from_size(logical), t, logical),
                r(0, 0, 64, 40),
                "{t:?}"
            );
        }
    }

    /// `(src_transform.invert(), output_transform) => image transform`, copied verbatim from
    /// `pixman/mod.rs` (`render_texture_from_to`).
    const PIXMAN_TABLE: [(Transform, Transform, Transform); 64] = {
        use Transform as T;
        [
            (T::Normal, T::Normal, T::Normal),
            (T::Normal, T::_90, T::_90),
            (T::Normal, T::_180, T::_180),
            (T::Normal, T::_270, T::_270),
            (T::Normal, T::Flipped, T::Flipped),
            (T::Normal, T::Flipped90, T::Flipped90),
            (T::Normal, T::Flipped180, T::Flipped180),
            (T::Normal, T::Flipped270, T::Flipped270),
            (T::_90, T::Normal, T::_270),
            (T::_90, T::_90, T::Normal),
            (T::_90, T::_180, T::_90),
            (T::_90, T::_270, T::_180),
            (T::_90, T::Flipped, T::Flipped90),
            (T::_90, T::Flipped90, T::Flipped180),
            (T::_90, T::Flipped180, T::Flipped270),
            (T::_90, T::Flipped270, T::Flipped),
            (T::_180, T::Normal, T::_180),
            (T::_180, T::_90, T::_270),
            (T::_180, T::_180, T::Normal),
            (T::_180, T::_270, T::_90),
            (T::_180, T::Flipped, T::Flipped180),
            (T::_180, T::Flipped90, T::Flipped270),
            (T::_180, T::Flipped180, T::Flipped),
            (T::_180, T::Flipped270, T::Flipped90),
            (T::_270, T::Normal, T::_90),
            (T::_270, T::_90, T::_180),
            (T::_270, T::_180, T::_270),
            (T::_270, T::_270, T::Normal),
            (T::_270, T::Flipped, T::Flipped270),
            (T::_270, T::Flipped90, T::Flipped),
            (T::_270, T::Flipped180, T::Flipped90),
            (T::_270, T::Flipped270, T::Flipped180),
            (T::Flipped, T::Normal, T::Flipped),
            (T::Flipped, T::_90, T::Flipped90),
            (T::Flipped, T::_180, T::Flipped180),
            (T::Flipped, T::_270, T::Flipped270),
            (T::Flipped, T::Flipped, T::Normal),
            (T::Flipped, T::Flipped90, T::_90),
            (T::Flipped, T::Flipped180, T::_180),
            (T::Flipped, T::Flipped270, T::_270),
            (T::Flipped90, T::Normal, T::Flipped90),
            (T::Flipped90, T::_90, T::Flipped180),
            (T::Flipped90, T::_180, T::Flipped270),
            (T::Flipped90, T::_270, T::Flipped),
            (T::Flipped90, T::Flipped, T::_270),
            (T::Flipped90, T::Flipped90, T::Normal),
            (T::Flipped90, T::Flipped180, T::_90),
            (T::Flipped90, T::Flipped270, T::_180),
            (T::Flipped180, T::Normal, T::Flipped180),
            (T::Flipped180, T::_90, T::Flipped270),
            (T::Flipped180, T::_180, T::Flipped),
            (T::Flipped180, T::_270, T::Flipped90),
            (T::Flipped180, T::Flipped, T::_180),
            (T::Flipped180, T::Flipped90, T::_270),
            (T::Flipped180, T::Flipped180, T::Normal),
            (T::Flipped180, T::Flipped270, T::_90),
            (T::Flipped270, T::Normal, T::Flipped270),
            (T::Flipped270, T::_90, T::Flipped),
            (T::Flipped270, T::_180, T::Flipped90),
            (T::Flipped270, T::_270, T::Flipped180),
            (T::Flipped270, T::Flipped, T::_90),
            (T::Flipped270, T::Flipped90, T::_180),
            (T::Flipped270, T::Flipped180, T::_270),
            (T::Flipped270, T::Flipped270, T::Normal),
        ]
    };

    #[test]
    fn effective_transform_matches_pixman_table() {
        let mut seen = std::collections::HashSet::new();
        for (inv_src, out, want) in PIXMAN_TABLE {
            assert!(seen.insert((inv_src as u32, out as u32)), "duplicate key");
            // The table is keyed by the inverted buffer transform; invert() is an involution.
            assert_eq!(
                effective_transform(inv_src.invert(), out),
                want,
                "{inv_src:?} {out:?}"
            );
        }
        assert_eq!(seen.len(), 64);
    }

    #[test]
    fn effective_transform_identity_cases() {
        for t in ALL {
            assert_eq!(effective_transform(Transform::Normal, t), t, "{t:?}");
            // Buffer transform alone: a pure buffer transform, the same rotation with the flip
            // kept (Pixman inverts with the point form, then draws with the rect form, so
            // Flipped90 and Flipped270 swap).
            let e = effective_transform(t, Transform::Normal);
            assert_eq!(e, rect_inverse(t.invert()), "{t:?}");
            assert_eq!(e.flipped(), t.flipped(), "{t:?}");
            assert_eq!(e.degrees() % 180, t.degrees() % 180, "{t:?}");
        }
    }

    #[test]
    fn unscaled_src_larger_than_texture_is_trimmed() {
        // A crop bigger than the buffer: only the part the texture covers is copied.
        let (copy, blend, _) = unscaled(plan_texture_draw(
            srcf(0.0, 0.0, 100.0, 100.0),
            tex(80, 80),
            r(0, 0, 100, 100),
            &[r(0, 0, 100, 100)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        ));
        assert!(blend.is_empty());
        assert_eq!(copy, vec![(Rect::new(0, 0, 80, 80), Rect::new(0, 0, 80, 80))]);
    }

    #[test]
    fn unscaled_rotated_overhanging_src_stays_in_texture() {
        // src (3, -2, 20, 10) of a 15x6 texture under _90: overhangs on both axes.
        let (ox, oy) = (3, -2);
        let t = Transform::_90;
        let dst = Rect::new(100, 50, 10, 20);
        let p = plan_texture_draw(
            srcf(ox as f64, oy as f64, 20.0, 10.0),
            tex(15, 6),
            r(dst.x, dst.y, dst.w, dst.h),
            &[r(90, 40, 40, 40)],
            &[],
            1.0,
            false,
            t,
            false,
        );
        let DrawPlan::Unscaled {
            copy,
            blend,
            transform,
            ..
        } = p
        else {
            panic!("expected Unscaled, got {p:?}");
        };
        assert_eq!(transform, t);
        assert!(blend.is_empty());
        let texr = Rect::new(0, 0, 15, 6);
        for (s, d) in &copy {
            // Inside the texture and the dst, sizes related by t, mapped as the blit maps.
            assert_eq!(s.intersect(&texr), Some(*s), "{s:?}");
            assert_eq!(d.intersect(&dst), Some(*d), "{d:?}");
            let sz = t.transform_size(Size::<i32, Physical>::from((s.w, s.h)));
            assert_eq!((d.w, d.h), (sz.w, sz.h));
            let pi = pre_image(*d, dst, t);
            assert_eq!(*s, Rect::new(pi.x + ox, pi.y + oy, pi.w, pi.h));
        }
        // Every dst pixel whose source pixel is in the texture is drawn exactly once, no other.
        let ds: Vec<Rect> = copy.iter().map(|p| p.1).collect();
        for y in dst.y..dst.y + dst.h {
            for x in dst.x..dst.x + dst.w {
                let pi = pre_image(Rect::new(x, y, 1, 1), dst, t);
                let (sx, sy) = (pi.x + ox, pi.y + oy);
                let inside = (0..15).contains(&sx) && (0..6).contains(&sy);
                assert_eq!(covers(&ds, x, y), inside as usize, "({x},{y})");
            }
        }
        assert_eq!(area(&ds), 12 * 6);
    }

    #[test]
    fn pixel_mapping_is_rect_form() {
        let t = Transform::Flipped90;
        let dst = Rect::new(0, 0, 3, 4);
        // The src the dst shows is 4x3.
        assert_eq!(
            rect_inverse(t).transform_size(Size::<i32, Physical>::from((3, 4))),
            (4, 3).into()
        );
        assert_eq!(pre_image(Rect::new(0, 0, 1, 1), dst, t), Rect::new(3, 2, 1, 1));
        // The point form disagrees for this transform.
        let p = t
            .invert()
            .transform_point_in(crate::utils::Point::<i32, Physical>::from((0, 0)), &(4, 3).into());
        assert_ne!((p.x, p.y), (3, 2));
    }

    #[test]
    fn pre_image_inverts_blit_mapping() {
        // Every 1x1 window's pre-image, pushed through the blit mapping, lands back on it.
        let dst = Rect::new(7, 9, 5, 3);
        for t in ALL {
            let src_size = rect_inverse(t).transform_size(Size::<i32, Physical>::from((dst.w, dst.h)));
            for y in 0..dst.h {
                for x in 0..dst.w {
                    let w = Rect::new(dst.x + x, dst.y + y, 1, 1);
                    let p = pre_image(w, dst, t);
                    assert!(p.x >= 0 && p.y >= 0 && p.x < src_size.w && p.y < src_size.h);
                    let back = t.transform_rect_in(r(p.x, p.y, 1, 1), &src_size);
                    assert_eq!((back.loc.x + dst.x, back.loc.y + dst.y), (w.x, w.y), "{t:?}");
                }
            }
        }
    }

    #[test]
    fn unscaled_rotated_pairs() {
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 20.0, 10.0),
            tex(20, 10),
            r(100, 50, 10, 20),
            &[r(100, 65, 10, 5)],
            &[],
            1.0,
            false,
            Transform::_90,
            false,
        );
        match p {
            DrawPlan::Unscaled {
                copy,
                blend,
                alpha,
                transform,
            } => {
                assert_eq!(transform, Transform::_90);
                assert_eq!(alpha, 255);
                assert!(blend.is_empty());
                assert_eq!(copy, vec![(Rect::new(15, 0, 5, 10), Rect::new(100, 65, 10, 5))]);
            }
            p => panic!("expected Unscaled, got {p:?}"),
        }
        // A 10x20 source onto a 10x20 dst under _90 is not 1:1.
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 10.0, 20.0),
            tex(20, 20),
            r(100, 50, 10, 20),
            &[r(100, 50, 10, 20)],
            &[],
            1.0,
            false,
            Transform::_90,
            false,
        );
        assert!(matches!(p, DrawPlan::Filtered { .. }), "{p:?}");
    }

    #[test]
    fn scaled_rotated_is_filtered_with_transform() {
        let p = plan_texture_draw(
            srcf(0.0, 0.0, 20.0, 10.0),
            tex(20, 10),
            r(0, 0, 20, 40),
            &[r(0, 0, 20, 40)],
            &[],
            1.0,
            false,
            Transform::_270,
            false,
        );
        match p {
            DrawPlan::Filtered {
                src,
                dst,
                copy_windows,
                transform,
                ..
            } => {
                assert_eq!(transform, Transform::_270);
                assert_eq!(src, (0.0, 0.0, 20.0, 10.0));
                assert_eq!(dst, Rect::new(0, 0, 20, 40));
                assert_eq!(copy_windows, vec![Rect::new(0, 0, 20, 40)]);
            }
            p => panic!("expected Filtered, got {p:?}"),
        }
    }

    #[test]
    fn trim_to_texture_left_overhang() {
        assert_eq!(
            trim_to_texture((-10.0, 0.0, 100.0, 50.0), 200, 100, tex(100, 50)),
            Some(((0.0, 0.0, 90.0, 50.0), Rect::new(20, 0, 180, 100)))
        );
    }

    #[test]
    fn trim_to_texture_inside_is_identity() {
        for (src, dw, dh) in [
            ((0.0, 0.0, 100.0, 50.0), 200, 100),
            ((2.5, 3.25, 40.0, 20.0), 17, 9),
            ((0.0, 0.0, 100.0, 50.0), 3, 2),
        ] {
            assert_eq!(
                trim_to_texture(src, dw, dh, tex(100, 50)),
                Some((src, Rect::new(0, 0, dw, dh))),
                "{src:?}"
            );
        }
    }

    #[test]
    fn trim_to_texture_keeps_far_edge_pixels_on_the_texture() {
        // phase-3 device case `filter_fade_blend_matches_model`: the src overhangs the 301x201
        // texture by 0.5 / 0.25 px (the last y sample centre, 201.14, is past the edge). Every
        // destination pixel starts on the texture, so nothing is trimmed: the last row and column
        // draw edge-clamped, as in phase 3.
        let src = (1.5, 2.25, 300.0, 200.0);
        assert_eq!(
            trim_to_texture(src, 135, 90, tex(301, 201)),
            Some((src, Rect::new(0, 0, 135, 90)))
        );
        // A destination pixel wholly past the edge goes (step 2: pixel 50 covers 100..102).
        assert_eq!(
            trim_to_texture((0.0, 0.0, 102.0, 50.0), 51, 50, tex(100, 50)),
            Some(((0.0, 0.0, 100.0, 50.0), Rect::new(0, 0, 50, 50)))
        );
        // Near side: a pixel straddling 0 goes, so the origin stays >= 0 (step 2: -0.5..1.5).
        assert_eq!(
            trim_to_texture((-0.5, 0.0, 20.0, 50.0), 10, 50, tex(100, 50)),
            Some(((1.5, 0.0, 18.0, 50.0), Rect::new(1, 0, 9, 50)))
        );
    }

    #[test]
    fn trim_to_texture_fully_outside_is_none() {
        assert_eq!(
            trim_to_texture((-60.0, 0.0, 50.0, 50.0), 100, 100, tex(100, 50)),
            None
        );
        assert_eq!(
            trim_to_texture((0.0, 60.0, 100.0, 20.0), 100, 100, tex(100, 50)),
            None
        );
        assert_eq!(
            trim_to_texture((100.0, 0.0, 10.0, 50.0), 20, 20, tex(100, 50)),
            None
        );
    }

    #[test]
    fn trim_to_texture_keeps_the_sampling() {
        // The kept destination pixels sample exactly where they did before the trim.
        let (src, dw, dh) = ((-7.3, 41.1, 60.0, 15.0), 23, 37);
        let ((x, y, w, h), sub) = trim_to_texture(src, dw, dh, tex(100, 50)).unwrap();
        let step = (src.2 / dw as f64, src.3 / dh as f64);
        assert!((w / sub.w as f64 - step.0).abs() < 1e-9 && (h / sub.h as f64 - step.1).abs() < 1e-9);
        assert!((x - (src.0 + sub.x as f64 * step.0)).abs() < 1e-9);
        assert!((y - (src.1 + sub.y as f64 * step.1)).abs() < 1e-9);
        assert!(x >= 0.0 && y >= 0.0);
        // The last kept pixels start inside the texture.
        assert!(x + w - step.0 < 100.0 && y + h - step.1 < 50.0);
    }

    #[test]
    fn filtered_trims_dst_and_windows() {
        // Left half of the source hangs off the texture: the left half of dst is not drawn.
        let p = plan_texture_draw(
            srcf(-50.0, 0.0, 100.0, 50.0),
            tex(100, 50),
            r(10, 10, 200, 100),
            &[r(0, 0, 300, 300)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        let (src, dst, copy, _, _) = filtered(p);
        assert_eq!(src, (0.0, 0.0, 50.0, 50.0));
        assert_eq!(dst, Rect::new(110, 10, 100, 100));
        assert_eq!(copy, vec![Rect::new(110, 10, 100, 100)]);
        // Damage only on the trimmed part: nothing.
        let p = plan_texture_draw(
            srcf(-50.0, 0.0, 100.0, 50.0),
            tex(100, 50),
            r(10, 10, 200, 100),
            &[r(10, 10, 50, 50)],
            &[],
            1.0,
            false,
            Transform::Normal,
            false,
        );
        assert_eq!(p, DrawPlan::Nothing);
    }

    #[test]
    fn filtered_trim_maps_back_through_the_transform() {
        // Under _90 the source's left (off-texture) half shows on the top half of dst.
        let p = plan_texture_draw(
            srcf(-50.0, 0.0, 100.0, 50.0),
            tex(100, 50),
            r(0, 0, 100, 200),
            &[r(0, 0, 100, 200)],
            &[],
            1.0,
            false,
            Transform::_90,
            false,
        );
        match p {
            DrawPlan::Filtered {
                src,
                dst,
                copy_windows,
                transform,
                ..
            } => {
                assert_eq!(transform, Transform::_90);
                assert_eq!(src, (0.0, 0.0, 50.0, 50.0));
                assert_eq!(dst, Rect::new(0, 100, 100, 100));
                assert_eq!(copy_windows, vec![Rect::new(0, 100, 100, 100)]);
            }
            p => panic!("expected Filtered, got {p:?}"),
        }
    }

    #[test]
    fn filtered_origin_never_negative() {
        let tx = tex(100, 50);
        let mut n = 0;
        for t in [Transform::Normal, Transform::_90, Transform::Flipped270] {
            for x in (-50..=150).step_by(7) {
                for y in (-50..=100).step_by(9) {
                    for (w, h) in [(13.5, 7.25), (100.0, 50.0), (61.0, 3.0), (0.75, 40.0)] {
                        for (dw, dh) in [(23, 37), (200, 9), (5, 120)] {
                            let src = srcf(x as f64 + 0.3, y as f64 - 0.6, w, h);
                            let p = plan_texture_draw(
                                src,
                                tx,
                                r(-5, 3, dw, dh),
                                &[r(-100, -100, 400, 400)],
                                &[],
                                1.0,
                                false,
                                t,
                                false,
                            );
                            if let DrawPlan::Filtered { src: s, dst: d, .. } = p {
                                n += 1;
                                assert!(s.0 >= 0.0 && s.1 >= 0.0, "{src:?} {dw}x{dh} {t:?}: {s:?}");
                                // The last kept pixels start inside the texture.
                                let pre =
                                    rect_inverse(t).transform_size(Size::<i32, Physical>::from((d.w, d.h)));
                                assert!(s.0 + s.2 - s.2 / (pre.w as f64) < 100.0);
                                assert!(s.1 + s.3 - s.3 / (pre.h as f64) < 50.0);
                            }
                        }
                    }
                }
            }
        }
        assert!(n > 1000, "only {n} filtered plans");
    }

    #[test]
    fn force_filter_turns_unscaled_into_filtered() {
        // A 1:1 draw (with damage and an opaque region on an alpha texture: copy and blend
        // windows), forced: the same src, dst, windows, alpha and transform, as `Filtered`.
        let plan = |force: bool, t: Transform, dst: Rectangle<i32, Physical>| {
            plan_texture_draw(
                srcf(4.0, 6.0, 20.0, 10.0),
                tex(40, 30),
                dst,
                &[r(0, 0, 500, 500)],
                &[r(100, 50, 8, 100)],
                1.0,
                true,
                t,
                force,
            )
        };
        let (copy, blend) = match plan(false, Transform::Normal, r(100, 50, 20, 10)) {
            DrawPlan::Unscaled {
                copy,
                blend,
                transform: Transform::Normal,
                ..
            } => (copy, blend),
            p => panic!("expected Unscaled, got {p:?}"),
        };
        assert!(!copy.is_empty() && !blend.is_empty());
        match plan(true, Transform::Normal, r(100, 50, 20, 10)) {
            DrawPlan::Filtered {
                src,
                dst,
                copy_windows,
                blend_windows,
                alpha,
                transform,
            } => {
                assert_eq!(src, (4.0, 6.0, 20.0, 10.0));
                assert_eq!(dst, Rect::new(100, 50, 20, 10));
                assert_eq!(copy_windows, copy.iter().map(|&(_, d)| d).collect::<Vec<_>>());
                assert_eq!(blend_windows, blend.iter().map(|&(_, d)| d).collect::<Vec<_>>());
                assert_eq!((alpha, transform), (255, Transform::Normal));
            }
            p => panic!("expected Filtered, got {p:?}"),
        }
        // Under _90 (a 10x20 dst is 1:1 for the 20x10 source) the Filtered plan carries _90.
        assert!(matches!(
            plan(false, Transform::_90, r(100, 50, 10, 20)),
            DrawPlan::Unscaled {
                transform: Transform::_90,
                ..
            }
        ));
        match plan(true, Transform::_90, r(100, 50, 10, 20)) {
            DrawPlan::Filtered {
                src, dst, transform, ..
            } => {
                assert_eq!(transform, Transform::_90);
                assert_eq!(src, (4.0, 6.0, 20.0, 10.0));
                assert_eq!(dst, Rect::new(100, 50, 10, 20));
            }
            p => panic!("expected Filtered, got {p:?}"),
        }
    }
}
