//! Pure geometry for texture draws: damage clipping, src↔dst mapping, the opaque split, the
//! filtered/unscaled decision and the de-tile region. No FFI, no device.
//!
//! All rectangles here are in target (absolute physical) coordinates; the frame translates
//! smithay's dst-relative damage and opaque regions before calling in.

use crate::utils::{Buffer as BufferCoord, Physical, Rectangle, Size};

use super::cmd::Rect;

/// How one `render_texture_from_to` turns into 2D-core ops.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DrawPlan {
    /// 1:1: `(src rect, dst rect)` pairs, copied or blended.
    Unscaled {
        copy: Vec<(Rect, Rect)>,
        blend: Vec<(Rect, Rect)>,
        alpha: u8,
    },
    /// Bilinear filter blit of `src` (`x, y, w, h` in source pixels, fractional) onto `dst`,
    /// writing only inside the windows (damage ∩ `dst`), copied or blended. For a scaled or
    /// sub-pixel source.
    Filtered {
        src: (f64, f64, f64, f64),
        dst: Rect,
        copy_windows: Vec<Rect>,
        blend_windows: Vec<Rect>,
        alpha: u8,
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

/// Plan drawing `src` of a `tex_size` texture onto `dst`, limited to `damage`.
///
/// `damage` and `opaque` are in target coordinates (not relative to `dst`). Damage is clipped
/// to `dst`; empty results are dropped. With `alpha == 1`, regions where the texture is known to
/// be opaque (no alpha channel, or inside `opaque`) are copied, the rest blended; with
/// `alpha < 1` everything blends.
pub(crate) fn plan_texture_draw(
    src: Rectangle<f64, BufferCoord>,
    tex_size: Size<i32, BufferCoord>,
    dst: Rectangle<i32, Physical>,
    damage: &[Rectangle<i32, Physical>],
    opaque: &[Rectangle<i32, Physical>],
    alpha: f32,
    tex_has_alpha: bool,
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

    let whole = |v: f64| (v - v.round()).abs() < UNSCALED_EPS;
    let unscaled = (src.size.w - dst.size.w as f64).abs() < UNSCALED_EPS
        && (src.size.h - dst.size.h as f64).abs() < UNSCALED_EPS
        && whole(src.loc.x)
        && whole(src.loc.y);
    if unscaled {
        // Integer source origin, kept inside the texture where the size allows.
        let clamp = |v: f64, len: i32, tex: i32| (v.round() as i32).clamp(0, (tex - len).max(0));
        let sx = clamp(src.loc.x, dst.size.w, tex_size.w);
        let sy = clamp(src.loc.y, dst.size.h, tex_size.h);
        let (dx, dy) = (sx - dst.loc.x, sy - dst.loc.y);
        let pairs = |rects: Vec<Rect>| -> Vec<(Rect, Rect)> {
            rects
                .into_iter()
                .map(|d| (Rect::new(d.x + dx, d.y + dy, d.w, d.h), d))
                .collect()
        };
        return DrawPlan::Unscaled {
            copy: pairs(copy),
            blend: pairs(blend),
            alpha: a,
        };
    }

    DrawPlan::Filtered {
        src: (src.loc.x, src.loc.y, src.size.w, src.size.h),
        dst: to_rect(dst),
        copy_windows: copy,
        blend_windows: blend,
        alpha: a,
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
            DrawPlan::Unscaled { copy, blend, alpha } => (copy, blend, alpha),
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
        );
        let (copy, blend, _) = unscaled(p);
        let copy_d: Vec<Rect> = copy.iter().map(|p| p.1).collect();
        let blend_d: Vec<Rect> = blend.iter().map(|p| p.1).collect();
        assert!(!copy_d.is_empty() && !blend_d.is_empty());
        assert_eq!(area(&copy_d) + area(&blend_d), 40 * 30);
        for y in 15..55 {
            for x in 5..55 {
                let inside = x >= 10 && x < 50 && y >= 20 && y < 50;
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
}
