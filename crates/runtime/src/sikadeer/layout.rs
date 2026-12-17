//! Classical page layout. Native OpenCV builds binary masks and connected
//! components. All geometry here is in half-open, original-resolution pixels.
use super::Image;
use anyhow::{Result, ensure};
use serde::Serialize;

type Rect = [usize; 4];

unsafe extern "C" {
    fn of_ocr_blocks(
        data: *mut u8,
        h: i32,
        w: i32,
        boxes: *mut i32,
        cap: i32,
        height: *mut f64,
    ) -> i32;
    fn of_ocr_ink(data: *const u8, h: i32, w: i32, out: *mut u8) -> i32;
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n == 0 {
        0.
    } else {
        (values[n / 2] + values[(n - 1) / 2]) * 0.5
    }
}

fn filled(input: &[usize]) -> (Vec<(usize, usize)>, f64) {
    let peak = input.iter().copied().max().unwrap_or_default() as f32;
    let mut segments = vec![];
    let mut start = None;
    for (i, &n) in input.iter().chain([&0]).enumerate() {
        if n as f32 > 0.03 * peak {
            start.get_or_insert(i);
        } else if let Some(j) = start.take() {
            segments.push((j, i));
        }
    }
    let thickness =
        |pairs: &[(usize, usize)]| median(pairs.iter().map(|&(a, b)| (b - a) as f64).collect());
    let thin = 0.4 * thickness(&segments);
    let mut merged: Vec<(usize, usize)> = vec![];
    for (a, b) in segments {
        if let Some(last) = merged.last_mut()
            && (((b - a) as f64) < thin || ((last.1 - last.0) as f64) < thin)
        {
            last.1 = b;
        } else {
            merged.push((a, b));
        }
    }
    let t = thickness(&merged);
    (merged, t)
}

fn split(img: &Image) -> Result<(bool, Vec<Rect>)> {
    let (h, w) = (img.h, img.w);
    let mut ink = vec![0; h * w];
    // SAFETY: Image guarantees exactly 3*h*w bytes. The call writes one
    // byte per pixel and retains neither pointer.
    ensure!(
        unsafe { of_ocr_ink(img.rgb.as_ptr(), h as i32, w as i32, ink.as_mut_ptr()) } != 0,
        "line segmentation failed"
    );
    let mut rows = vec![0; h];
    let mut cols = vec![0; w];
    let mut count = 0;
    for (i, &v) in ink.iter().enumerate() {
        if v > 0 {
            count += 1;
            rows[i / w] += 1;
            cols[i % w] += 1;
        }
    }
    if count < 8 {
        return Ok((false, vec![[0, 0, w, h]]));
    }
    let extent = |v: &[usize]| {
        (
            v.iter().position(|&n| n > 0).unwrap(),
            1 + v.iter().rposition(|&n| n > 0).unwrap(),
        )
    };
    let (x0, x1) = extent(&cols);
    let (y0, y1) = extent(&rows);
    let (rs, tr) = filled(&rows);
    let (cs, tc) = filled(&cols);
    let vertical = (y1 - y0) as f64 / tc.max(1.) > 1.15 * (x1 - x0) as f64 / tr.max(1.);
    let boxes = if vertical {
        let p = (tc * 0.18) as usize;
        cs.iter()
            .rev()
            .map(|&(a, b)| {
                [
                    a.saturating_sub(p),
                    y0.saturating_sub(p),
                    (b + p).min(w),
                    (y1 + p).min(h),
                ]
            })
            .collect()
    } else {
        let p = (tr * 0.18) as usize;
        rs.iter()
            .map(|&(a, b)| {
                [
                    x0.saturating_sub(p),
                    a.saturating_sub(p),
                    (x1 + p).min(w),
                    (b + p).min(h),
                ]
            })
            .collect()
    };
    Ok((vertical, boxes))
}

fn width(a: Rect) -> usize {
    a[2] - a[0]
}
fn height(a: Rect) -> usize {
    a[3] - a[1]
}
fn overlap(a: Rect, b: Rect, axis: usize) -> usize {
    a[axis + 2]
        .min(b[axis + 2])
        .saturating_sub(a[axis].max(b[axis]))
}
fn union(a: Rect, b: Rect) -> Rect {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

fn columns(run: &mut [Rect], out: &mut Vec<Rect>) {
    run.sort_by_key(|b| b[0]);
    let mut cols: Vec<Vec<Rect>> = vec![];
    for &b in run.iter() {
        if let Some(c) = cols
            .iter_mut()
            .find(|c| b[0] < c.last().unwrap()[2] && b[2] > c[0][0])
        {
            c.push(b);
        } else {
            cols.push(vec![b]);
        }
    }
    run.sort_by_key(|b| b[1] + b[3]);
    let mut rows: Vec<(Rect, Vec<Rect>)> = vec![];
    for &b in run.iter() {
        if let Some((area, siblings)) = rows.last_mut()
            && 2 * overlap(b, *area, 1) > height(b)
        {
            *area = union(*area, b);
            siblings.push(b);
        } else {
            rows.push((b, vec![b]));
        }
    }
    // Multiple, aligned label/value pairs form a table. Read these row-first.
    if cols.len() >= 2
        && rows.len() >= 3
        && rows.iter().filter(|(_, r)| r.len() >= 2).count() * 5 >= rows.len() * 3
    {
        for (_, mut r) in rows {
            r.sort_by_key(|a| a[0]);
            out.extend(r);
        }
    } else {
        for mut c in cols {
            c.sort_by_key(|a| a[1]);
            out.extend(c);
        }
    }
}

fn order(src: &[Rect], ch: f64, w: usize) -> Vec<Rect> {
    let mut boxes: Vec<Rect> = src
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(i, a)| {
            let duplicate = src.iter().enumerate().any(|(j, &b)| {
                i != j && 10 * overlap(a, b, 0) * overlap(a, b, 1) >= 9 * width(a) * height(a)
            });
            (!duplicate).then_some(a)
        })
        .collect();
    // Attach a short isolated label or list number to its neighbouring block.
    loop {
        let mut indices: Vec<_> = (0..boxes.len()).collect();
        indices.sort_by_key(|&i| width(boxes[i]));
        let pair = indices.into_iter().find_map(|i| {
            let a = boxes[i];
            if width(a) as f64 >= 4. * ch {
                return None;
            }
            boxes
                .iter()
                .position(|&b| {
                    width(a) < width(b)
                        && 2 * overlap(a, b, 1) > height(a)
                        && (b[0].saturating_sub(a[2]).max(a[0].saturating_sub(b[2])) as f64)
                            < 2.5 * ch
                })
                .map(|j| (i, j))
        });
        let Some((i, j)) = pair else { break };
        boxes[j] = union(boxes[i], boxes[j]);
        boxes.remove(i);
    }
    boxes.sort_by_key(|b| b[1]);
    let mut out = vec![];
    let mut run = vec![];
    for b in boxes {
        if width(b) * 5 >= w * 3 {
            columns(&mut run, &mut out);
            run.clear();
            out.push(b);
        } else {
            run.push(b);
        }
    }
    columns(&mut run, &mut out);
    out
}

#[derive(Serialize, Clone, Debug)]
pub struct Region {
    pub pixels: Rect,
    pub bbox: Rect,
}

impl Image {
    pub fn crop(&self, [x0, y0, x1, y1]: Rect) -> Result<Self> {
        ensure!(
            x0 < x1 && y0 < y1 && x1 <= self.w && y1 <= self.h,
            "invalid OCR crop"
        );
        let mut dst = Vec::with_capacity((y1 - y0) * (x1 - x0) * 3);
        for y in y0..y1 {
            dst.extend_from_slice(&self.rgb[(y * self.w + x0) * 3..(y * self.w + x1) * 3]);
        }
        Self::rgb(y1 - y0, x1 - x0, dst)
    }
    pub(super) fn region(&self, pixels: Rect) -> Region {
        let bbox = std::array::from_fn(|i| {
            (pixels[i] as f64 / [self.w, self.h][i % 2] as f64 * 999.).round_ties_even() as usize
        });
        Region { pixels, bbox }
    }
}

pub(super) struct Plan {
    pub image: Image,
    pub blocks: Vec<(Region, Vec<Region>, bool)>,
    pub fallback: bool,
}

pub(super) fn plan(src: &Image) -> Result<Plan> {
    let mut image = src.clone();
    let (h, w) = (image.h, image.w);
    let mut raw = vec![[0i32; 4]; 1024];
    let mut ch = 0.;
    // SAFETY: the RGB copy is exclusive. Each entry holds four i32s.
    // OpenCV returns at most raw.len() boxes, or -1 on error/overflow.
    let n = unsafe {
        of_ocr_blocks(
            image.rgb.as_mut_ptr(),
            h as i32,
            w as i32,
            raw.as_mut_ptr().cast(),
            raw.len() as i32,
            &mut ch,
        )
    };
    ensure!(
        n >= 0 && n as usize <= raw.len(),
        "page separation failed or too many components"
    );
    let mut boxes: Vec<_> = raw[..n as usize]
        .iter()
        .map(|b| b.map(|v| v as usize))
        .collect();
    if boxes.is_empty() {
        boxes.push([0, 0, w, h]);
    }
    let mut blocks = vec![];
    let mut ratios = vec![];
    for [x, y, r, b] in order(&boxes, ch, w) {
        let rect = [
            x.saturating_sub(4),
            y.saturating_sub(4),
            (r + 4).min(w),
            (b + 4).min(h),
        ];
        let (v, lines) = split(&image.crop(rect)?)?;
        let mut spans = vec![];
        for [a, b, c, d] in lines {
            if c - a < 6 || d - b < 6 {
                continue;
            }
            let ratio = (c - a) as f64 / (d - b) as f64;
            ratios.push(if v { 1. / ratio } else { ratio });
            spans.push(image.region([a + rect[0], b + rect[1], c + rect[0], d + rect[1]]));
        }
        if !spans.is_empty() {
            blocks.push((image.region(rect), spans, v));
        }
    }
    let fallback =
        ratios.is_empty() || (h.max(w) <= 1280 && ratios.len() >= 3 && median(ratios) < 2.5);
    if fallback {
        let page = src.region([0, 0, w, h]);
        blocks = vec![(page.clone(), vec![page], false)];
        image = src.clone();
    }
    Ok(Plan {
        image,
        blocks,
        fallback,
    })
}

#[test]
fn forms_and_columns() {
    let form = [
        [12, 1, 19, 4],
        [12, 12, 20, 15],
        [12, 6, 20, 9],
        [1, 1, 4, 4],
        [1, 6, 4, 9],
        [1, 12, 4, 15],
    ];
    assert_eq!(
        order(&form, 1., 30),
        [form[3], form[0], form[4], form[2], form[5], form[1]]
    );
    let cols = [[1, 0, 10, 10], [25, 1, 35, 6], [1, 15, 10, 25]];
    assert_eq!(order(&cols, 1., 40), [cols[0], cols[2], cols[1]]);
}
