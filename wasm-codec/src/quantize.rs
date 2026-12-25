//! Fast Oklab-refined variance-weighted Median-Cut palette builder.
//! Quantizes sampled RGBA pixels into `max_colors` (2..=255) perceptual RGB entries in ~2-5ms.

use crate::oklab::{oklab_dist_sq, oklab_to_rgb, rgb_to_oklab, Oklab};

const HIST_BITS: usize = 5;
const HIST_SIDE: usize = 1 << HIST_BITS; // 32
const HIST_SIZE: usize = HIST_SIDE * HIST_SIDE * HIST_SIDE; // 32,768

#[derive(Clone, Copy)]
struct HistBin {
    oklab: Oklab,
    weight: f32,
}

#[derive(Clone, Copy)]
struct ColorBox {
    start: usize,
    end: usize,
    /// Variance-weighted split priority (higher = split next)
    priority: f32,
    longest_axis: u8,
}

impl ColorBox {
    fn compute(bins: &[HistBin], start: usize, end: usize) -> Self {
        if end <= start + 1 {
            return Self {
                start,
                end,
                priority: 0.0,
                longest_axis: 0,
            };
        }

        let mut total_w = 0.0f32;
        let mut mean_l = 0.0f32;
        let mut mean_a = 0.0f32;
        let mut mean_b = 0.0f32;

        for bin in &bins[start..end] {
            total_w += bin.weight;
            mean_l += bin.oklab.l * bin.weight;
            mean_a += bin.oklab.a * bin.weight;
            mean_b += bin.oklab.b * bin.weight;
        }

        if total_w <= 0.0 {
            return Self {
                start,
                end,
                priority: 0.0,
                longest_axis: 0,
            };
        }

        let inv_w = 1.0 / total_w;
        mean_l *= inv_w;
        mean_a *= inv_w;
        mean_b *= inv_w;

        let mut var_l = 0.0f32;
        let mut var_a = 0.0f32;
        let mut var_b = 0.0f32;

        for bin in &bins[start..end] {
            let dl = bin.oklab.l - mean_l;
            let da = bin.oklab.a - mean_a;
            let db = bin.oklab.b - mean_b;
            var_l += dl * dl * bin.weight;
            var_a += da * da * bin.weight;
            var_b += db * db * bin.weight;
        }

        let longest_axis = if var_l >= var_a && var_l >= var_b {
            0
        } else if var_a >= var_b {
            1
        } else {
            2
        };

        Self {
            start,
            end,
            priority: var_l + var_a + var_b,
            longest_axis,
        }
    }
}

/// Build an optimal RGB palette of up to `max_colors` (<= 255) entries from sampled RGBA pixels.
/// Returns a flat RGB byte vector of length `max_colors * 3` (unused slots zero-padded).
pub fn build_palette_from_rgba(rgba: &[u8], max_colors: usize) -> Vec<u8> {
    let target_k = max_colors.clamp(2, 255);
    let mut counts = vec![0u32; HIST_SIZE];
    let mut sum_r = vec![0u64; HIST_SIZE];
    let mut sum_g = vec![0u64; HIST_SIZE];
    let mut sum_b = vec![0u64; HIST_SIZE];

    let pixel_count = rgba.len() / 4;
    // Stride if huge sample so histogram stays <2ms
    let stride = (pixel_count / 250_000).max(1);
    let mut i = 0usize;
    while i < pixel_count {
        let off = i * 4;
        if rgba[off + 3] >= 128 {
            let r = rgba[off];
            let g = rgba[off + 1];
            let b = rgba[off + 2];
            let idx = (((r as usize) >> 3) << 10) | (((g as usize) >> 3) << 5) | ((b as usize) >> 3);
            counts[idx] += 1;
            sum_r[idx] += r as u64;
            sum_g[idx] += g as u64;
            sum_b[idx] += b as u64;
        }
        i += stride;
    }

    let mut bins: Vec<HistBin> = Vec::with_capacity(4096);
    for idx in 0..HIST_SIZE {
        let c = counts[idx];
        if c > 0 {
            let r = (sum_r[idx] / c as u64) as u8;
            let g = (sum_g[idx] / c as u64) as u8;
            let b = (sum_b[idx] / c as u64) as u8;
            bins.push(HistBin {
                oklab: rgb_to_oklab(r, g, b),
                weight: c as f32,
            });
        }
    }

    quantize_bins(bins, target_k)
}

/// Build an optimal palette directly from already-decoded 8-bit indexed pixels + palettes!
/// Avoids expanding to full RGBA when estimating global palettes from original GIF frames.
pub fn build_palette_from_indexed_hist(
    rgb_weights: &[(u8, u8, u8, u32)],
    max_colors: usize,
) -> Vec<u8> {
    let target_k = max_colors.clamp(2, 255);
    let mut counts = vec![0u32; HIST_SIZE];
    let mut sum_r = vec![0u64; HIST_SIZE];
    let mut sum_g = vec![0u64; HIST_SIZE];
    let mut sum_b = vec![0u64; HIST_SIZE];

    for &(r, g, b, w) in rgb_weights {
        if w == 0 {
            continue;
        }
        let idx = (((r as usize) >> 3) << 10) | (((g as usize) >> 3) << 5) | ((b as usize) >> 3);
        counts[idx] = counts[idx].saturating_add(w);
        sum_r[idx] += (r as u64) * (w as u64);
        sum_g[idx] += (g as u64) * (w as u64);
        sum_b[idx] += (b as u64) * (w as u64);
    }

    let mut bins: Vec<HistBin> = Vec::with_capacity(2048);
    for idx in 0..HIST_SIZE {
        let c = counts[idx];
        if c > 0 {
            let r = (sum_r[idx] / c as u64) as u8;
            let g = (sum_g[idx] / c as u64) as u8;
            let b = (sum_b[idx] / c as u64) as u8;
            bins.push(HistBin {
                oklab: rgb_to_oklab(r, g, b),
                weight: c as f32,
            });
        }
    }

    quantize_bins(bins, target_k)
}

fn quantize_bins(mut bins: Vec<HistBin>, target_k: usize) -> Vec<u8> {
    if bins.is_empty() {
        return vec![0u8; target_k * 3];
    }

    if bins.len() <= target_k {
        let mut out = vec![0u8; target_k * 3];
        let first_rgb = oklab_to_rgb(bins[0].oklab);
        for idx in 0..target_k {
            let rgb = if idx < bins.len() {
                oklab_to_rgb(bins[idx].oklab)
            } else {
                first_rgb
            };
            out[idx * 3] = rgb[0];
            out[idx * 3 + 1] = rgb[1];
            out[idx * 3 + 2] = rgb[2];
        }
        return out;
    }

    let mut boxes: Vec<ColorBox> = Vec::with_capacity(target_k);
    boxes.push(ColorBox::compute(&bins, 0, bins.len()));

    while boxes.len() < target_k {
        let mut best_idx = None;
        let mut best_prio = 0.0f32;
        for (idx, b) in boxes.iter().enumerate() {
            if b.end > b.start + 1 && b.priority > best_prio {
                best_prio = b.priority;
                best_idx = Some(idx);
            }
        }
        let Some(bi) = best_idx else {
            break;
        };

        let cbox = boxes[bi];
        let slice = &mut bins[cbox.start..cbox.end];
        match cbox.longest_axis {
            0 => slice.sort_unstable_by(|x, y| x.oklab.l.total_cmp(&y.oklab.l)),
            1 => slice.sort_unstable_by(|x, y| x.oklab.a.total_cmp(&y.oklab.a)),
            _ => slice.sort_unstable_by(|x, y| x.oklab.b.total_cmp(&y.oklab.b)),
        }

        let total_w: f32 = slice.iter().map(|b| b.weight).sum();
        let half_w = total_w * 0.5;
        let mut acc = 0.0f32;
        let mut split_rel = 1usize;
        for (j, bin) in slice.iter().enumerate() {
            acc += bin.weight;
            if acc >= half_w {
                split_rel = j.clamp(1, slice.len() - 1);
                break;
            }
        }
        let mid = cbox.start + split_rel;

        boxes[bi] = ColorBox::compute(&bins, cbox.start, mid);
        boxes.push(ColorBox::compute(&bins, mid, cbox.end));
    }

    let k = boxes.len();
    let mut centroids: Vec<Oklab> = Vec::with_capacity(k);
    for b in &boxes {
        let mut w = 0.0f32;
        let mut l = 0.0f32;
        let mut a = 0.0f32;
        let mut bv = 0.0f32;
        for bin in &bins[b.start..b.end] {
            w += bin.weight;
            l += bin.oklab.l * bin.weight;
            a += bin.oklab.a * bin.weight;
            bv += bin.oklab.b * bin.weight;
        }
        centroids.push(if w > 0.0 {
            Oklab {
                l: l / w,
                a: a / w,
                b: bv / w,
            }
        } else {
            Oklab::default()
        });
    }

    let mut acc_l = vec![0.0f32; k];
    let mut acc_a = vec![0.0f32; k];
    let mut acc_b = vec![0.0f32; k];
    let mut acc_w = vec![0.0f32; k];

    for _ in 0..2 {
        acc_l.fill(0.0);
        acc_a.fill(0.0);
        acc_b.fill(0.0);
        acc_w.fill(0.0);

        for bin in &bins {
            let mut best_c = 0usize;
            let mut best_d2 = f32::MAX;
            for (ci, cent) in centroids.iter().enumerate() {
                let d2 = oklab_dist_sq(bin.oklab, *cent);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = ci;
                }
            }
            acc_l[best_c] += bin.oklab.l * bin.weight;
            acc_a[best_c] += bin.oklab.a * bin.weight;
            acc_b[best_c] += bin.oklab.b * bin.weight;
            acc_w[best_c] += bin.weight;
        }

        for ci in 0..k {
            if acc_w[ci] > 0.0 {
                let inv = 1.0 / acc_w[ci];
                centroids[ci] = Oklab {
                    l: acc_l[ci] * inv,
                    a: acc_a[ci] * inv,
                    b: acc_b[ci] * inv,
                };
            }
        }
    }

    centroids.sort_unstable_by(|x, y| x.l.total_cmp(&y.l));

    let mut out = vec![0u8; target_k * 3];
    for (ci, cent) in centroids.iter().enumerate() {
        let rgb = oklab_to_rgb(*cent);
        out[ci * 3] = rgb[0];
        out[ci * 3 + 1] = rgb[1];
        out[ci * 3 + 2] = rgb[2];
    }
    out
}
