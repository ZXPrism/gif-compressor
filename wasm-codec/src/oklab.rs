//! Björn Ottosson's Oklab perceptual color space + fast LUTs for palette quantization
//! and cache-friendly perceptual Lossy LZW matching.

/// Precomputed sRGB u8 -> linear f32 lookup table (generated at runtime once or inline).
#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = (v as f32) * (1.0 / 255.0);
    if x <= 0.04045 {
        x * (1.0 / 12.92)
    } else {
        ((x + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_u8(x: f32) -> u8 {
    let clamped = x.clamp(0.0, 1.0);
    let s = if clamped <= 0.0031308 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Oklab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

#[inline]
pub fn rgb_to_oklab(r: u8, g: u8, b: u8) -> Oklab {
    let rl = srgb_u8_to_linear(r);
    let gl = srgb_u8_to_linear(g);
    let bl = srgb_u8_to_linear(b);

    let l = 0.412_221_46 * rl + 0.536_332_55 * gl + 0.051_445_995 * bl;
    let m = 0.211_903_5 * rl + 0.680_699_5 * gl + 0.107_396_96 * bl;
    let s = 0.088_302_46 * rl + 0.281_718_85 * gl + 0.629_978_7 * bl;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    Oklab {
        l: 0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        a: 1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        b: 0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
    }
}

#[inline]
pub fn oklab_to_rgb(c: Oklab) -> [u8; 3] {
    let l_ = c.l + 0.396_337_78 * c.a + 0.215_803_76 * c.b;
    let m_ = c.l - 0.105_561_346 * c.a - 0.063_854_17 * c.b;
    let s_ = c.l - 0.089_484_18 * c.a - 1.291_485_5 * c.b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let rl = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let gl = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s;
    let bl = -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s;

    [
        linear_to_srgb_u8(rl),
        linear_to_srgb_u8(gl),
        linear_to_srgb_u8(bl),
    ]
}

#[inline]
pub fn oklab_dist_sq(x: Oklab, y: Oklab) -> f32 {
    let dl = x.l - y.l;
    let da = x.a - y.a;
    let db = x.b - y.b;
    dl * dl + da * da + db * db
}

pub const MAX_NEIGHBORS: usize = 10;

/// Precomputed perceptual lookup tables for a GIF palette (<= 256 colors).
/// Fits comfortably inside L1/L2 CPU cache (~8 KB for Oklab + neighbors).
pub struct PaletteLut {
    pub oklab: [Oklab; 256],
    /// Sorted nearest opaque neighbor palette indices for each color within `max_delta_e`.
    pub neighbors: [[u8; MAX_NEIGHBORS]; 256],
    pub neighbor_counts: [u8; 256],
    pub num_colors: usize,
    pub transparent_idx: i16,
}

impl PaletteLut {
    /// Build Oklab coordinates and per-color neighbor lists within `max_delta_e` (in Oklab units,
    /// e.g. 0.02 = very subtle, 0.08 = moderate, 0.16 = aggressive lossy).
    pub fn build(palette_rgb: &[u8], transparent_idx: i16, max_delta_e: f32) -> Self {
        let num_colors = (palette_rgb.len() / 3).min(256);
        let mut oklab = [Oklab::default(); 256];
        for i in 0..num_colors {
            oklab[i] = rgb_to_oklab(
                palette_rgb[i * 3],
                palette_rgb[i * 3 + 1],
                palette_rgb[i * 3 + 2],
            );
        }

        let mut neighbors = [[0u8; MAX_NEIGHBORS]; 256];
        let mut neighbor_counts = [0u8; 256];

        if max_delta_e > 0.0 {
            let max_sq = max_delta_e * max_delta_e;
            let mut candidates: Vec<(f32, u8)> = Vec::with_capacity(32);

            for i in 0..num_colors {
                if (i as i16) == transparent_idx {
                    continue;
                }
                candidates.clear();
                let ci = oklab[i];
                for j in 0..num_colors {
                    if j == i || (j as i16) == transparent_idx {
                        continue;
                    }
                    let d2 = oklab_dist_sq(ci, oklab[j]);
                    if d2 <= max_sq {
                        candidates.push((d2, j as u8));
                    }
                }
                candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let count = candidates.len().min(MAX_NEIGHBORS);
                for k in 0..count {
                    neighbors[i][k] = candidates[k].1;
                }
                neighbor_counts[i] = count as u8;
            }
        }

        Self {
            oklab,
            neighbors,
            neighbor_counts,
            num_colors,
            transparent_idx,
        }
    }
}
