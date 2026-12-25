//! High-speed flat-hash-table GIF LZW encoder + perceptual Oklab Lossy LZW encoder.
//!
//! Speed techniques:
//! - Open-addressing power-of-2 hash table (8192 slots) with 16-bit generation epoch:
//!   resetting the dictionary on Clear codes is O(1) (`epoch += 1`), zero `memset`!
//! - 64-bit bit accumulator writing directly into 255-byte GIF sub-blocks.
//! - Lossy path uses precomputed Oklab neighbor lists + damped scanline error diffusion
//!   to extend LZW dictionary runs smoothly without banding or static-background corruption.

use crate::oklab::{oklab_dist_sq, Oklab, PaletteLut};

const HASH_SIZE: usize = 8192;
const HASH_MASK: usize = HASH_SIZE - 1;
const MAX_CODE: u16 = 4096;

#[derive(Clone, Copy, Default)]
struct HashSlot {
    /// Packed key: `(prefix << 8) | pixel`
    key: u32,
    code: u16,
    epoch: u16,
}

pub struct LzwEncoder {
    table: Box<[HashSlot; HASH_SIZE]>,
    epoch: u16,
}

impl LzwEncoder {
    pub fn new() -> Self {
        Self {
            table: Box::new([HashSlot::default(); HASH_SIZE]),
            epoch: 1,
        }
    }

    #[inline]
    fn reset_table(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for slot in self.table.iter_mut() {
                slot.epoch = 0;
            }
            self.epoch = 1;
        }
    }

    #[inline]
    fn hash(key: u32) -> usize {
        // Fast Knuth-style multiplicative hash for 20-bit key -> 13-bit index
        ((key.wrapping_mul(0x9E37_79B1)) >> 19) as usize & HASH_MASK
    }

    #[inline]
    fn lookup(&self, prefix: u16, pixel: u8) -> Option<u16> {
        let key = ((prefix as u32) << 8) | (pixel as u32);
        let mut idx = Self::hash(key);
        let ep = self.epoch;
        loop {
            let slot = self.table[idx];
            if slot.epoch != ep {
                return None;
            }
            if slot.key == key {
                return Some(slot.code);
            }
            idx = (idx + 1) & HASH_MASK;
        }
    }

    #[inline]
    fn insert(&mut self, prefix: u16, pixel: u8, code: u16) {
        let key = ((prefix as u32) << 8) | (pixel as u32);
        let mut idx = Self::hash(key);
        let ep = self.epoch;
        loop {
            let slot = &mut self.table[idx];
            if slot.epoch != ep {
                slot.key = key;
                slot.code = code;
                slot.epoch = ep;
                return;
            }
            idx = (idx + 1) & HASH_MASK;
        }
    }

    /// Encode indexed pixels into GIF LZW sub-blocks (including trailing 0x00 block terminator,
    /// NOT including the leading `min_code_size` byte).
    pub fn encode_lossless(&mut self, pixels: &[u8], min_code_size: u8, out: &mut Vec<u8>) {
        let mcs = min_code_size.clamp(2, 8);
        let clear_code: u16 = 1u16 << mcs;
        let eoi_code: u16 = clear_code + 1;
        let max_pixel: u8 = (clear_code - 1) as u8;

        let mut writer = SubBlockBitWriter::new(out);
        let mut code_size: u32 = (mcs as u32) + 1;
        let mut next_code: u16 = eoi_code + 1;
        let mut max_code_for_size: u16 = 1u16 << code_size;

        self.reset_table();
        writer.write_bits(clear_code, code_size);

        if pixels.is_empty() {
            writer.write_bits(eoi_code, code_size);
            writer.finish();
            return;
        }

        let mut prefix: u16 = (pixels[0] & max_pixel) as u16;

        for &raw_px in &pixels[1..] {
            let px = raw_px & max_pixel;
            if let Some(found) = self.lookup(prefix, px) {
                prefix = found;
            } else {
                writer.write_bits(prefix, code_size);
                if next_code < MAX_CODE {
                    self.insert(prefix, px, next_code);
                    next_code += 1;
                    if next_code > max_code_for_size && code_size < 12 {
                        code_size += 1;
                        max_code_for_size = 1u16 << code_size;
                    }
                } else {
                    writer.write_bits(clear_code, code_size);
                    self.reset_table();
                    code_size = (mcs as u32) + 1;
                    next_code = eoi_code + 1;
                    max_code_for_size = 1u16 << code_size;
                }
                prefix = px as u16;
            }
        }

        writer.write_bits(prefix, code_size);
        writer.write_bits(eoi_code, code_size);
        writer.finish();
    }

    /// Perceptual Lossy LZW encoder using Oklab distance LUT + damped scanline error diffusion.
    /// `lambda` is the max allowed perceptual Oklab ΔE for substituting a dictionary-extending color
    /// (0.0 = exact lossless; ~0.02..0.18 = subtle to aggressive lossy).
    pub fn encode_lossy(
        &mut self,
        pixels: &[u8],
        width: usize,
        min_code_size: u8,
        lut: &PaletteLut,
        lambda: f32,
        out: &mut Vec<u8>,
    ) {
        if lambda <= 0.0005 || pixels.is_empty() {
            self.encode_lossless(pixels, min_code_size, out);
            return;
        }

        let mcs = min_code_size.clamp(2, 8);
        let clear_code: u16 = 1u16 << mcs;
        let eoi_code: u16 = clear_code + 1;
        let max_pixel: u8 = (clear_code - 1) as u8;
        let trans_idx = lut.transparent_idx;
        let max_err_sq = lambda * lambda;

        let mut writer = SubBlockBitWriter::new(out);
        let mut code_size: u32 = (mcs as u32) + 1;
        let mut next_code: u16 = eoi_code + 1;
        let mut max_code_for_size: u16 = 1u16 << code_size;

        self.reset_table();
        writer.write_bits(clear_code, code_size);

        let mut prefix: u16 = (pixels[0] & max_pixel) as u16;
        let mut err = Oklab::default();
        let mut col: usize = 1;
        let row_w = width.max(1);
        // Cap consecutive fuzzy substitutions so Lossy LZW never smears flat streaks across edges
        let mut fuzzy_streak: u8 = 0;
        let max_fuzzy_streak: u8 = 4;

        for &raw_px in &pixels[1..] {
            if col >= row_w {
                col = 0;
                err = Oklab::default();
                fuzzy_streak = 0;
            }
            col += 1;

            let px = raw_px & max_pixel;

            // Never fuzz transparent pixels — keeps static background & transparency rock-solid
            if (px as i16) == trans_idx {
                err = Oklab::default();
                fuzzy_streak = 0;
                if let Some(found) = self.lookup(prefix, px) {
                    prefix = found;
                } else {
                    writer.write_bits(prefix, code_size);
                    if next_code < MAX_CODE {
                        self.insert(prefix, px, next_code);
                        next_code += 1;
                        if next_code > max_code_for_size && code_size < 12 {
                            code_size += 1;
                            max_code_for_size = 1u16 << code_size;
                        }
                    } else {
                        writer.write_bits(clear_code, code_size);
                        self.reset_table();
                        code_size = (mcs as u32) + 1;
                        next_code = eoi_code + 1;
                        max_code_for_size = 1u16 << code_size;
                    }
                    prefix = px as u16;
                }
                continue;
            }

            let orig = lut.oklab[px as usize];
            // Target perceptual color incorporating damped scanline error
            let target = Oklab {
                l: orig.l + err.l,
                a: orig.a + err.a,
                b: orig.b + err.b,
            };

            // 1. Try exact pixel match first if already in dictionary and within tolerance
            let mut matched: Option<(u16, u8, bool)> = None;
            if let Some(found) = self.lookup(prefix, px) {
                let d2 = oklab_dist_sq(target, orig);
                if d2 <= max_err_sq {
                    matched = Some((found, px, false));
                }
            }

            // 2. Otherwise search precomputed perceptual neighbors that extend the LZW run,
            //    tightening tolerance as consecutive fuzzy substitutions grow to prevent streaking!
            if matched.is_none() && fuzzy_streak < max_fuzzy_streak {
                let streak_decay = 1.0 - (fuzzy_streak as f32) * 0.2;
                let eff_err_sq = max_err_sq * streak_decay * streak_decay;
                let n_count = lut.neighbor_counts[px as usize] as usize;
                let nbrs = &lut.neighbors[px as usize];
                let mut best_d2 = eff_err_sq;
                for &cand in &nbrs[..n_count] {
                    if cand > max_pixel {
                        continue;
                    }
                    let d2 = oklab_dist_sq(target, lut.oklab[cand as usize]);
                    if d2 <= best_d2 {
                        if let Some(found) = self.lookup(prefix, cand) {
                            best_d2 = d2;
                            matched = Some((found, cand, true));
                            if d2 <= eff_err_sq * 0.25 {
                                break;
                            }
                        }
                    }
                }
            }

            if let Some((found_code, chosen_px, was_fuzzy)) = matched {
                prefix = found_code;
                if was_fuzzy {
                    fuzzy_streak = fuzzy_streak.saturating_add(1);
                } else {
                    fuzzy_streak = 0;
                }
                let chosen = lut.oklab[chosen_px as usize];
                // Error diffusion preserves local brightness/structure (key for SSIM!)
                err = Oklab {
                    l: ((target.l - chosen.l) * 0.65).clamp(-lambda, lambda),
                    a: ((target.a - chosen.a) * 0.65).clamp(-lambda, lambda),
                    b: ((target.b - chosen.b) * 0.65).clamp(-lambda, lambda),
                };
            } else {
                // Emit current prefix and start a fresh run with the true pixel
                writer.write_bits(prefix, code_size);
                if next_code < MAX_CODE {
                    self.insert(prefix, px, next_code);
                    next_code += 1;
                    if next_code > max_code_for_size && code_size < 12 {
                        code_size += 1;
                        max_code_for_size = 1u16 << code_size;
                    }
                } else {
                    writer.write_bits(clear_code, code_size);
                    self.reset_table();
                    code_size = (mcs as u32) + 1;
                    next_code = eoi_code + 1;
                    max_code_for_size = 1u16 << code_size;
                }
                prefix = px as u16;
                err = Oklab::default();
                fuzzy_streak = 0;
            }
        }

        writer.write_bits(prefix, code_size);
        writer.write_bits(eoi_code, code_size);
        writer.finish();
    }
}

/// Fast LSB-first bit packer writing 255-byte GIF sub-blocks directly into `out`.
struct SubBlockBitWriter<'a> {
    out: &'a mut Vec<u8>,
    block: [u8; 255],
    block_len: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> SubBlockBitWriter<'a> {
    #[inline]
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            block: [0u8; 255],
            block_len: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, code: u16, bits: u32) {
        self.bit_buf |= (code as u64) << self.bit_count;
        self.bit_count += bits;

        while self.bit_count >= 8 {
            self.block[self.block_len] = (self.bit_buf & 0xFF) as u8;
            self.block_len += 1;
            self.bit_buf >>= 8;
            self.bit_count -= 8;

            if self.block_len == 255 {
                self.flush_block();
            }
        }
    }

    #[inline]
    fn flush_block(&mut self) {
        if self.block_len > 0 {
            self.out.push(self.block_len as u8);
            self.out.extend_from_slice(&self.block[..self.block_len]);
            self.block_len = 0;
        }
    }

    fn finish(mut self) {
        if self.bit_count > 0 {
            self.block[self.block_len] = (self.bit_buf & 0xFF) as u8;
            self.block_len += 1;
            self.bit_buf = 0;
            self.bit_count = 0;
        }
        self.flush_block();
        // GIF sub-block terminator
        self.out.push(0x00);
    }
}

/// Write a complete GIF89a Graphic Control Extension + Image Descriptor + optional LCT + LZW data.
#[allow(clippy::too_many_arguments)]
pub fn write_gif_frame(
    encoder: &mut LzwEncoder,
    lut: &PaletteLut,
    pixels: &[u8],
    left: u16,
    top: u16,
    width: u16,
    height: u16,
    delay_cs: u16,
    disposal: u8,
    transparent_idx: i16,
    table_size_pow2: u16,
    local_palette_rgb: Option<&[u8]>,
    lambda: f32,
    out: &mut Vec<u8>,
) {
    let table_size = table_size_pow2.clamp(4, 256);
    let min_code_size = (table_size.trailing_zeros() as u8).max(2);

    // Graphic Control Extension (8 bytes)
    let has_trans = transparent_idx >= 0;
    let gce_packed = ((disposal & 0x07) << 2) | if has_trans { 0x01 } else { 0x00 };
    let delay_bytes = delay_cs.to_le_bytes();
    out.extend_from_slice(&[
        0x21,
        0xF9,
        0x04,
        gce_packed,
        delay_bytes[0],
        delay_bytes[1],
        if has_trans { transparent_idx as u8 } else { 0 },
        0x00,
    ]);

    // Image Descriptor (10 bytes)
    let lct_flag = if local_palette_rgb.is_some() {
        0x80 | ((min_code_size - 1) & 0x07)
    } else {
        0x00
    };
    out.push(0x2C);
    out.extend_from_slice(&left.to_le_bytes());
    out.extend_from_slice(&top.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.push(lct_flag);

    // Optional Local Color Table padded to `table_size * 3`
    if let Some(lct) = local_palette_rgb {
        let needed = (table_size as usize) * 3;
        let copy_len = lct.len().min(needed);
        out.extend_from_slice(&lct[..copy_len]);
        if copy_len < needed {
            out.resize(out.len() + (needed - copy_len), 0);
        }
    }

    // LZW minimum code size + sub-blocks
    out.push(min_code_size);
    encoder.encode_lossy(pixels, width as usize, min_code_size, lut, lambda, out);
}

/// Build the GIF89a Logical Screen Header + Global Color Table + NETSCAPE2.0 loop extension.
pub fn build_gif_header(
    width: u16,
    height: u16,
    gct_rgb: &[u8],
    table_size_pow2: u16,
    bg_index: u8,
    loop_count: u16,
    include_netscape_loop: bool,
) -> Vec<u8> {
    let table_size = table_size_pow2.clamp(4, 256);
    let size_field = ((table_size.trailing_zeros() as u8).saturating_sub(1)) & 0x07;
    let packed = 0x80 | (7 << 4) | size_field; // GCT present, 8-bit color res, size_field

    let mut out = Vec::with_capacity(13 + (table_size as usize) * 3 + 19);
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.push(packed);
    out.push(bg_index);
    out.push(0x00); // pixel aspect ratio

    let needed = (table_size as usize) * 3;
    let copy_len = gct_rgb.len().min(needed);
    out.extend_from_slice(&gct_rgb[..copy_len]);
    if copy_len < needed {
        out.resize(out.len() + (needed - copy_len), 0);
    }

    if include_netscape_loop {
        out.extend_from_slice(&[
            0x21, 0xFF, 0x0B, b'N', b'E', b'T', b'S', b'C', b'A', b'P', b'E', b'2', b'.', b'0',
            0x03, 0x01,
        ]);
        out.extend_from_slice(&loop_count.to_le_bytes());
        out.push(0x00);
    }

    out
}
