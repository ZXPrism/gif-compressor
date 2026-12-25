//! Zero-dependency Rust/WASM (+simd128) GIF codec core.
//! Exports a clean, flat-memory C-ABI for Web Workers and the main thread.

pub mod lzw_decode;
pub mod lzw_encode;
pub mod oklab;
pub mod quantize;
pub mod scanner;

use std::alloc::{alloc, dealloc, Layout};
use std::slice;

use lzw_decode::LzwDecoder;
use lzw_encode::{build_gif_header, write_gif_frame, LzwEncoder};
use oklab::PaletteLut;
use quantize::{build_palette_from_indexed_hist, build_palette_from_rgba};
use scanner::{scan_gif, serialize_scan_result};

// Result buffer descriptor stored at fixed offsets via getters to keep ABI trivial & wasm32-safe.
static mut LAST_RESULT_PTR: usize = 0;
static mut LAST_RESULT_LEN: usize = 0;

#[no_mangle]
pub extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    let layout = match Layout::from_size_align(size, 16) {
        Ok(l) => l,
        Err(_) => return std::ptr::null_mut(),
    };
    unsafe { alloc(layout) }
}

#[no_mangle]
pub extern "C" fn wasm_free(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size, 16) {
        unsafe { dealloc(ptr, layout) };
    }
}

#[no_mangle]
pub extern "C" fn wasm_last_ptr() -> usize {
    unsafe { LAST_RESULT_PTR }
}

#[no_mangle]
pub extern "C" fn wasm_last_len() -> usize {
    unsafe { LAST_RESULT_LEN }
}

/// Allocate a buffer via `wasm_alloc`, copy `bytes` into it, and expose pointer+length via
/// `wasm_last_ptr` / `wasm_last_len`. Caller MUST free with `wasm_free(ptr, len)`.
fn stash_bytes(bytes: &[u8]) -> i32 {
    if bytes.is_empty() {
        unsafe {
            LAST_RESULT_PTR = 0;
            LAST_RESULT_LEN = 0;
        }
        return 0;
    }
    let ptr = wasm_alloc(bytes.len());
    if ptr.is_null() {
        return -1;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        LAST_RESULT_PTR = ptr as usize;
        LAST_RESULT_LEN = bytes.len();
    }
    0
}

/// Scan GIF binary buffer and return packed u32 metadata array.
/// Returns 0 on success, -1 on error.
#[no_mangle]
pub extern "C" fn wasm_scan_gif(data_ptr: *const u8, data_len: usize) -> i32 {
    if data_ptr.is_null() || data_len == 0 {
        return -1;
    }
    let data = unsafe { slice::from_raw_parts(data_ptr, data_len) };
    let Ok(scan) = scan_gif(data) else {
        return -1;
    };
    let packed = serialize_scan_result(&scan);
    let byte_len = packed.len() * 4;
    let bytes = unsafe { slice::from_raw_parts(packed.as_ptr() as *const u8, byte_len) };
    stash_bytes(bytes)
}

/// Batch-decode multiple GIF frames' LZW sub-blocks in one call.
///
/// `descs_ptr` points to `frame_count * 6` u32s:
/// `[data_offset, data_len, width, height, min_code_size, interlaced]`
///
/// Outputs contiguous decoded 8-bit indexed pixel bytes for all frames concatenated in order.
#[no_mangle]
pub extern "C" fn wasm_decode_batch(
    gif_ptr: *const u8,
    gif_len: usize,
    descs_ptr: *const u32,
    frame_count: usize,
) -> i32 {
    if gif_ptr.is_null() || descs_ptr.is_null() || frame_count == 0 {
        return -1;
    }
    let gif = unsafe { slice::from_raw_parts(gif_ptr, gif_len) };
    let descs = unsafe { slice::from_raw_parts(descs_ptr, frame_count * 6) };

    let mut total_pixels = 0usize;
    for i in 0..frame_count {
        let w = descs[i * 6 + 2] as usize;
        let h = descs[i * 6 + 3] as usize;
        total_pixels = total_pixels.saturating_add(w.saturating_mul(h));
    }

    let out_ptr = wasm_alloc(total_pixels.max(1));
    if out_ptr.is_null() {
        return -1;
    }
    let out = unsafe { slice::from_raw_parts_mut(out_ptr, total_pixels) };

    let mut decoder = LzwDecoder::new();
    let mut cursor = 0usize;

    for i in 0..frame_count {
        let data_off = descs[i * 6] as usize;
        let data_len = descs[i * 6 + 1] as usize;
        let w = descs[i * 6 + 2] as usize;
        let h = descs[i * 6 + 3] as usize;
        let min_code_size = descs[i * 6 + 4] as u8;
        let interlaced = descs[i * 6 + 5] != 0;
        let px_len = w.saturating_mul(h);

        if data_off <= gif_len && px_len > 0 {
            let end = data_off.saturating_add(data_len).min(gif_len);
            decoder.decode_frame(
                &gif[data_off..end],
                min_code_size,
                w,
                h,
                interlaced,
                &mut out[cursor..cursor + px_len],
            );
        }
        cursor += px_len;
    }

    unsafe {
        LAST_RESULT_PTR = out_ptr as usize;
        LAST_RESULT_LEN = total_pixels;
    }
    0
}

/// Build an Oklab-refined palette of `max_colors` (<=255) from sampled RGBA bytes.
#[no_mangle]
pub extern "C" fn wasm_build_palette_rgba(
    rgba_ptr: *const u8,
    rgba_len: usize,
    max_colors: usize,
) -> i32 {
    if rgba_ptr.is_null() || rgba_len < 4 {
        return -1;
    }
    let rgba = unsafe { slice::from_raw_parts(rgba_ptr, rgba_len) };
    let pal = build_palette_from_rgba(rgba, max_colors);
    stash_bytes(&pal)
}

/// Build an Oklab-refined palette from packed weighted RGB entries:
/// `entries_ptr` points to `count` records of 8 bytes `[r, g, b, pad, w0, w1, w2, w3]` (weight u32 LE).
#[no_mangle]
pub extern "C" fn wasm_build_palette_weighted(
    entries_ptr: *const u8,
    count: usize,
    max_colors: usize,
) -> i32 {
    if entries_ptr.is_null() || count == 0 {
        return -1;
    }
    let raw = unsafe { slice::from_raw_parts(entries_ptr, count * 8) };
    let mut weights = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * 8;
        let w = u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]);
        weights.push((raw[off], raw[off + 1], raw[off + 2], w));
    }
    let pal = build_palette_from_indexed_hist(&weights, max_colors);
    stash_bytes(&pal)
}

/// Encode a chunk of already-quantized indexed frames into valid GIF89a frame byte blocks.
/// Supports strided sub-rect cropping directly in Rust (zero JS row copying).
///
/// `frame_descs_ptr` points to `frame_count * 9` u32s:
/// `[frame_base_offset, src_stride, left, top, width, height, delay_cs, disposal, flags]`
/// where `flags & 1` indicates whether to embed `palette_ptr` as a Local Color Table on this frame.
/// If `src_stride == 0` or `src_stride == width`, pixels are read contiguously from `frame_base_offset`.
/// Otherwise row `y` is read from `frame_base_offset + (top + y) * src_stride + left`.
///
/// `lambda` is the perceptual Oklab ΔE threshold for Lossy LZW (0.0 = lossless).
#[no_mangle]
pub extern "C" fn wasm_encode_chunk(
    pixels_ptr: *const u8,
    pixels_len: usize,
    frame_descs_ptr: *const u32,
    frame_count: usize,
    palette_ptr: *const u8,
    palette_len: usize,
    table_size_pow2: u32,
    transparent_idx: i32,
    lambda: f32,
) -> i32 {
    if pixels_ptr.is_null() || frame_descs_ptr.is_null() || palette_ptr.is_null() || frame_count == 0
    {
        return -1;
    }

    let pixels = unsafe { slice::from_raw_parts(pixels_ptr, pixels_len) };
    let descs = unsafe { slice::from_raw_parts(frame_descs_ptr, frame_count * 9) };
    let palette = unsafe { slice::from_raw_parts(palette_ptr, palette_len) };

    let lut = PaletteLut::build(palette, transparent_idx as i16, lambda);
    let mut encoder = LzwEncoder::new();
    let mut crop_buf: Vec<u8> = Vec::new();
    let mut out = Vec::with_capacity((pixels_len / 3).max(1024));

    for i in 0..frame_count {
        let base_off = descs[i * 9] as usize;
        let src_stride = descs[i * 9 + 1] as usize;
        let left = descs[i * 9 + 2] as u16;
        let top = descs[i * 9 + 3] as u16;
        let width = descs[i * 9 + 4] as u16;
        let height = descs[i * 9 + 5] as u16;
        let delay_cs = descs[i * 9 + 6] as u16;
        let disposal = descs[i * 9 + 7] as u8;
        let flags = descs[i * 9 + 8];
        let embed_lct = (flags & 1) != 0;

        let w = width as usize;
        let h = height as usize;
        let px_len = w * h;
        if px_len == 0 {
            continue;
        }

        let frame_slice: &[u8] = if src_stride == 0 || (src_stride == w && left == 0 && top == 0) {
            if base_off + px_len > pixels_len {
                continue;
            }
            &pixels[base_off..base_off + px_len]
        } else {
            let needed_end = base_off + ((top as usize) + h - 1) * src_stride + (left as usize) + w;
            if needed_end > pixels_len {
                continue;
            }
            crop_buf.resize(px_len, 0);
            for y in 0..h {
                let src_row = base_off + ((top as usize) + y) * src_stride + (left as usize);
                let dst_row = y * w;
                crop_buf[dst_row..dst_row + w].copy_from_slice(&pixels[src_row..src_row + w]);
            }
            &crop_buf[..px_len]
        };

        write_gif_frame(
            &mut encoder,
            &lut,
            frame_slice,
            left,
            top,
            width,
            height,
            delay_cs,
            disposal,
            transparent_idx as i16,
            table_size_pow2 as u16,
            if embed_lct { Some(palette) } else { None },
            lambda,
            &mut out,
        );
    }

    stash_bytes(&out)
}

/// Build GIF89a header + GCT + optional NETSCAPE2.0 loop extension.
#[no_mangle]
pub extern "C" fn wasm_build_header(
    width: u32,
    height: u32,
    gct_ptr: *const u8,
    gct_len: usize,
    table_size_pow2: u32,
    bg_index: u32,
    loop_count: u32,
    include_netscape_loop: u32,
) -> i32 {
    if gct_ptr.is_null() {
        return -1;
    }
    let gct = unsafe { slice::from_raw_parts(gct_ptr, gct_len) };
    let header = build_gif_header(
        width as u16,
        height as u16,
        gct,
        table_size_pow2 as u16,
        bg_index as u8,
        loop_count as u16,
        include_netscape_loop != 0,
    );
    stash_bytes(&header)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_palette() -> Vec<u8> {
        let mut pal = Vec::with_capacity(256 * 3);
        for i in 0..256 {
            let r = ((i * 37) & 0xFF) as u8;
            let g = ((i * 73) & 0xFF) as u8;
            let b = ((i * 151) & 0xFF) as u8;
            pal.extend_from_slice(&[r, g, b]);
        }
        pal
    }

    #[test]
    fn roundtrip_lossless_gif_encode_scan_decode() {
        let w = 64u16;
        let h = 48u16;
        let pal = make_test_palette();
        let lut = PaletteLut::build(&pal, 255, 0.0);
        let mut enc = LzwEncoder::new();

        let mut gif = build_gif_header(w, h, &pal, 256, 0, 0, true);
        let mut orig_frames: Vec<Vec<u8>> = Vec::new();

        for f in 0..5u8 {
            let mut px = vec![0u8; (w as usize) * (h as usize)];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    px[y * w as usize + x] = ((x * 3 + y * 5 + (f as usize) * 11) % 250) as u8;
                }
            }
            write_gif_frame(
                &mut enc,
                &lut,
                &px,
                0,
                0,
                w,
                h,
                4,
                1,
                255,
                256,
                None,
                0.0,
                &mut gif,
            );
            orig_frames.push(px);
        }
        gif.push(0x3B);

        let scanned = scan_gif(&gif).expect("valid gif scan");
        assert_eq!(scanned.width, w);
        assert_eq!(scanned.height, h);
        assert_eq!(scanned.frames.len(), 5);
        assert_eq!(scanned.gct_size, 256);

        let mut dec = LzwDecoder::new();
        for (i, fm) in scanned.frames.iter().enumerate() {
            assert_eq!(fm.delay_cs, 4);
            assert_eq!(fm.transparent_index, 255);
            let mut out = vec![0u8; (w as usize) * (h as usize)];
            let off = fm.data_offset as usize;
            let end = off + fm.data_len as usize;
            dec.decode_frame(
                &gif[off..end],
                fm.lzw_min_code_size,
                fm.width as usize,
                fm.height as usize,
                fm.interlaced,
                &mut out,
            );
            assert_eq!(out, orig_frames[i], "frame {i} mismatch");
        }
    }

    #[test]
    fn lossy_lzw_shrinks_noisy_gradient_significantly() {
        // Build a smooth grayscale/color palette where neighbors are close in Oklab
        let mut pal = Vec::with_capacity(256 * 3);
        for i in 0..256u16 {
            let v = i as u8;
            pal.extend_from_slice(&[v, v.saturating_sub(4), v.saturating_add(4)]);
        }
        let w = 256usize;
        let h = 128usize;
        let mut pixels = vec![0u8; w * h];
        // Smooth gradient + slight high-frequency dither noise (hard for lossless LZW)
        let mut seed = 0x1234_5678u32;
        for y in 0..h {
            for x in 0..w {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = ((seed >> 24) % 9) as i32 - 4;
                let base = ((x * 200) / w + (y * 30) / h) as i32;
                pixels[y * w + x] = (base + noise).clamp(0, 254) as u8;
            }
        }

        let mut enc = LzwEncoder::new();
        let lut_lossless = PaletteLut::build(&pal, 255, 0.0);
        let mut lossless_out = Vec::new();
        enc.encode_lossy(&pixels, w, 8, &lut_lossless, 0.0, &mut lossless_out);

        let lut_lossy = PaletteLut::build(&pal, 255, 0.06);
        let mut lossy_out = Vec::new();
        enc.encode_lossy(&pixels, w, 8, &lut_lossy, 0.06, &mut lossy_out);

        assert!(
            lossy_out.len() * 10 < lossless_out.len() * 7,
            "Expected >=30% reduction from lossy LZW, got lossless={} vs lossy={}",
            lossless_out.len(),
            lossy_out.len()
        );

        // Ensure lossy output still decodes cleanly to valid pixels!
        let mut dec = LzwDecoder::new();
        let mut decoded = vec![0u8; w * h];
        dec.decode_frame(&lossy_out, 8, w, h, false, &mut decoded);
        assert_eq!(decoded.len(), w * h);
        // Verify no pixel drifted wildly
        let mut max_diff = 0i32;
        for i in 0..decoded.len() {
            let d = (decoded[i] as i32 - pixels[i] as i32).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        assert!(max_diff < 40, "Unexpected large color drift: {max_diff}");
    }

    #[test]
    fn oklab_palette_quantizer_preserves_distinct_colors() {
        let mut rgba = Vec::with_capacity(4 * 4000);
        let primaries = [
            [240u8, 20, 20, 255],
            [20, 230, 30, 255],
            [20, 40, 240, 255],
            [245, 240, 30, 255],
        ];
        for i in 0..4000 {
            rgba.extend_from_slice(&primaries[i % 4]);
        }

        let pal = build_palette_from_rgba(&rgba, 16);
        assert_eq!(pal.len(), 16 * 3);
        // Every primary should have a near-exact match in palette
        for p in primaries {
            let mut best = u32::MAX;
            for c in 0..16 {
                let dr = pal[c * 3] as i32 - p[0] as i32;
                let dg = pal[c * 3 + 1] as i32 - p[1] as i32;
                let db = pal[c * 3 + 2] as i32 - p[2] as i32;
                let d2 = (dr * dr + dg * dg + db * db) as u32;
                best = best.min(d2);
            }
            assert!(best < 64, "Primary {:?} poorly represented (d2={best})", p);
        }
    }
}
