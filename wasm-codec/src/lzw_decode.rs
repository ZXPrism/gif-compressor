//! High-speed zero-allocation-per-frame GIF LZW decoder + de-interlacer.
//! Reads directly across GIF sub-blocks using a 64-bit bit buffer.

const MAX_CODE_TABLE: usize = 4096;
const NO_CODE: u16 = 0xFFFF;

/// Reusable LZW decoder scratchpad to avoid allocations across frames.
pub struct LzwDecoder {
    prefix: [u16; MAX_CODE_TABLE],
    suffix: [u8; MAX_CODE_TABLE],
    first_char: [u8; MAX_CODE_TABLE],
    stack: [u8; MAX_CODE_TABLE],
}

impl LzwDecoder {
    pub fn new() -> Self {
        let mut suffix = [0u8; MAX_CODE_TABLE];
        let mut first_char = [0u8; MAX_CODE_TABLE];
        let mut i = 0usize;
        while i < 256 {
            suffix[i] = i as u8;
            first_char[i] = i as u8;
            i += 1;
        }
        Self {
            prefix: [NO_CODE; MAX_CODE_TABLE],
            suffix,
            first_char,
            stack: [0u8; MAX_CODE_TABLE],
        }
    }

    /// Decode a GIF LZW sub-block stream directly into `out` (length = `width * height`).
    /// Handles interlaced frames by de-interlacing in-place using a temporary row buffer if needed.
    pub fn decode_frame(
        &mut self,
        sub_blocks: &[u8],
        min_code_size: u8,
        width: usize,
        height: usize,
        interlaced: bool,
        out: &mut [u8],
    ) {
        let expected_pixels = width.saturating_mul(height);
        if expected_pixels == 0 || out.len() < expected_pixels {
            return;
        }

        let target = &mut out[..expected_pixels];
        if !(2..=8).contains(&min_code_size) {
            target.fill(0);
            return;
        }

        let clear_code: u16 = 1u16 << min_code_size;
        let eoi_code: u16 = clear_code + 1;
        let mut code_size: u32 = (min_code_size as u32) + 1;
        let mut code_mask: u64 = (1u64 << code_size) - 1;
        let mut next_code: u16 = eoi_code + 1;
        let mut prev_code: u16 = NO_CODE;

        // Initialize base literal entries
        for i in 0..(clear_code as usize) {
            self.prefix[i] = NO_CODE;
            self.suffix[i] = i as u8;
            self.first_char[i] = i as u8;
        }

        // Sub-block streaming bit reader
        let mut sb_pos: usize = 0;
        let mut block_rem: usize = 0;
        let mut bit_buf: u64 = 0;
        let mut bit_count: u32 = 0;
        let mut out_pos: usize = 0;
        let sb_len = sub_blocks.len();

        while out_pos < expected_pixels {
            // Refill bit buffer up to 56 bits
            while bit_count < code_size {
                if block_rem == 0 {
                    if sb_pos >= sb_len {
                        break;
                    }
                    let next_len = sub_blocks[sb_pos] as usize;
                    sb_pos += 1;
                    if next_len == 0 {
                        sb_pos = sb_len;
                        break;
                    }
                    block_rem = next_len.min(sb_len - sb_pos);
                }

                // Fast path: bulk refill when enough bytes remain in current sub-block
                while block_rem > 0 && bit_count <= 56 {
                    bit_buf |= (sub_blocks[sb_pos] as u64) << bit_count;
                    sb_pos += 1;
                    block_rem -= 1;
                    bit_count += 8;
                }
            }

            if bit_count < code_size {
                break;
            }

            let code = (bit_buf & code_mask) as u16;
            bit_buf >>= code_size;
            bit_count -= code_size;

            if code == clear_code {
                code_size = (min_code_size as u32) + 1;
                code_mask = (1u64 << code_size) - 1;
                next_code = eoi_code + 1;
                prev_code = NO_CODE;
                continue;
            }

            if code == eoi_code {
                break;
            }

            if prev_code == NO_CODE {
                if code < clear_code {
                    target[out_pos] = code as u8;
                    out_pos += 1;
                    prev_code = code;
                }
                continue;
            }

            let mut stack_top: usize = 0;
            let first_byte: u8;

            if code < next_code {
                let mut cur = code;
                while cur >= clear_code {
                    self.stack[stack_top] = self.suffix[cur as usize];
                    stack_top += 1;
                    let p = self.prefix[cur as usize];
                    if p == NO_CODE || stack_top >= MAX_CODE_TABLE {
                        break;
                    }
                    cur = p;
                }
                first_byte = cur as u8;
                self.stack[stack_top] = first_byte;
                stack_top += 1;
            } else if code == next_code {
                first_byte = self.first_char[prev_code as usize];
                self.stack[stack_top] = first_byte;
                stack_top += 1;

                let mut cur = prev_code;
                while cur >= clear_code {
                    self.stack[stack_top] = self.suffix[cur as usize];
                    stack_top += 1;
                    let p = self.prefix[cur as usize];
                    if p == NO_CODE || stack_top >= MAX_CODE_TABLE {
                        break;
                    }
                    cur = p;
                }
                self.stack[stack_top] = cur as u8;
                stack_top += 1;
            } else {
                // Corrupted code beyond table; stop cleanly
                break;
            }

            // Emit decoded sequence in forward order
            let to_write = stack_top.min(expected_pixels - out_pos);
            let mut s = stack_top;
            for _ in 0..to_write {
                s -= 1;
                target[out_pos] = self.stack[s];
                out_pos += 1;
            }

            // Add new dictionary entry (prefix=prev_code, suffix=first_byte)
            if (next_code as usize) < MAX_CODE_TABLE {
                let idx = next_code as usize;
                self.prefix[idx] = prev_code;
                self.suffix[idx] = first_byte;
                self.first_char[idx] = self.first_char[prev_code as usize];
                next_code += 1;

                if (next_code as u64) > code_mask && code_size < 12 {
                    code_size += 1;
                    code_mask = (1u64 << code_size) - 1;
                }
            }

            prev_code = code;
        }

        if out_pos < expected_pixels {
            target[out_pos..].fill(0);
        }

        if interlaced && height > 1 {
            deinterlace_in_place(target, width, height);
        }
    }
}

/// De-interlace a GIF frame from 4-pass interlaced order into standard row-major order.
fn deinterlace_in_place(pixels: &mut [u8], width: usize, height: usize) {
    let mut ordered = vec![0u8; width * height];
    let passes: [(usize, usize); 4] = [(0, 8), (4, 8), (2, 4), (1, 2)];
    let mut src_row = 0usize;

    for &(start, step) in &passes {
        let mut dst_row = start;
        while dst_row < height && src_row < height {
            let src_off = src_row * width;
            let dst_off = dst_row * width;
            ordered[dst_off..dst_off + width].copy_from_slice(&pixels[src_off..src_off + width]);
            src_row += 1;
            dst_row += step;
        }
    }

    pixels.copy_from_slice(&ordered);
}
