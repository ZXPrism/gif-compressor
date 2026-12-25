//! Fast sub-block-jump GIF87a/89a scanner.
//! Jumps directly over LZW sub-blocks (`pos += data[pos] + 1`) so scanning a 50MB GIF
//! touches <0.5% of bytes and completes in ~1-2ms.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameMeta {
    pub left: u16,
    pub top: u16,
    pub width: u16,
    pub height: u16,
    pub disposal: u8,
    pub interlaced: bool,
    pub lzw_min_code_size: u8,
    /// -1 if no transparency, else 0..=255.
    pub transparent_index: i16,
    pub delay_cs: u16,
    pub lct_offset: u32,
    pub lct_size: u16,
    pub data_offset: u32,
    pub data_len: u32,
}

#[derive(Debug, Clone)]
pub struct GifScanResult {
    pub width: u16,
    pub height: u16,
    pub gct_offset: u32,
    pub gct_size: u16,
    pub bg_index: u8,
    pub loop_count: u16,
    pub total_orig_frame_bytes: u32,
    pub total_subrect_pixels: u64,
    pub frames: Vec<FrameMeta>,
}

#[inline]
fn read_u16_le(data: &[u8], pos: usize) -> Option<u16> {
    if pos + 2 > data.len() {
        return None;
    }
    Some(u16::from_le_bytes([data[pos], data[pos + 1]]))
}

/// Skip a sequence of GIF sub-blocks ending in a 0x00 length byte.
/// Returns the index immediately after the 0x00 terminator.
#[inline]
fn skip_sub_blocks(data: &[u8], mut pos: usize) -> usize {
    let len = data.len();
    while pos < len {
        let block_len = data[pos] as usize;
        pos += 1;
        if block_len == 0 {
            break;
        }
        pos = pos.saturating_add(block_len);
        if pos >= len {
            return len;
        }
    }
    pos
}

pub fn scan_gif(data: &[u8]) -> Result<GifScanResult, &'static str> {
    if data.len() < 13 {
        return Err("File too small to be a GIF");
    }
    if &data[0..6] != b"GIF89a" && &data[0..6] != b"GIF87a" {
        return Err("Invalid GIF signature");
    }

    let width = read_u16_le(data, 6).ok_or("Truncated header")?;
    let height = read_u16_le(data, 8).ok_or("Truncated header")?;
    let packed = data[10];
    let bg_index = data[11];
    // data[12] = pixel aspect ratio

    let mut pos: usize = 13;
    let has_gct = (packed & 0x80) != 0;
    let (gct_offset, gct_size) = if has_gct {
        let count = 1u16 << ((packed & 0x07) + 1);
        let bytes = (count as usize) * 3;
        if pos + bytes > data.len() {
            return Err("Truncated Global Color Table");
        }
        let off = pos as u32;
        pos += bytes;
        (off, count)
    } else {
        (0u32, 0u16)
    };

    let mut loop_count: u16 = 0; // 0 = loop forever by default for animated GIFs
    let mut frames = Vec::with_capacity(64);
    let mut total_orig_frame_bytes: u32 = 0;
    let mut total_subrect_pixels: u64 = 0;

    // Pending Graphic Control Extension state for the next image descriptor
    let mut pending_disposal: u8 = 0;
    let mut pending_delay_cs: u16 = 10;
    let mut pending_transparent: i16 = -1;

    let len = data.len();
    while pos < len {
        let introducer = data[pos];
        pos += 1;

        match introducer {
            0x3B => {
                // Trailer
                break;
            }
            0x21 => {
                // Extension
                if pos >= len {
                    break;
                }
                let label = data[pos];
                pos += 1;

                if label == 0xF9 {
                    // Graphic Control Extension
                    if pos < len && data[pos] == 4 && pos + 5 <= len {
                        let gce_packed = data[pos + 1];
                        pending_disposal = (gce_packed >> 2) & 0x07;
                        let has_trans = (gce_packed & 0x01) != 0;
                        pending_delay_cs = read_u16_le(data, pos + 2).unwrap_or(10);
                        pending_transparent = if has_trans {
                            data[pos + 4] as i16
                        } else {
                            -1
                        };
                    }
                    pos = skip_sub_blocks(data, pos);
                } else if label == 0xFF {
                    // Application Extension (check for NETSCAPE2.0 / ANIMEXTS1.0 loop count)
                    if pos < len && data[pos] == 11 && pos + 12 <= len {
                        let app_id = &data[pos + 1..pos + 12];
                        let sub_pos = pos + 12;
                        if (app_id == b"NETSCAPE2.0" || app_id == b"ANIMEXTS1.0")
                            && sub_pos + 4 <= len
                            && data[sub_pos] == 3
                            && data[sub_pos + 1] == 1
                        {
                            loop_count = read_u16_le(data, sub_pos + 2).unwrap_or(0);
                        }
                    }
                    pos = skip_sub_blocks(data, pos);
                } else {
                    pos = skip_sub_blocks(data, pos);
                }
            }
            0x2C => {
                // Image Descriptor (9 bytes)
                if pos + 9 > len {
                    break;
                }
                let f_left = read_u16_le(data, pos).unwrap_or(0);
                let f_top = read_u16_le(data, pos + 2).unwrap_or(0);
                let f_width = read_u16_le(data, pos + 4).unwrap_or(0);
                let f_height = read_u16_le(data, pos + 6).unwrap_or(0);
                let f_packed = data[pos + 8];
                pos += 9;

                let has_lct = (f_packed & 0x80) != 0;
                let interlaced = (f_packed & 0x40) != 0;

                let (lct_offset, lct_size) = if has_lct {
                    let count = 1u16 << ((f_packed & 0x07) + 1);
                    let bytes = (count as usize) * 3;
                    if pos + bytes > len {
                        break;
                    }
                    let off = pos as u32;
                    pos += bytes;
                    (off, count)
                } else {
                    (0u32, 0u16)
                };

                if pos >= len {
                    break;
                }
                let lzw_min_code_size = data[pos];
                pos += 1;

                let data_offset = pos as u32;
                let end_pos = skip_sub_blocks(data, pos);
                // data_len includes the sub-blocks up to (and including) the 0x00 terminator
                let data_len = (end_pos - pos) as u32;
                pos = end_pos;

                total_orig_frame_bytes = total_orig_frame_bytes.saturating_add(data_len);
                total_subrect_pixels = total_subrect_pixels
                    .saturating_add((f_width as u64) * (f_height as u64));

                frames.push(FrameMeta {
                    left: f_left,
                    top: f_top,
                    width: f_width,
                    height: f_height,
                    disposal: pending_disposal,
                    interlaced,
                    lzw_min_code_size,
                    transparent_index: pending_transparent,
                    delay_cs: pending_delay_cs,
                    lct_offset,
                    lct_size,
                    data_offset,
                    data_len,
                });

                // Reset GCE state for next frame
                pending_disposal = 0;
                pending_delay_cs = 10;
                pending_transparent = -1;
            }
            0x00 => {
                // Stray padding byte, skip
            }
            _ => {
                // Unknown byte in stream; stop scanning safely rather than looping forever
                break;
            }
        }
    }

    if frames.is_empty() {
        return Err("GIF contains no image frames");
    }

    Ok(GifScanResult {
        width,
        height,
        gct_offset,
        gct_size,
        bg_index,
        loop_count,
        total_orig_frame_bytes,
        total_subrect_pixels,
        frames,
    })
}

/// Pack `GifScanResult` into a flat `Vec<u32>` for zero-parse JS reading.
///
/// Header (10 u32s):
/// [0] width
/// [1] height
/// [2] gct_offset
/// [3] gct_size
/// [4] bg_index
/// [5] loop_count
/// [6] frame_count
/// [7] total_orig_frame_bytes
/// [8] total_subrect_pixels_lo
/// [9] total_subrect_pixels_hi
///
/// Per frame (10 u32s each):
/// [0] left
/// [1] top
/// [2] width
/// [3] height
/// [4] packed_flags: disposal(0..3) | interlaced(3) | lzw_min_code_size(4..12) | (transparent_index+1)(12..21)
/// [5] delay_cs
/// [6] lct_offset
/// [7] lct_size
/// [8] data_offset
/// [9] data_len
pub fn serialize_scan_result(res: &GifScanResult) -> Vec<u32> {
    let mut out = Vec::with_capacity(10 + res.frames.len() * 10);
    out.push(res.width as u32);
    out.push(res.height as u32);
    out.push(res.gct_offset);
    out.push(res.gct_size as u32);
    out.push(res.bg_index as u32);
    out.push(res.loop_count as u32);
    out.push(res.frames.len() as u32);
    out.push(res.total_orig_frame_bytes);
    out.push((res.total_subrect_pixels & 0xFFFF_FFFF) as u32);
    out.push((res.total_subrect_pixels >> 32) as u32);

    for f in &res.frames {
        let trans_encoded = (f.transparent_index + 1) as u32;
        let packed_flags = ((f.disposal as u32) & 0x07)
            | (if f.interlaced { 1u32 << 3 } else { 0 })
            | ((f.lzw_min_code_size as u32) << 4)
            | (trans_encoded << 12);

        out.push(f.left as u32);
        out.push(f.top as u32);
        out.push(f.width as u32);
        out.push(f.height as u32);
        out.push(packed_flags);
        out.push(f.delay_cs as u32);
        out.push(f.lct_offset);
        out.push(f.lct_size as u32);
        out.push(f.data_offset);
        out.push(f.data_len);
    }

    out
}
