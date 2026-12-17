use crate::types::HapCodec;
use anyhow::{bail, Result};
use rayon::prelude::*;

/// HAP section header & framing helpers per the Vidvox HAP open specification.
///
/// Section Header:
/// - 4-byte short header (len < 2^24): `[len_lo, len_mid, len_hi, section_type]`
/// - 8-byte long header  (len >= 2^24): `[0, 0, 0, section_type, len_b0, len_b1, len_b2, len_b3]`
pub fn write_section_header(out: &mut Vec<u8>, section_type: u8, payload_len: usize) {
    if payload_len < 0x0100_0000 {
        let len = payload_len as u32;
        out.push((len & 0xFF) as u8);
        out.push(((len >> 8) & 0xFF) as u8);
        out.push(((len >> 16) & 0xFF) as u8);
        out.push(section_type);
    } else {
        let len = payload_len as u32;
        out.push(0);
        out.push(0);
        out.push(0);
        out.push(section_type);
        out.extend_from_slice(&len.to_le_bytes());
    }
}

/// Parse a HAP section header returning `(section_type, payload_len, header_len)`.
pub fn read_section_header(data: &[u8]) -> Result<(u8, usize, usize)> {
    if data.len() < 4 {
        bail!("HAP section truncated: {} bytes", data.len());
    }
    let len24 = (data[0] as usize) | ((data[1] as usize) << 8) | ((data[2] as usize) << 16);
    let stype = data[3];
    if len24 != 0 {
        Ok((stype, len24, 4))
    } else {
        if data.len() < 8 {
            bail!("HAP 8-byte section header truncated");
        }
        let len32 = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        Ok((stype, len32, 8))
    }
}

/// Compress a single compressed GPU texture buffer into a valid HAP texture section.
/// Uses Rayon parallel Snappy compression across `chunks` (1..=64) when `snappy == true`.
pub fn pack_texture_section(
    raw_blocks: &[u8],
    format_nibble: u8,
    block_bytes: usize,
    snappy: bool,
    chunks: u32,
) -> Vec<u8> {
    let chunks = chunks.clamp(1, 64) as usize;
    let total_blocks = raw_blocks.len() / block_bytes;

    // Single chunk path (no Decode Instructions Container needed — smallest & fastest)
    if !snappy || chunks <= 1 || total_blocks < chunks {
        if !snappy {
            let stype = 0xA0 | format_nibble;
            let mut out = Vec::with_capacity(8 + raw_blocks.len());
            write_section_header(&mut out, stype, raw_blocks.len());
            out.extend_from_slice(raw_blocks);
            return out;
        }
        let mut enc = snap::raw::Encoder::new();
        let compressed = enc
            .compress_vec(raw_blocks)
            .unwrap_or_else(|_| raw_blocks.to_vec());
        if compressed.len() < raw_blocks.len() {
            let stype = 0xB0 | format_nibble;
            let mut out = Vec::with_capacity(8 + compressed.len());
            write_section_header(&mut out, stype, compressed.len());
            out.extend_from_slice(&compressed);
            return out;
        } else {
            let stype = 0xA0 | format_nibble;
            let mut out = Vec::with_capacity(8 + raw_blocks.len());
            write_section_header(&mut out, stype, raw_blocks.len());
            out.extend_from_slice(raw_blocks);
            return out;
        }
    }

    // Multi-chunk complex section (0xC0 | format_nibble) with parallel Snappy across CPU cores.
    // Split on 4x4 block boundaries so every chunk has an exact integer number of blocks.
    let base_blocks = total_blocks / chunks;
    let rem_blocks = total_blocks % chunks;

    let mut chunk_slices: Vec<&[u8]> = Vec::with_capacity(chunks);
    let mut byte_offset = 0usize;
    for i in 0..chunks {
        let b_count = base_blocks + usize::from(i < rem_blocks);
        let b_len = b_count * block_bytes;
        chunk_slices.push(&raw_blocks[byte_offset..byte_offset + b_len]);
        byte_offset += b_len;
    }

    // Compress all chunks concurrently using Rayon thread pool.
    // If Snappy expands a noisy chunk, automatically store that chunk uncompressed (0x0A)!
    let compressed_chunks: Vec<(u8, Vec<u8>)> = chunk_slices
        .par_iter()
        .map(|slice| {
            let mut enc = snap::raw::Encoder::new();
            match enc.compress_vec(slice) {
                Ok(c) if c.len() < slice.len() => (0x0B_u8, c), // Snappy
                _ => (0x0A_u8, slice.to_vec()),                 // None
            }
        })
        .collect();

    // Build Decode Instructions Container (0x01):
    //   0x02: Chunk Second-Stage Compressor Table (N bytes: 0x0A or 0x0B)
    //   0x03: Chunk Size Table (N * 4 bytes, u32 LE)
    let mut decode_instr_body = Vec::with_capacity(8 + chunks + 8 + chunks * 4);
    write_section_header(&mut decode_instr_body, 0x02, chunks);
    for (comp, _) in &compressed_chunks {
        decode_instr_body.push(*comp);
    }
    write_section_header(&mut decode_instr_body, 0x03, chunks * 4);
    let mut total_payload_bytes = 0usize;
    for (_, bytes) in &compressed_chunks {
        let sz = bytes.len() as u32;
        decode_instr_body.extend_from_slice(&sz.to_le_bytes());
        total_payload_bytes += bytes.len();
    }

    let mut decode_instr_section = Vec::with_capacity(8 + decode_instr_body.len());
    write_section_header(&mut decode_instr_section, 0x01, decode_instr_body.len());
    decode_instr_section.extend_from_slice(&decode_instr_body);

    let outer_payload_len = decode_instr_section.len() + total_payload_bytes;
    let stype = 0xC0 | format_nibble;
    let mut out = Vec::with_capacity(8 + outer_payload_len);
    write_section_header(&mut out, stype, outer_payload_len);
    out.extend_from_slice(&decode_instr_section);
    for (_, bytes) in &compressed_chunks {
        out.extend_from_slice(bytes);
    }
    out
}

/// Pack a complete HAP frame (handles both single-texture codecs and dual-texture HAP Q Alpha `0x0D`).
pub fn pack_hap_frame(
    codec: HapCodec,
    primary_blocks: &[u8],
    secondary_alpha_blocks: Option<&[u8]>,
    snappy: bool,
    chunks: u32,
) -> Vec<u8> {
    let primary_sec = pack_texture_section(
        primary_blocks,
        codec.primary_format_nibble(),
        codec.primary_block_bytes(),
        snappy,
        chunks,
    );

    if codec.is_dual_texture() {
        let alpha_blocks = secondary_alpha_blocks
            .expect("HAP Q Alpha requires secondary BC4 alpha blocks");
        let alpha_sec = pack_texture_section(alpha_blocks, 0x01, 8, snappy, chunks);
        let body_len = primary_sec.len() + alpha_sec.len();
        let mut out = Vec::with_capacity(8 + body_len);
        write_section_header(&mut out, 0x0D, body_len); // Multiple Images Container
        out.extend_from_slice(&primary_sec);
        out.extend_from_slice(&alpha_sec);
        out
    } else {
        primary_sec
    }
}

/// Decompress a single HAP texture section back into raw DXT/BCn blocks (used for Smart Rendering!).
pub fn unpack_texture_section(section: &[u8]) -> Result<(u8, Vec<u8>)> {
    let (stype, payload_len, hdr_len) = read_section_header(section)?;
    if section.len() < hdr_len + payload_len {
        bail!("HAP texture section payload truncated");
    }
    let body = &section[hdr_len..hdr_len + payload_len];
    let comp = stype & 0xF0;
    let fmt = stype & 0x0F;

    match comp {
        0xA0 => Ok((fmt, body.to_vec())),
        0xB0 => {
            let mut dec = snap::raw::Decoder::new();
            let raw = dec.decompress_vec(body)?;
            Ok((fmt, raw))
        }
        0xC0 => {
            // First sub-section must be Decode Instructions Container (0x01)
            let (di_type, di_len, di_hdr) = read_section_header(body)?;
            if di_type != 0x01 {
                bail!("Expected Decode Instructions Container 0x01, got 0x{:02X}", di_type);
            }
            let di_body = &body[di_hdr..di_hdr + di_len];
            let mut compressors: Vec<u8> = Vec::new();
            let mut sizes: Vec<usize> = Vec::new();
            let mut pos = 0usize;
            while pos < di_body.len() {
                let (sub_type, sub_len, sub_hdr) = read_section_header(&di_body[pos..])?;
                let sub_data = &di_body[pos + sub_hdr..pos + sub_hdr + sub_len];
                match sub_type {
                    0x02 => compressors.extend_from_slice(sub_data),
                    0x03 => {
                        for chunk in sub_data.chunks_exact(4) {
                            sizes.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize);
                        }
                    }
                    _ => {}
                }
                pos += sub_hdr + sub_len;
            }
            if compressors.len() != sizes.len() || compressors.is_empty() {
                bail!("Invalid HAP decode instructions chunk tables");
            }
            let mut chunk_slices = Vec::with_capacity(sizes.len());
            let mut data_pos = di_hdr + di_len;
            for &sz in &sizes {
                if data_pos + sz > body.len() {
                    bail!("HAP chunk slice out of bounds");
                }
                chunk_slices.push(&body[data_pos..data_pos + sz]);
                data_pos += sz;
            }

            let decoded: Result<Vec<Vec<u8>>> = chunk_slices
                .par_iter()
                .zip(compressors.par_iter())
                .map(|(slice, &c)| match c {
                    0x0A => Ok(slice.to_vec()),
                    0x0B => {
                        let mut dec = snap::raw::Decoder::new();
                        Ok(dec.decompress_vec(slice)?)
                    }
                    other => bail!("Unsupported HAP chunk compressor 0x{:02X}", other),
                })
                .collect();
            let parts = decoded?;
            let total_len: usize = parts.iter().map(|p| p.len()).sum();
            let mut out = Vec::with_capacity(total_len);
            for p in parts {
                out.extend_from_slice(&p);
            }
            Ok((fmt, out))
        }
        other => bail!("Unsupported HAP section compressor 0x{:02X}", other),
    }
}

/// Decompress a complete HAP frame (single or dual texture) into raw block buffers.
pub fn unpack_hap_frame(frame: &[u8]) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
    let (stype, payload_len, hdr_len) = read_section_header(frame)?;
    if stype == 0x0D {
        let body = &frame[hdr_len..hdr_len + payload_len];
        let (_, len0, hdr0) = read_section_header(body)?;
        let sec0 = &body[..hdr0 + len0];
        let sec1 = &body[hdr0 + len0..];
        let (_, raw0) = unpack_texture_section(sec0)?;
        let (_, raw1) = unpack_texture_section(sec1)?;
        Ok((raw0, Some(raw1)))
    } else {
        let (_, raw) = unpack_texture_section(frame)?;
        Ok((raw, None))
    }
}

/// Lossless 4px-aligned tile crop on raw BCn blocks (zero re-encoding, zero generational loss!).
pub fn crop_blocks_4px(
    src_blocks: &[u8],
    src_width: u32,
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    block_bytes: usize,
) -> Result<Vec<u8>> {
    if crop_x % 4 != 0 || crop_y % 4 != 0 || crop_w % 4 != 0 || crop_h % 4 != 0 {
        bail!("Tile crop requires 4px alignment");
    }
    let src_bx = ((src_width + 3) / 4) as usize;
    let cx = (crop_x / 4) as usize;
    let cy = (crop_y / 4) as usize;
    let cw = (crop_w / 4) as usize;
    let ch = (crop_h / 4) as usize;

    let mut out = Vec::with_capacity(cw * ch * block_bytes);
    for row in 0..ch {
        let src_start = ((cy + row) * src_bx + cx) * block_bytes;
        let src_end = src_start + cw * block_bytes;
        if src_end > src_blocks.len() {
            bail!("Tile crop out of source bounds");
        }
        out.extend_from_slice(&src_blocks[src_start..src_end]);
    }
    Ok(out)
}
