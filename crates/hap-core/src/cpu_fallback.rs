use crate::types::{align_to_4, HapCodec, QualityPreset};
use rayon::prelude::*;

/// Multi-threaded CPU fallback encoder for all 6 HAP codecs (uses Rayon across all CPU cores).
/// Ensures the application works even on headless VMs or machines without Vulkan/Metal.
pub fn encode_frame_cpu(
    rgba: &[u8],
    width: u32,
    height: u32,
    codec: HapCodec,
    _quality: QualityPreset,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let aw = align_to_4(width) as usize;
    let ah = align_to_4(height) as usize;
    let bx = aw / 4;
    let by = ah / 4;
    let block_bytes = codec.primary_block_bytes();
    let total_blocks = bx * by;

    let mut primary = vec![0u8; total_blocks * block_bytes];
    let mut secondary = if codec.is_dual_texture() {
        Some(vec![0u8; total_blocks * 8])
    } else {
        None
    };

    let w = width as usize;
    let h = height as usize;

    primary
        .par_chunks_exact_mut(bx * block_bytes)
        .enumerate()
        .for_each(|(row_y, out_row)| {
            for col_x in 0..bx {
                let mut block = [[0u8; 4]; 16];
                for py in 0..4 {
                    let sy = (row_y * 4 + py).min(h - 1);
                    for px in 0..4 {
                        let sx = (col_x * 4 + px).min(w - 1);
                        let off = (sy * w + sx) * 4;
                        block[py * 4 + px] = [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]];
                    }
                }
                let dst = &mut out_row[col_x * block_bytes..(col_x + 1) * block_bytes];
                match codec {
                    HapCodec::Hap => {
                        let bc1 = encode_bc1_block(&block, None);
                        dst.copy_from_slice(&bc1);
                    }
                    HapCodec::HapAlpha => {
                        let a: [u8; 16] = std::array::from_fn(|i| block[i][3]);
                        let bc4 = encode_bc4_block(&a);
                        let bc1 = encode_bc1_block(&block, None);
                        dst[0..8].copy_from_slice(&bc4);
                        dst[8..16].copy_from_slice(&bc1);
                    }
                    HapCodec::HapAlphaOnly => {
                        let a: [u8; 16] = std::array::from_fn(|i| block[i][3]);
                        dst.copy_from_slice(&encode_bc4_block(&a));
                    }
                    HapCodec::HapQ | HapCodec::HapQAlpha => {
                        dst.copy_from_slice(&encode_ycocg_block(&block));
                    }
                    HapCodec::HapR => {
                        dst.copy_from_slice(&encode_bc7_mode6_block(&block));
                    }
                }
            }
        });

    if let Some(ref mut sec) = secondary {
        sec.par_chunks_exact_mut(bx * 8)
            .enumerate()
            .for_each(|(row_y, out_row)| {
                for col_x in 0..bx {
                    let mut a = [0u8; 16];
                    for py in 0..4 {
                        let sy = (row_y * 4 + py).min(h - 1);
                        for px in 0..4 {
                            let sx = (col_x * 4 + px).min(w - 1);
                            a[py * 4 + px] = rgba[(sy * w + sx) * 4 + 3];
                        }
                    }
                    out_row[col_x * 8..(col_x + 1) * 8].copy_from_slice(&encode_bc4_block(&a));
                }
            });
    }

    (primary, secondary)
}

fn pack_565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = ((r as u16 * 31 + 127) / 255) & 31;
    let g6 = ((g as u16 * 63 + 127) / 255) & 63;
    let b5 = ((b as u16 * 31 + 127) / 255) & 31;
    (r5 << 11) | (g6 << 5) | b5
}

fn unpack_565(c: u16) -> [i32; 3] {
    let r5 = ((c >> 11) & 31) as i32;
    let g6 = ((c >> 5) & 63) as i32;
    let b5 = (c & 31) as i32;
    [(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)]
}

fn encode_bc1_block(blk: &[[u8; 4]; 16], fixed_b5: Option<u16>) -> [u8; 8] {
    let mut min_c = [255u8; 3];
    let mut max_c = [0u8; 3];
    for p in blk {
        for ch in 0..3 {
            min_c[ch] = min_c[ch].min(p[ch]);
            max_c[ch] = max_c[ch].max(p[ch]);
        }
    }
    let inset = [
        (max_c[0] - min_c[0]) >> 4,
        (max_c[1] - min_c[1]) >> 4,
        (max_c[2] - min_c[2]) >> 4,
    ];
    let cmax = [max_c[0] - inset[0], max_c[1] - inset[1], max_c[2] - inset[2]];
    let cmin = [min_c[0] + inset[0], min_c[1] + inset[1], min_c[2] + inset[2]];

    let mut p0 = if let Some(b5) = fixed_b5 {
        (pack_565(cmax[0], cmax[1], 0) & !31) | (b5 & 31)
    } else {
        pack_565(cmax[0], cmax[1], cmax[2])
    };
    let mut p1 = if let Some(b5) = fixed_b5 {
        (pack_565(cmin[0], cmin[1], 0) & !31) | (b5 & 31)
    } else {
        pack_565(cmin[0], cmin[1], cmin[2])
    };
    if p0 < p1 {
        std::mem::swap(&mut p0, &mut p1);
    }

    let e0 = unpack_565(p0);
    let e1 = unpack_565(p1);
    let pal = if p0 == p1 {
        [e0, e0, e0, e0]
    } else {
        [
            e0,
            e1,
            [(2 * e0[0] + e1[0] + 1) / 3, (2 * e0[1] + e1[1] + 1) / 3, (2 * e0[2] + e1[2] + 1) / 3],
            [(e0[0] + 2 * e1[0] + 1) / 3, (e0[1] + 2 * e1[1] + 1) / 3, (e0[2] + 2 * e1[2] + 1) / 3],
        ]
    };

    let mut idxs = 0u32;
    for (i, p) in blk.iter().enumerate() {
        let mut bk = 0u32;
        let mut bd = i32::MAX;
        for (k, c) in pal.iter().enumerate() {
            let dr = p[0] as i32 - c[0];
            let dg = p[1] as i32 - c[1];
            let db = p[2] as i32 - c[2];
            let d = dr * dr + dg * dg + db * db;
            if d < bd {
                bd = d;
                bk = k as u32;
            }
        }
        idxs |= bk << (i * 2);
    }

    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&p0.to_le_bytes());
    out[2..4].copy_from_slice(&p1.to_le_bytes());
    out[4..8].copy_from_slice(&idxs.to_le_bytes());
    out
}

fn encode_bc4_block(vals: &[u8; 16]) -> [u8; 8] {
    let min_v = *vals.iter().min().unwrap();
    let max_v = *vals.iter().max().unwrap();
    if min_v == max_v {
        return [max_v, min_v, 0, 0, 0, 0, 0, 0];
    }
    let a0 = max_v;
    let a1 = min_v;
    let mut pal = [0i32; 8];
    pal[0] = a0 as i32;
    pal[1] = a1 as i32;
    for k in 1..=6 {
        pal[k + 1] = ((7 - k as i32) * a0 as i32 + (k as i32) * a1 as i32 + 3) / 7;
    }
    let mut bits = 0u64;
    for (i, &v) in vals.iter().enumerate() {
        let mut bk = 0u64;
        let mut bd = i32::MAX;
        for (k, &pv) in pal.iter().enumerate() {
            let d = (v as i32 - pv).abs();
            if d < bd {
                bd = d;
                bk = k as u64;
            }
        }
        bits |= bk << (i * 3);
    }
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    let b = bits.to_le_bytes();
    out[2..8].copy_from_slice(&b[0..6]);
    out
}

fn encode_ycocg_block(blk: &[[u8; 4]; 16]) -> [u8; 16] {
    let mut y = [0u8; 16];
    let mut co = [0.0f32; 16];
    let mut cg = [0.0f32; 16];
    let mut max_c = 0.0f32;

    for (i, p) in blk.iter().enumerate() {
        let r = p[0] as f32;
        let g = p[1] as f32;
        let b = p[2] as f32;
        y[i] = ((r + 2.0 * g + b) * 0.25).round().clamp(0.0, 255.0) as u8;
        co[i] = (r - b) * 0.5;
        cg[i] = (2.0 * g - r - b) * 0.25;
        max_c = max_c.max(co[i].abs()).max(cg[i].abs());
    }

    let scale: u16 = if max_c <= 31.75 {
        4
    } else if max_c <= 42.25 {
        3
    } else if max_c <= 63.5 {
        2
    } else {
        1
    };
    let fs = scale as f32;
    let b5 = scale - 1;
    let mut cocg = [[0u8; 4]; 16];
    for i in 0..16 {
        cocg[i][0] = (co[i] * fs + 128.0).round().clamp(0.0, 255.0) as u8;
        cocg[i][1] = (cg[i] * fs + 128.0).round().clamp(0.0, 255.0) as u8;
        cocg[i][2] = (b5 * 8) as u8;
        cocg[i][3] = 255;
    }

    let bc4 = encode_bc4_block(&y);
    let bc1 = encode_bc1_block(&cocg, Some(b5));
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&bc4);
    out[8..16].copy_from_slice(&bc1);
    out
}

/// CPU fallback BC7 Mode 6 block encoder.
fn encode_bc7_mode6_block(blk: &[[u8; 4]; 16]) -> [u8; 16] {
    const W4: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
    let mut min_c = [255u8; 4];
    let mut max_c = [0u8; 4];
    for p in blk {
        for ch in 0..4 {
            min_c[ch] = min_c[ch].min(p[ch]);
            max_c[ch] = max_c[ch].max(p[ch]);
        }
    }
    let mut q0 = [min_c[0] >> 1, min_c[1] >> 1, min_c[2] >> 1, min_c[3] >> 1];
    let mut q1 = [max_c[0] >> 1, max_c[1] >> 1, max_c[2] >> 1, max_c[3] >> 1];
    let mut p0 = min_c[0] & 1;
    let mut p1 = max_c[0] & 1;
    let e0: [i32; 4] = std::array::from_fn(|c| ((q0[c] << 1) | p0) as i32);
    let e1: [i32; 4] = std::array::from_fn(|c| ((q1[c] << 1) | p1) as i32);

    let mut pal = [[0i32; 4]; 16];
    for k in 0..16 {
        let w = W4[k];
        for c in 0..4 {
            pal[k][c] = ((64 - w) * e0[c] + w * e1[c] + 32) >> 6;
        }
    }
    let mut idx = [0u8; 16];
    for (i, p) in blk.iter().enumerate() {
        let mut bk = 0u8;
        let mut bd = i32::MAX;
        for k in 0..16 {
            let mut d = 0i32;
            for c in 0..4 {
                let df = p[c] as i32 - pal[k][c];
                d += df * df;
            }
            if d < bd {
                bd = d;
                bk = k as u8;
            }
        }
        idx[i] = bk;
    }
    if idx[0] >= 8 {
        std::mem::swap(&mut q0, &mut q1);
        std::mem::swap(&mut p0, &mut p1);
        for v in &mut idx {
            *v = 15 - *v;
        }
    }
    let mut bits = 0u128;
    let mut pos = 0u32;
    let mut push = |val: u8, n: u32| {
        bits |= ((val as u128) & ((1u128 << n) - 1)) << pos;
        pos += n;
    };
    push(0x40, 7);
    for c in 0..4 {
        push(q0[c], 7);
        push(q1[c], 7);
    }
    push(p0, 1);
    push(p1, 1);
    push(idx[0], 3);
    for &v in &idx[1..] {
        push(v, 4);
    }
    bits.to_le_bytes()
}
