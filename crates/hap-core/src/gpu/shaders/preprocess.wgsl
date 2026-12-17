// GPU Preprocess Compute Shader:
// Converts RGBA8 / NV12 / YUV420P / YUV422P directly in VRAM, applies
// color range & BT.709/BT.601 matrix, alpha straight<->premultiplied conversion,
// rotate/flip transform, crop, and Bilinear / Bicubic / Lanczos scaling into
// a 4px-aligned RGBA8 buffer ready for BC1/BC3/BC4/YCoCg/BC7 encoding.

struct PreprocessParams {
    src_w: u32,
    src_h: u32,
    // Input pixel format:
    // 0 = RGBA8, 1 = NV12, 2 = YUV420P, 3 = YUV422P, 4 = P016,
    // 5 = BC1 (Hap1), 6 = BC3 (Hap5), 7 = YCoCg-DXT5 (HapY)
    src_format: u32,
    // Color matrix: 0 = BT.709, 1 = BT.601, 2 = BT.2020 NCL
    color_matrix: u32,
    // Color range: 0 = Limited (16..235 / 16..240), 1 = Full (0..255)
    color_range: u32,
    // Alpha conversion: 0 = Preserve, 1 = Discard(255), 2 = Straight->Premul, 3 = Premul->Straight
    alpha_mode: u32,
    // Transform: rotation (0,1=90CW,2=180,3=270CW)
    rotation: u32,
    // flip flags: bit0 = flip_h, bit1 = flip_v
    flip_flags: u32,
    // Crop rectangle in transformed source coordinates
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    // Output logical dimensions and 4px-aligned buffer dimensions
    out_w: u32,
    out_h: u32,
    aligned_w: u32,
    aligned_h: u32,
    // Scale filter: 0 = Bilinear, 1 = Bicubic, 2 = Lanczos
    scale_filter: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: PreprocessParams;
@group(0) @binding(1) var<storage, read> src_bytes: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<u32>;

fn unpack_rgb565_unorm(c: u32) -> vec3<f32> {
    let r5 = f32((c >> 11u) & 31u);
    let g6 = f32((c >> 5u) & 63u);
    let b5 = f32(c & 31u);
    return vec3<f32>(r5 * (255.0 / 31.0), g6 * (255.0 / 63.0), b5 * (255.0 / 31.0));
}

fn decode_bc1_rgb(w0: u32, w1: u32, px_idx: u32, force_4color: bool) -> vec3<f32> {
    let c0 = w0 & 0xFFFFu;
    let c1 = (w0 >> 16u) & 0xFFFFu;
    let p0 = unpack_rgb565_unorm(c0);
    let p1 = unpack_rgb565_unorm(c1);
    let code = (w1 >> (px_idx * 2u)) & 3u;
    if (force_4color || c0 > c1) {
        if (code == 0u) { return p0; }
        if (code == 1u) { return p1; }
        if (code == 2u) { return (2.0 * p0 + p1) * (1.0 / 3.0); }
        return (p0 + 2.0 * p1) * (1.0 / 3.0);
    } else {
        if (code == 0u) { return p0; }
        if (code == 1u) { return p1; }
        if (code == 2u) { return (p0 + p1) * 0.5; }
        return vec3<f32>(0.0);
    }
}

fn decode_bc4_sample(w0: u32, w1: u32, px_idx: u32) -> f32 {
    let a0 = f32(w0 & 0xFFu);
    let a1 = f32((w0 >> 8u) & 0xFFu);
    let bit_pos = px_idx * 3u;
    var code: u32;
    if (bit_pos < 16u) {
        let lo = (w0 >> (bit_pos + 16u)) & 7u;
        if (bit_pos + 3u > 16u) {
            code = lo | ((w1 & 1u) << 2u);
        } else {
            code = lo;
        }
    } else {
        code = (w1 >> (bit_pos - 16u)) & 7u;
    }
    if (code == 0u) { return a0; }
    if (code == 1u) { return a1; }
    if (a0 > a1) {
        let s = f32(code - 1u);
        return ((7.0 - s) * a0 + s * a1) * (1.0 / 7.0);
    } else {
        if (code == 6u) { return 0.0; }
        if (code == 7u) { return 255.0; }
        let s = f32(code - 1u);
        return ((5.0 - s) * a0 + s * a1) * (1.0 / 5.0);
    }
}

fn read_u8(byte_idx: u32) -> u32 {
    let word = src_bytes[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn yuv_to_rgb(y_in: f32, u_in: f32, v_in: f32) -> vec3<f32> {
    var y = y_in;
    var cb = u_in - 128.0;
    var cr = v_in - 128.0;

    if (params.color_range == 0u) {
        // Limited range (TV): Y in [16..235], Cb/Cr in [16..240]
        y = (y_in - 16.0) * (255.0 / 219.0);
        cb = (u_in - 128.0) * (255.0 / 224.0);
        cr = (v_in - 128.0) * (255.0 / 224.0);
    }

    var r: f32;
    var g: f32;
    var b: f32;
    if (params.color_matrix == 0u) {
        // BT.709
        r = y + 1.5748 * cr;
        g = y - 0.187324 * cb - 0.468124 * cr;
        b = y + 1.8556 * cb;
    } else if (params.color_matrix == 1u) {
        // BT.601
        r = y + 1.402 * cr;
        g = y - 0.344136 * cb - 0.714136 * cr;
        b = y + 1.772 * cb;
    } else {
        // BT.2020 NCL (Kr=0.2627, Kg=0.6780, Kb=0.0593)
        r = y + 1.4746 * cr;
        g = y - 0.164553 * cb - 0.571353 * cr;
        b = y + 1.8814 * cb;
    }
    return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(255.0));
}

fn fetch_raw_pixel(sx_in: i32, sy_in: i32) -> vec4<f32> {
    let sx = u32(clamp(sx_in, 0, i32(params.src_w) - 1));
    let sy = u32(clamp(sy_in, 0, i32(params.src_h) - 1));
    let w = params.src_w;
    let h = params.src_h;

    if (params.src_format == 0u) {
        // RGBA8 packed u32 per pixel
        let px = src_bytes[sy * w + sx];
        return vec4<f32>(
            f32(px & 0xFFu),
            f32((px >> 8u) & 0xFFu),
            f32((px >> 16u) & 0xFFu),
            f32((px >> 24u) & 0xFFu)
        );
    } else if (params.src_format == 1u) {
        // NV12: Y plane (w*h), interleaved UV plane (w*(h/2))
        let y = f32(read_u8(sy * w + sx));
        let uv_base = w * h + (sy >> 1u) * w + (sx & ~1u);
        let u = f32(read_u8(uv_base));
        let v = f32(read_u8(uv_base + 1u));
        return vec4<f32>(yuv_to_rgb(y, u, v), 255.0);
    } else if (params.src_format == 2u) {
        // YUV420P: Y (w*h), U ((w/2)*(h/2)), V ((w/2)*(h/2))
        let y = f32(read_u8(sy * w + sx));
        let cw = (w + 1u) >> 1u;
        let ch = (h + 1u) >> 1u;
        let u_offset = w * h;
        let v_offset = u_offset + cw * ch;
        let cx = sx >> 1u;
        let cy = sy >> 1u;
        let u = f32(read_u8(u_offset + cy * cw + cx));
        let v = f32(read_u8(v_offset + cy * cw + cx));
        return vec4<f32>(yuv_to_rgb(y, u, v), 255.0);
    } else if (params.src_format == 3u) {
        // YUV422P: Y (w*h), U ((w/2)*h), V ((w/2)*h)
        let y = f32(read_u8(sy * w + sx));
        let cw = (w + 1u) >> 1u;
        let u_offset = w * h;
        let v_offset = u_offset + cw * h;
        let cx = sx >> 1u;
        let u = f32(read_u8(u_offset + sy * cw + cx));
        let v = f32(read_u8(v_offset + sy * cw + cx));
        return vec4<f32>(yuv_to_rgb(y, u, v), 255.0);
    } else if (params.src_format == 4u) {
        // P016 (10-bit/16-bit MSB-aligned semi-planar YUV420 directly from NVDEC VRAM):
        // Exact 10-bit -> 8-bit float scaling is `/ 256.0` (so 64<<6=4096 -> 16.0, 512<<6=32768 -> 128.0, 940<<6=60160 -> 235.0!)
        let y_byte = (sy * w + sx) * 2u;
        let y16 = f32(read_u8(y_byte) | (read_u8(y_byte + 1u) << 8u)) * (1.0 / 256.0);
        let uv_base = (w * h + (sy >> 1u) * w + (sx & ~1u)) * 2u;
        let u16 = f32(read_u8(uv_base) | (read_u8(uv_base + 1u) << 8u)) * (1.0 / 256.0);
        let v16 = f32(read_u8(uv_base + 2u) | (read_u8(uv_base + 3u) << 8u)) * (1.0 / 256.0);
        return vec4<f32>(yuv_to_rgb(y16, u16, v16), 255.0);
    } else if (params.src_format == 5u) {
        // Direct GPU BC1 (Hap1) decode — 8x smaller than RGBA8 upload, zero FFmpeg pipe!
        let blocks_x = (w + 3u) >> 2u;
        let blk = ((sy >> 2u) * blocks_x + (sx >> 2u)) * 2u;
        let px_idx = ((sy & 3u) << 2u) | (sx & 3u);
        let rgb = decode_bc1_rgb(src_bytes[blk], src_bytes[blk + 1u], px_idx, false);
        return vec4<f32>(rgb, 255.0);
    } else if (params.src_format == 6u) {
        // Direct GPU BC3 (Hap5 / HAP Alpha) decode
        let blocks_x = (w + 3u) >> 2u;
        let blk = ((sy >> 2u) * blocks_x + (sx >> 2u)) * 4u;
        let px_idx = ((sy & 3u) << 2u) | (sx & 3u);
        let alpha = decode_bc4_sample(src_bytes[blk], src_bytes[blk + 1u], px_idx);
        let rgb = decode_bc1_rgb(src_bytes[blk + 2u], src_bytes[blk + 3u], px_idx, true);
        return vec4<f32>(rgb, alpha);
    } else {
        // Direct GPU Scaled YCoCg-DXT5 (HapY / HAP Q) decode
        let blocks_x = (w + 3u) >> 2u;
        let blk = ((sy >> 2u) * blocks_x + (sx >> 2u)) * 4u;
        let px_idx = ((sy & 3u) << 2u) | (sx & 3u);
        let y = decode_bc4_sample(src_bytes[blk], src_bytes[blk + 1u], px_idx);
        let cw0 = src_bytes[blk + 2u];
        let cw1 = src_bytes[blk + 3u];
        let cocg = decode_bc1_rgb(cw0, cw1, px_idx, true);
        let scale = f32((cw0 & 31u) + 1u);
        let co = (cocg.x - 128.0) / scale;
        let cg = (cocg.y - 128.0) / scale;
        let r = clamp(y + co - cg, 0.0, 255.0);
        let g = clamp(y + cg, 0.0, 255.0);
        let b = clamp(y - co - cg, 0.0, 255.0);
        return vec4<f32>(r, g, b, 255.0);
    }
}

// Map from post-transform (tx, ty) back to raw source (sx, sy)
fn fetch_transformed_pixel(tx_in: i32, ty_in: i32) -> vec4<f32> {
    let trans_w = select(params.src_w, params.src_h, (params.rotation & 1u) == 1u);
    let trans_h = select(params.src_h, params.src_w, (params.rotation & 1u) == 1u);

    var tx = clamp(tx_in, 0, i32(trans_w) - 1);
    var ty = clamp(ty_in, 0, i32(trans_h) - 1);

    if ((params.flip_flags & 1u) != 0u) {
        tx = i32(trans_w) - 1 - tx;
    }
    if ((params.flip_flags & 2u) != 0u) {
        ty = i32(trans_h) - 1 - ty;
    }

    var sx = tx;
    var sy = ty;
    if (params.rotation == 1u) {
        // 90 deg CW: (tx, ty) comes from (ty, src_h - 1 - tx) -> inverse: sx = ty, sy = src_h - 1 - tx
        sx = ty;
        sy = i32(params.src_h) - 1 - tx;
    } else if (params.rotation == 2u) {
        sx = i32(params.src_w) - 1 - tx;
        sy = i32(params.src_h) - 1 - ty;
    } else if (params.rotation == 3u) {
        // 270 deg CW: sx = src_w - 1 - ty, sy = tx
        sx = i32(params.src_w) - 1 - ty;
        sy = tx;
    }

    return fetch_raw_pixel(sx, sy);
}

fn catmull_rom(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1.0) {
        return (1.5 * ax - 2.5) * ax * ax + 1.0;
    } else if (ax < 2.0) {
        return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
    }
    return 0.0;
}

fn lanczos2(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1e-5) {
        return 1.0;
    }
    if (ax >= 2.0) {
        return 0.0;
    }
    let pi_x = 3.14159265 * ax;
    return (sin(pi_x) / pi_x) * (sin(pi_x * 0.5) / (pi_x * 0.5));
}

fn sample_cropped(ox: u32, oy: u32) -> vec4<f32> {
    // Clamp padding pixels beyond out_w / out_h to edge pixel
    let x = min(ox, params.out_w - 1u);
    let y = min(oy, params.out_h - 1u);

    // Exact 1:1 fast path (no scaling needed!)
    if (params.crop_w == params.out_w && params.crop_h == params.out_h) {
        return fetch_transformed_pixel(i32(params.crop_x + x), i32(params.crop_y + y));
    }

    let fx = (f32(x) + 0.5) * (f32(params.crop_w) / f32(params.out_w)) - 0.5 + f32(params.crop_x);
    let fy = (f32(y) + 0.5) * (f32(params.crop_h) / f32(params.out_h)) - 0.5 + f32(params.crop_y);

    let ix = i32(floor(fx));
    let iy = i32(floor(fy));
    let dx = fx - f32(ix);
    let dy = fy - f32(iy);

    if (params.scale_filter == 0u) {
        // Bilinear
        let c00 = fetch_transformed_pixel(ix, iy);
        let c10 = fetch_transformed_pixel(ix + 1, iy);
        let c01 = fetch_transformed_pixel(ix, iy + 1);
        let c11 = fetch_transformed_pixel(ix + 1, iy + 1);
        let top = mix(c00, c10, dx);
        let bot = mix(c01, c11, dx);
        return mix(top, bot, dy);
    } else {
        // 4x4 tap Bicubic Catmull-Rom or Lanczos2
        var accum = vec4<f32>(0.0);
        var wsum = 0.0;
        for (var j: i32 = -1; j <= 2; j = j + 1) {
            let wy = select(lanczos2(f32(j) - dy), catmull_rom(f32(j) - dy), params.scale_filter == 1u);
            for (var i: i32 = -1; i <= 2; i = i + 1) {
                let wx = select(lanczos2(f32(i) - dx), catmull_rom(f32(i) - dx), params.scale_filter == 1u);
                let w = wx * wy;
                accum = accum + fetch_transformed_pixel(ix + i, iy + j) * w;
                wsum = wsum + w;
            }
        }
        return clamp(accum / max(wsum, 1e-6), vec4<f32>(0.0), vec4<f32>(255.0));
    }
}

fn apply_alpha_mode(c: vec4<f32>) -> vec4<f32> {
    if (params.alpha_mode == 1u) {
        // Discard alpha
        return vec4<f32>(c.rgb, 255.0);
    } else if (params.alpha_mode == 2u) {
        // Straight -> Premultiplied
        let a = c.a / 255.0;
        return vec4<f32>(c.rgb * a, c.a);
    } else if (params.alpha_mode == 3u) {
        // Premultiplied -> Straight
        if (c.a > 0.5) {
            let inv_a = 255.0 / c.a;
            return vec4<f32>(clamp(c.rgb * inv_a, vec3<f32>(0.0), vec3<f32>(255.0)), c.a);
        } else {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
    }
    return c;
}

// 4x4 Bayer ordered dither offset in [-0.46875, +0.46875] for 10-bit -> 8-bit conversion:
// preserves exact 8-bit integers (0, 255, etc.) bit-identically with zero noise, while smoothly
// dithering genuine sub-LSB 10-bit gradient fractions so 10-bit ramps stay band-free in HAP Q / HAP R!
fn bayer4x4_dither(x: u32, y: u32) -> f32 {
    let bx = x & 3u;
    let by = y & 3u;
    let b0 = ((bx ^ by) & 1u) << 1u | (by & 1u);
    let b1 = (((bx >> 1u) ^ (by >> 1u)) & 1u) << 1u | ((by >> 1u) & 1u);
    let idx = (b0 << 2u) | b1;
    return (f32(idx) + 0.5) * (1.0 / 16.0) - 0.5;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.aligned_w || gid.y >= params.aligned_h) {
        return;
    }

    let rgba = apply_alpha_mode(sample_cropped(gid.x, gid.y));
    let dither = select(0.0, bayer4x4_dither(gid.x, gid.y), params.src_format == 4u);
    let r = u32(clamp(round(rgba.r + dither), 0.0, 255.0));
    let g = u32(clamp(round(rgba.g + dither), 0.0, 255.0));
    let b = u32(clamp(round(rgba.b + dither), 0.0, 255.0));
    let a = u32(clamp(round(rgba.a), 0.0, 255.0));

    dst_rgba[gid.y * params.aligned_w + gid.x] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
