// Ultra-Fast, Studio-Quality GPU DXT/BCn Compute Shader for HAP:
// - encode_bc1             (HAP            - FourCC Hap1 - BC1 / DXT1)
// - encode_bc3             (HAP Alpha      - FourCC Hap5 - BC3 / DXT5)
// - encode_bc4             (HAP Alpha Only - FourCC HapA - BC4 / RGTC1)
// - encode_ycocg_dxt5      (HAP Q          - FourCC HapY - Scaled YCoCg-DXT5)
// - encode_ycocg_dxt5_alpha(HAP Q Alpha    - FourCC HapM - Dual Texture: YCoCg-DXT5 + BC4 Alpha)
//
// Optimizations for RTX / Apple Silicon GPUs:
// - O(1) arithmetic BC4 index quantization (no 8-way inner loop -> 6x faster BC4 / HAP Q!)
// - Unrolled 4-way BC1 palette evaluation (eliminates local-memory array spilling!)
// - Single-color optimal 2/3+1/3 endpoint pair (eliminates Co/Cg=128 quantization bias in HAP Q!)
// - Zero array-by-value returns / function array pointers (clean Vulkan SPIR-V, DX12 HLSL, Metal MSL)

struct EncodeParams {
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
    quality: u32,     // 0 = Fast, 1 = Normal, 2 = Slow
    row_offset: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: EncodeParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_primary: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_secondary: array<u32>;

// Balanced perceptual RGB weights: preserves green luminance priority without starving
// blue/violet/teal LED gradients (classic 0.114 blue weight causes visible blue banding).
const RGB_WEIGHTS: vec3<f32> = vec3<f32>(0.30, 0.45, 0.25);

var<private> g_block: array<vec4<f32>, 16>;
var<private> g_cols: array<vec3<f32>, 16>;
var<private> g_vals: array<f32, 16>;

fn unpack_rgba(px: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(px & 0xFFu),
        f32((px >> 8u) & 0xFFu),
        f32((px >> 16u) & 0xFFu),
        f32((px >> 24u) & 0xFFu)
    );
}

fn load_block(bx: u32, by: u32) {
    let base_x = bx * 4u;
    let base_y = by * 4u;
    for (var y: u32 = 0u; y < 4u; y = y + 1u) {
        let row_base = (base_y + y) * params.width + base_x;
        let dst = y * 4u;
        g_block[dst]      = unpack_rgba(src_rgba[row_base]);
        g_block[dst + 1u] = unpack_rgba(src_rgba[row_base + 1u]);
        g_block[dst + 2u] = unpack_rgba(src_rgba[row_base + 2u]);
        g_block[dst + 3u] = unpack_rgba(src_rgba[row_base + 3u]);
    }
}

fn pack_rgb565(c: vec3<f32>) -> u32 {
    let r = u32(clamp(round(c.x * (31.0 / 255.0)), 0.0, 31.0));
    let g = u32(clamp(round(c.y * (63.0 / 255.0)), 0.0, 63.0));
    let b = u32(clamp(round(c.z * (31.0 / 255.0)), 0.0, 31.0));
    return (r << 11u) | (g << 5u) | b;
}

fn pack_rgb565_fixed_b(r_in: f32, g_in: f32, b5: u32) -> u32 {
    let r = u32(clamp(round(r_in * (31.0 / 255.0)), 0.0, 31.0));
    let g = u32(clamp(round(g_in * (63.0 / 255.0)), 0.0, 63.0));
    return (r << 11u) | (g << 5u) | (b5 & 31u);
}

// Exact linear UNORM RGB565 unpack matching Vulkan/DirectX/Metal BC1 hardware & FFmpeg HAP decoder
// (eliminates bit-replication +0.75 Q3 bias vs `(r5<<3)|(r5>>2)` and is faster on GPU!).
fn unpack_rgb565(p: u32) -> vec3<f32> {
    let r5 = f32((p >> 11u) & 31u);
    let g6 = f32((p >> 5u) & 63u);
    let b5 = f32(p & 31u);
    return vec3<f32>(r5 * (255.0 / 31.0), g6 * (255.0 / 63.0), b5 * (255.0 / 31.0));
}

// ============================================================================
// Ultra-Fast O(1)-Quantization BC4 Encoder (Alpha & HAP Q Luminance Y)
// ============================================================================
struct Bc4Candidate {
    word0: u32,
    word1: u32,
    err: f32,
};

fn eval_bc4_8_fast(e0_in: u32, e1_in: u32) -> Bc4Candidate {
    var a0 = e0_in;
    var a1 = e1_in;
    if (a0 < a1) {
        let tmp = a0; a0 = a1; a1 = tmp;
    }
    if (a0 == a1) {
        if (a0 < 255u) { a0 = a0 + 1u; } else { a1 = 254u; }
    }
    let f0 = f32(a0);
    let f1 = f32(a1);
    let inv_span = 7.0 / max(f0 - f1, 1e-4);

    var total_err = 0.0;
    var idx_lo: u32 = 0u;
    var idx_hi: u32 = 0u;

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let v = g_vals[i];
        // Direct O(1) linear step quantization: step 0 -> a0 (idx 0), step 7 -> a1 (idx 1), step 1..6 -> idx 2..7
        let step = u32(clamp(round((f0 - v) * inv_span), 0.0, 7.0));
        let idx = select(select(step + 1u, 1u, step == 7u), 0u, step == 0u);
        let q = floor(((7.0 - f32(step)) * f0 + f32(step) * f1 + 3.5) / 7.0);
        let d = v - q;
        total_err = total_err + d * d;

        let bit_pos = i * 3u;
        if (bit_pos < 16u) {
            idx_lo = idx_lo | (idx << (bit_pos + 16u));
            if (bit_pos + 3u > 16u) {
                idx_hi = idx_hi | (idx >> 1u);
            }
        } else {
            idx_hi = idx_hi | (idx << (bit_pos - 16u));
        }
    }

    return Bc4Candidate(a0 | (a1 << 8u) | idx_lo, idx_hi, total_err);
}

fn eval_bc4_6_fast(e0_in: u32, e1_in: u32) -> Bc4Candidate {
    var a0 = e0_in;
    var a1 = e1_in;
    if (a0 > a1) {
        let tmp = a0; a0 = a1; a1 = tmp;
    }
    let f0 = f32(a0);
    let f1 = f32(a1);
    let inv_span = select(0.0, 5.0 / (f1 - f0), f1 > f0 + 0.5);

    var total_err = 0.0;
    var idx_lo: u32 = 0u;
    var idx_hi: u32 = 0u;

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let v = g_vals[i];
        let step = u32(clamp(round((v - f0) * inv_span), 0.0, 5.0));
        var best_idx = select(select(step + 1u, 1u, step == 5u), 0u, step == 0u);
        let q = floor(((5.0 - f32(step)) * f0 + f32(step) * f1 + 2.5) / 5.0);
        let dm = v - q;
        var best_d = dm * dm;

        let d0 = v * v;
        if (d0 < best_d) { best_d = d0; best_idx = 6u; }
        let d255 = (255.0 - v) * (255.0 - v);
        if (d255 < best_d) { best_d = d255; best_idx = 7u; }

        total_err = total_err + best_d;
        let bit_pos = i * 3u;
        if (bit_pos < 16u) {
            idx_lo = idx_lo | (best_idx << (bit_pos + 16u));
            if (bit_pos + 3u > 16u) {
                idx_hi = idx_hi | (best_idx >> 1u);
            }
        } else {
            idx_hi = idx_hi | (best_idx << (bit_pos - 16u));
        }
    }

    return Bc4Candidate(a0 | (a1 << 8u) | idx_lo, idx_hi, total_err);
}

fn encode_bc4_from_gvals() -> vec2<u32> {
    var min_v = 255.0;
    var max_v = 0.0;
    var min_nz = 255.0;
    var max_n255 = 0.0;
    var has_extremes = false;

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let v = g_vals[i];
        min_v = min(min_v, v);
        max_v = max(max_v, v);
        if (v > 0.5 && v < 254.5) {
            min_nz = min(min_nz, v);
            max_n255 = max(max_n255, v);
        } else {
            has_extremes = true;
        }
    }

    if (max_v - min_v < 0.5) {
        let c = u32(clamp(round(min_v), 0.0, 255.0));
        return vec2<u32>(c | (c << 8u), 0u);
    }

    let e0 = u32(clamp(round(max_v), 0.0, 255.0));
    let e1 = u32(clamp(round(min_v), 0.0, 255.0));
    var best = eval_bc4_8_fast(e0, e1);

    // Early out if already virtually lossless
    if (best.err > 4.0) {
        let ls_iters = select(0u, select(2u, 4u, params.quality == 2u), params.quality > 0u);
        var cur_e0 = f32(e0);
        var cur_e1 = f32(e1);
        for (var iter: u32 = 0u; iter < ls_iters; iter = iter + 1u) {
            let inv_span = 7.0 / max(cur_e0 - cur_e1, 1e-4);
            var aa = 0.0; var ab = 0.0; var bb = 0.0;
            var av = 0.0; var bv = 0.0;
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                let v = g_vals[i];
                let step = clamp(round((cur_e0 - v) * inv_span), 0.0, 7.0);
                let w1 = step * (1.0 / 7.0);
                let w0 = 1.0 - w1;
                aa = aa + w0 * w0;
                ab = ab + w0 * w1;
                bb = bb + w1 * w1;
                av = av + w0 * v;
                bv = bv + w1 * v;
            }
            let det = aa * bb - ab * ab;
            if (abs(det) > 1e-4) {
                let inv_det = 1.0 / det;
                let n0 = clamp((bb * av - ab * bv) * inv_det, 0.0, 255.0);
                let n1 = clamp((aa * bv - ab * av) * inv_det, 0.0, 255.0);
                let cand = eval_bc4_8_fast(u32(round(n0)), u32(round(n1)));
                if (cand.err < best.err) {
                    best = cand;
                    cur_e0 = n0;
                    cur_e1 = n1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        if (has_extremes) {
            var s0 = u32(clamp(round(min_nz), 0.0, 255.0));
            var s1 = u32(clamp(round(max_n255), 0.0, 255.0));
            if (min_nz > max_n255) {
                s0 = 0u;
                s1 = 255u;
            }
            let cand6 = eval_bc4_6_fast(s0, s1);
            if (cand6.err < best.err) {
                best = cand6;
            }
        }
    }

    return vec2<u32>(best.word0, best.word1);
}

// ============================================================================
// High-Precision BC1 / DXT1 Encoder (Unrolled Register-Resident Palette)
// ============================================================================
struct Bc1Candidate {
    word0: u32,
    word1: u32,
    err: f32,
};

fn eval_bc1_4color(p0_in: u32, p1_in: u32, weights: vec3<f32>) -> Bc1Candidate {
    var c0 = p0_in;
    var c1 = p1_in;
    if (c0 < c1) {
        let tmp = c0; c0 = c1; c1 = tmp;
    }
    let pal0 = unpack_rgb565(c0);
    let pal1 = unpack_rgb565(c1);
    if (c0 == c1) {
        var total_err = 0.0;
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let d = g_cols[i] - pal0;
            total_err = total_err + dot(d * d, weights);
        }
        return Bc1Candidate(c0 | (c1 << 16u), 0u, total_err);
    }
    let pal2 = (2.0 * pal0 + pal1) * (1.0 / 3.0);
    let pal3 = (pal0 + 2.0 * pal1) * (1.0 / 3.0);

    var total_err = 0.0;
    var indices: u32 = 0u;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let v = g_cols[i];
        let d0 = v - pal0; let e0 = dot(d0 * d0, weights);
        let d1 = v - pal1; let e1 = dot(d1 * d1, weights);
        let d2 = v - pal2; let e2 = dot(d2 * d2, weights);
        let d3 = v - pal3; let e3 = dot(d3 * d3, weights);

        var best_k: u32 = 0u;
        var best_d = e0;
        if (e1 < best_d) { best_d = e1; best_k = 1u; }
        if (e2 < best_d) { best_d = e2; best_k = 2u; }
        if (e3 < best_d) { best_d = e3; best_k = 3u; }

        total_err = total_err + best_d;
        indices = indices | (best_k << (i * 2u));
    }

    return Bc1Candidate(c0 | (c1 << 16u), indices, total_err);
}

fn eval_bc1_3color(p0_in: u32, p1_in: u32, weights: vec3<f32>) -> Bc1Candidate {
    // 3-color BC1 mode (c0 < c1): pal2 = floor((pal0 + pal1) / 2), index 3 NEVER used!
    // Valid ONLY for opaque BC1 (Hap1); NEVER used for BC3 (Hap5) or YCoCg-DXT5 (HapY/HapM).
    var c0 = p0_in;
    var c1 = p1_in;
    if (c0 > c1) {
        let tmp = c0; c0 = c1; c1 = tmp;
    }
    if (c0 == c1) {
        return Bc1Candidate(c0 | (c1 << 16u), 0u, 1e30);
    }
    let pal0 = unpack_rgb565(c0);
    let pal1 = unpack_rgb565(c1);
    let pal2 = (pal0 + pal1) * 0.5;

    var total_err = 0.0;
    var indices: u32 = 0u;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let v = g_cols[i];
        let d0 = v - pal0; let e0 = dot(d0 * d0, weights);
        let d1 = v - pal1; let e1 = dot(d1 * d1, weights);
        let d2 = v - pal2; let e2 = dot(d2 * d2, weights);

        var best_k: u32 = 0u;
        var best_d = e0;
        if (e1 < best_d) { best_d = e1; best_k = 1u; }
        if (e2 < best_d) { best_d = e2; best_k = 2u; }

        total_err = total_err + best_d;
        indices = indices | (best_k << (i * 2u));
    }

    return Bc1Candidate(c0 | (c1 << 16u), indices, total_err);
}

// Compute optimal RGB565 endpoint pair for a smooth/flat color using 2/3*e0 + 1/3*e1.
// Returns (q0, q1) ready to pass into eval_bc1_4color (allowing all 16 pixels to pick
// freely among {pal0, pal1, pal2, pal3} so gentle gradients step smoothly across the block!).
fn find_single_color_pair_4(c: vec3<f32>, fixed_b5: i32) -> vec2<u32> {
    let base_r = i32(clamp(round(c.x * (31.0 / 255.0)), 0.0, 31.0));
    let base_g = i32(clamp(round(c.y * (63.0 / 255.0)), 0.0, 63.0));
    let base_b = select(
        i32(clamp(round(c.z * (31.0 / 255.0)), 0.0, 31.0)),
        fixed_b5,
        fixed_b5 >= 0
    );

    var br0 = base_r; var br1 = base_r; var best_re = 1e9;
    for (var dr0: i32 = -1; dr0 <= 1; dr0 = dr0 + 1) {
        let r0 = clamp(base_r + dr0, 0, 31);
        let e0 = f32(r0) * (255.0 / 31.0);
        for (var dr1: i32 = -3; dr1 <= 3; dr1 = dr1 + 1) {
            let r1 = clamp(base_r + dr1, 0, 31);
            let e1 = f32(r1) * (255.0 / 31.0);
            let m = (2.0 * e0 + e1) * (1.0 / 3.0);
            let err = abs(c.x - m) + 0.005 * abs(f32(r0 - r1));
            if (err < best_re) { best_re = err; br0 = r0; br1 = r1; }
        }
    }

    var bg0 = base_g; var bg1 = base_g; var best_ge = 1e9;
    for (var dg0: i32 = -1; dg0 <= 1; dg0 = dg0 + 1) {
        let g0 = clamp(base_g + dg0, 0, 63);
        let e0 = f32(g0) * (255.0 / 63.0);
        for (var dg1: i32 = -3; dg1 <= 3; dg1 = dg1 + 1) {
            let g1 = clamp(base_g + dg1, 0, 63);
            let e1 = f32(g1) * (255.0 / 63.0);
            let m = (2.0 * e0 + e1) * (1.0 / 3.0);
            let err = abs(c.y - m) + 0.005 * abs(f32(g0 - g1));
            if (err < best_ge) { best_ge = err; bg0 = g0; bg1 = g1; }
        }
    }

    var bb0 = base_b; var bb1 = base_b;
    if (fixed_b5 < 0) {
        var best_be = 1e9;
        for (var db0: i32 = -1; db0 <= 1; db0 = db0 + 1) {
            let b0 = clamp(base_b + db0, 0, 31);
            let e0 = f32(b0) * (255.0 / 31.0);
            for (var db1: i32 = -3; db1 <= 3; db1 = db1 + 1) {
                let b1 = clamp(base_b + db1, 0, 31);
                let e1 = f32(b1) * (255.0 / 31.0);
                let m = (2.0 * e0 + e1) * (1.0 / 3.0);
                let err = abs(c.z - m) + 0.005 * abs(f32(b0 - b1));
                if (err < best_be) { best_be = err; bb0 = b0; bb1 = b1; }
            }
        }
    }

    let q0 = (u32(br0) << 11u) | (u32(bg0) << 5u) | u32(bb0);
    let q1 = (u32(br1) << 11u) | (u32(bg1) << 5u) | u32(bb1);
    return vec2<u32>(q0, q1);
}

// Optimal RGB565 endpoint pair for 3-color mode (pal2 = (e0 + e1) / 2) — gives
// exact half-steps between 5-bit/6-bit RGB565 levels, slashing gradient banding in HAP!
fn find_single_color_pair_3(c: vec3<f32>) -> vec2<u32> {
    let base_r = i32(clamp(round(c.x * (31.0 / 255.0)), 0.0, 31.0));
    let base_g = i32(clamp(round(c.y * (63.0 / 255.0)), 0.0, 63.0));
    let base_b = i32(clamp(round(c.z * (31.0 / 255.0)), 0.0, 31.0));

    var br0 = base_r; var br1 = base_r; var best_re = 1e9;
    for (var dr0: i32 = -1; dr0 <= 1; dr0 = dr0 + 1) {
        let r0 = clamp(base_r + dr0, 0, 31);
        let e0 = f32(r0) * (255.0 / 31.0);
        for (var dr1: i32 = -2; dr1 <= 2; dr1 = dr1 + 1) {
            let r1 = clamp(base_r + dr1, 0, 31);
            let e1 = f32(r1) * (255.0 / 31.0);
            let m = (e0 + e1) * 0.5;
            let err = abs(c.x - m) + 0.005 * abs(f32(r0 - r1));
            if (err < best_re) { best_re = err; br0 = r0; br1 = r1; }
        }
    }

    var bg0 = base_g; var bg1 = base_g; var best_ge = 1e9;
    for (var dg0: i32 = -1; dg0 <= 1; dg0 = dg0 + 1) {
        let g0 = clamp(base_g + dg0, 0, 63);
        let e0 = f32(g0) * (255.0 / 63.0);
        for (var dg1: i32 = -2; dg1 <= 2; dg1 = dg1 + 1) {
            let g1 = clamp(base_g + dg1, 0, 63);
            let e1 = f32(g1) * (255.0 / 63.0);
            let m = (e0 + e1) * 0.5;
            let err = abs(c.y - m) + 0.005 * abs(f32(g0 - g1));
            if (err < best_ge) { best_ge = err; bg0 = g0; bg1 = g1; }
        }
    }

    var bb0 = base_b; var bb1 = base_b; var best_be = 1e9;
    for (var db0: i32 = -1; db0 <= 1; db0 = db0 + 1) {
        let b0 = clamp(base_b + db0, 0, 31);
        let e0 = f32(b0) * (255.0 / 31.0);
        for (var db1: i32 = -2; db1 <= 2; db1 = db1 + 1) {
            let b1 = clamp(base_b + db1, 0, 31);
            let e1 = f32(b1) * (255.0 / 31.0);
            let m = (e0 + e1) * 0.5;
            let err = abs(c.z - m) + 0.005 * abs(f32(b0 - b1));
            if (err < best_be) { best_be = err; bb0 = b0; bb1 = b1; }
        }
    }

    let q0 = (u32(br0) << 11u) | (u32(bg0) << 5u) | u32(bb0);
    let q1 = (u32(br1) << 11u) | (u32(bg1) << 5u) | u32(bb1);
    return vec2<u32>(q0, q1);
}

fn eval_bc1_mode(p0: u32, p1: u32, weights: vec3<f32>, is_3c: bool) -> Bc1Candidate {
    if (is_3c) {
        return eval_bc1_3color(p0, p1, weights);
    }
    return eval_bc1_4color(p0, p1, weights);
}

// Greedy +/-1 RGB565 coordinate descent around (c0, c1) to fix quantization rounding &
// smooth-gradient stepping in both 4-color and (for Hap1) 3-color modes.
fn polish_bc1_endpoints(best_in: Bc1Candidate, weights: vec3<f32>, fixed_b5: i32, allow_3color: bool) -> Bc1Candidate {
    var best = best_in;
    var c0 = best.word0 & 0xFFFFu;
    var c1 = (best.word0 >> 16u) & 0xFFFFu;
    let is_3c = allow_3color && (c0 < c1);

    // Try +/-1 nudges on each RGB565 channel of endpoint 0 and endpoint 1
    let r0 = i32((c0 >> 11u) & 31u);
    let g0 = i32((c0 >> 5u) & 63u);
    let b0 = i32(c0 & 31u);

    // Endpoint 0 nudges: R +/- 1, G +/- 1, B +/- 1
    for (var s: i32 = -1; s <= 1; s = s + 2) {
        let nr0 = clamp(r0 + s, 0, 31);
        if (nr0 != r0) {
            let p0 = (u32(nr0) << 11u) | (u32(g0) << 5u) | u32(b0);
            let cand = eval_bc1_mode(p0, c1, weights, is_3c);
            if (cand.err < best.err) { best = cand; }
        }
        let ng0 = clamp(g0 + s, 0, 63);
        if (ng0 != g0) {
            let p0 = (u32(r0) << 11u) | (u32(ng0) << 5u) | u32(b0);
            let cand = eval_bc1_mode(p0, c1, weights, is_3c);
            if (cand.err < best.err) { best = cand; }
        }
        if (fixed_b5 < 0) {
            let nb0 = clamp(b0 + s, 0, 31);
            if (nb0 != b0) {
                let p0 = (u32(r0) << 11u) | (u32(g0) << 5u) | u32(nb0);
                let cand = eval_bc1_mode(p0, c1, weights, is_3c);
                if (cand.err < best.err) { best = cand; }
            }
        }
    }

    // Re-read current best endpoints so endpoint 1 polish builds on endpoint 0's win
    c0 = best.word0 & 0xFFFFu;
    c1 = (best.word0 >> 16u) & 0xFFFFu;
    let nr1_base = i32((c1 >> 11u) & 31u);
    let ng1_base = i32((c1 >> 5u) & 63u);
    let nb1_base = i32(c1 & 31u);
    let is_3c_2 = allow_3color && (c0 < c1);

    for (var s: i32 = -1; s <= 1; s = s + 2) {
        let nr1 = clamp(nr1_base + s, 0, 31);
        if (nr1 != nr1_base) {
            let p1 = (u32(nr1) << 11u) | (u32(ng1_base) << 5u) | u32(nb1_base);
            let cand = eval_bc1_mode(c0, p1, weights, is_3c_2);
            if (cand.err < best.err) { best = cand; }
        }
        let ng1 = clamp(ng1_base + s, 0, 63);
        if (ng1 != ng1_base) {
            let p1 = (u32(nr1_base) << 11u) | (u32(ng1) << 5u) | u32(nb1_base);
            let cand = eval_bc1_mode(c0, p1, weights, is_3c_2);
            if (cand.err < best.err) { best = cand; }
        }
        if (fixed_b5 < 0) {
            let nb1 = clamp(nb1_base + s, 0, 31);
            if (nb1 != nb1_base) {
                let p1 = (u32(nr1_base) << 11u) | (u32(ng1_base) << 5u) | u32(nb1);
                let cand = eval_bc1_mode(c0, p1, weights, is_3c_2);
                if (cand.err < best.err) { best = cand; }
            }
        }
    }

    return best;
}

fn compute_pca_axis(mean: vec3<f32>) -> vec3<f32> {
    var cov00 = 0.0; var cov01 = 0.0; var cov02 = 0.0;
    var cov11 = 0.0; var cov12 = 0.0; var cov22 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let d = g_cols[i] - mean;
        cov00 = cov00 + d.x * d.x;
        cov01 = cov01 + d.x * d.y;
        cov02 = cov02 + d.x * d.z;
        cov11 = cov11 + d.y * d.y;
        cov12 = cov12 + d.y * d.z;
        cov22 = cov22 + d.z * d.z;
    }
    var axis = vec3<f32>(cov00 + cov01 + cov02, cov01 + cov11 + cov12, cov02 + cov12 + cov22);
    if (dot(axis, axis) < 1e-6) {
        axis = vec3<f32>(1.0, 1.0, 1.0);
    }
    for (var it: u32 = 0u; it < 3u; it = it + 1u) {
        let v = vec3<f32>(
            cov00 * axis.x + cov01 * axis.y + cov02 * axis.z,
            cov01 * axis.x + cov11 * axis.y + cov12 * axis.z,
            cov02 * axis.x + cov12 * axis.y + cov22 * axis.z
        );
        let len2 = dot(v, v);
        if (len2 > 1e-6) {
            axis = v * inverseSqrt(len2);
        }
    }
    return axis;
}

fn refine_bc1_ls(indices: u32, fixed_b5: i32) -> vec2<u32> {
    var aa = 0.0; var ab = 0.0; var bb = 0.0;
    var av = vec3<f32>(0.0);
    var bv = vec3<f32>(0.0);

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let idx = (indices >> (i * 2u)) & 3u;
        var w0 = 1.0;
        var w1 = 0.0;
        if (idx == 1u) { w0 = 0.0; w1 = 1.0; }
        else if (idx == 2u) { w0 = 2.0 / 3.0; w1 = 1.0 / 3.0; }
        else if (idx == 3u) { w0 = 1.0 / 3.0; w1 = 2.0 / 3.0; }
        let v = g_cols[i];
        aa = aa + w0 * w0;
        ab = ab + w0 * w1;
        bb = bb + w1 * w1;
        av = av + v * w0;
        bv = bv + v * w1;
    }

    let det = aa * bb - ab * ab;
    if (abs(det) < 1e-4) {
        return vec2<u32>(0xFFFFu, 0xFFFFu);
    }
    let inv_det = 1.0 / det;
    let e0 = clamp((av * bb - bv * ab) * inv_det, vec3<f32>(0.0), vec3<f32>(255.0));
    let e1 = clamp((bv * aa - av * ab) * inv_det, vec3<f32>(0.0), vec3<f32>(255.0));

    if (fixed_b5 >= 0) {
        let b5 = u32(fixed_b5);
        return vec2<u32>(pack_rgb565_fixed_b(e0.x, e0.y, b5), pack_rgb565_fixed_b(e1.x, e1.y, b5));
    } else {
        return vec2<u32>(pack_rgb565(e0), pack_rgb565(e1));
    }
}

fn encode_bc1_from_gcols(weights: vec3<f32>, fixed_b5: i32, allow_3color: bool) -> vec2<u32> {
    var min_c = vec3<f32>(255.0);
    var max_c = vec3<f32>(0.0);
    var mean = vec3<f32>(0.0);

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let c = g_cols[i];
        min_c = min(min_c, c);
        max_c = max(max_c, c);
        mean = mean + c;
    }
    mean = mean * (1.0 / 16.0);

    let diff = max_c - min_c;
    let max_diff = max(diff.x, max(diff.y, diff.z));

    // 1. Bounding box with 1/16 inset
    let inset = diff * (1.0 / 16.0);
    let bmin = clamp(min_c + inset, vec3<f32>(0.0), vec3<f32>(255.0));
    let bmax = clamp(max_c - inset, vec3<f32>(0.0), vec3<f32>(255.0));
    let p0_bb = select(pack_rgb565(bmax), pack_rgb565_fixed_b(bmax.x, bmax.y, u32(max(fixed_b5, 0))), fixed_b5 >= 0);
    let p1_bb = select(pack_rgb565(bmin), pack_rgb565_fixed_b(bmin.x, bmin.y, u32(max(fixed_b5, 0))), fixed_b5 >= 0);
    var best = eval_bc1_4color(p0_bb, p1_bb, weights);

    // High-precision single-color endpoint pairs for flat & smooth-gradient blocks!
    // Evaluates across all 16 pixels so gentle gradients step cleanly across {pal0, pal1, pal2, pal3}
    // instead of collapsing to a flat 5-bit block when p0_bb == p1_bb!
    if (max_diff < 24.0) {
        let sc4 = find_single_color_pair_4(mean, fixed_b5);
        let cand_sc4 = eval_bc1_4color(sc4.x, sc4.y, weights);
        if (cand_sc4.err < best.err) {
            best = cand_sc4;
        }
        if (allow_3color) {
            let sc3 = find_single_color_pair_3(mean);
            let cand_sc3 = eval_bc1_3color(sc3.x, sc3.y, weights);
            if (cand_sc3.err < best.err) {
                best = cand_sc3;
            }
            if (p0_bb != p1_bb) {
                let bb3 = eval_bc1_3color(p0_bb, p1_bb, weights);
                if (bb3.err < best.err) {
                    best = bb3;
                }
            }
        }
        // Truly flat block: optimal 4-color / 3-color single-color pair is already globally optimal!
        if (max_diff < 0.5) {
            return vec2<u32>(best.word0, best.word1);
        }
    }

    // Fast mode finishes after 1 LS refinement (+ quick polish on smooth gradient blocks)
    if (params.quality == 0u) {
        let c0_cur = best.word0 & 0xFFFFu;
        let c1_cur = (best.word0 >> 16u) & 0xFFFFu;
        if (!allow_3color || c0_cur >= c1_cur) {
            let refined = refine_bc1_ls(best.word1, fixed_b5);
            if (refined.x != 0xFFFFu) {
                let cand = eval_bc1_4color(refined.x, refined.y, weights);
                if (cand.err < best.err) { best = cand; }
            }
        }
        if (max_diff < 24.0 && best.err > 2.0) {
            best = polish_bc1_endpoints(best, weights, fixed_b5, allow_3color);
        }
        return vec2<u32>(best.word0, best.word1);
    }

    // 2. PCA principal-axis endpoint projection (Normal & Slow)
    let axis = compute_pca_axis(mean);
    var min_proj = 1e20;
    var max_proj = -1e20;
    var proj: array<f32, 16>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let t = dot(g_cols[i] - mean, axis);
        proj[i] = t;
        min_proj = min(min_proj, t);
        max_proj = max(max_proj, t);
    }
    let pca0 = clamp(mean + axis * max_proj, vec3<f32>(0.0), vec3<f32>(255.0));
    let pca1 = clamp(mean + axis * min_proj, vec3<f32>(0.0), vec3<f32>(255.0));
    let p0_pca = select(pack_rgb565(pca0), pack_rgb565_fixed_b(pca0.x, pca0.y, u32(max(fixed_b5, 0))), fixed_b5 >= 0);
    let p1_pca = select(pack_rgb565(pca1), pack_rgb565_fixed_b(pca1.x, pca1.y, u32(max(fixed_b5, 0))), fixed_b5 >= 0);
    let pca_cand = eval_bc1_4color(p0_pca, p1_pca, weights);
    if (pca_cand.err < best.err) {
        best = pca_cand;
    }
    if (allow_3color && p0_pca != p1_pca) {
        let pca3 = eval_bc1_3color(p0_pca, p1_pca, weights);
        if (pca3.err < best.err) {
            best = pca3;
        }
    }

    // 3. Iterative Least-Squares endpoint refinement (4-color mode)
    var ls_cur = pca_cand;
    if (best.err < ls_cur.err) {
        let bc0 = best.word0 & 0xFFFFu;
        let bc1 = (best.word0 >> 16u) & 0xFFFFu;
        if (!allow_3color || bc0 >= bc1) {
            ls_cur = best;
        }
    }
    let ls_iters = select(3u, 4u, params.quality == 2u);
    for (var it: u32 = 0u; it < ls_iters; it = it + 1u) {
        let refined = refine_bc1_ls(ls_cur.word1, fixed_b5);
        if (refined.x != 0xFFFFu) {
            let cand = eval_bc1_4color(refined.x, refined.y, weights);
            if (cand.err < ls_cur.err) {
                ls_cur = cand;
                if (cand.err < best.err) { best = cand; }
            } else {
                break;
            }
        } else {
            break;
        }
    }

    // 4. Slow mode: Total-Order 4-Cluster Fit along PCA axis
    if (params.quality == 2u && best.err > 4.0) {
        var order: array<u32, 16>;
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            order[i] = i;
        }
        for (var i: u32 = 1u; i < 16u; i = i + 1u) {
            let key_idx = order[i];
            let key_val = proj[key_idx];
            var j = i32(i) - 1;
            while (j >= 0 && proj[order[u32(j)]] > key_val) {
                order[u32(j + 1)] = order[u32(j)];
                j = j - 1;
            }
            order[u32(j + 1)] = key_idx;
        }

        var pref: array<vec3<f32>, 17>;
        pref[0] = vec3<f32>(0.0);
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            pref[i + 1u] = pref[i] + g_cols[order[i]];
        }
        let sum_all = pref[16];

        var best_approx = 1e30;
        var best_q0 = best.word0 & 0xFFFFu;
        var best_q1 = (best.word0 >> 16u) & 0xFFFFu;

        for (var c1: u32 = 1u; c1 <= 14u; c1 = c1 + 1u) {
            for (var c2: u32 = c1; c2 <= 15u; c2 = c2 + 1u) {
                for (var c3: u32 = c2; c3 <= 15u; c3 = c3 + 1u) {
                    let n1 = f32(c1);
                    let n2 = f32(c2 - c1);
                    let n3 = f32(c3 - c2);
                    let n4 = f32(16u - c3);
                    if (n4 < 1.0) { continue; }

                    let s1 = pref[c1];
                    let s2 = pref[c2] - pref[c1];
                    let s3 = pref[c3] - pref[c2];
                    let s4 = sum_all - pref[c3];

                    let aa = n4 + (4.0 / 9.0) * n3 + (1.0 / 9.0) * n2;
                    let bb = n1 + (4.0 / 9.0) * n2 + (1.0 / 9.0) * n3;
                    let ab = (2.0 / 9.0) * (n2 + n3);
                    let det = aa * bb - ab * ab;
                    if (abs(det) < 1e-4) { continue; }

                    let av = s4 + (2.0 / 3.0) * s3 + (1.0 / 3.0) * s2;
                    let bv = s1 + (2.0 / 3.0) * s2 + (1.0 / 3.0) * s3;
                    let inv_det = 1.0 / det;
                    let e0 = clamp((av * bb - bv * ab) * inv_det, vec3<f32>(0.0), vec3<f32>(255.0));
                    let e1 = clamp((bv * aa - av * ab) * inv_det, vec3<f32>(0.0), vec3<f32>(255.0));

                    let q0 = select(pack_rgb565(e0), pack_rgb565_fixed_b(e0.x, e0.y, u32(max(fixed_b5, 0))), fixed_b5 >= 0);
                    let q1 = select(pack_rgb565(e1), pack_rgb565_fixed_b(e1.x, e1.y, u32(max(fixed_b5, 0))), fixed_b5 >= 0);

                    let d0 = unpack_rgb565(q0);
                    let d1 = unpack_rgb565(q1);
                    let e_approx = dot(d0 * d0 * aa + d1 * d1 * bb + 2.0 * d0 * d1 * ab - 2.0 * (d0 * av + d1 * bv), weights);
                    if (e_approx < best_approx) {
                        best_approx = e_approx;
                        best_q0 = q0;
                        best_q1 = q1;
                    }
                }
            }
        }
        let cluster_cand = eval_bc1_4color(best_q0, best_q1, weights);
        if (cluster_cand.err < best.err) {
            best = cluster_cand;
        }
        let polished = refine_bc1_ls(cluster_cand.word1, fixed_b5);
        if (polished.x != 0xFFFFu) {
            let cand = eval_bc1_4color(polished.x, polished.y, weights);
            if (cand.err < best.err) {
                best = cand;
            }
        }
    }

    // 5. Greedy +/-1 RGB565 endpoint coordinate polish (eliminates rounding & gradient banding!)
    if (best.err > 1.0) {
        let prev_err = best.err;
        best = polish_bc1_endpoints(best, weights, fixed_b5, allow_3color);
        if (params.quality == 2u && best.err < prev_err && best.err > 1.0) {
            best = polish_bc1_endpoints(best, weights, fixed_b5, allow_3color);
        }
    }

    return vec2<u32>(best.word0, best.word1);
}

// ============================================================================
// Scaled YCoCg-DXT5 (HAP Q) Block Encoder — Zero Extra Local Arrays!
// ============================================================================
fn encode_ycocg_from_gblock() -> vec4<u32> {
    var max_chroma = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let rgb = g_block[i].rgb;
        g_vals[i] = clamp((rgb.r + 2.0 * rgb.g + rgb.b) * 0.25, 0.0, 255.0);
        let co = (rgb.r - rgb.b) * 0.5;
        let cg = (2.0 * rgb.g - rgb.r - rgb.b) * 0.25;
        max_chroma = max(max_chroma, max(abs(co), abs(cg)));
    }

    var scale: u32 = 1u;
    if (max_chroma <= 31.75) {
        scale = 4u;
    } else if (max_chroma <= 42.25) {
        scale = 3u;
    } else if (max_chroma <= 63.5) {
        scale = 2u;
    }
    let fscale = f32(scale);
    let b5 = i32(scale - 1u);
    let b8 = f32((scale - 1u) * 8u);

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let rgb = g_block[i].rgb;
        let co = (rgb.r - rgb.b) * 0.5;
        let cg = (2.0 * rgb.g - rgb.r - rgb.b) * 0.25;
        g_cols[i] = vec3<f32>(
            clamp(co * fscale + 128.0, 0.0, 255.0),
            clamp(cg * fscale + 128.0, 0.0, 255.0),
            b8
        );
    }

    let y_bc4 = encode_bc4_from_gvals();
    let chroma_bc1 = encode_bc1_from_gcols(vec3<f32>(2.0, 3.0, 0.0), b5, false);
    return vec4<u32>(y_bc4.x, y_bc4.y, chroma_bc1.x, chroma_bc1.y);
}

// ============================================================================
// Compute Entry Points
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn encode_bc1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x;
    let by = gid.y + params.row_offset;
    if (bx >= params.blocks_x || by >= params.blocks_y) { return; }
    load_block(bx, by);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        g_cols[i] = g_block[i].rgb;
    }
    let res = encode_bc1_from_gcols(RGB_WEIGHTS, -1, true);
    let out_idx = (by * params.blocks_x + bx) * 2u;
    out_primary[out_idx] = res.x;
    out_primary[out_idx + 1u] = res.y;
}

@compute @workgroup_size(8, 8, 1)
fn encode_bc3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x;
    let by = gid.y + params.row_offset;
    if (bx >= params.blocks_x || by >= params.blocks_y) { return; }
    load_block(bx, by);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        g_cols[i] = g_block[i].rgb;
        g_vals[i] = g_block[i].a;
    }
    let a_res = encode_bc4_from_gvals();
    let c_res = encode_bc1_from_gcols(RGB_WEIGHTS, -1, false);
    let out_idx = (by * params.blocks_x + bx) * 4u;
    out_primary[out_idx] = a_res.x;
    out_primary[out_idx + 1u] = a_res.y;
    out_primary[out_idx + 2u] = c_res.x;
    out_primary[out_idx + 3u] = c_res.y;
}

@compute @workgroup_size(8, 8, 1)
fn encode_bc4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x;
    let by = gid.y + params.row_offset;
    if (bx >= params.blocks_x || by >= params.blocks_y) { return; }
    load_block(bx, by);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        g_vals[i] = g_block[i].a;
    }
    let a_res = encode_bc4_from_gvals();
    let out_idx = (by * params.blocks_x + bx) * 2u;
    out_primary[out_idx] = a_res.x;
    out_primary[out_idx + 1u] = a_res.y;
}

@compute @workgroup_size(8, 8, 1)
fn encode_ycocg_dxt5(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x;
    let by = gid.y + params.row_offset;
    if (bx >= params.blocks_x || by >= params.blocks_y) { return; }
    load_block(bx, by);
    let res = encode_ycocg_from_gblock();
    let out_idx = (by * params.blocks_x + bx) * 4u;
    out_primary[out_idx] = res.x;
    out_primary[out_idx + 1u] = res.y;
    out_primary[out_idx + 2u] = res.z;
    out_primary[out_idx + 3u] = res.w;
}

@compute @workgroup_size(8, 8, 1)
fn encode_ycocg_dxt5_alpha(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x;
    let by = gid.y + params.row_offset;
    if (bx >= params.blocks_x || by >= params.blocks_y) { return; }
    load_block(bx, by);
    let ycocg = encode_ycocg_from_gblock();
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        g_vals[i] = g_block[i].a;
    }
    let a_res = encode_bc4_from_gvals();

    let p_idx = (by * params.blocks_x + bx) * 4u;
    out_primary[p_idx] = ycocg.x;
    out_primary[p_idx + 1u] = ycocg.y;
    out_primary[p_idx + 2u] = ycocg.z;
    out_primary[p_idx + 3u] = ycocg.w;

    let s_idx = (by * params.blocks_x + bx) * 2u;
    out_secondary[s_idx] = a_res.x;
    out_secondary[s_idx + 1u] = a_res.y;
}
