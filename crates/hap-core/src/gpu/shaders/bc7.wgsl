// High-Speed, High-Quality GPU BC7 (HAP R / FourCC Hap7) Compute Shader
// Implements Khronos/D3D11 BC7 Modes 6, 5, 1, and 7 with:
//   - Full 64-partition 2-subset table & exact anchor indices
//   - Variance-guided partition pre-filtering (Fast: top 2, Normal: top 6, Slow: top 14)
//   - PCA principal-axis projection + iterative Least-Squares endpoint refinement
//   - Exact P-bit optimization & Windows TDR-safe row_offset batching
//   - Zero array-by-value returns / function array pointers (100% clean SPIR-V/HLSL/MSL)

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
@group(0) @binding(2) var<storage, read_write> out_bc7: array<u32>;

const W2: array<u32, 4> = array<u32, 4>(0u, 21u, 43u, 64u);
const W3: array<u32, 8> = array<u32, 8>(0u, 9u, 18u, 27u, 37u, 46u, 55u, 64u);
const W4: array<u32, 16> = array<u32, 16>(
    0u, 4u, 9u, 13u, 17u, 21u, 26u, 30u,
    34u, 38u, 43u, 47u, 51u, 55u, 60u, 64u
);

const PART2: array<u32, 64> = array<u32, 64>(
    0xCCCCu, 0x8888u, 0xEEEEu, 0xECC8u, 0xC880u, 0xFEECu, 0xFEC8u, 0xEC80u,
    0xC800u, 0xFFECu, 0xFE80u, 0xE800u, 0xFFE8u, 0xFF00u, 0xFFF0u, 0xF000u,
    0xF710u, 0x008Eu, 0x7100u, 0x08CEu, 0x008Cu, 0x7310u, 0x3100u, 0x8CCEu,
    0x088Cu, 0x3110u, 0x6666u, 0x366Cu, 0x17E8u, 0x0FF0u, 0x718Eu, 0x399Cu,
    0xAAAAu, 0xF0F0u, 0x5A5Au, 0x33CCu, 0x3C3Cu, 0x55AAu, 0x9696u, 0xA55Au,
    0x73CEu, 0x13C8u, 0x324Cu, 0x3BDCu, 0x6996u, 0xC33Cu, 0x9966u, 0x0660u,
    0x0272u, 0x04E4u, 0x4E40u, 0x2720u, 0xC936u, 0x936Cu, 0x39C6u, 0x639Cu,
    0x9336u, 0x9CC6u, 0x817Eu, 0xE718u, 0xCCF0u, 0x0FCCu, 0x7744u, 0xEE22u
);

const ANCHOR2: array<u32, 64> = array<u32, 64>(
    15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u,
    15u, 15u, 15u, 15u, 15u, 15u, 15u, 15u,
    15u,  2u,  8u,  2u,  2u,  8u,  8u, 15u,
     2u,  8u,  2u,  2u,  8u,  8u,  2u,  2u,
    15u, 15u,  6u,  8u,  2u,  8u, 15u, 15u,
     2u,  8u,  2u,  2u,  2u, 15u, 15u,  6u,
     6u,  2u,  6u,  8u, 15u, 15u,  2u,  2u,
    15u, 15u, 15u, 15u, 15u,  2u,  2u, 15u
);

struct Bc7Block {
    w0: u32,
    w1: u32,
    w2: u32,
    w3: u32,
    err: f32,
};

struct Vec4Pair {
    a: vec4<f32>,
    b: vec4<f32>,
};

struct Vec3Pair {
    a: vec3<f32>,
    b: vec3<f32>,
};

// Per-thread private state (zero pointer/array-return Naga codegen quirks!)
var<private> g_blk: array<vec4<f32>, 16>;
var<private> g_rblk: array<vec4<f32>, 16>;
var<private> g_bw0: u32;
var<private> g_bw1: u32;
var<private> g_bw2: u32;
var<private> g_bw3: u32;
var<private> g_bw_pos: u32;

fn bw_reset() {
    g_bw0 = 0u;
    g_bw1 = 0u;
    g_bw2 = 0u;
    g_bw3 = 0u;
    g_bw_pos = 0u;
}

fn bw_write(val_in: u32, bits: u32) {
    let val = val_in & ((1u << bits) - 1u);
    let p = g_bw_pos;
    let word_idx = p >> 5u;
    let bit_off = p & 31u;

    if (word_idx == 0u) {
        g_bw0 = g_bw0 | (val << bit_off);
        if (bit_off + bits > 32u) {
            g_bw1 = g_bw1 | (val >> (32u - bit_off));
        }
    } else if (word_idx == 1u) {
        g_bw1 = g_bw1 | (val << bit_off);
        if (bit_off + bits > 32u) {
            g_bw2 = g_bw2 | (val >> (32u - bit_off));
        }
    } else if (word_idx == 2u) {
        g_bw2 = g_bw2 | (val << bit_off);
        if (bit_off + bits > 32u) {
            g_bw3 = g_bw3 | (val >> (32u - bit_off));
        }
    } else {
        g_bw3 = g_bw3 | (val << bit_off);
    }
    g_bw_pos = p + bits;
}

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
        for (var x: u32 = 0u; x < 4u; x = x + 1u) {
            g_blk[y * 4u + x] = unpack_rgba(src_rgba[row_base + x]);
        }
    }
}

fn bc7_interp(e0: vec4<f32>, e1: vec4<f32>, w: u32) -> vec4<f32> {
    let wf = f32(w);
    return floor(((64.0 - wf) * e0 + wf * e1 + 32.0) / 64.0);
}

fn bc7_interp3(e0: vec3<f32>, e1: vec3<f32>, w: u32) -> vec3<f32> {
    let wf = f32(w);
    return floor(((64.0 - wf) * e0 + wf * e1 + 32.0) / 64.0);
}

fn bc7_interp1(e0: f32, e1: f32, w: u32) -> f32 {
    let wf = f32(w);
    return floor(((64.0 - wf) * e0 + wf * e1 + 32.0) / 64.0);
}

fn subset_endpoints_rgba(mask: u32, target_bit: u32) -> Vec4Pair {
    var mean = vec4<f32>(0.0);
    var count = 0.0;
    var vmin = vec4<f32>(255.0);
    var vmax = vec4<f32>(0.0);

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        if (((mask >> i) & 1u) == target_bit) {
            let p = g_blk[i];
            mean = mean + p;
            vmin = min(vmin, p);
            vmax = max(vmax, p);
            count = count + 1.0;
        }
    }
    if (count < 0.5) {
        return Vec4Pair(vec4<f32>(0.0), vec4<f32>(0.0));
    }
    mean = mean / count;

    var axis = vmax - vmin;
    if (dot(axis, axis) < 1e-4) {
        return Vec4Pair(mean, mean);
    }
    axis = normalize(axis);

    for (var it: u32 = 0u; it < 3u; it = it + 1u) {
        var next_a = vec4<f32>(0.0);
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            if (((mask >> i) & 1u) == target_bit) {
                let d = g_blk[i] - mean;
                next_a = next_a + d * dot(d, axis);
            }
        }
        let l2 = dot(next_a, next_a);
        if (l2 > 1e-6) {
            axis = next_a * inverseSqrt(l2);
        }
    }

    var tmin = 1e20;
    var tmax = -1e20;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        if (((mask >> i) & 1u) == target_bit) {
            let t = dot(g_blk[i] - mean, axis);
            tmin = min(tmin, t);
            tmax = max(tmax, t);
        }
    }
    return Vec4Pair(
        clamp(mean + axis * tmin, vec4<f32>(0.0), vec4<f32>(255.0)),
        clamp(mean + axis * tmax, vec4<f32>(0.0), vec4<f32>(255.0))
    );
}

fn subset_endpoints_rgb(mask: u32, target_bit: u32, use_rblk: bool) -> Vec3Pair {
    var mean = vec3<f32>(0.0);
    var count = 0.0;
    var vmin = vec3<f32>(255.0);
    var vmax = vec3<f32>(0.0);

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        if (((mask >> i) & 1u) == target_bit) {
            let p = select(g_blk[i].rgb, g_rblk[i].rgb, use_rblk);
            mean = mean + p;
            vmin = min(vmin, p);
            vmax = max(vmax, p);
            count = count + 1.0;
        }
    }
    if (count < 0.5) {
        return Vec3Pair(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    mean = mean / count;

    var axis = vmax - vmin;
    if (dot(axis, axis) < 1e-4) {
        return Vec3Pair(mean, mean);
    }
    axis = normalize(axis);

    for (var it: u32 = 0u; it < 3u; it = it + 1u) {
        var next_a = vec3<f32>(0.0);
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            if (((mask >> i) & 1u) == target_bit) {
                let p = select(g_blk[i].rgb, g_rblk[i].rgb, use_rblk);
                let d = p - mean;
                next_a = next_a + d * dot(d, axis);
            }
        }
        let l2 = dot(next_a, next_a);
        if (l2 > 1e-6) {
            axis = next_a * inverseSqrt(l2);
        }
    }

    var tmin = 1e20;
    var tmax = -1e20;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        if (((mask >> i) & 1u) == target_bit) {
            let p = select(g_blk[i].rgb, g_rblk[i].rgb, use_rblk);
            let t = dot(p - mean, axis);
            tmin = min(tmin, t);
            tmax = max(tmax, t);
        }
    }
    return Vec3Pair(
        clamp(mean + axis * tmin, vec3<f32>(0.0), vec3<f32>(255.0)),
        clamp(mean + axis * tmax, vec3<f32>(0.0), vec3<f32>(255.0))
    );
}

// ============================================================================
// Mode 6: 1 subset, 7-bit RGBA + unique P-bit (= full 8-bit!), 4-bit indices
// ============================================================================
fn quantize_7p(v: vec4<f32>, pbit: u32) -> vec4<u32> {
    let pf = f32(pbit);
    return vec4<u32>(
        u32(clamp(round((v.r - pf) * 0.5), 0.0, 127.0)),
        u32(clamp(round((v.g - pf) * 0.5), 0.0, 127.0)),
        u32(clamp(round((v.b - pf) * 0.5), 0.0, 127.0)),
        u32(clamp(round((v.a - pf) * 0.5), 0.0, 127.0))
    );
}

fn dequant_7p(q: vec4<u32>, pbit: u32) -> vec4<f32> {
    return vec4<f32>(
        f32((q.x << 1u) | pbit),
        f32((q.y << 1u) | pbit),
        f32((q.z << 1u) | pbit),
        f32((q.w << 1u) | pbit)
    );
}

fn encode_mode6() -> Bc7Block {
    let eps_init = subset_endpoints_rgba(0u, 0u);
    var e0 = eps_init.a;
    var e1 = eps_init.b;

    let ls_iters = select(1u, select(3u, 5u, params.quality == 2u), params.quality > 0u);
    for (var it: u32 = 0u; it < ls_iters; it = it + 1u) {
        let dir = e1 - e0;
        let len2 = dot(dir, dir);
        if (len2 < 1e-4) { break; }
        let inv_len2 = 1.0 / len2;

        var aa = 0.0; var ab = 0.0; var bb = 0.0;
        var av = vec4<f32>(0.0);
        var bv = vec4<f32>(0.0);

        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let p = g_blk[i];
            let t = clamp(dot(p - e0, dir) * inv_len2, 0.0, 1.0);
            let idx = u32(clamp(round(t * 15.0), 0.0, 15.0));
            let w1 = f32(W4[idx]) / 64.0;
            let w0 = 1.0 - w1;
            aa = aa + w0 * w0;
            ab = ab + w0 * w1;
            bb = bb + w1 * w1;
            av = av + p * w0;
            bv = bv + p * w1;
        }
        let det = aa * bb - ab * ab;
        if (abs(det) > 1e-4) {
            let inv_det = 1.0 / det;
            e0 = clamp((av * bb - bv * ab) * inv_det, vec4<f32>(0.0), vec4<f32>(255.0));
            e1 = clamp((bv * aa - av * ab) * inv_det, vec4<f32>(0.0), vec4<f32>(255.0));
        }
    }

    var best_err = 1e30;
    var best_q0 = vec4<u32>(0u);
    var best_q1 = vec4<u32>(0u);
    var best_p0: u32 = 0u;
    var best_p1: u32 = 0u;
    var best_idx: array<u32, 16>;

    for (var pc: u32 = 0u; pc < 4u; pc = pc + 1u) {
        let p0 = pc & 1u;
        let p1 = (pc >> 1u) & 1u;
        let q0 = quantize_7p(e0, p0);
        let q1 = quantize_7p(e1, p1);
        let d0 = dequant_7p(q0, p0);
        let d1 = dequant_7p(q1, p1);

        var pal: array<vec4<f32>, 16>;
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            pal[k] = bc7_interp(d0, d1, W4[k]);
        }

        var err = 0.0;
        var cur_idx: array<u32, 16>;
        let dir = d1 - d0;
        let len2 = dot(dir, dir);
        let inv_len2 = select(0.0, 1.0 / len2, len2 > 1e-4);

        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let p = g_blk[i];
            let est = i32(clamp(round(dot(p - d0, dir) * inv_len2 * 15.0), 0.0, 15.0));
            let lo = u32(max(est - 1, 0));
            let hi = u32(min(est + 1, 15));
            var bk = lo;
            var bd = 1e20;
            for (var k: u32 = lo; k <= hi; k = k + 1u) {
                let diff = p - pal[k];
                let d2 = dot(diff, diff);
                if (d2 < bd) {
                    bd = d2;
                    bk = k;
                }
            }
            err = err + bd;
            cur_idx[i] = bk;
        }

        if (err < best_err) {
            best_err = err;
            best_q0 = q0;
            best_q1 = q1;
            best_p0 = p0;
            best_p1 = p1;
            best_idx = cur_idx;
        }
    }

    if (best_idx[0] >= 8u) {
        let tq = best_q0; best_q0 = best_q1; best_q1 = tq;
        let tp = best_p0; best_p0 = best_p1; best_p1 = tp;
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            best_idx[i] = 15u - best_idx[i];
        }
    }

    bw_reset();
    bw_write(0x40u, 7u);
    bw_write(best_q0.x, 7u); bw_write(best_q1.x, 7u);
    bw_write(best_q0.y, 7u); bw_write(best_q1.y, 7u);
    bw_write(best_q0.z, 7u); bw_write(best_q1.z, 7u);
    bw_write(best_q0.w, 7u); bw_write(best_q1.w, 7u);
    bw_write(best_p0, 1u);
    bw_write(best_p1, 1u);
    bw_write(best_idx[0], 3u);
    for (var i: u32 = 1u; i < 16u; i = i + 1u) {
        bw_write(best_idx[i], 4u);
    }

    return Bc7Block(g_bw0, g_bw1, g_bw2, g_bw3, best_err);
}

// ============================================================================
// Mode 5: 1 subset, 7-bit RGB + 8-bit A, 2-bit rotation, 2-bit C + 2-bit A
// ============================================================================
fn rotate_pixel(p: vec4<f32>, rot: u32) -> vec4<f32> {
    if (rot == 1u) { return vec4<f32>(p.a, p.g, p.b, p.r); }
    if (rot == 2u) { return vec4<f32>(p.r, p.a, p.b, p.g); }
    if (rot == 3u) { return vec4<f32>(p.r, p.g, p.a, p.b); }
    return p;
}

fn encode_mode5_rot(rot: u32) -> Bc7Block {
    var a_min = 255.0;
    var a_max = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let p = rotate_pixel(g_blk[i], rot);
        g_rblk[i] = p;
        a_min = min(a_min, p.a);
        a_max = max(a_max, p.a);
    }

    let c_eps = subset_endpoints_rgb(0u, 0u, true);
    var c0 = c_eps.a;
    var c1 = c_eps.b;

    for (var it: u32 = 0u; it < 2u; it = it + 1u) {
        let dir = c1 - c0;
        let l2 = dot(dir, dir);
        if (l2 < 1e-4) { break; }
        let il2 = 1.0 / l2;
        var aa = 0.0; var ab = 0.0; var bb = 0.0;
        var av = vec3<f32>(0.0); var bv = vec3<f32>(0.0);
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let p = g_rblk[i].rgb;
            let idx = u32(clamp(round(dot(p - c0, dir) * il2 * 3.0), 0.0, 3.0));
            let w1 = f32(W2[idx]) / 64.0;
            let w0 = 1.0 - w1;
            aa = aa + w0 * w0; ab = ab + w0 * w1; bb = bb + w1 * w1;
            av = av + p * w0; bv = bv + p * w1;
        }
        let det = aa * bb - ab * ab;
        if (abs(det) > 1e-4) {
            let id = 1.0 / det;
            c0 = clamp((av * bb - bv * ab) * id, vec3<f32>(0.0), vec3<f32>(255.0));
            c1 = clamp((bv * aa - av * ab) * id, vec3<f32>(0.0), vec3<f32>(255.0));
        }
    }

    var qc0 = vec3<u32>(
        u32(clamp(round(c0.r * (127.0 / 255.0)), 0.0, 127.0)),
        u32(clamp(round(c0.g * (127.0 / 255.0)), 0.0, 127.0)),
        u32(clamp(round(c0.b * (127.0 / 255.0)), 0.0, 127.0))
    );
    var qc1 = vec3<u32>(
        u32(clamp(round(c1.r * (127.0 / 255.0)), 0.0, 127.0)),
        u32(clamp(round(c1.g * (127.0 / 255.0)), 0.0, 127.0)),
        u32(clamp(round(c1.b * (127.0 / 255.0)), 0.0, 127.0))
    );
    var qa0 = u32(clamp(round(a_min), 0.0, 255.0));
    var qa1 = u32(clamp(round(a_max), 0.0, 255.0));

    let dc0 = vec3<f32>(
        f32((qc0.x << 1u) | (qc0.x >> 6u)),
        f32((qc0.y << 1u) | (qc0.y >> 6u)),
        f32((qc0.z << 1u) | (qc0.z >> 6u))
    );
    let dc1 = vec3<f32>(
        f32((qc1.x << 1u) | (qc1.x >> 6u)),
        f32((qc1.y << 1u) | (qc1.y >> 6u)),
        f32((qc1.z << 1u) | (qc1.z >> 6u))
    );
    let da0 = f32(qa0);
    let da1 = f32(qa1);

    var cpal: array<vec3<f32>, 4>;
    var apal: array<f32, 4>;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        cpal[k] = bc7_interp3(dc0, dc1, W2[k]);
        apal[k] = bc7_interp1(da0, da1, W2[k]);
    }

    var err = 0.0;
    var cidx: array<u32, 16>;
    var aidx: array<u32, 16>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let p = g_rblk[i];
        var bc: u32 = 0u; var bcd = 1e20;
        var ba: u32 = 0u; var bad = 1e20;
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let cd = p.rgb - cpal[k];
            let cd2 = dot(cd, cd);
            if (cd2 < bcd) { bcd = cd2; bc = k; }
            let ad = p.a - apal[k];
            let ad2 = ad * ad;
            if (ad2 < bad) { bad = ad2; ba = k; }
        }
        err = err + bcd + bad;
        cidx[i] = bc;
        aidx[i] = ba;
    }

    if (cidx[0] >= 2u) {
        let t = qc0; qc0 = qc1; qc1 = t;
        for (var i: u32 = 0u; i < 16u; i = i + 1u) { cidx[i] = 3u - cidx[i]; }
    }
    if (aidx[0] >= 2u) {
        let t = qa0; qa0 = qa1; qa1 = t;
        for (var i: u32 = 0u; i < 16u; i = i + 1u) { aidx[i] = 3u - aidx[i]; }
    }

    bw_reset();
    bw_write(0x20u, 6u);
    bw_write(rot, 2u);
    bw_write(qc0.x, 7u); bw_write(qc1.x, 7u);
    bw_write(qc0.y, 7u); bw_write(qc1.y, 7u);
    bw_write(qc0.z, 7u); bw_write(qc1.z, 7u);
    bw_write(qa0, 8u);   bw_write(qa1, 8u);
    bw_write(cidx[0], 1u);
    for (var i: u32 = 1u; i < 16u; i = i + 1u) { bw_write(cidx[i], 2u); }
    bw_write(aidx[0], 1u);
    for (var i: u32 = 1u; i < 16u; i = i + 1u) { bw_write(aidx[i], 2u); }

    return Bc7Block(g_bw0, g_bw1, g_bw2, g_bw3, err);
}

// ============================================================================
// Mode 1: 2 subsets, 64 partitions, 6-bit+shared P RGB, 3-bit indices (opaque)
// ============================================================================
fn quantize_6p(v: vec3<f32>, pbit: u32) -> vec3<u32> {
    let pf = f32(pbit);
    return vec3<u32>(
        u32(clamp(round((v.r * (127.0 / 255.0) - pf) * 0.5), 0.0, 63.0)),
        u32(clamp(round((v.g * (127.0 / 255.0) - pf) * 0.5), 0.0, 63.0)),
        u32(clamp(round((v.b * (127.0 / 255.0) - pf) * 0.5), 0.0, 63.0))
    );
}

fn dequant_6p(q: vec3<u32>, pbit: u32) -> vec3<f32> {
    let r7 = (q.x << 1u) | pbit;
    let g7 = (q.y << 1u) | pbit;
    let b7 = (q.z << 1u) | pbit;
    return vec3<f32>(
        f32((r7 << 1u) | (r7 >> 6u)),
        f32((g7 << 1u) | (g7 >> 6u)),
        f32((b7 << 1u) | (b7 >> 6u))
    );
}

fn encode_mode1_part(part: u32) -> Bc7Block {
    let mask = PART2[part];
    let anc1 = ANCHOR2[part];

    var q0_s = array<vec3<u32>, 2>(vec3<u32>(0u), vec3<u32>(0u));
    var q1_s = array<vec3<u32>, 2>(vec3<u32>(0u), vec3<u32>(0u));
    var p_s = array<u32, 2>(0u, 0u);
    var idxs: array<u32, 16>;
    var total_err = 0.0;

    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
        let eps = subset_endpoints_rgb(mask, s, false);
        var e0 = eps.a;
        var e1 = eps.b;

        let iters = select(1u, 2u, params.quality > 0u);
        for (var it: u32 = 0u; it < iters; it = it + 1u) {
            let dir = e1 - e0;
            let l2 = dot(dir, dir);
            if (l2 < 1e-4) { break; }
            let il2 = 1.0 / l2;
            var aa = 0.0; var ab = 0.0; var bb = 0.0;
            var av = vec3<f32>(0.0); var bv = vec3<f32>(0.0);
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                if (((mask >> i) & 1u) == s) {
                    let p = g_blk[i].rgb;
                    let idx = u32(clamp(round(dot(p - e0, dir) * il2 * 7.0), 0.0, 7.0));
                    let w1 = f32(W3[idx]) / 64.0;
                    let w0 = 1.0 - w1;
                    aa = aa + w0 * w0; ab = ab + w0 * w1; bb = bb + w1 * w1;
                    av = av + p * w0; bv = bv + p * w1;
                }
            }
            let det = aa * bb - ab * ab;
            if (abs(det) > 1e-4) {
                let id = 1.0 / det;
                e0 = clamp((av * bb - bv * ab) * id, vec3<f32>(0.0), vec3<f32>(255.0));
                e1 = clamp((bv * aa - av * ab) * id, vec3<f32>(0.0), vec3<f32>(255.0));
            }
        }

        var best_se = 1e30;
        var bq0 = vec3<u32>(0u);
        var bq1 = vec3<u32>(0u);
        var bp: u32 = 0u;
        var sub_idx: array<u32, 16>;

        for (var pb: u32 = 0u; pb < 2u; pb = pb + 1u) {
            let q0 = quantize_6p(e0, pb);
            let q1 = quantize_6p(e1, pb);
            let d0 = dequant_6p(q0, pb);
            let d1 = dequant_6p(q1, pb);

            var pal: array<vec3<f32>, 8>;
            for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                pal[k] = bc7_interp3(d0, d1, W3[k]);
            }

            var se = 0.0;
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                if (((mask >> i) & 1u) == s) {
                    let p = g_blk[i].rgb;
                    var bk: u32 = 0u; var bd = 1e20;
                    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                        let d = p - pal[k];
                        let d2 = dot(d, d);
                        if (d2 < bd) { bd = d2; bk = k; }
                    }
                    se = se + bd;
                    sub_idx[i] = bk;
                }
            }
            if (se < best_se) {
                best_se = se;
                bq0 = q0; bq1 = q1; bp = pb;
                for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                    if (((mask >> i) & 1u) == s) {
                        idxs[i] = sub_idx[i];
                    }
                }
            }
        }

        let anc = select(0u, anc1, s == 1u);
        if (idxs[anc] >= 4u) {
            let t = bq0; bq0 = bq1; bq1 = t;
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                if (((mask >> i) & 1u) == s) {
                    idxs[i] = 7u - idxs[i];
                }
            }
        }

        q0_s[s] = bq0;
        q1_s[s] = bq1;
        p_s[s] = bp;
        total_err = total_err + best_se;
    }

    bw_reset();
    bw_write(0x02u, 2u);
    bw_write(part, 6u);
    bw_write(q0_s[0].x, 6u); bw_write(q1_s[0].x, 6u);
    bw_write(q0_s[1].x, 6u); bw_write(q1_s[1].x, 6u);
    bw_write(q0_s[0].y, 6u); bw_write(q1_s[0].y, 6u);
    bw_write(q0_s[1].y, 6u); bw_write(q1_s[1].y, 6u);
    bw_write(q0_s[0].z, 6u); bw_write(q1_s[0].z, 6u);
    bw_write(q0_s[1].z, 6u); bw_write(q1_s[1].z, 6u);
    bw_write(p_s[0], 1u);
    bw_write(p_s[1], 1u);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let bits = select(3u, 2u, i == 0u || i == anc1);
        bw_write(idxs[i], bits);
    }

    return Bc7Block(g_bw0, g_bw1, g_bw2, g_bw3, total_err);
}

// ============================================================================
// Mode 7: 2 subsets, 64 partitions, 5-bit+unique P RGBA, 2-bit indices
// ============================================================================
fn quantize_5p(v: vec4<f32>, pbit: u32) -> vec4<u32> {
    let pf = f32(pbit);
    return vec4<u32>(
        u32(clamp(round((v.r * (63.0 / 255.0) - pf) * 0.5), 0.0, 31.0)),
        u32(clamp(round((v.g * (63.0 / 255.0) - pf) * 0.5), 0.0, 31.0)),
        u32(clamp(round((v.b * (63.0 / 255.0) - pf) * 0.5), 0.0, 31.0)),
        u32(clamp(round((v.a * (63.0 / 255.0) - pf) * 0.5), 0.0, 31.0))
    );
}

fn dequant_5p(q: vec4<u32>, pbit: u32) -> vec4<f32> {
    let r6 = (q.x << 1u) | pbit;
    let g6 = (q.y << 1u) | pbit;
    let b6 = (q.z << 1u) | pbit;
    let a6 = (q.w << 1u) | pbit;
    return vec4<f32>(
        f32((r6 << 2u) | (r6 >> 4u)),
        f32((g6 << 2u) | (g6 >> 4u)),
        f32((b6 << 2u) | (b6 >> 4u)),
        f32((a6 << 2u) | (a6 >> 4u))
    );
}

fn encode_mode7_part(part: u32) -> Bc7Block {
    let mask = PART2[part];
    let anc1 = ANCHOR2[part];

    var q0_s = array<vec4<u32>, 2>(vec4<u32>(0u), vec4<u32>(0u));
    var q1_s = array<vec4<u32>, 2>(vec4<u32>(0u), vec4<u32>(0u));
    var p0_s = array<u32, 2>(0u, 0u);
    var p1_s = array<u32, 2>(0u, 0u);
    var idxs: array<u32, 16>;
    var total_err = 0.0;

    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
        let eps = subset_endpoints_rgba(mask, s);
        let e0 = eps.a;
        let e1 = eps.b;

        var best_se = 1e30;
        var bq0 = vec4<u32>(0u); var bq1 = vec4<u32>(0u);
        var bp0: u32 = 0u; var bp1: u32 = 0u;
        var sub_idx: array<u32, 16>;

        for (var pc: u32 = 0u; pc < 4u; pc = pc + 1u) {
            let p0 = pc & 1u;
            let p1 = (pc >> 1u) & 1u;
            let q0 = quantize_5p(e0, p0);
            let q1 = quantize_5p(e1, p1);
            let d0 = dequant_5p(q0, p0);
            let d1 = dequant_5p(q1, p1);
            var pal: array<vec4<f32>, 4>;
            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                pal[k] = bc7_interp(d0, d1, W2[k]);
            }
            var se = 0.0;
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                if (((mask >> i) & 1u) == s) {
                    let p = g_blk[i];
                    var bk: u32 = 0u; var bd = 1e20;
                    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                        let d = p - pal[k];
                        let d2 = dot(d, d);
                        if (d2 < bd) { bd = d2; bk = k; }
                    }
                    se = se + bd;
                    sub_idx[i] = bk;
                }
            }
            if (se < best_se) {
                best_se = se;
                bq0 = q0; bq1 = q1; bp0 = p0; bp1 = p1;
                for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                    if (((mask >> i) & 1u) == s) {
                        idxs[i] = sub_idx[i];
                    }
                }
            }
        }

        let anc = select(0u, anc1, s == 1u);
        if (idxs[anc] >= 2u) {
            let tq = bq0; bq0 = bq1; bq1 = tq;
            let tp = bp0; bp0 = bp1; bp1 = tp;
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                if (((mask >> i) & 1u) == s) {
                    idxs[i] = 3u - idxs[i];
                }
            }
        }
        q0_s[s] = bq0; q1_s[s] = bq1;
        p0_s[s] = bp0; p1_s[s] = bp1;
        total_err = total_err + best_se;
    }

    bw_reset();
    bw_write(0x80u, 8u);
    bw_write(part, 6u);
    bw_write(q0_s[0].x, 5u); bw_write(q1_s[0].x, 5u);
    bw_write(q0_s[1].x, 5u); bw_write(q1_s[1].x, 5u);
    bw_write(q0_s[0].y, 5u); bw_write(q1_s[0].y, 5u);
    bw_write(q0_s[1].y, 5u); bw_write(q1_s[1].y, 5u);
    bw_write(q0_s[0].z, 5u); bw_write(q1_s[0].z, 5u);
    bw_write(q0_s[1].z, 5u); bw_write(q1_s[1].z, 5u);
    bw_write(q0_s[0].w, 5u); bw_write(q1_s[0].w, 5u);
    bw_write(q0_s[1].w, 5u); bw_write(q1_s[1].w, 5u);
    bw_write(p0_s[0], 1u); bw_write(p1_s[0], 1u);
    bw_write(p0_s[1], 1u); bw_write(p1_s[1], 1u);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let bits = select(2u, 1u, i == 0u || i == anc1);
        bw_write(idxs[i], bits);
    }
    return Bc7Block(g_bw0, g_bw1, g_bw2, g_bw3, total_err);
}

fn score_partition(mask: u32, use_alpha: bool) -> f32 {
    var s0 = vec4<f32>(0.0); var s1 = vec4<f32>(0.0);
    var c0 = 0.0; var c1 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        var p = g_blk[i];
        if (!use_alpha) { p.a = 0.0; }
        if (((mask >> i) & 1u) == 0u) {
            s0 = s0 + p; c0 = c0 + 1.0;
        } else {
            s1 = s1 + p; c1 = c1 + 1.0;
        }
    }
    let gain = dot(s0, s0) / max(c0, 1.0) + dot(s1, s1) / max(c1, 1.0);
    return -gain;
}

@compute @workgroup_size(8, 8, 1)
fn encode_bc7(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x;
    let by = gid.y + params.row_offset;
    if (bx >= params.blocks_x || by >= params.blocks_y) { return; }

    load_block(bx, by);

    var is_opaque = true;
    var a_min = 255.0;
    var a_max = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let a = g_blk[i].a;
        a_min = min(a_min, a);
        a_max = max(a_max, a);
        if (a < 254.5) { is_opaque = false; }
    }
    let has_alpha_var = (a_max - a_min) > 0.5;

    var best = encode_mode6();

    if (best.err > 12.0) {
        let rot_count = select(1u, 4u, params.quality > 0u);
        for (var rot: u32 = 0u; rot < rot_count; rot = rot + 1u) {
            if (rot == 0u && !has_alpha_var) { continue; }
            let m5 = encode_mode5_rot(rot);
            if (m5.err < best.err) {
                best = m5;
            }
        }

        let top_k = select(2u, select(6u, 14u, params.quality == 2u), params.quality > 0u);
        var best_parts: array<u32, 14>;
        var best_scores: array<f32, 14>;
        for (var k: u32 = 0u; k < 14u; k = k + 1u) {
            best_parts[k] = 0u;
            best_scores[k] = 1e30;
        }

        for (var p: u32 = 0u; p < 64u; p = p + 1u) {
            let sc = score_partition(PART2[p], !is_opaque);
            if (sc < best_scores[top_k - 1u]) {
                var pos = top_k - 1u;
                while (pos > 0u && sc < best_scores[pos - 1u]) {
                    best_scores[pos] = best_scores[pos - 1u];
                    best_parts[pos] = best_parts[pos - 1u];
                    pos = pos - 1u;
                }
                best_scores[pos] = sc;
                best_parts[pos] = p;
            }
        }

        for (var k: u32 = 0u; k < top_k; k = k + 1u) {
            let part = best_parts[k];
            if (is_opaque) {
                let m1 = encode_mode1_part(part);
                if (m1.err < best.err) {
                    best = m1;
                }
            } else {
                let m7 = encode_mode7_part(part);
                if (m7.err < best.err) {
                    best = m7;
                }
            }
        }
    }

    let out_idx = (by * params.blocks_x + bx) * 4u;
    out_bc7[out_idx]      = best.w0;
    out_bc7[out_idx + 1u] = best.w1;
    out_bc7[out_idx + 2u] = best.w2;
    out_bc7[out_idx + 3u] = best.w3;
}
