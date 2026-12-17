use crate::types::{EncodeConfig, HapCodec, SmartRenderCheck};
use anyhow::{anyhow, Result};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Parsed QuickTime HAP video track sample table for lossless Smart Rendering
/// (direct packet remux, Snappy re-chunking, or 4px-aligned tile crop with zero re-encoding!).
#[derive(Debug, Clone)]
pub struct HapMovTrack {
    pub codec: HapCodec,
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub sample_delta: u32,
    pub sample_offsets: Vec<u64>,
    pub sample_sizes: Vec<u32>,
}

impl HapMovTrack {
    pub fn frame_count(&self) -> usize {
        self.sample_offsets.len()
    }
}

/// Inspect a QuickTime `.mov` file and extract its HAP video track sample table if present.
pub fn parse_hap_mov(path: &Path) -> Result<Option<HapMovTrack>> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    let mut pos = 0u64;

    while pos + 8 <= file_len {
        let (atom_type, header_len, atom_size) = read_atom_header(&mut f, pos, file_len)?;
        if &atom_type == b"moov" {
            let body_len = (atom_size - header_len) as usize;
            let mut moov = vec![0u8; body_len];
            f.seek(SeekFrom::Start(pos + header_len))?;
            f.read_exact(&mut moov)?;
            return Ok(parse_moov_for_hap(&moov));
        }
        if atom_size == 0 {
            break;
        }
        pos += atom_size;
    }
    Ok(None)
}

/// Evaluate whether an EncodeConfig qualifies for lossless Smart Rendering on an existing HAP `.mov`.
pub fn check_smart_render(config: &EncodeConfig) -> SmartRenderCheck {
    if !config.smart_render {
        return SmartRenderCheck {
            eligible: false,
            mode: "full_encode".into(),
            reasons: vec!["Smart Rendering is disabled.".into()],
        };
    }

    let track = match parse_hap_mov(&config.input_path) {
        Ok(Some(t)) => t,
        _ => {
            return SmartRenderCheck {
                eligible: false,
                mode: "full_encode".into(),
                reasons: vec!["Source file is not a QuickTime HAP .mov container.".into()],
            };
        }
    };

    let mut reasons = Vec::new();
    if track.codec != config.codec {
        reasons.push(format!(
            "Target codec ({}) differs from source ({}).",
            config.codec.display_name(),
            track.codec.display_name()
        ));
    }
    if !config.transform.is_identity() {
        reasons.push("Rotation or flip requires pixel re-encoding.".into());
    }
    if config.scale.is_some() {
        reasons.push("Scaling requires pixel re-encoding.".into());
    }
    if config.alpha_conversion != crate::types::AlphaConversion::Preserve {
        reasons.push("Alpha conversion requires pixel re-encoding.".into());
    }

    let mut needs_tile_crop = false;
    for crop in &config.crops {
        if crop.x % 4 != 0 || crop.y % 4 != 0 || crop.width % 4 != 0 || crop.height % 4 != 0 {
            reasons.push(format!(
                "Crop '{}' ({}x{} at {},{}) is not aligned to 4px block boundaries.",
                crop.name, crop.width, crop.height, crop.x, crop.y
            ));
        } else if crop.x > 0 || crop.y > 0 || crop.width != track.width || crop.height != track.height {
            needs_tile_crop = true;
        }
    }

    if !reasons.is_empty() {
        return SmartRenderCheck {
            eligible: false,
            mode: "full_encode".into(),
            reasons,
        };
    }

    let mode = if needs_tile_crop {
        "tile_crop"
    } else {
        "rechunk"
    };

    SmartRenderCheck {
        eligible: true,
        mode: mode.into(),
        reasons: vec![format!(
            "Eligible for lossless {} on {} ({} frames).",
            mode,
            track.codec.display_name(),
            track.frame_count()
        )],
    }
}

fn read_atom_header(f: &mut File, pos: u64, file_len: u64) -> Result<([u8; 4], u64, u64)> {
    f.seek(SeekFrom::Start(pos))?;
    let mut hdr = [0u8; 8];
    f.read_exact(&mut hdr)?;
    let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
    let fourcc = [hdr[4], hdr[5], hdr[6], hdr[7]];
    if size32 == 1 {
        let mut ext = [0u8; 8];
        f.read_exact(&mut ext)?;
        let size64 = u64::from_be_bytes(ext);
        Ok((fourcc, 16, size64))
    } else if size32 == 0 {
        Ok((fourcc, 8, file_len - pos))
    } else {
        Ok((fourcc, 8, size32))
    }
}

fn iter_children<'a>(buf: &'a [u8]) -> Vec<([u8; 4], &'a [u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= buf.len() {
        let sz32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let fourcc = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        let (hdr, total) = if sz32 == 1 && pos + 16 <= buf.len() {
            let sz64 = u64::from_be_bytes([
                buf[pos + 8],
                buf[pos + 9],
                buf[pos + 10],
                buf[pos + 11],
                buf[pos + 12],
                buf[pos + 13],
                buf[pos + 14],
                buf[pos + 15],
            ]) as usize;
            (16, sz64)
        } else if sz32 == 0 {
            (8, buf.len() - pos)
        } else {
            (8, sz32)
        };
        if total < hdr || pos + total > buf.len() {
            break;
        }
        out.push((fourcc, &buf[pos + hdr..pos + total]));
        pos += total;
    }
    out
}

fn find_child<'a>(buf: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    iter_children(buf)
        .into_iter()
        .find(|(t, _)| t == tag)
        .map(|(_, data)| data)
}

fn parse_moov_for_hap(moov: &[u8]) -> Option<HapMovTrack> {
    for (tag, trak) in iter_children(moov) {
        if &tag != b"trak" {
            continue;
        }
        let mdia = find_child(trak, b"mdia")?;
        let mdhd = find_child(mdia, b"mdhd")?;
        let minf = find_child(mdia, b"minf")?;
        let stbl = find_child(minf, b"stbl")?;
        let stsd = find_child(stbl, b"stsd")?;

        if stsd.len() < 16 {
            continue;
        }
        // First sample entry inside stsd (after 4-byte version/flags + 4-byte count)
        let entries = iter_children(&stsd[8..]);
        let (fourcc, entry_body) = entries.first()?;
        let Some(codec) = HapCodec::from_fourcc(*fourcc) else {
            continue;
        };
        if entry_body.len() < 28 {
            continue;
        }
        let width = u16::from_be_bytes([entry_body[24], entry_body[25]]) as u32;
        let height = u16::from_be_bytes([entry_body[26], entry_body[27]]) as u32;

        // Parse timescale from mdhd
        let timescale = if mdhd.first().copied() == Some(1) && mdhd.len() >= 24 {
            u32::from_be_bytes([mdhd[20], mdhd[21], mdhd[22], mdhd[23]])
        } else if mdhd.len() >= 16 {
            u32::from_be_bytes([mdhd[12], mdhd[13], mdhd[14], mdhd[15]])
        } else {
            30
        };

        // Parse sample_delta from stts
        let sample_delta = find_child(stbl, b"stts")
            .filter(|b| b.len() >= 16)
            .map(|b| u32::from_be_bytes([b[12], b[13], b[14], b[15]]))
            .unwrap_or(1);

        // Parse sample sizes from stsz
        let stsz = find_child(stbl, b"stsz")?;
        if stsz.len() < 12 {
            continue;
        }
        let fixed_size = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]);
        let sample_count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
        let mut sample_sizes = Vec::with_capacity(sample_count);
        if fixed_size != 0 {
            sample_sizes.resize(sample_count, fixed_size);
        } else {
            for i in 0..sample_count {
                let off = 12 + i * 4;
                if off + 4 > stsz.len() {
                    break;
                }
                sample_sizes.push(u32::from_be_bytes([
                    stsz[off],
                    stsz[off + 1],
                    stsz[off + 2],
                    stsz[off + 3],
                ]));
            }
        }

        // Parse chunk offsets from co64 or stco
        let mut chunk_offsets: Vec<u64> = Vec::new();
        if let Some(co64) = find_child(stbl, b"co64") {
            if co64.len() >= 8 {
                let n = u32::from_be_bytes([co64[4], co64[5], co64[6], co64[7]]) as usize;
                for i in 0..n {
                    let off = 8 + i * 8;
                    if off + 8 <= co64.len() {
                        chunk_offsets.push(u64::from_be_bytes([
                            co64[off],
                            co64[off + 1],
                            co64[off + 2],
                            co64[off + 3],
                            co64[off + 4],
                            co64[off + 5],
                            co64[off + 6],
                            co64[off + 7],
                        ]));
                    }
                }
            }
        } else if let Some(stco) = find_child(stbl, b"stco") {
            if stco.len() >= 8 {
                let n = u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
                for i in 0..n {
                    let off = 8 + i * 4;
                    if off + 4 <= stco.len() {
                        chunk_offsets.push(u32::from_be_bytes([
                            stco[off],
                            stco[off + 1],
                            stco[off + 2],
                            stco[off + 3],
                        ]) as u64);
                    }
                }
            }
        }

        // Expand chunk_offsets + stsc -> per-sample byte offsets
        let stsc = find_child(stbl, b"stsc")?;
        let mut stsc_runs: Vec<(usize, usize)> = Vec::new();
        if stsc.len() >= 8 {
            let n = u32::from_be_bytes([stsc[4], stsc[5], stsc[6], stsc[7]]) as usize;
            for i in 0..n {
                let off = 8 + i * 12;
                if off + 12 <= stsc.len() {
                    let first_chunk = u32::from_be_bytes([
                        stsc[off],
                        stsc[off + 1],
                        stsc[off + 2],
                        stsc[off + 3],
                    ]) as usize;
                    let spc = u32::from_be_bytes([
                        stsc[off + 4],
                        stsc[off + 5],
                        stsc[off + 6],
                        stsc[off + 7],
                    ]) as usize;
                    stsc_runs.push((first_chunk, spc));
                }
            }
        }

        let mut sample_offsets = Vec::with_capacity(sample_sizes.len());
        let mut s_idx = 0usize;
        for (chunk_idx_0, &base_off) in chunk_offsets.iter().enumerate() {
            let chunk_num = chunk_idx_0 + 1;
            let spc = stsc_runs
                .iter()
                .rev()
                .find(|&&(fc, _)| chunk_num >= fc)
                .map(|&(_, spc)| spc)
                .unwrap_or(1);
            let mut cur_off = base_off;
            for _ in 0..spc {
                if s_idx >= sample_sizes.len() {
                    break;
                }
                sample_offsets.push(cur_off);
                cur_off += sample_sizes[s_idx] as u64;
                s_idx += 1;
            }
        }

        if sample_offsets.len() == sample_sizes.len() && !sample_offsets.is_empty() {
            return Some(HapMovTrack {
                codec,
                width,
                height,
                timescale,
                sample_delta,
                sample_offsets,
                sample_sizes,
            });
        }
    }
    None
}

/// Read raw HAP sample bytes for frame `index` directly from the source `.mov`.
pub fn read_hap_sample(file: &mut File, track: &HapMovTrack, index: usize) -> Result<Vec<u8>> {
    let off = *track
        .sample_offsets
        .get(index)
        .ok_or_else(|| anyhow!("Sample index {index} out of bounds"))?;
    let sz = track.sample_sizes[index] as usize;
    let mut buf = vec![0u8; sz];
    file.seek(SeekFrom::Start(off))?;
    file.read_exact(&mut buf)?;
    Ok(buf)
}
