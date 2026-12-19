use crate::types::{AudioBitDepth, HapCodec};
use anyhow::{Context, Result};
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Audio track specification for QuickTime PCM embedding.
#[derive(Debug, Clone)]
pub struct MovAudioTrackSpec {
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_depth: AudioBitDepth,
}

impl MovAudioTrackSpec {
    pub fn bytes_per_sample(&self) -> u16 {
        match self.bit_depth {
            AudioBitDepth::Pcm16 => 2,
            AudioBitDepth::Pcm24 => 3,
            AudioBitDepth::Float32 => 4,
        }
    }

    pub fn bytes_per_frame(&self) -> u32 {
        self.bytes_per_sample() as u32 * self.channels as u32
    }
}

/// Streaming QuickTime `.mov` writer compatible with Jokyo HAP Player, Resolume, TouchDesigner,
/// Disguise, Millumin, VLC, QuickTime Player, and FFmpeg.
///
/// Uses Apple's official `wide` + 32-bit `mdat` + `ver=0` (`mvhd`/`tkhd`/`mdhd`) + `stco` for
/// files < 4 GB, and seamlessly upgrades to 64-bit `mdat` + `co64` for files >= 4 GB!
pub struct QuickTimeMovWriter {
    final_path: PathBuf,
    part_path: PathBuf,
    writer: BufWriter<File>,
    mdat_header_pos: u64,
    current_pos: u64,

    codec: HapCodec,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,

    video_offsets: Vec<u64>,
    video_sizes: Vec<u32>,

    audio_spec: Option<MovAudioTrackSpec>,
    audio_chunk_offsets: Vec<u64>,
    audio_chunk_sample_counts: Vec<u32>,
    total_audio_samples: u64,

    metadata_comment: Option<String>,
}

impl QuickTimeMovWriter {
    pub fn create(
        output_path: &Path,
        codec: HapCodec,
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        audio_spec: Option<MovAudioTrackSpec>,
        metadata_comment: Option<String>,
    ) -> Result<Self> {
        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("Failed to create output dir {}", parent.display()))?;
            }
        }

        let mut part_os = output_path.as_os_str().to_os_string();
        part_os.push(".part");
        let part_path = PathBuf::from(part_os);

        let file = File::create(&part_path)
            .with_context(|| format!("Failed to create temp output {}", part_path.display()))?;
        let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);

        // 1. Write `ftyp` atom (20 bytes)
        let ftyp = build_atom(b"ftyp", |buf| {
            buf.extend_from_slice(b"qt  "); // major brand
            buf.extend_from_slice(&0x0000_0200u32.to_be_bytes()); // minor version
            buf.extend_from_slice(b"qt  "); // compatible brand
        });
        writer.write_all(&ftyp)?;
        let mdat_header_pos = ftyp.len() as u64;

        // 2. Reserve 16 bytes for Apple's official `wide` (8B) + 32-bit `mdat` (8B) header,
        //    which seamlessly becomes a 16-byte 64-bit `mdat` header if file exceeds 4 GB!
        writer.write_all(&8u32.to_be_bytes())?;
        writer.write_all(b"wide")?;
        writer.write_all(&0u32.to_be_bytes())?;
        writer.write_all(b"mdat")?;
        let mdat_data_start = mdat_header_pos + 16;

        Ok(Self {
            final_path: output_path.to_path_buf(),
            part_path,
            writer,
            mdat_header_pos,
            current_pos: mdat_data_start,
            codec,
            width,
            height,
            fps_num: fps_num.max(1),
            fps_den: fps_den.max(1),
            video_offsets: Vec::with_capacity(1024),
            video_sizes: Vec::with_capacity(1024),
            audio_spec,
            audio_chunk_offsets: Vec::new(),
            audio_chunk_sample_counts: Vec::new(),
            total_audio_samples: 0,
            metadata_comment,
        })
    }

    pub fn write_video_frame(&mut self, hap_frame_bytes: &[u8]) -> Result<()> {
        let offset = self.current_pos;
        self.writer.write_all(hap_frame_bytes)?;
        self.video_offsets.push(offset);
        self.video_sizes.push(hap_frame_bytes.len() as u32);
        self.current_pos += hap_frame_bytes.len() as u64;
        Ok(())
    }

    pub fn write_audio_pcm_chunk(&mut self, pcm_bytes: &[u8]) -> Result<()> {
        let Some(ref spec) = self.audio_spec else {
            return Ok(());
        };
        if pcm_bytes.is_empty() {
            return Ok(());
        }
        let bpf = spec.bytes_per_frame() as usize;
        let total_frames = pcm_bytes.len() / bpf;
        if total_frames == 0 {
            return Ok(());
        }
        // Split into <= 1-second chunks (e.g. 48,000 frames = 192 KB for 16-bit stereo)
        // so media servers never have to seek or buffer a multi-megabyte single PCM chunk.
        let max_chunk_frames = (spec.sample_rate as usize).max(1024);
        let mut frame_off = 0usize;
        while frame_off < total_frames {
            let chunk_frames = (total_frames - frame_off).min(max_chunk_frames);
            let byte_start = frame_off * bpf;
            let byte_len = chunk_frames * bpf;
            let offset = self.current_pos;
            self.writer.write_all(&pcm_bytes[byte_start..byte_start + byte_len])?;
            self.audio_chunk_offsets.push(offset);
            self.audio_chunk_sample_counts.push(chunk_frames as u32);
            self.total_audio_samples += chunk_frames as u64;
            self.current_pos += byte_len as u64;
            frame_off += chunk_frames;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        let mdat_end = self.current_pos;
        let mdat_payload_bytes = mdat_end - (self.mdat_header_pos + 16);
        let mdat_32_size = mdat_payload_bytes + 8;

        // Append `moov` atom at end of file
        let moov = self.build_moov();
        self.writer.write_all(&moov)?;
        let total_file_size = mdat_end + moov.len() as u64;

        // Flush buffer, seek back and patch either 32-bit `wide`+`mdat` (<4GB) or 64-bit `mdat` (>=4GB)
        self.writer.flush()?;
        let mut file = self.writer.into_inner()?;
        file.seek(SeekFrom::Start(self.mdat_header_pos))?;
        if mdat_32_size <= u32::MAX as u64 {
            file.write_all(&8u32.to_be_bytes())?;
            file.write_all(b"wide")?;
            file.write_all(&(mdat_32_size as u32).to_be_bytes())?;
            file.write_all(b"mdat")?;
        } else {
            let mdat_64_size = mdat_payload_bytes + 16;
            file.write_all(&1u32.to_be_bytes())?;
            file.write_all(b"mdat")?;
            file.write_all(&mdat_64_size.to_be_bytes())?;
        }
        file.flush()?;
        drop(file);

        if self.final_path.exists() {
            let _ = fs::remove_file(&self.final_path);
        }
        fs::rename(&self.part_path, &self.final_path).with_context(|| {
            format!(
                "Failed to rename {} to {}",
                self.part_path.display(),
                self.final_path.display()
            )
        })?;

        Ok(total_file_size)
    }

    pub fn abort(mut self) {
        let _ = self.writer.flush();
        drop(self.writer);
        let _ = fs::remove_file(&self.part_path);
    }

    fn build_moov(&self) -> Vec<u8> {
        let movie_timescale: u32 = self.fps_num;
        let video_duration: u64 = self.video_offsets.len() as u64 * self.fps_den as u64;
        let has_audio = self.audio_spec.is_some() && self.total_audio_samples > 0;
        let next_track_id: u32 = if has_audio { 3 } else { 2 };

        build_atom(b"moov", |buf| {
            // mvhd: use standard QuickTime ver=0 whenever duration fits in u32 (universal player compatibility!)
            let mvhd = build_atom(b"mvhd", |b| {
                if video_duration <= u32::MAX as u64 {
                    b.push(0); // version 0
                    b.extend_from_slice(&[0, 0, 0]);
                    b.extend_from_slice(&0u32.to_be_bytes()); // creation_time
                    b.extend_from_slice(&0u32.to_be_bytes()); // modification_time
                    b.extend_from_slice(&movie_timescale.to_be_bytes());
                    b.extend_from_slice(&(video_duration as u32).to_be_bytes());
                } else {
                    b.push(1); // version 1
                    b.extend_from_slice(&[0, 0, 0]);
                    b.extend_from_slice(&0u64.to_be_bytes());
                    b.extend_from_slice(&0u64.to_be_bytes());
                    b.extend_from_slice(&movie_timescale.to_be_bytes());
                    b.extend_from_slice(&video_duration.to_be_bytes());
                }
                b.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
                b.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
                b.extend_from_slice(&[0u8; 10]); // reserved
                write_unity_matrix(b);
                b.extend_from_slice(&[0u8; 24]); // pre_defined
                b.extend_from_slice(&next_track_id.to_be_bytes());
            });
            buf.extend_from_slice(&mvhd);

            buf.extend_from_slice(&self.build_video_trak(video_duration));

            if has_audio {
                buf.extend_from_slice(&self.build_audio_trak(movie_timescale));
            }

            if let Some(ref comment) = self.metadata_comment {
                let udta = build_atom(b"udta", |u| {
                    let cmt = build_atom(b"\xa9cmt", |c| {
                        let bytes = comment.as_bytes();
                        c.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
                        c.extend_from_slice(&0x55C4u16.to_be_bytes());
                        c.extend_from_slice(bytes);
                    });
                    u.extend_from_slice(&cmt);
                    let swr = build_atom(b"\xa9swr", |c| {
                        let s = b"HAPme";
                        c.extend_from_slice(&(s.len() as u16).to_be_bytes());
                        c.extend_from_slice(&0x55C4u16.to_be_bytes());
                        c.extend_from_slice(s);
                    });
                    u.extend_from_slice(&swr);
                });
                buf.extend_from_slice(&udta);
            }
        })
    }

    fn build_video_trak(&self, duration: u64) -> Vec<u8> {
        build_atom(b"trak", |buf| {
            // tkhd: standard QuickTime ver=0 (92 bytes) whenever duration <= u32::MAX!
            let tkhd = build_atom(b"tkhd", |b| {
                if duration <= u32::MAX as u64 {
                    b.push(0); // version 0
                    b.extend_from_slice(&[0, 0, 0x0F]); // enabled | in_movie | in_preview
                    b.extend_from_slice(&0u32.to_be_bytes()); // creation
                    b.extend_from_slice(&0u32.to_be_bytes()); // modification
                    b.extend_from_slice(&1u32.to_be_bytes()); // track_id = 1
                    b.extend_from_slice(&0u32.to_be_bytes()); // reserved
                    b.extend_from_slice(&(duration as u32).to_be_bytes());
                } else {
                    b.push(1);
                    b.extend_from_slice(&[0, 0, 0x0F]);
                    b.extend_from_slice(&0u64.to_be_bytes());
                    b.extend_from_slice(&0u64.to_be_bytes());
                    b.extend_from_slice(&1u32.to_be_bytes());
                    b.extend_from_slice(&0u32.to_be_bytes());
                    b.extend_from_slice(&duration.to_be_bytes());
                }
                b.extend_from_slice(&[0u8; 8]); // reserved
                b.extend_from_slice(&0i16.to_be_bytes()); // layer
                b.extend_from_slice(&0i16.to_be_bytes()); // alternate_group
                b.extend_from_slice(&0u16.to_be_bytes()); // volume (video = 0)
                b.extend_from_slice(&0u16.to_be_bytes()); // reserved
                write_unity_matrix(b);
                b.extend_from_slice(&((self.width) << 16).to_be_bytes());
                b.extend_from_slice(&((self.height) << 16).to_be_bytes());
            });
            buf.extend_from_slice(&tkhd);

            // edts -> elst (standard QuickTime single full-duration edit list)
            let edts = build_atom(b"edts", |e| {
                let elst = build_atom(b"elst", |b| {
                    if duration <= u32::MAX as u64 {
                        b.extend_from_slice(&0u32.to_be_bytes()); // ver 0
                        b.extend_from_slice(&1u32.to_be_bytes()); // entry count = 1
                        b.extend_from_slice(&(duration as u32).to_be_bytes());
                        b.extend_from_slice(&0i32.to_be_bytes()); // media_time = 0
                    } else {
                        b.push(1);
                        b.extend_from_slice(&[0, 0, 0]);
                        b.extend_from_slice(&1u32.to_be_bytes());
                        b.extend_from_slice(&duration.to_be_bytes());
                        b.extend_from_slice(&0i64.to_be_bytes());
                    }
                    b.extend_from_slice(&1i16.to_be_bytes()); // media_rate_integer = 1
                    b.extend_from_slice(&0i16.to_be_bytes()); // media_rate_fraction = 0
                });
                e.extend_from_slice(&elst);
            });
            buf.extend_from_slice(&edts);

            // mdia
            let mdia = build_atom(b"mdia", |m| {
                let mdhd = build_atom(b"mdhd", |b| {
                    if duration <= u32::MAX as u64 {
                        b.push(0); // version 0
                        b.extend_from_slice(&[0, 0, 0]);
                        b.extend_from_slice(&0u32.to_be_bytes());
                        b.extend_from_slice(&0u32.to_be_bytes());
                        b.extend_from_slice(&self.fps_num.to_be_bytes());
                        b.extend_from_slice(&(duration as u32).to_be_bytes());
                    } else {
                        b.push(1);
                        b.extend_from_slice(&[0, 0, 0]);
                        b.extend_from_slice(&0u64.to_be_bytes());
                        b.extend_from_slice(&0u64.to_be_bytes());
                        b.extend_from_slice(&self.fps_num.to_be_bytes());
                        b.extend_from_slice(&duration.to_be_bytes());
                    }
                    b.extend_from_slice(&0x55C4u16.to_be_bytes());
                    b.extend_from_slice(&0u16.to_be_bytes());
                });
                m.extend_from_slice(&mdhd);

                let hdlr = build_atom(b"hdlr", |b| {
                    b.extend_from_slice(&0u32.to_be_bytes());
                    b.extend_from_slice(b"mhlr");
                    b.extend_from_slice(b"vide");
                    b.extend_from_slice(&[0u8; 12]);
                    b.push(12);
                    b.extend_from_slice(b"VideoHandler");
                });
                m.extend_from_slice(&hdlr);

                let minf = build_atom(b"minf", |mf| {
                    let vmhd = build_atom(b"vmhd", |b| {
                        b.extend_from_slice(&1u32.to_be_bytes());
                        b.extend_from_slice(&[0u8; 8]);
                    });
                    mf.extend_from_slice(&vmhd);

                    // Data handler atom (`dhlr` / `alis`) expected by classic QuickTime readers
                    let dhlr = build_atom(b"hdlr", |b| {
                        b.extend_from_slice(&0u32.to_be_bytes());
                        b.extend_from_slice(b"dhlr");
                        b.extend_from_slice(b"url ");
                        b.extend_from_slice(&[0u8; 12]);
                        b.push(11);
                        b.extend_from_slice(b"DataHandler");
                    });
                    mf.extend_from_slice(&dhlr);

                    mf.extend_from_slice(&build_dinf());

                    let stbl = build_atom(b"stbl", |sb| {
                        let stsd = build_atom(b"stsd", |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                            let sample_entry = build_atom(&self.codec.fourcc(), |e| {
                                e.extend_from_slice(&[0u8; 6]);
                                e.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
                                e.extend_from_slice(&0u16.to_be_bytes()); // version
                                e.extend_from_slice(&0u16.to_be_bytes()); // revision
                                e.extend_from_slice(b"wlfh"); // vendor
                                e.extend_from_slice(&512u32.to_be_bytes()); // temporal_quality
                                e.extend_from_slice(&512u32.to_be_bytes()); // spatial_quality
                                e.extend_from_slice(&(self.width as u16).to_be_bytes());
                                e.extend_from_slice(&(self.height as u16).to_be_bytes());
                                e.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi
                                e.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi
                                e.extend_from_slice(&0u32.to_be_bytes()); // data_size
                                e.extend_from_slice(&1u16.to_be_bytes()); // frame_count
                                let mut cname = [0u8; 32];
                                let name_bytes = self.codec.display_name().as_bytes();
                                let n = name_bytes.len().min(31);
                                cname[0] = n as u8;
                                cname[1..1 + n].copy_from_slice(&name_bytes[..n]);
                                e.extend_from_slice(&cname);
                                let depth: u16 = if self.codec.has_alpha() { 32 } else { 24 };
                                e.extend_from_slice(&depth.to_be_bytes());
                                e.extend_from_slice(&(-1i16).to_be_bytes());
                            });
                            b.extend_from_slice(&sample_entry);
                        });
                        sb.extend_from_slice(&stsd);

                        let stts = build_atom(b"stts", |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                            b.extend_from_slice(&(self.video_offsets.len() as u32).to_be_bytes());
                            b.extend_from_slice(&self.fps_den.to_be_bytes());
                        });
                        sb.extend_from_slice(&stts);

                        let stsc = build_atom(b"stsc", |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                        });
                        sb.extend_from_slice(&stsc);

                        let stsz = build_atom(b"stsz", |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&(self.video_sizes.len() as u32).to_be_bytes());
                            for &sz in &self.video_sizes {
                                b.extend_from_slice(&sz.to_be_bytes());
                            }
                        });
                        sb.extend_from_slice(&stsz);

                        // Use standard 32-bit `stco` when all offsets < 4 GB, and `co64` >= 4 GB!
                        sb.extend_from_slice(&build_chunk_offset_atom(&self.video_offsets));
                    });
                    mf.extend_from_slice(&stbl);
                });
                m.extend_from_slice(&minf);
            });
            buf.extend_from_slice(&mdia);
        })
    }

    fn build_audio_trak(&self, movie_timescale: u32) -> Vec<u8> {
        let spec = self.audio_spec.as_ref().unwrap();
        let track_duration_movie = (self.total_audio_samples as u128 * movie_timescale as u128
            / spec.sample_rate as u128) as u64;

        build_atom(b"trak", |buf| {
            let tkhd = build_atom(b"tkhd", |b| {
                if track_duration_movie <= u32::MAX as u64 {
                    b.push(0);
                    b.extend_from_slice(&[0, 0, 0x0F]);
                    b.extend_from_slice(&0u32.to_be_bytes());
                    b.extend_from_slice(&0u32.to_be_bytes());
                    b.extend_from_slice(&2u32.to_be_bytes());
                    b.extend_from_slice(&0u32.to_be_bytes());
                    b.extend_from_slice(&(track_duration_movie as u32).to_be_bytes());
                } else {
                    b.push(1);
                    b.extend_from_slice(&[0, 0, 0x0F]);
                    b.extend_from_slice(&0u64.to_be_bytes());
                    b.extend_from_slice(&0u64.to_be_bytes());
                    b.extend_from_slice(&2u32.to_be_bytes());
                    b.extend_from_slice(&0u32.to_be_bytes());
                    b.extend_from_slice(&track_duration_movie.to_be_bytes());
                }
                b.extend_from_slice(&[0u8; 8]);
                b.extend_from_slice(&0i16.to_be_bytes());
                b.extend_from_slice(&0i16.to_be_bytes());
                b.extend_from_slice(&0x0100u16.to_be_bytes());
                b.extend_from_slice(&0u16.to_be_bytes());
                write_unity_matrix(b);
                b.extend_from_slice(&0u32.to_be_bytes());
                b.extend_from_slice(&0u32.to_be_bytes());
            });
            buf.extend_from_slice(&tkhd);

            // Standard QuickTime edit list (`edts`/`elst`) for audio track sync
            let edts = build_atom(b"edts", |eb| {
                let elst = build_atom(b"elst", |b| {
                    if track_duration_movie <= u32::MAX as u64 {
                        b.push(0);
                        b.extend_from_slice(&[0, 0, 0]);
                        b.extend_from_slice(&1u32.to_be_bytes());
                        b.extend_from_slice(&(track_duration_movie as u32).to_be_bytes());
                        b.extend_from_slice(&0i32.to_be_bytes());
                        b.extend_from_slice(&0x0001_0000u32.to_be_bytes());
                    } else {
                        b.push(1);
                        b.extend_from_slice(&[0, 0, 0]);
                        b.extend_from_slice(&1u32.to_be_bytes());
                        b.extend_from_slice(&track_duration_movie.to_be_bytes());
                        b.extend_from_slice(&0i64.to_be_bytes());
                        b.extend_from_slice(&0x0001_0000u32.to_be_bytes());
                    }
                });
                eb.extend_from_slice(&elst);
            });
            buf.extend_from_slice(&edts);

            let mdia = build_atom(b"mdia", |m| {
                let mdhd = build_atom(b"mdhd", |b| {
                    if self.total_audio_samples <= u32::MAX as u64 {
                        b.push(0);
                        b.extend_from_slice(&[0, 0, 0]);
                        b.extend_from_slice(&0u32.to_be_bytes());
                        b.extend_from_slice(&0u32.to_be_bytes());
                        b.extend_from_slice(&spec.sample_rate.to_be_bytes());
                        b.extend_from_slice(&(self.total_audio_samples as u32).to_be_bytes());
                    } else {
                        b.push(1);
                        b.extend_from_slice(&[0, 0, 0]);
                        b.extend_from_slice(&0u64.to_be_bytes());
                        b.extend_from_slice(&0u64.to_be_bytes());
                        b.extend_from_slice(&spec.sample_rate.to_be_bytes());
                        b.extend_from_slice(&self.total_audio_samples.to_be_bytes());
                    }
                    b.extend_from_slice(&0x55C4u16.to_be_bytes());
                    b.extend_from_slice(&0u16.to_be_bytes());
                });
                m.extend_from_slice(&mdhd);

                let hdlr = build_atom(b"hdlr", |b| {
                    b.extend_from_slice(&0u32.to_be_bytes());
                    b.extend_from_slice(b"mhlr");
                    b.extend_from_slice(b"soun");
                    b.extend_from_slice(&[0u8; 12]);
                    b.push(12);
                    b.extend_from_slice(b"SoundHandler");
                });
                m.extend_from_slice(&hdlr);

                let minf = build_atom(b"minf", |mf| {
                    let smhd = build_atom(b"smhd", |b| {
                        b.extend_from_slice(&0u32.to_be_bytes());
                        b.extend_from_slice(&0u32.to_be_bytes());
                    });
                    mf.extend_from_slice(&smhd);
                    mf.extend_from_slice(&build_dinf());

                    let stbl = build_atom(b"stbl", |sb| {
                        let stsd = build_atom(b"stsd", |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                            // Use classic QuickTime `sowt` (Sound Sample Description v0) for 16-bit LE PCM
                            // when sample_rate fits in 16.16 fixed-point (<= 65535 Hz) and channels <= 2 —
                            // 100% compatible with QuickTime, TouchDesigner, Resolume, Jokyo HAP Player, Premiere & FFmpeg!
                            let entry = if spec.bit_depth == AudioBitDepth::Pcm16
                                && spec.sample_rate <= 65535
                                && spec.channels <= 2
                            {
                                build_atom(b"sowt", |e| {
                                    e.extend_from_slice(&[0u8; 6]);
                                    e.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
                                    e.extend_from_slice(&0u16.to_be_bytes()); // version = 0
                                    e.extend_from_slice(&0u16.to_be_bytes()); // revision_level
                                    e.extend_from_slice(&0u32.to_be_bytes()); // vendor
                                    e.extend_from_slice(&spec.channels.to_be_bytes());
                                    e.extend_from_slice(&16u16.to_be_bytes()); // sample_size = 16 bits
                                    e.extend_from_slice(&0i16.to_be_bytes()); // compression_id
                                    e.extend_from_slice(&0u16.to_be_bytes()); // packet_size
                                    e.extend_from_slice(&(spec.sample_rate << 16).to_be_bytes()); // 16.16 fixed-point
                                    // Standard Apple `chan` atom so players see exact Mono / Stereo channel layout
                                    let layout_tag: u32 = if spec.channels == 1 {
                                        0x0064_0001 // kAudioChannelLayoutTag_Mono
                                    } else {
                                        0x0065_0002 // kAudioChannelLayoutTag_Stereo
                                    };
                                    let chan = build_atom(b"chan", |cb| {
                                        cb.extend_from_slice(&0u32.to_be_bytes()); // version + flags
                                        cb.extend_from_slice(&layout_tag.to_be_bytes());
                                        cb.extend_from_slice(&0u32.to_be_bytes()); // channel_bitmap
                                        cb.extend_from_slice(&0u32.to_be_bytes()); // num_descriptions
                                    });
                                    e.extend_from_slice(&chan);
                                })
                            } else {
                                build_atom(b"lpcm", |e| {
                                    e.extend_from_slice(&[0u8; 6]);
                                    e.extend_from_slice(&1u16.to_be_bytes());
                                    e.extend_from_slice(&2u16.to_be_bytes());
                                    e.extend_from_slice(&0u16.to_be_bytes());
                                    e.extend_from_slice(&0u32.to_be_bytes());
                                    e.extend_from_slice(&3u16.to_be_bytes());
                                    e.extend_from_slice(&16u16.to_be_bytes());
                                    e.extend_from_slice(&(-2i16).to_be_bytes());
                                    e.extend_from_slice(&0u16.to_be_bytes());
                                    e.extend_from_slice(&0x0001_0000u32.to_be_bytes());
                                    e.extend_from_slice(&72u32.to_be_bytes());
                                    e.extend_from_slice(&(spec.sample_rate as f64).to_be_bytes());
                                    e.extend_from_slice(&(spec.channels as u32).to_be_bytes());
                                    e.extend_from_slice(&0x7F00_0000u32.to_be_bytes());
                                    let bits = (spec.bytes_per_sample() * 8) as u32;
                                    e.extend_from_slice(&bits.to_be_bytes());
                                    let flags: u32 = match spec.bit_depth {
                                        AudioBitDepth::Float32 => 0x09,
                                        AudioBitDepth::Pcm16 | AudioBitDepth::Pcm24 => 0x0C,
                                    };
                                    e.extend_from_slice(&flags.to_be_bytes());
                                    e.extend_from_slice(&spec.bytes_per_frame().to_be_bytes());
                                    e.extend_from_slice(&1u32.to_be_bytes());
                                })
                            };
                            b.extend_from_slice(&entry);
                        });
                        sb.extend_from_slice(&stsd);

                        let stts = build_atom(b"stts", |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                            b.extend_from_slice(&(self.total_audio_samples as u32).to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                        });
                        sb.extend_from_slice(&stts);

                        let mut stsc_entries: Vec<(u32, u32)> = Vec::new();
                        for (idx, &cnt) in self.audio_chunk_sample_counts.iter().enumerate() {
                            if stsc_entries.last().map(|&(_, c)| c) != Some(cnt) {
                                stsc_entries.push((idx as u32 + 1, cnt));
                            }
                        }
                        let stsc = build_atom(b"stsc", |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&(stsc_entries.len() as u32).to_be_bytes());
                            for (first_chunk, spc) in stsc_entries {
                                b.extend_from_slice(&first_chunk.to_be_bytes());
                                b.extend_from_slice(&spc.to_be_bytes());
                                b.extend_from_slice(&1u32.to_be_bytes());
                            }
                        });
                        sb.extend_from_slice(&stsc);

                        let stsz = build_atom(b"stsz", |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&spec.bytes_per_frame().to_be_bytes());
                            b.extend_from_slice(&(self.total_audio_samples as u32).to_be_bytes());
                        });
                        sb.extend_from_slice(&stsz);

                        sb.extend_from_slice(&build_chunk_offset_atom(&self.audio_chunk_offsets));
                    });
                    mf.extend_from_slice(&stbl);
                });
                m.extend_from_slice(&minf);
            });
            buf.extend_from_slice(&mdia);
        })
    }
}

fn build_chunk_offset_atom(offsets: &[u64]) -> Vec<u8> {
    let needs_64 = offsets.iter().any(|&o| o > u32::MAX as u64);
    if !needs_64 {
        build_atom(b"stco", |b| {
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&(offsets.len() as u32).to_be_bytes());
            for &off in offsets {
                b.extend_from_slice(&(off as u32).to_be_bytes());
            }
        })
    } else {
        build_atom(b"co64", |b| {
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&(offsets.len() as u32).to_be_bytes());
            for &off in offsets {
                b.extend_from_slice(&off.to_be_bytes());
            }
        })
    }
}

/// Write a standard RIFF WAVE file from raw interleaved PCM bytes (supports 16/24-bit PCM & 32-bit float).
pub fn write_wav_file(path: &Path, pcm_bytes: &[u8], spec: &MovAudioTrackSpec) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut f = BufWriter::new(File::create(path)?);
    let audio_format: u16 = match spec.bit_depth {
        AudioBitDepth::Float32 => 3,
        _ => 1,
    };
    let bits_per_sample = spec.bytes_per_sample() * 8;
    let block_align = spec.bytes_per_frame() as u16;
    let byte_rate = spec.sample_rate * spec.bytes_per_frame();
    let data_size = pcm_bytes.len() as u32;
    let riff_size = 36u32.saturating_add(data_size);

    f.write_all(b"RIFF")?;
    f.write_all(&riff_size.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&audio_format.to_le_bytes())?;
    f.write_all(&spec.channels.to_le_bytes())?;
    f.write_all(&spec.sample_rate.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&block_align.to_le_bytes())?;
    f.write_all(&bits_per_sample.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_size.to_le_bytes())?;
    f.write_all(pcm_bytes)?;
    f.flush()?;
    Ok(())
}

/// Split interleaved PCM bytes into multi-mono WAV files (`_ch01.wav`, `_ch02.wav`, ...).
pub fn write_multi_mono_wav_files(
    base_path: &Path,
    pcm_bytes: &[u8],
    spec: &MovAudioTrackSpec,
) -> Result<Vec<PathBuf>> {
    let bps = spec.bytes_per_sample() as usize;
    let chs = spec.channels as usize;
    let bpf = bps * chs;
    let frames = pcm_bytes.len() / bpf;
    let mono_spec = MovAudioTrackSpec {
        sample_rate: spec.sample_rate,
        channels: 1,
        bit_depth: spec.bit_depth,
    };

    let stem = base_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("audio");
    let parent = base_path.parent().unwrap_or_else(|| Path::new("."));

    let mut outputs = Vec::with_capacity(chs);
    for ch in 0..chs {
        let mut mono_buf = Vec::with_capacity(frames * bps);
        for f_idx in 0..frames {
            let start = f_idx * bpf + ch * bps;
            mono_buf.extend_from_slice(&pcm_bytes[start..start + bps]);
        }
        let out_path = parent.join(format!("{}_ch{:02}.wav", stem, ch + 1));
        write_wav_file(&out_path, &mono_buf, &mono_spec)?;
        outputs.push(out_path);
    }
    Ok(outputs)
}

fn build_atom<F: FnOnce(&mut Vec<u8>)>(fourcc: &[u8; 4], fill: F) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(fourcc);
    fill(&mut buf);
    let len = buf.len() as u32;
    buf[0..4].copy_from_slice(&len.to_be_bytes());
    buf
}

fn build_dinf() -> Vec<u8> {
    build_atom(b"dinf", |d| {
        let dref = build_atom(b"dref", |r| {
            r.extend_from_slice(&0u32.to_be_bytes());
            r.extend_from_slice(&1u32.to_be_bytes());
            let url = build_atom(b"url ", |u| {
                u.extend_from_slice(&1u32.to_be_bytes()); // self-contained
            });
            r.extend_from_slice(&url);
        });
        d.extend_from_slice(&dref);
    })
}

fn write_unity_matrix(b: &mut Vec<u8>) {
    let vals: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];
    for v in vals {
        b.extend_from_slice(&v.to_be_bytes());
    }
}
