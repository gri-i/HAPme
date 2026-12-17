use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use hap_core::{
    encode_video, export_snapshot_png, hap_format::pack_hap_frame, list_gpu_adapters, probe_media,
    ComputeBackend, EncodeConfig, FrameTransformSpec, GpuHapEngine, HapCodec, QualityPreset,
    RenderControl, IN_FLIGHT_SLOTS,
};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "hap-cli",
    version,
    about = "HAPme CLI — High-Speed GPU Vulkan/Metal HAP Encoder"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum CodecArg {
    Hap,
    HapAlpha,
    HapQ,
    HapQAlpha,
    HapAlphaOnly,
    HapR,
}

impl From<CodecArg> for HapCodec {
    fn from(c: CodecArg) -> Self {
        match c {
            CodecArg::Hap => HapCodec::Hap,
            CodecArg::HapAlpha => HapCodec::HapAlpha,
            CodecArg::HapQ => HapCodec::HapQ,
            CodecArg::HapQAlpha => HapCodec::HapQAlpha,
            CodecArg::HapAlphaOnly => HapCodec::HapAlphaOnly,
            CodecArg::HapR => HapCodec::HapR,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum QualityArg {
    Fast,
    Normal,
    Slow,
}

impl From<QualityArg> for QualityPreset {
    fn from(q: QualityArg) -> Self {
        match q {
            QualityArg::Fast => QualityPreset::Fast,
            QualityArg::Normal => QualityPreset::Normal,
            QualityArg::Slow => QualityPreset::Slow,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Encode a video or image sequence to HAP .mov
    Encode {
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(short, long, value_enum, default_value = "hap-q")]
        codec: CodecArg,
        #[arg(short, long, value_enum, default_value = "normal")]
        quality: QualityArg,
        #[arg(long, default_value_t = 8)]
        chunks: u32,
        #[arg(long, default_value_t = false)]
        no_snappy: bool,
        #[arg(long, default_value_t = false)]
        smart_render: bool,
        #[arg(long, default_value_t = false)]
        cpu: bool,
        #[arg(long, default_value_t = false)]
        no_audio: bool,
        #[arg(long)]
        in_frame: Option<u64>,
        #[arg(long)]
        out_frame: Option<u64>,
        #[arg(long, default_value_t = false)]
        json_progress: bool,
    },
    /// Probe media file streams and metadata as JSON
    Probe {
        #[arg(short, long)]
        input: PathBuf,
    },
    /// Export a single frame as a PNG snapshot
    Snapshot {
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(short, long, default_value_t = 0)]
        frame: u64,
    },
    /// Benchmark pure GPU + Snappy throughput across all 6 HAP codecs on this machine
    Benchmark {
        #[arg(long, default_value_t = 3840)]
        width: u32,
        #[arg(long, default_value_t = 2160)]
        height: u32,
        #[arg(long, default_value_t = 60)]
        frames: u32,
        #[arg(long, default_value_t = 8)]
        chunks: u32,
    },
    /// List detected Vulkan/Metal/DX12 GPU adapters
    Gpus,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Gpus => {
            let adapters = list_gpu_adapters();
            println!("{}", serde_json::to_string_pretty(&adapters)?);
        }
        Commands::Probe { input } => {
            let probe = probe_media(&input, (30, 1))?;
            println!("{}", serde_json::to_string_pretty(&probe)?);
        }
        Commands::Snapshot {
            input,
            output,
            frame,
        } => {
            let probe = probe_media(&input, (30, 1))?;
            export_snapshot_png(&input, &probe, frame, &output)?;
            println!(
                "{}",
                serde_json::json!({
                    "ok": true,
                    "output": output,
                    "frame": frame,
                    "width": probe.width,
                    "height": probe.height
                })
            );
        }
        Commands::Encode {
            input,
            output,
            codec,
            quality,
            chunks,
            no_snappy,
            smart_render,
            cpu,
            no_audio,
            in_frame,
            out_frame,
            json_progress,
        } => {
            let mut cfg = EncodeConfig::simple(input, output, codec.into());
            cfg.quality = quality.into();
            cfg.chunks = chunks.clamp(1, 64);
            cfg.snappy = !no_snappy;
            cfg.smart_render = smart_render;
            cfg.in_frame = in_frame;
            cfg.out_frame = out_frame;
            if no_audio {
                cfg.audio.enabled = false;
            }
            if cpu {
                cfg.backend = ComputeBackend::CpuFallback;
            }

            let gpu = if cpu {
                None
            } else {
                match GpuHapEngine::new() {
                    Ok(e) => Some(e),
                    Err(e) => {
                        eprintln!("Warning: GPU unavailable ({e}), using CPU fallback");
                        None
                    }
                }
            };

            let ctrl = RenderControl::new();
            let stats = encode_video(&cfg, gpu.as_ref(), ctrl, |prog| {
                if json_progress {
                    if let Ok(line) = serde_json::to_string(&prog) {
                        println!("{line}");
                    }
                } else {
                    eprint!(
                        "\r[{}] {:5.1}% | frame {}/{} | {:6.1} fps   ",
                        prog.step, prog.progress_pct, prog.frame, prog.total_frames, prog.process_fps
                    );
                }
            })?;

            if !json_progress {
                eprintln!();
            }
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        Commands::Benchmark {
            width,
            height,
            frames,
            chunks,
        } => {
            run_gpu_benchmark(width, height, frames, chunks)?;
        }
    }
    Ok(())
}

fn run_gpu_benchmark(width: u32, height: u32, frames: u32, chunks: u32) -> Result<()> {
    let gpu = GpuHapEngine::new()?;
    println!(
        "GPU Adapter: {} ({} / {})",
        gpu.adapter_info.name, gpu.adapter_info.backend, gpu.adapter_info.device_type
    );
    println!(
        "Resolution : {}x{} | Frames: {} | Chunks: {} | Pipeline: Triple-Buffered Async + Rayon Snappy",
        width, height, frames, chunks
    );
    println!("{}", "-".repeat(92));
    println!(
        "{:<16} {:<8} {:>10} {:>12} {:>12} {:>14}",
        "Codec", "Quality", "GPU+Snappy", "ms/frame", "Frame MB", "Throughput"
    );
    println!("{}", "-".repeat(92));

    // Synthesize rich non-trivial RGBA test frame (gradients + fine noise + varying alpha)
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for y in 0..height {
        for x in 0..width {
            let off = ((y * width + x) * 4) as usize;
            let r = ((x * 255 / width) ^ ((y >> 2) & 0x3F)) as u8;
            let g = ((y * 255 / height) ^ ((x >> 2) & 0x3F)) as u8;
            let b = (((x + y) * 127 / (width + height)) + ((x ^ y) & 0x1F)) as u8;
            let a = if (x / 64 + y / 64) % 2 == 0 {
                255
            } else {
                ((x * 255) / width) as u8
            };
            rgba[off] = r;
            rgba[off + 1] = g;
            rgba[off + 2] = b;
            rgba[off + 3] = a;
        }
    }

    let codecs = [
        HapCodec::Hap,
        HapCodec::HapAlpha,
        HapCodec::HapQ,
        HapCodec::HapQAlpha,
        HapCodec::HapAlphaOnly,
        HapCodec::HapR,
    ];
    let qualities = [QualityPreset::Fast, QualityPreset::Normal, QualityPreset::Slow];

    for codec in codecs {
        for quality in qualities {
            let mut session = gpu.create_session(
                FrameTransformSpec::identity_rgba(width, height),
                codec,
                quality,
            )?;

            // Warmup 3 frames
            for i in 0..3 {
                session.submit_slot(i % IN_FLIGHT_SLOTS, &rgba)?;
                let _ = session.collect_slot(i % IN_FLIGHT_SLOTS)?;
            }

            let t0 = Instant::now();
            let mut in_flight = VecDeque::new();
            let mut total_bytes = 0usize;

            for f in 0..frames {
                let slot = (f as usize) % IN_FLIGHT_SLOTS;
                session.submit_slot(slot, &rgba)?;
                in_flight.push_back(slot);
                if in_flight.len() >= IN_FLIGHT_SLOTS {
                    let done = in_flight.pop_front().unwrap();
                    let pkt_len = session.collect_slot_with(done, |p, s| {
                        pack_hap_frame(codec, p, s, true, chunks).len()
                    })?;
                    total_bytes += pkt_len;
                }
            }
            while let Some(done) = in_flight.pop_front() {
                let pkt_len = session.collect_slot_with(done, |p, s| {
                    pack_hap_frame(codec, p, s, true, chunks).len()
                })?;
                total_bytes += pkt_len;
            }

            let elapsed = t0.elapsed().as_secs_f64();
            if elapsed <= 0.0 {
                bail!("Invalid timer");
            }
            let fps = frames as f64 / elapsed;
            let ms_per_frame = (elapsed * 1000.0) / frames as f64;
            let avg_mb = (total_bytes as f64 / frames as f64) / (1024.0 * 1024.0);
            let mb_per_sec = (total_bytes as f64 / elapsed) / (1024.0 * 1024.0);

            println!(
                "{:<16} {:<8} {:>7.1} fps {:>9.2} ms {:>9.2} MB {:>10.1} MB/s",
                codec.display_name(),
                format!("{:?}", quality),
                fps,
                ms_per_frame,
                avg_mb,
                mb_per_sec
            );
        }
    }
    Ok(())
}
