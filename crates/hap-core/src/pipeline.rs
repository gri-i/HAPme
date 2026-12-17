use crate::cpu_fallback::encode_frame_cpu;
use crate::gpu::{FrameTransformSpec, GpuHapEngine, InputPixelFormat, IN_FLIGHT_SLOTS};
use crate::hap_format::{crop_blocks_4px, pack_hap_frame, unpack_hap_frame, unpack_texture_section};
use crate::media_io::{
    detect_image_sequence, extract_processed_audio_pcm, pick_optimal_decode_format, probe_media,
    FfmpegFrameReader,
};
use crate::mov_demuxer::{check_smart_render, parse_hap_mov, read_hap_sample, HapMovTrack};
use crate::mov_muxer::{write_multi_mono_wav_files, write_wav_file, QuickTimeMovWriter};
#[cfg(windows)]
use crate::nvdec::{match_nvdec_stream, NvdecCodecSpec};
use crate::types::{
    align_to_4, ComputeBackend, CropRegion, EncodeConfig, EncodeStats, HapCodec, MediaProbe,
    ProgressUpdate, Rotation, ScaleFilter,
};
use anyhow::{anyhow, bail, Context, Result};
use crossbeam_channel::bounded;
use rayon::prelude::*;
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

/// Cooperative cancel & pause controls shared between GUI/CLI and the active render job.
#[derive(Debug, Default)]
pub struct RenderControl {
    pub cancelled: AtomicBool,
    pub paused: AtomicBool,
}

impl RenderControl {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub fn wait_if_paused(&self) -> bool {
        while self.paused.load(Ordering::Relaxed) {
            if self.is_cancelled() {
                return true;
            }
            thread::sleep(Duration::from_millis(50));
        }
        self.is_cancelled()
    }
}

/// Main entry point: encodes a video or image sequence to HAP `.mov` (with optional Multicrop,
/// Smart Rendering, audio embed/WAV, and live progress telemetry).
pub fn encode_video<F>(
    config: &EncodeConfig,
    gpu_engine: Option<&GpuHapEngine>,
    control: Arc<RenderControl>,
    mut on_progress: F,
) -> Result<EncodeStats>
where
    F: FnMut(ProgressUpdate),
{
    let start_time = Instant::now();
    let default_seq_fps = config.override_fps.unwrap_or((30, 1));
    let probe = probe_media(&config.input_path, default_seq_fps)?;

    // Check Smart Rendering fast path (lossless HAP remux / re-chunk / 4px-aligned tile crop!)
    if config.smart_render {
        let sr = check_smart_render(config);
        if sr.eligible {
            return run_smart_render(config, &probe, control, on_progress, start_time);
        }
    }

    // Determine effective frame range (IN/OUT + optional demo max_frames_limit)
    let in_frame = config.in_frame.unwrap_or(0);
    let out_frame = config
        .out_frame
        .unwrap_or(probe.frame_count)
        .min(probe.frame_count.max(1));
    let mut target_frames = out_frame.saturating_sub(in_frame).max(1);
    if let Some(cap) = config.max_frames_limit {
        target_frames = target_frames.min(cap);
    }

    let (fps_num, fps_den) = config
        .override_fps
        .unwrap_or((probe.fps_num, probe.fps_den));

    // Resolve post-transform source dimensions
    let (trans_w, trans_h) = match config.transform.rotation {
        Rotation::Deg90 | Rotation::Deg270 => (probe.height, probe.width),
        Rotation::Deg0 | Rotation::Deg180 => (probe.width, probe.height),
    };

    // Build list of output targets (1 for normal encode, N for Multicrop!)
    let targets: Vec<CropRegion> = if config.crops.is_empty() {
        vec![CropRegion {
            name: "Full".into(),
            x: 0,
            y: 0,
            width: trans_w,
            height: trans_h,
            output_path: Some(config.output_path.clone()),
        }]
    } else {
        config
            .crops
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut cloned = c.clone();
                if cloned.output_path.is_none() {
                    if config.crops.len() == 1 {
                        cloned.output_path = Some(config.output_path.clone());
                    } else {
                        let stem = config
                            .output_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("output");
                        let parent = config
                            .output_path
                            .parent()
                            .unwrap_or_else(|| std::path::Path::new("."));
                        let suffix = if c.name.is_empty() {
                            format!("crop{:02}", i + 1)
                        } else {
                            c.name.clone()
                        };
                        cloned.output_path = Some(parent.join(format!("{stem}_{suffix}.mov")));
                    }
                }
                cloned
            })
            .collect()
    };

    // Extract audio concurrently (or upfront if small) so it is ready to embed/write
    let processed_audio = if config.audio.enabled
        && (config.audio.embed_in_mov
            || config.audio.write_wav
            || config.audio.write_multi_mono_wav)
    {
        extract_processed_audio_pcm(
            &config.input_path,
            &probe,
            &config.audio,
            config.in_frame,
            Some(in_frame + target_frames),
        )?
    } else {
        None
    };

    // Choose optimal decode pixel format:
    // 1. On Windows + NVIDIA Vulkan + H.264/HEVC -> ZERO-COPY NVDEC -> CUDA -> Vulkan VRAM!
    // 2. Otherwise -> NV12 / YUV422P (2x-2.67x smaller than RGBA) -> GPU preprocess shader!
    let use_gpu = config.backend == ComputeBackend::AutoGpu && gpu_engine.is_some();

    #[cfg(windows)]
    let nvdec_spec: Option<NvdecCodecSpec> = if let (true, Some(eng)) = (use_gpu, gpu_engine) {
        if eng.has_nvdec_zero_copy() {
            match_nvdec_stream(&probe, config.codec.has_alpha())
        } else {
            None
        }
    } else {
        None
    };
    #[cfg(not(windows))]
    let nvdec_spec: Option<()> = None;

    // Direct In-Process GPU HAP Decode: when source is already a HAP .mov (Hap1/Hap5/HapY)
    // and we're re-encoding on GPU (codec conversion, scale, crop, or Smart Render off),
    // skip FFmpeg & raw RGBA pipes completely! Decompress Snappy in parallel across all CPU cores
    // and upload compact BC1/BC3/YCoCg blocks directly to GPU VRAM (4x-8x less PCIe traffic!).
    let direct_hap_track: Option<(HapMovTrack, InputPixelFormat)> =
        if use_gpu && nvdec_spec.is_none() && probe.video_codec == "hap" {
            parse_hap_mov(&config.input_path)
                .ok()
                .flatten()
                .and_then(|tr| {
                    let fmt = match tr.codec {
                        HapCodec::Hap => Some(InputPixelFormat::Bc1),
                        HapCodec::HapAlpha => Some(InputPixelFormat::Bc3),
                        HapCodec::HapQ => Some(InputPixelFormat::YcocgDxt5),
                        _ => None,
                    }?;
                    if tr.width == probe.width && tr.height == probe.height {
                        Some((tr, fmt))
                    } else {
                        None
                    }
                })
        } else {
            None
        };

    let (decode_fmt, ffmpeg_pix_fmt) = if let Some(nv) = nvdec_spec {
        #[cfg(windows)]
        {
            (nv.input_pixel_format, "nv12")
        }
        #[cfg(not(windows))]
        {
            let _ = nv;
            (InputPixelFormat::Nv12, "nv12")
        }
    } else if let Some((_, hap_fmt)) = &direct_hap_track {
        (*hap_fmt, "rgba")
    } else if probe.is_image_sequence {
        (InputPixelFormat::Rgba8, "rgba")
    } else if use_gpu {
        pick_optimal_decode_format(&probe, config.codec.has_alpha())
    } else {
        (InputPixelFormat::Rgba8, "rgba")
    };

    let color_matrix = config.color_matrix.unwrap_or(probe.color_matrix);
    let color_range = config.color_range.unwrap_or(probe.color_range);

    // Prepare per-target transform specs and QuickTime MOV writers
    let mut specs: Vec<FrameTransformSpec> = Vec::with_capacity(targets.len());
    let mut writers: Vec<QuickTimeMovWriter> = Vec::with_capacity(targets.len());
    let mut output_paths: Vec<PathBuf> = Vec::with_capacity(targets.len());

    for t in &targets {
        let (mut out_w, mut out_h, filter) = if let Some(sc) = config.scale {
            (sc.width, sc.height, sc.filter)
        } else {
            (t.width, t.height, ScaleFilter::Bicubic)
        };
        if config.stretch_to_mult_4 {
            out_w = align_to_4(out_w);
            out_h = align_to_4(out_h);
        }
        let spec = FrameTransformSpec {
            src_w: probe.width,
            src_h: probe.height,
            src_format: decode_fmt,
            color_matrix,
            color_range,
            alpha_conversion: config.alpha_conversion,
            transform: config.transform,
            crop_x: t.x,
            crop_y: t.y,
            crop_w: t.width,
            crop_h: t.height,
            out_w,
            out_h,
            scale_filter: filter,
        };
        let out_path = t
            .output_path
            .clone()
            .unwrap_or_else(|| config.output_path.clone());
        let mov_audio_spec = if config.audio.embed_in_mov {
            processed_audio.as_ref().map(|(_, s)| s.clone())
        } else {
            None
        };
        let meta = format!(
            "HAPme | {} {:?} | {}x{} | {} chunks | crop=({},{},{},{})",
            config.codec.display_name(),
            config.quality,
            out_w,
            out_h,
            config.chunks,
            t.x,
            t.y,
            t.width,
            t.height
        );
        let writer = QuickTimeMovWriter::create(
            &out_path,
            config.codec,
            out_w,
            out_h,
            fps_num,
            fps_den,
            mov_audio_spec,
            Some(meta),
        )?;
        specs.push(spec);
        writers.push(writer);
        output_paths.push(out_path);
    }

    let primary_out_w = specs[0].out_w;
    let primary_out_h = specs[0].out_h;

    let adapter_name = if let (true, Some(eng)) = (use_gpu, gpu_engine) {
        if nvdec_spec.is_some() {
            format!(
                "{} ({} + NVDEC Zero-Copy)",
                eng.adapter_info.name, eng.adapter_info.backend
            )
        } else if direct_hap_track.is_some() {
            format!(
                "{} ({} + Direct GPU HAP Decode)",
                eng.adapter_info.name, eng.adapter_info.backend
            )
        } else {
            format!("{} ({})", eng.adapter_info.name, eng.adapter_info.backend)
        }
    } else {
        "CPU Fallback (Rayon)".into()
    };

    // Bounded channels for the decoupled multi-stage pipeline + zero-alloc buffer recycle pools
    let frame_bytes = decode_fmt.frame_bytes(probe.width, probe.height);
    let pool_size = if direct_hap_track.is_some() { 10usize } else { 6usize };
    let (recycle_tx, recycle_rx) = bounded::<Vec<u8>>(pool_size);
    for _ in 0..pool_size {
        let _ = recycle_tx.send(vec![0u8; frame_bytes]);
    }
    let (decoded_tx, decoded_rx) = bounded::<(u64, Vec<u8>)>(pool_size.saturating_sub(2).max(4));

    let snappy_workers = std::thread::available_parallelism()
        .map(|n| (n.get() / 4).clamp(2, 6))
        .unwrap_or(4);
    let raw_pool_depth = snappy_workers + 4;

    let codec = config.codec;
    let quality = config.quality;
    let snappy = config.snappy;
    let chunks = config.chunks;

    let mut frames_encoded = 0u64;
    let mut pipeline_err: Option<anyhow::Error> = None;

    // =========================================================================
    // FAST PATH: DIRECT ZERO-COPY NVDEC -> CUDA -> VULKAN VRAM -> GPU HAP
    //            -> MULTI-FRAME PARALLEL CPU SNAPPY POOL -> 8 MB MOV WRITER!
    // =========================================================================
    #[cfg(windows)]
    if let (Some(nv_spec), Some(eng)) = (nvdec_spec, gpu_engine) {
        if let Some(nvdec_rt) = eng.nvdec_runtime() {
            type RawTargets = Vec<(Vec<u8>, Option<Vec<u8>>)>;
            let (raw_tx, raw_rx) = bounded::<(u64, RawTargets)>(raw_pool_depth);
            let (raw_recycle_tx, raw_recycle_rx) = bounded::<RawTargets>(raw_pool_depth);
            let (packed_tx, packed_rx) = bounded::<(u64, Vec<Vec<u8>>)>(raw_pool_depth * 2);

            let specs_ref = &specs;
            let ctrl_nv = Arc::clone(&control);
            let input_path = config.input_path.clone();

            thread::scope(|s| {
                // Spawn multi-frame parallel CPU Snappy worker pool (saturates all CPU cores
                // without ever stalling the NVDEC / GPU submission loop!)
                for _ in 0..snappy_workers {
                    let rx = raw_rx.clone();
                    let rec_tx = raw_recycle_tx.clone();
                    let tx = packed_tx.clone();
                    let ctrl_w = Arc::clone(&control);
                    s.spawn(move || {
                        while let Ok((seq_idx, raw_list)) = rx.recv() {
                            if ctrl_w.is_cancelled() {
                                break;
                            }
                            let mut packed_list = Vec::with_capacity(raw_list.len());
                            for (p, sec) in &raw_list {
                                packed_list.push(pack_hap_frame(
                                    codec,
                                    p,
                                    sec.as_deref(),
                                    snappy,
                                    chunks,
                                ));
                            }
                            let _ = rec_tx.send(raw_list);
                            if tx.send((seq_idx, packed_list)).is_err() {
                                break;
                            }
                        }
                    });
                }
                drop(raw_rx);
                drop(packed_tx);

                let nv_handle = s.spawn(move || -> Result<()> {
                    let mut sessions = Vec::with_capacity(specs_ref.len());
                    for sp in specs_ref {
                        sessions.push(eng.create_nvdec_session(sp.clone(), codec, quality)?);
                    }
                    // Pre-allocate reusable raw BCn readback buffers
                    for _ in 0..raw_pool_depth {
                        let mut item = Vec::with_capacity(sessions.len());
                        for sess in &sessions {
                            let sec = if sess.secondary_bytes() > 0 {
                                Some(vec![0u8; sess.secondary_bytes()])
                            } else {
                                None
                            };
                            item.push((vec![0u8; sess.primary_bytes()], sec));
                        }
                        let _ = raw_recycle_tx.send(item);
                    }

                    let mut in_flight: VecDeque<(u64, usize)> =
                        VecDeque::with_capacity(IN_FLIGHT_SLOTS);
                    let mut next_slot = 0usize;
                    let mut seq_counter = 0u64;

                    nvdec_rt.decode_stream_vram(
                        &input_path,
                        nv_spec,
                        probe.width,
                        probe.height,
                        in_frame,
                        target_frames,
                        |_f_idx, copy_to_cuda_ptr| {
                            if ctrl_nv.wait_if_paused() {
                                return Ok(false);
                            }
                            let slot = next_slot % IN_FLIGHT_SLOTS;
                            next_slot += 1;
                            let seq_idx = seq_counter;
                            seq_counter += 1;

                            // VRAM -> VRAM copy into each session's shared Vulkan VkBuffer (~0.04 ms @ 500 GB/s!)
                            for sess in &mut sessions {
                                let dst_ptr = sess
                                    .slot_cuda_ptr(slot)
                                    .ok_or_else(|| anyhow!("Missing shared CUDA pointer for NVDEC slot"))?;
                                copy_to_cuda_ptr(dst_ptr)?;
                                sess.submit_slot_vram_ready(slot)?;
                            }
                            in_flight.push_back((seq_idx, slot));

                            if in_flight.len() >= IN_FLIGHT_SLOTS {
                                let (done_seq, done_slot) = in_flight.pop_front().unwrap();
                                let mut raw_list = match raw_recycle_rx.recv() {
                                    Ok(b) => b,
                                    Err(_) => return Ok(false),
                                };
                                for (sess, (p_buf, s_buf)) in
                                    sessions.iter_mut().zip(raw_list.iter_mut())
                                {
                                    sess.collect_slot_into(done_slot, p_buf, s_buf.as_mut())?;
                                }
                                if raw_tx.send((done_seq, raw_list)).is_err() {
                                    return Ok(false);
                                }
                            }
                            Ok(true)
                        },
                    )?;

                    // Drain remaining in-flight GPU slots in order
                    while let Some((done_seq, done_slot)) = in_flight.pop_front() {
                        let mut raw_list = match raw_recycle_rx.recv() {
                            Ok(b) => b,
                            Err(_) => break,
                        };
                        for (sess, (p_buf, s_buf)) in
                            sessions.iter_mut().zip(raw_list.iter_mut())
                        {
                            sess.collect_slot_into(done_slot, p_buf, s_buf.as_mut())?;
                        }
                        if raw_tx.send((done_seq, raw_list)).is_err() {
                            break;
                        }
                    }
                    drop(raw_tx);
                    Ok(())
                });

                // Ordered 8 MB Buffered MOV Writer + 10Hz Telemetry
                let mut last_progress = Instant::now();
                let mut pending: BTreeMap<u64, Vec<Vec<u8>>> = BTreeMap::new();
                let mut next_write_seq = 0u64;

                while let Ok((seq_idx, packed_list)) = packed_rx.recv() {
                    if control.is_cancelled() {
                        break;
                    }
                    pending.insert(seq_idx, packed_list);
                    while let Some(ordered_list) = pending.remove(&next_write_seq) {
                        next_write_seq += 1;
                        for (writer, frame_bytes) in writers.iter_mut().zip(ordered_list.iter()) {
                            if let Err(e) = writer.write_video_frame(frame_bytes) {
                                pipeline_err = Some(e);
                                break;
                            }
                        }
                        if pipeline_err.is_some() {
                            break;
                        }
                        frames_encoded += 1;

                        if last_progress.elapsed() >= Duration::from_millis(100)
                            || frames_encoded == target_frames
                        {
                            let elapsed_ms = start_time.elapsed().as_millis() as u64;
                            let elapsed_s = start_time.elapsed().as_secs_f64().max(0.001);
                            let fps = frames_encoded as f64 / elapsed_s;
                            let pct = ((frames_encoded as f64 / target_frames.max(1) as f64)
                                * 100.0)
                                .min(100.0) as f32;
                            let rem = target_frames.saturating_sub(frames_encoded);
                            let eta_ms = if fps > 0.01 {
                                Some(((rem as f64 / fps) * 1000.0) as u64)
                            } else {
                                None
                            };
                            on_progress(ProgressUpdate {
                                frame: frames_encoded,
                                total_frames: target_frames,
                                progress_pct: pct,
                                step: format!("NVDEC Zero-Copy → {}", codec.display_name()),
                                elapsed_ms,
                                eta_ms,
                                process_fps: fps,
                            });
                            last_progress = Instant::now();
                        }
                    }
                    if pipeline_err.is_some() {
                        break;
                    }
                }

                drop(packed_rx);
                if let Ok(Err(e)) = nv_handle.join() {
                    pipeline_err.get_or_insert(e);
                }
            });

            if control.is_cancelled() {
                for w in writers {
                    w.abort();
                }
                bail!("Render cancelled by user");
            }
            if let Some(err) = pipeline_err {
                for w in writers {
                    w.abort();
                }
                return Err(err);
            }

            let mut total_bytes = 0u64;
            for (idx, mut w) in writers.into_iter().enumerate() {
                if config.audio.embed_in_mov {
                    if let Some((ref pcm, _)) = processed_audio {
                        w.write_audio_pcm_chunk(pcm)?;
                    }
                }
                total_bytes += w.finish()?;
                if idx == 0 {
                    if let Some((ref pcm, ref spec)) = processed_audio {
                        if config.audio.write_wav {
                            let wav_path = output_paths[0].with_extension("wav");
                            write_wav_file(&wav_path, pcm, spec)?;
                            output_paths.push(wav_path);
                        }
                        if config.audio.write_multi_mono_wav {
                            let mono_paths =
                                write_multi_mono_wav_files(&output_paths[0], pcm, spec)?;
                            output_paths.extend(mono_paths);
                        }
                    }
                }
            }

            let elapsed_ms = start_time.elapsed().as_millis() as u64;
            let avg_fps = frames_encoded as f64 / start_time.elapsed().as_secs_f64().max(0.001);

            return Ok(EncodeStats {
                output_paths,
                frames_encoded,
                width: primary_out_w,
                height: primary_out_h,
                codec: config.codec,
                quality: config.quality,
                smart_rendered: false,
                gpu_adapter: adapter_name,
                elapsed_ms,
                avg_fps,
                output_bytes: total_bytes,
            });
        }
    }

    type RawTargets = Vec<(Vec<u8>, Option<Vec<u8>>)>;
    let (raw_tx, raw_rx) = bounded::<(u64, RawTargets)>(raw_pool_depth);
    let (raw_recycle_tx, raw_recycle_rx) = bounded::<RawTargets>(raw_pool_depth);
    let (packed_tx, packed_rx) = bounded::<(u64, Vec<Vec<u8>>)>(raw_pool_depth * 2);

    thread::scope(|s| {
        // STAGE 1: Decode Thread (Direct In-Process Rayon HAP Demux/Snappy OR 16MB Named Pipe FFmpeg OR Image Sequence)
        let ctrl_dec = Arc::clone(&control);
        let input_path = config.input_path.clone();
        let probe_ref = &probe;
        let hap_track_ref = direct_hap_track.as_ref();
        let dec_handle = s.spawn(move || -> Result<()> {
            if let Some((track, _)) = hap_track_ref {
                // Direct in-process HAP .mov reader + 8-frame parallel Rayon Snappy decompression!
                // Zero FFmpeg, zero pipe, 4x-8x smaller GPU upload (BC1/BC3/YCoCg directly to VRAM)!
                let mut src_file = File::open(&input_path)?;
                let start = in_frame as usize;
                let end = (start + target_frames as usize).min(track.frame_count());
                let mut f_idx = 0u64;
                let mut pos = start;
                while pos < end {
                    if ctrl_dec.wait_if_paused() {
                        break;
                    }
                    let batch_end = (pos + 8).min(end);
                    let mut compressed_batch = Vec::with_capacity(batch_end - pos);
                    for i in pos..batch_end {
                        compressed_batch.push(read_hap_sample(&mut src_file, track, i)?);
                    }
                    let decoded_batch: Result<Vec<Vec<u8>>> = compressed_batch
                        .par_iter()
                        .map(|pkt| {
                            let (_fmt, blocks) = unpack_texture_section(pkt)?;
                            Ok(blocks)
                        })
                        .collect();
                    for raw in decoded_batch? {
                        if ctrl_dec.is_cancelled() {
                            return Ok(());
                        }
                        if decoded_tx.send((f_idx, raw)).is_err() {
                            return Ok(());
                        }
                        f_idx += 1;
                    }
                    pos = batch_end;
                }
                return Ok(());
            }

            if probe_ref.is_image_sequence {
                let seq_files = detect_image_sequence(&input_path)
                    .ok_or_else(|| anyhow!("Image sequence not found"))?;
                let start = in_frame as usize;
                let end = (start + target_frames as usize).min(seq_files.len());
                let slice = &seq_files[start..end];
                let mut f_idx = 0u64;
                for batch in slice.chunks(8) {
                    if ctrl_dec.wait_if_paused() {
                        break;
                    }
                    let decoded_batch: Result<Vec<Vec<u8>>> = batch
                        .par_iter()
                        .map(|p| {
                            let img = image::open(p)
                                .with_context(|| format!("Failed to read {}", p.display()))?;
                            Ok(img.to_rgba8().into_raw())
                        })
                        .collect();
                    for raw in decoded_batch? {
                        if ctrl_dec.is_cancelled() {
                            return Ok(());
                        }
                        if decoded_tx.send((f_idx, raw)).is_err() {
                            return Ok(());
                        }
                        f_idx += 1;
                    }
                }
                return Ok(());
            }

            let mut reader = FfmpegFrameReader::spawn(
                &input_path,
                probe_ref,
                decode_fmt,
                ffmpeg_pix_fmt,
                config.in_frame,
                Some(target_frames),
            )?;

            let mut f_idx = 0u64;
            while f_idx < target_frames {
                if ctrl_dec.wait_if_paused() {
                    reader.kill_and_wait();
                    return Ok(());
                }
                let mut buf = match recycle_rx.recv() {
                    Ok(b) => b,
                    Err(_) => break,
                };
                match reader.read_frame_into(&mut buf) {
                    Ok(true) => {
                        if decoded_tx.send((f_idx, buf)).is_err() {
                            break;
                        }
                        f_idx += 1;
                    }
                    Ok(false) => break,
                    Err(e) => {
                        reader.kill_and_wait();
                        return Err(e);
                    }
                }
            }
            reader.kill_and_wait();
            Ok(())
        });

        // STAGE 3: Multi-Frame Parallel CPU Snappy Worker Pool (saturates all CPU cores!)
        for _ in 0..snappy_workers {
            let rx = raw_rx.clone();
            let rec_tx = raw_recycle_tx.clone();
            let tx = packed_tx.clone();
            let ctrl_w = Arc::clone(&control);
            s.spawn(move || {
                while let Ok((seq_idx, raw_list)) = rx.recv() {
                    if ctrl_w.is_cancelled() {
                        break;
                    }
                    let mut packed_list = Vec::with_capacity(raw_list.len());
                    for (p, sec) in &raw_list {
                        packed_list.push(pack_hap_frame(codec, p, sec.as_deref(), snappy, chunks));
                    }
                    let _ = rec_tx.send(raw_list);
                    if tx.send((seq_idx, packed_list)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(raw_rx);

        // STAGE 2: Triple-Buffered Async GPU Encode (never blocks on Snappy!) OR CPU Fallback
        let ctrl_enc = Arc::clone(&control);
        let specs_ref = &specs;
        let is_direct_hap = direct_hap_track.is_some();
        let packed_tx_cpu = packed_tx.clone();
        drop(packed_tx);
        let enc_handle = s.spawn(move || -> Result<()> {
            if let (true, Some(eng)) = (use_gpu, gpu_engine) {
                drop(packed_tx_cpu);
                let mut sessions = Vec::with_capacity(specs_ref.len());
                for sp in specs_ref {
                    sessions.push(eng.create_session(sp.clone(), codec, quality)?);
                }
                for _ in 0..raw_pool_depth {
                    let mut item = Vec::with_capacity(sessions.len());
                    for sess in &sessions {
                        let sec = if sess.secondary_bytes() > 0 {
                            Some(vec![0u8; sess.secondary_bytes()])
                        } else {
                            None
                        };
                        item.push((vec![0u8; sess.primary_bytes()], sec));
                    }
                    let _ = raw_recycle_tx.send(item);
                }

                let mut in_flight: VecDeque<(u64, usize)> = VecDeque::with_capacity(IN_FLIGHT_SLOTS);
                let mut next_slot = 0usize;

                while let Ok((f_idx, buf)) = decoded_rx.recv() {
                    if ctrl_enc.is_cancelled() {
                        break;
                    }
                    let slot = next_slot % IN_FLIGHT_SLOTS;
                    next_slot += 1;

                    for sess in &mut sessions {
                        sess.submit_slot(slot, &buf)?;
                    }
                    if !is_direct_hap {
                        let _ = recycle_tx.send(buf);
                    }
                    in_flight.push_back((f_idx, slot));

                    if in_flight.len() >= IN_FLIGHT_SLOTS {
                        let (done_idx, done_slot) = in_flight.pop_front().unwrap();
                        let mut raw_list = match raw_recycle_rx.recv() {
                            Ok(b) => b,
                            Err(_) => break,
                        };
                        for (sess, (p_buf, s_buf)) in sessions.iter_mut().zip(raw_list.iter_mut()) {
                            sess.collect_slot_into(done_slot, p_buf, s_buf.as_mut())?;
                        }
                        if raw_tx.send((done_idx, raw_list)).is_err() {
                            break;
                        }
                    }
                }

                while let Some((done_idx, done_slot)) = in_flight.pop_front() {
                    let mut raw_list = match raw_recycle_rx.recv() {
                        Ok(b) => b,
                        Err(_) => break,
                    };
                    for (sess, (p_buf, s_buf)) in sessions.iter_mut().zip(raw_list.iter_mut()) {
                        sess.collect_slot_into(done_slot, p_buf, s_buf.as_mut())?;
                    }
                    if raw_tx.send((done_idx, raw_list)).is_err() {
                        break;
                    }
                }
                drop(raw_tx);
            } else {
                drop(raw_tx);
                drop(raw_recycle_tx);
                while let Ok((f_idx, buf)) = decoded_rx.recv() {
                    if ctrl_enc.is_cancelled() {
                        break;
                    }
                    let mut packed_list = Vec::with_capacity(specs_ref.len());
                    for sp in specs_ref {
                        let (p, s) = encode_frame_cpu(&buf, sp.src_w, sp.src_h, codec, quality);
                        packed_list.push(pack_hap_frame(codec, &p, s.as_deref(), snappy, chunks));
                    }
                    let _ = recycle_tx.send(buf);
                    if packed_tx_cpu.send((f_idx, packed_list)).is_err() {
                        break;
                    }
                }
            }
            Ok(())
        });

        // STAGE 4 (current thread): Ordered 8 MB Buffered MOV Writer + 10Hz Telemetry
        let mut last_progress = Instant::now();
        let mut pending: BTreeMap<u64, Vec<Vec<u8>>> = BTreeMap::new();
        let mut next_write_seq = 0u64;
        let step_label = if is_direct_hap {
            format!("Direct GPU HAP → {}", codec.display_name())
        } else {
            format!("Encoding {}", codec.display_name())
        };

        while let Ok((seq_idx, packed_list)) = packed_rx.recv() {
            if control.is_cancelled() {
                break;
            }
            pending.insert(seq_idx, packed_list);
            while let Some(ordered_list) = pending.remove(&next_write_seq) {
                next_write_seq += 1;
                for (writer, frame_bytes) in writers.iter_mut().zip(ordered_list.iter()) {
                    if let Err(e) = writer.write_video_frame(frame_bytes) {
                        pipeline_err = Some(e);
                        break;
                    }
                }
                if pipeline_err.is_some() {
                    break;
                }
                frames_encoded += 1;

                if last_progress.elapsed() >= Duration::from_millis(100)
                    || frames_encoded == target_frames
                {
                    let elapsed_ms = start_time.elapsed().as_millis() as u64;
                    let elapsed_s = start_time.elapsed().as_secs_f64().max(0.001);
                    let fps = frames_encoded as f64 / elapsed_s;
                    let pct = ((frames_encoded as f64 / target_frames.max(1) as f64) * 100.0)
                        .min(100.0) as f32;
                    let rem = target_frames.saturating_sub(frames_encoded);
                    let eta_ms = if fps > 0.01 {
                        Some(((rem as f64 / fps) * 1000.0) as u64)
                    } else {
                        None
                    };
                    on_progress(ProgressUpdate {
                        frame: frames_encoded,
                        total_frames: target_frames,
                        progress_pct: pct,
                        step: step_label.clone(),
                        elapsed_ms,
                        eta_ms,
                        process_fps: fps,
                    });
                    last_progress = Instant::now();
                }
            }
            if pipeline_err.is_some() {
                break;
            }
        }

        drop(packed_rx);

        if let Ok(Err(e)) = dec_handle.join() {
            pipeline_err.get_or_insert(e);
        }
        if let Ok(Err(e)) = enc_handle.join() {
            pipeline_err.get_or_insert(e);
        }
    });

    if control.is_cancelled() {
        for w in writers {
            w.abort();
        }
        bail!("Render cancelled by user");
    }
    if let Some(err) = pipeline_err {
        for w in writers {
            w.abort();
        }
        return Err(err);
    }

    // Write embedded PCM audio + optional external WAV / multi-mono WAV outputs
    let mut total_bytes = 0u64;
    for (idx, mut w) in writers.into_iter().enumerate() {
        if config.audio.embed_in_mov {
            if let Some((ref pcm, _)) = processed_audio {
                w.write_audio_pcm_chunk(pcm)?;
            }
        }
        total_bytes += w.finish()?;

        if idx == 0 {
            if let Some((ref pcm, ref spec)) = processed_audio {
                if config.audio.write_wav {
                    let wav_path = output_paths[0].with_extension("wav");
                    write_wav_file(&wav_path, pcm, spec)?;
                    output_paths.push(wav_path);
                }
                if config.audio.write_multi_mono_wav {
                    let mono_paths = write_multi_mono_wav_files(&output_paths[0], pcm, spec)?;
                    output_paths.extend(mono_paths);
                }
            }
        }
    }

    let elapsed_ms = start_time.elapsed().as_millis() as u64;
    let avg_fps = frames_encoded as f64 / start_time.elapsed().as_secs_f64().max(0.001);

    Ok(EncodeStats {
        output_paths,
        frames_encoded,
        width: primary_out_w,
        height: primary_out_h,
        codec: config.codec,
        quality: config.quality,
        smart_rendered: false,
        gpu_adapter: adapter_name,
        elapsed_ms,
        avg_fps,
        output_bytes: total_bytes,
    })
}

/// Lossless Smart Rendering pipeline for existing HAP `.mov` files:
/// Performs packet-level remux, Snappy re-chunking, or 4px-aligned tile cropping without re-encoding a single DXT/BC7 block!
fn run_smart_render<F>(
    config: &EncodeConfig,
    probe: &MediaProbe,
    control: Arc<RenderControl>,
    mut on_progress: F,
    start_time: Instant,
) -> Result<EncodeStats>
where
    F: FnMut(ProgressUpdate),
{
    let track = parse_hap_mov(&config.input_path)?
        .ok_or_else(|| anyhow!("Failed to parse HAP track for Smart Rendering"))?;

    let in_frame = config.in_frame.unwrap_or(0) as usize;
    let out_frame = config
        .out_frame
        .map(|f| f as usize)
        .unwrap_or(track.frame_count())
        .min(track.frame_count());
    let mut end_frame = out_frame.max(in_frame);
    if let Some(cap) = config.max_frames_limit {
        end_frame = end_frame.min(in_frame + cap as usize);
    }
    let total_frames = end_frame.saturating_sub(in_frame);

    let crop = config.crops.first();
    let (out_w, out_h, needs_crop) = if let Some(c) = crop {
        let nc = c.x > 0 || c.y > 0 || c.width != track.width || c.height != track.height;
        (c.width, c.height, nc)
    } else {
        (track.width, track.height, false)
    };

    let processed_audio = if config.audio.enabled && config.audio.embed_in_mov {
        extract_processed_audio_pcm(
            &config.input_path,
            probe,
            &config.audio,
            config.in_frame,
            Some(end_frame as u64),
        )?
    } else {
        None
    };

    let mut writer = QuickTimeMovWriter::create(
        &config.output_path,
        track.codec,
        out_w,
        out_h,
        track.timescale,
        track.sample_delta,
        processed_audio.as_ref().map(|(_, s)| s.clone()),
        Some(format!(
            "HAPme | Smart Render ({})",
            if needs_crop { "tile_crop" } else { "rechunk" }
        )),
    )?;

    let mut src_file = File::open(&config.input_path)?;
    let mut last_progress = Instant::now();
    let mut encoded = 0u64;

    // Process Smart Render frames in parallel batches of 8 (saturates all 32 CPU threads + NVMe!)
    let frame_indices: Vec<usize> = (in_frame..end_frame).collect();
    for batch in frame_indices.chunks(8) {
        if control.wait_if_paused() {
            writer.abort();
            bail!("Smart Render cancelled by user");
        }
        let mut raw_samples = Vec::with_capacity(batch.len());
        for &idx in batch {
            raw_samples.push(read_hap_sample(&mut src_file, &track, idx)?);
        }

        let processed: Result<Vec<Vec<u8>>> = raw_samples
            .par_iter()
            .map(|raw_sample| {
                let (raw_p, raw_s) = unpack_hap_frame(raw_sample)?;
                if needs_crop {
                    let c = crop.unwrap();
                    let cropped_p = crop_blocks_4px(
                        &raw_p,
                        track.width,
                        c.x,
                        c.y,
                        c.width,
                        c.height,
                        track.codec.primary_block_bytes(),
                    )?;
                    let cropped_s = match raw_s {
                        Some(sec) => Some(crop_blocks_4px(
                            &sec,
                            track.width,
                            c.x,
                            c.y,
                            c.width,
                            c.height,
                            8,
                        )?),
                        None => None,
                    };
                    Ok(pack_hap_frame(
                        track.codec,
                        &cropped_p,
                        cropped_s.as_deref(),
                        config.snappy,
                        config.chunks,
                    ))
                } else {
                    Ok(pack_hap_frame(
                        track.codec,
                        &raw_p,
                        raw_s.as_deref(),
                        config.snappy,
                        config.chunks,
                    ))
                }
            })
            .collect();

        for out_frame_bytes in processed? {
            writer.write_video_frame(&out_frame_bytes)?;
            encoded += 1;
        }

        if last_progress.elapsed() >= Duration::from_millis(100) || encoded as usize == total_frames {
            let elapsed_ms = start_time.elapsed().as_millis() as u64;
            let fps = encoded as f64 / start_time.elapsed().as_secs_f64().max(0.001);
            on_progress(ProgressUpdate {
                frame: encoded,
                total_frames: total_frames as u64,
                progress_pct: (encoded as f32 / total_frames.max(1) as f32) * 100.0,
                step: "Smart Rendering (Lossless)".into(),
                elapsed_ms,
                eta_ms: Some(((total_frames as u64 - encoded) as f64 / fps.max(0.01) * 1000.0) as u64),
                process_fps: fps,
            });
            last_progress = Instant::now();
        }
    }

    if let Some((ref pcm, _)) = processed_audio {
        writer.write_audio_pcm_chunk(pcm)?;
    }
    let output_bytes = writer.finish()?;
    let elapsed_ms = start_time.elapsed().as_millis() as u64;
    let avg_fps = encoded as f64 / start_time.elapsed().as_secs_f64().max(0.001);

    Ok(EncodeStats {
        output_paths: vec![config.output_path.clone()],
        frames_encoded: encoded,
        width: out_w,
        height: out_h,
        codec: track.codec,
        quality: config.quality,
        smart_rendered: true,
        gpu_adapter: "Smart Render (Zero Re-encode)".into(),
        elapsed_ms,
        avg_fps,
        output_bytes,
    })
}
