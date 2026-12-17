//! Direct In-Process NVIDIA NVDEC Hardware Decoder -> Zero-Copy CUDA-Vulkan VRAM Bridge.
//! Decodes H.264 / HEVC (8-bit NV12 & 10-bit P016) directly on RTX NVDEC silicon and copies
//! VRAM-to-VRAM (`cuMemcpy2DAsync` @ 500+ GB/s) into our `wgpu` Vulkan compute shader buffers!

pub mod ffi;
pub mod interop;

use crate::gpu::InputPixelFormat;
use crate::nvdec::ffi::{
    cu_check, cudaVideoCodec_H264, cudaVideoCodec_HEVC, cudaVideoCreate_PreferCUVID,
    cudaVideoDeinterlaceMode_Weave, cudaVideoSurfaceFormat_NV12, cudaVideoSurfaceFormat_P016,
    CUcontext, CUdevice, CUdeviceptr, CUstream, CUvideoctxlock, CUvideodecoder, CUvideoparser,
    NvdecLibs, RectShort, CUDA_MEMCPY2D, CUVIDEOFORMAT, CUVIDDECODECREATEINFO, CUVIDPARSERDISPINFO,
    CUVIDPARSERPARAMS, CUVIDPROCPARAMS, CUVIDSOURCEDATAPACKET, CUVID_PKT_ENDOFSTREAM,
    CU_MEMORYTYPE_DEVICE, CU_STREAM_NON_BLOCKING,
};
use crate::types::MediaProbe;
use anyhow::{anyhow, Context, Result};
use std::ffi::{c_int, c_ulong, c_void};
use std::io::Read;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Copy)]
pub struct NvdecCodecSpec {
    pub cuvid_codec: c_int,
    pub bsf: &'static str,
    pub mux_format: &'static str,
    pub surface_format: c_int,
    pub input_pixel_format: InputPixelFormat,
    pub bytes_per_sample: usize,
}

/// Check if a probed video stream can be decoded via our zero-copy NVDEC -> Vulkan VRAM pipeline!
pub fn match_nvdec_stream(probe: &MediaProbe, need_alpha: bool) -> Option<NvdecCodecSpec> {
    if probe.is_image_sequence || (need_alpha && probe.has_alpha) {
        return None;
    }

    let (cuvid_codec, bsf, mux_format) = match probe.video_codec.as_str() {
        "h264" => (cudaVideoCodec_H264, "h264_mp4toannexb", "h264"),
        "hevc" => (cudaVideoCodec_HEVC, "hevc_mp4toannexb", "hevc"),
        _ => return None,
    };

    let pf = probe.pix_fmt.as_str();
    if pf.starts_with("yuv420p10") || pf == "p010le" || pf == "p016le" {
        Some(NvdecCodecSpec {
            cuvid_codec,
            bsf,
            mux_format,
            surface_format: cudaVideoSurfaceFormat_P016,
            input_pixel_format: InputPixelFormat::P016,
            bytes_per_sample: 2,
        })
    } else if pf.starts_with("yuv420") || pf.starts_with("yuvj420") || pf == "nv12" {
        Some(NvdecCodecSpec {
            cuvid_codec,
            bsf,
            mux_format,
            surface_format: cudaVideoSurfaceFormat_NV12,
            input_pixel_format: InputPixelFormat::Nv12,
            bytes_per_sample: 1,
        })
    } else {
        None
    }
}

/// Persistent CUDA + NVDEC driver context retained once per `GpuHapEngine` (zero per-job init latency!).
pub struct NvdecRuntime {
    pub libs: Arc<NvdecLibs>,
    device: CUdevice,
    ctx: CUcontext,
    ctx_lock: CUvideoctxlock,
    stream: CUstream,
}

unsafe impl Send for NvdecRuntime {}
unsafe impl Sync for NvdecRuntime {}

impl NvdecRuntime {
    pub fn new() -> Result<Self> {
        let libs = Arc::new(NvdecLibs::load()?);
        unsafe {
            let mut device: CUdevice = 0;
            cu_check((libs.cuDeviceGet)(&mut device, 0), "cuDeviceGet")?;

            let mut ctx: CUcontext = std::ptr::null_mut();
            cu_check(
                (libs.cuDevicePrimaryCtxRetain)(&mut ctx, device),
                "cuDevicePrimaryCtxRetain",
            )?;
            cu_check((libs.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;

            let mut ctx_lock: CUvideoctxlock = std::ptr::null_mut();
            cu_check(
                (libs.cuvidCtxLockCreate)(&mut ctx_lock, ctx),
                "cuvidCtxLockCreate",
            )?;

            let mut stream: CUstream = std::ptr::null_mut();
            cu_check(
                (libs.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?;

            Ok(Self {
                libs,
                device,
                ctx,
                ctx_lock,
                stream,
            })
        }
    }

    pub fn bind_current_thread(&self) -> Result<()> {
        unsafe { cu_check((self.libs.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent") }
    }

    /// Decode compressed H.264 / HEVC bitstream directly on NVDEC silicon and invoke `on_vram_frame`
    /// for each decoded frame. Inside `on_vram_frame`, call `copy_to_shared_vram(dst_cuda_ptr)` to
    /// transfer the decoded NV12/P016 frame VRAM-to-VRAM at 500+ GB/s with ZERO CPU copy!
    pub fn decode_stream_vram<F>(
        &self,
        input_path: &Path,
        spec: NvdecCodecSpec,
        expected_width: u32,
        expected_height: u32,
        skip_frames: u64,
        max_frames: u64,
        mut on_vram_frame: F,
    ) -> Result<u64>
    where
        F: FnMut(u64, &dyn Fn(CUdeviceptr) -> Result<()>) -> Result<bool>,
    {
        self.bind_current_thread()?;

        // Spawn FFmpeg as a ZERO-DECODE compressed bitstream demuxer (`-c:v copy` -> 5000+ FPS!)
        let mut cmd = Command::new("ffmpeg");
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.args(["-v", "error", "-nostdin", "-i"]);
        cmd.arg(input_path);
        cmd.args([
            "-an",
            "-sn",
            "-dn",
            "-c:v",
            "copy",
            "-bsf:v",
            spec.bsf,
            "-f",
            spec.mux_format,
            "pipe:1",
        ]);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .context("Failed to spawn ffmpeg Annex-B demuxer for NVDEC")?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("Failed to capture Annex-B demuxer stdout"))?;

        let mut cb_state = ParserCallbackState {
            runtime: self,
            spec,
            target_width: expected_width,
            target_height: expected_height,
            decoder: std::ptr::null_mut(),
            skip_frames,
            max_frames,
            seen_frames: 0,
            emitted_frames: 0,
            stop_requested: false,
            last_error: None,
            callback: &mut on_vram_frame,
        };

        let mut parser: CUvideoparser = std::ptr::null_mut();
        let mut parser_params: CUVIDPARSERPARAMS = unsafe { std::mem::zeroed() };
        parser_params.CodecType = spec.cuvid_codec;
        parser_params.ulMaxNumDecodeSurfaces = 20;
        parser_params.ulClockRate = 10_000_000;
        parser_params.ulErrorThreshold = 100;
        parser_params.ulMaxDisplayDelay = 2; // smooth async pipelining on NVDEC silicon
        parser_params.pUserData = (&mut cb_state as *mut ParserCallbackState<F>).cast();
        parser_params.pfnSequenceCallback = Some(nvdec_sequence_cb::<F>);
        parser_params.pfnDecodePicture = Some(nvdec_decode_cb::<F>);
        parser_params.pfnDisplayPicture = Some(nvdec_display_cb::<F>);

        unsafe {
            cu_check(
                (self.libs.cuvidCreateVideoParser)(&mut parser, &mut parser_params),
                "cuvidCreateVideoParser",
            )?;
        }

        // Feed compressed Annex-B bitstream chunks (256 KB each) into NVDEC parser
        let mut read_buf = vec![0u8; 256 * 1024];
        let mut parse_err: Option<anyhow::Error> = None;

        loop {
            if cb_state.stop_requested || cb_state.last_error.is_some() {
                break;
            }
            let n = match stdout.read(&mut read_buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) => {
                    parse_err = Some(e.into());
                    break;
                }
            };
            let mut pkt = CUVIDSOURCEDATAPACKET {
                flags: 0,
                payload_size: n as c_ulong,
                payload: read_buf.as_ptr(),
                timestamp: 0,
            };
            let res = unsafe { (self.libs.cuvidParseVideoData)(parser, &mut pkt) };
            if res != ffi::CUDA_SUCCESS && !cb_state.stop_requested {
                parse_err = Some(anyhow!("cuvidParseVideoData failed with code {res}"));
                break;
            }
        }

        // Flush remaining display-ordered frames in NVDEC DPB with EOS packet
        if parse_err.is_none() && !cb_state.stop_requested && cb_state.last_error.is_none() {
            let mut eos = CUVIDSOURCEDATAPACKET {
                flags: CUVID_PKT_ENDOFSTREAM,
                payload_size: 0,
                payload: std::ptr::null(),
                timestamp: 0,
            };
            let _ = unsafe { (self.libs.cuvidParseVideoData)(parser, &mut eos) };
        }

        // Cleanup parser, decoder & demuxer process cleanly
        unsafe {
            if !parser.is_null() {
                let _ = (self.libs.cuvidDestroyVideoParser)(parser);
            }
            if !cb_state.decoder.is_null() {
                let _ = (self.libs.cuvidDestroyDecoder)(cb_state.decoder);
            }
        }
        let _ = child.kill();
        let _ = child.wait();

        if let Some(err) = cb_state.last_error {
            return Err(err);
        }
        if let Some(err) = parse_err {
            return Err(err);
        }
        Ok(cb_state.emitted_frames)
    }
}

impl Drop for NvdecRuntime {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.libs.cuCtxSetCurrent)(self.ctx);
            if !self.stream.is_null() {
                let _ = (self.libs.cuStreamDestroy)(self.stream);
            }
            if !self.ctx_lock.is_null() {
                let _ = (self.libs.cuvidCtxLockDestroy)(self.ctx_lock);
            }
            let _ = (self.libs.cuDevicePrimaryCtxRelease)(self.device);
        }
    }
}

struct ParserCallbackState<'a, F> {
    runtime: &'a NvdecRuntime,
    spec: NvdecCodecSpec,
    target_width: u32,
    target_height: u32,
    decoder: CUvideodecoder,
    skip_frames: u64,
    max_frames: u64,
    seen_frames: u64,
    emitted_frames: u64,
    stop_requested: bool,
    last_error: Option<anyhow::Error>,
    callback: &'a mut F,
}

unsafe extern "C" fn nvdec_sequence_cb<F>(
    user_data: *mut c_void,
    fmt_ptr: *mut CUVIDEOFORMAT,
) -> c_int
where
    F: FnMut(u64, &dyn Fn(CUdeviceptr) -> Result<()>) -> Result<bool>,
{
    let st = &mut *(user_data as *mut ParserCallbackState<F>);
    if fmt_ptr.is_null() {
        return 0;
    }
    let fmt = &*fmt_ptr;

    if !st.decoder.is_null() {
        let _ = (st.runtime.libs.cuvidDestroyDecoder)(st.decoder);
        st.decoder = std::ptr::null_mut();
    }

    let num_surfaces = (fmt.min_num_decode_surfaces as u32 + 4).clamp(8, 24);
    let disp_w = (fmt.display_area.right - fmt.display_area.left).max(1) as u32;
    let disp_h = (fmt.display_area.bottom - fmt.display_area.top).max(1) as u32;
    let out_w = if st.target_width > 0 { st.target_width } else { disp_w };
    let out_h = if st.target_height > 0 { st.target_height } else { disp_h };

    let mut info: CUVIDDECODECREATEINFO = std::mem::zeroed();
    info.ulWidth = fmt.coded_width as c_ulong;
    info.ulHeight = fmt.coded_height as c_ulong;
    info.ulNumDecodeSurfaces = num_surfaces as c_ulong;
    info.CodecType = fmt.codec;
    info.ChromaFormat = fmt.chroma_format;
    info.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    info.bitDepthMinus8 = fmt.bit_depth_luma_minus8 as c_ulong;
    info.ulMaxWidth = fmt.coded_width as c_ulong;
    info.ulMaxHeight = fmt.coded_height as c_ulong;
    info.display_area = RectShort {
        left: fmt.display_area.left as i16,
        top: fmt.display_area.top as i16,
        right: fmt.display_area.right as i16,
        bottom: fmt.display_area.bottom as i16,
    };
    info.OutputFormat = if fmt.bit_depth_luma_minus8 > 0 {
        cudaVideoSurfaceFormat_P016
    } else {
        cudaVideoSurfaceFormat_NV12
    };
    info.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    info.ulTargetWidth = out_w as c_ulong;
    info.ulTargetHeight = out_h as c_ulong;
    info.ulNumOutputSurfaces = 4;
    info.vidLock = st.runtime.ctx_lock;

    let res = (st.runtime.libs.cuvidCreateDecoder)(&mut st.decoder, &mut info);
    if res != ffi::CUDA_SUCCESS {
        st.last_error = Some(anyhow!("cuvidCreateDecoder failed with CUDA error {res}"));
        return 0;
    }
    num_surfaces as c_int
}

unsafe extern "C" fn nvdec_decode_cb<F>(
    user_data: *mut c_void,
    pic_params: *mut c_void,
) -> c_int
where
    F: FnMut(u64, &dyn Fn(CUdeviceptr) -> Result<()>) -> Result<bool>,
{
    let st = &mut *(user_data as *mut ParserCallbackState<F>);
    if st.decoder.is_null() || st.stop_requested {
        return 0;
    }
    let res = (st.runtime.libs.cuvidDecodePicture)(st.decoder, pic_params);
    if res != ffi::CUDA_SUCCESS {
        st.last_error = Some(anyhow!("cuvidDecodePicture failed with CUDA error {res}"));
        return 0;
    }
    1
}

unsafe extern "C" fn nvdec_display_cb<F>(
    user_data: *mut c_void,
    disp_ptr: *mut CUVIDPARSERDISPINFO,
) -> c_int
where
    F: FnMut(u64, &dyn Fn(CUdeviceptr) -> Result<()>) -> Result<bool>,
{
    let st = &mut *(user_data as *mut ParserCallbackState<F>);
    if disp_ptr.is_null() || st.decoder.is_null() || st.stop_requested {
        return 1;
    }
    let disp = &*disp_ptr;

    let current = st.seen_frames;
    st.seen_frames += 1;
    if current < st.skip_frames {
        return 1;
    }
    if st.emitted_frames >= st.max_frames {
        st.stop_requested = true;
        return 0;
    }

    let mut proc_params: CUVIDPROCPARAMS = std::mem::zeroed();
    proc_params.progressive_frame = disp.progressive_frame;
    proc_params.second_field = 0;
    proc_params.top_field_first = disp.top_field_first;
    proc_params.unpaired_field = 0;
    proc_params.output_stream = st.runtime.stream;

    let mut src_dev_ptr: u64 = 0;
    let mut src_pitch: u32 = 0;
    let map_res = (st.runtime.libs.cuvidMapVideoFrame64)(
        st.decoder,
        disp.picture_index,
        &mut src_dev_ptr,
        &mut src_pitch,
        &mut proc_params,
    );
    if map_res != ffi::CUDA_SUCCESS {
        st.last_error = Some(anyhow!("cuvidMapVideoFrame64 failed with code {map_res}"));
        return 0;
    }

    let w = st.target_width as usize;
    let h = st.target_height as usize;
    let bps = st.spec.bytes_per_sample;
    let row_bytes = w * bps;
    let y_bytes = row_bytes * h;
    let uv_rows = (h + 1) / 2;
    let runtime = st.runtime;

    let copy_vram_fn = |dst_cuda_ptr: CUdeviceptr| -> Result<()> {
        // 1. Copy Y plane: NVDEC VRAM -> Shared Vulkan VkBuffer VRAM (500+ GB/s GDDR6X!)
        let copy_y = CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: CU_MEMORYTYPE_DEVICE,
            srcHost: std::ptr::null(),
            srcDevice: src_dev_ptr,
            srcArray: std::ptr::null_mut(),
            srcPitch: src_pitch as usize,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: CU_MEMORYTYPE_DEVICE,
            dstHost: std::ptr::null_mut(),
            dstDevice: dst_cuda_ptr,
            dstArray: std::ptr::null_mut(),
            dstPitch: row_bytes,
            WidthInBytes: row_bytes,
            Height: h,
        };
        cu_check(
            (runtime.libs.cuMemcpy2DAsync)(&copy_y, runtime.stream),
            "cuMemcpy2DAsync(Y)",
        )?;

        // 2. Copy interleaved UV plane right after Y plane in Shared Vulkan VkBuffer VRAM
        let copy_uv = CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: h,
            srcMemoryType: CU_MEMORYTYPE_DEVICE,
            srcHost: std::ptr::null(),
            srcDevice: src_dev_ptr,
            srcArray: std::ptr::null_mut(),
            srcPitch: src_pitch as usize,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: CU_MEMORYTYPE_DEVICE,
            dstHost: std::ptr::null_mut(),
            dstDevice: dst_cuda_ptr + y_bytes as u64,
            dstArray: std::ptr::null_mut(),
            dstPitch: row_bytes,
            WidthInBytes: row_bytes,
            Height: uv_rows,
        };
        cu_check(
            (runtime.libs.cuMemcpy2DAsync)(&copy_uv, runtime.stream),
            "cuMemcpy2DAsync(UV)",
        )?;

        // Wait for VRAM-to-VRAM copy (~0.04 ms for 4K NV12!) before Vulkan compute reads it
        cu_check(
            (runtime.libs.cuStreamSynchronize)(runtime.stream),
            "cuStreamSynchronize",
        )?;
        Ok(())
    };

    let frame_idx = st.emitted_frames;
    let keep_going = match (st.callback)(frame_idx, &copy_vram_fn) {
        Ok(cont) => {
            st.emitted_frames += 1;
            cont
        }
        Err(e) => {
            st.last_error = Some(e);
            false
        }
    };

    let _ = (st.runtime.libs.cuvidUnmapVideoFrame64)(st.decoder, src_dev_ptr);

    if !keep_going {
        st.stop_requested = true;
        0
    } else {
        1
    }
}
