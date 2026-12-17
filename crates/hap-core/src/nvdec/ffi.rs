//! Dynamic FFI bindings to NVIDIA CUDA Driver (`nvcuda.dll`) and NVDEC (`nvcuvid.dll`).
//! Loaded at runtime via `libloading` — zero compile-time CUDA SDK dependency, graceful fallback
//! on non-NVIDIA GPUs. ABI layouts verified against FFmpeg `nv-codec-headers` (NVIDIA SDK 13.1).

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code)]

use anyhow::{bail, Context, Result};
use libloading::Library;
use std::ffi::{c_int, c_longlong, c_short, c_uchar, c_uint, c_ulong, c_void};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUarray = *mut c_void;
pub type CUexternalMemory = *mut c_void;
pub type CUvideoparser = *mut c_void;
pub type CUvideodecoder = *mut c_void;
pub type CUvideoctxlock = *mut c_void;
pub type CUvideotimestamp = c_longlong;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_MEMORYTYPE_HOST: c_int = 1;
pub const CU_MEMORYTYPE_DEVICE: c_int = 2;
pub const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32: c_int = 2;

// cudaVideoCodec enum
pub const cudaVideoCodec_MPEG1: c_int = 0;
pub const cudaVideoCodec_MPEG2: c_int = 1;
pub const cudaVideoCodec_MPEG4: c_int = 2;
pub const cudaVideoCodec_VC1: c_int = 3;
pub const cudaVideoCodec_H264: c_int = 4;
pub const cudaVideoCodec_JPEG: c_int = 5;
pub const cudaVideoCodec_HEVC: c_int = 8;
pub const cudaVideoCodec_VP8: c_int = 9;
pub const cudaVideoCodec_VP9: c_int = 10;
pub const cudaVideoCodec_AV1: c_int = 11;

// cudaVideoSurfaceFormat enum
pub const cudaVideoSurfaceFormat_NV12: c_int = 0;
pub const cudaVideoSurfaceFormat_P016: c_int = 1;

// cudaVideoChromaFormat enum
pub const cudaVideoChromaFormat_420: c_int = 1;
pub const cudaVideoChromaFormat_422: c_int = 2;
pub const cudaVideoChromaFormat_444: c_int = 3;

// cudaVideoDeinterlaceMode enum
pub const cudaVideoDeinterlaceMode_Weave: c_int = 0;
pub const cudaVideoDeinterlaceMode_Adaptive: c_int = 2;

// cudaVideoCreateFlags
pub const cudaVideoCreate_PreferCUVID: c_ulong = 0x04;

// CUvideopacketflags
pub const CUVID_PKT_ENDOFSTREAM: c_ulong = 0x01;
pub const CUVID_PKT_TIMESTAMP: c_ulong = 0x02;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUDA_EXTERNAL_MEMORY_HANDLE_WIN32 {
    pub handle: *mut c_void,
    pub name: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union CUDA_EXTERNAL_MEMORY_HANDLE_UNION {
    pub fd: c_int,
    pub win32: CUDA_EXTERNAL_MEMORY_HANDLE_WIN32,
}

#[repr(C)]
pub struct CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
    pub r#type: c_int,
    pub handle: CUDA_EXTERNAL_MEMORY_HANDLE_UNION,
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
pub struct CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
    pub offset: u64,
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
pub struct CUDA_MEMCPY2D {
    pub srcXInBytes: usize,
    pub srcY: usize,
    pub srcMemoryType: c_int,
    pub srcHost: *const c_void,
    pub srcDevice: CUdeviceptr,
    pub srcArray: CUarray,
    pub srcPitch: usize,

    pub dstXInBytes: usize,
    pub dstY: usize,
    pub dstMemoryType: c_int,
    pub dstHost: *mut c_void,
    pub dstDevice: CUdeviceptr,
    pub dstArray: CUarray,
    pub dstPitch: usize,

    pub WidthInBytes: usize,
    pub Height: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RectShort {
    pub left: c_short,
    pub top: c_short,
    pub right: c_short,
    pub bottom: c_short,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RectInt {
    pub left: c_int,
    pub top: c_int,
    pub right: c_int,
    pub bottom: c_int,
}

#[repr(C)]
pub struct CUVIDDECODECREATEINFO {
    pub ulWidth: c_ulong,
    pub ulHeight: c_ulong,
    pub ulNumDecodeSurfaces: c_ulong,
    pub CodecType: c_int,
    pub ChromaFormat: c_int,
    pub ulCreationFlags: c_ulong,
    pub bitDepthMinus8: c_ulong,
    pub ulIntraDecodeOnly: c_ulong,
    pub ulMaxWidth: c_ulong,
    pub ulMaxHeight: c_ulong,
    pub Reserved1: c_ulong,
    pub display_area: RectShort,
    pub OutputFormat: c_int,
    pub DeinterlaceMode: c_int,
    pub ulTargetWidth: c_ulong,
    pub ulTargetHeight: c_ulong,
    pub ulNumOutputSurfaces: c_ulong,
    pub vidLock: CUvideoctxlock,
    pub target_rect: RectShort,
    pub enableHistogram: c_ulong,
    pub enableDecodeFeatures: c_ulong,
    pub Reserved2: [c_ulong; 3],
}

#[repr(C)]
pub struct CUVIDPROCPARAMS {
    pub progressive_frame: c_int,
    pub second_field: c_int,
    pub top_field_first: c_int,
    pub unpaired_field: c_int,
    pub reserved_flags: c_uint,
    pub reserved_zero: c_uint,
    pub raw_input_dptr: u64,
    pub raw_input_pitch: c_uint,
    pub raw_input_format: c_uint,
    pub raw_output_dptr: u64,
    pub raw_output_pitch: c_uint,
    pub Reserved1: c_uint,
    pub output_stream: CUstream,
    pub Reserved: [c_uint; 46],
    pub histogram_dptr: *mut u64,
    pub pCuvidProcExt: *mut c_void,
}

#[repr(C)]
pub struct FrameRateRational {
    pub numerator: c_uint,
    pub denominator: c_uint,
}

/// Prefix of `CUVIDEOFORMAT` (exact ABI match up through `chroma_format` & `bitrate`).
/// Parser passes a pointer to its own buffer, so we only read these validated fields.
#[repr(C)]
pub struct CUVIDEOFORMAT {
    pub codec: c_int,
    pub frame_rate: FrameRateRational,
    pub progressive_sequence: c_uchar,
    pub bit_depth_luma_minus8: c_uchar,
    pub bit_depth_chroma_minus8: c_uchar,
    pub min_num_decode_surfaces: c_uchar,
    pub coded_width: c_uint,
    pub coded_height: c_uint,
    pub display_area: RectInt,
    pub chroma_format: c_int,
    pub bitrate: c_uint,
}

#[repr(C)]
pub struct CUVIDPARSERDISPINFO {
    pub picture_index: c_int,
    pub progressive_frame: c_int,
    pub top_field_first: c_int,
    pub repeat_first_field: c_int,
    pub timestamp: CUvideotimestamp,
}

#[repr(C)]
pub struct CUVIDSOURCEDATAPACKET {
    pub flags: c_ulong,
    pub payload_size: c_ulong,
    pub payload: *const c_uchar,
    pub timestamp: CUvideotimestamp,
}

pub type PFNVIDSEQUENCECALLBACK = Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDEOFORMAT) -> c_int>;
pub type PFNVIDDECODECALLBACK = Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>;
pub type PFNVIDDISPLAYCALLBACK = Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> c_int>;

#[repr(C)]
pub struct CUVIDPARSERPARAMS {
    pub CodecType: c_int,
    pub ulMaxNumDecodeSurfaces: c_uint,
    pub ulClockRate: c_uint,
    pub ulErrorThreshold: c_uint,
    pub ulMaxDisplayDelay: c_uint,
    pub bitfields: c_uint, // bAnnexb:1, bMemoryOptimize:1, uReserved:30
    pub uReserved1: [c_uint; 4],
    pub pUserData: *mut c_void,
    pub pfnSequenceCallback: PFNVIDSEQUENCECALLBACK,
    pub pfnDecodePicture: PFNVIDDECODECALLBACK,
    pub pfnDisplayPicture: PFNVIDDISPLAYCALLBACK,
    pub pfnGetOperatingPoint: *mut c_void,
    pub pfnGetSEIMsg: *mut c_void,
    pub pvReserved2: [*mut c_void; 5],
    pub pExtVideoInfo: *mut c_void,
}

/// Loaded `nvcuda.dll` + `nvcuvid.dll` function tables.
pub struct NvdecLibs {
    _cuda_lib: Library,
    _cuvid_lib: Library,

    // CUDA Driver API
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRelease: unsafe extern "C" fn(CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamDestroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuMemcpy2DAsync: unsafe extern "C" fn(*const CUDA_MEMCPY2D, CUstream) -> CUresult,
    pub cuImportExternalMemory:
        unsafe extern "C" fn(*mut CUexternalMemory, *const CUDA_EXTERNAL_MEMORY_HANDLE_DESC) -> CUresult,
    pub cuExternalMemoryGetMappedBuffer: unsafe extern "C" fn(
        *mut CUdeviceptr,
        CUexternalMemory,
        *const CUDA_EXTERNAL_MEMORY_BUFFER_DESC,
    ) -> CUresult,
    pub cuDestroyExternalMemory: unsafe extern "C" fn(CUexternalMemory) -> CUresult,
    pub cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUresult,

    // NVDEC / CUVID API
    pub cuvidCtxLockCreate: unsafe extern "C" fn(*mut CUvideoctxlock, CUcontext) -> CUresult,
    pub cuvidCtxLockDestroy: unsafe extern "C" fn(CUvideoctxlock) -> CUresult,
    pub cuvidCreateVideoParser:
        unsafe extern "C" fn(*mut CUvideoparser, *mut CUVIDPARSERPARAMS) -> CUresult,
    pub cuvidParseVideoData:
        unsafe extern "C" fn(CUvideoparser, *mut CUVIDSOURCEDATAPACKET) -> CUresult,
    pub cuvidDestroyVideoParser: unsafe extern "C" fn(CUvideoparser) -> CUresult,
    pub cuvidCreateDecoder:
        unsafe extern "C" fn(*mut CUvideodecoder, *mut CUVIDDECODECREATEINFO) -> CUresult,
    pub cuvidDecodePicture: unsafe extern "C" fn(CUvideodecoder, *mut c_void) -> CUresult,
    pub cuvidDestroyDecoder: unsafe extern "C" fn(CUvideodecoder) -> CUresult,
    pub cuvidMapVideoFrame64: unsafe extern "C" fn(
        CUvideodecoder,
        c_int,
        *mut u64,
        *mut c_uint,
        *mut CUVIDPROCPARAMS,
    ) -> CUresult,
    pub cuvidUnmapVideoFrame64: unsafe extern "C" fn(CUvideodecoder, u64) -> CUresult,
}

unsafe impl Send for NvdecLibs {}
unsafe impl Sync for NvdecLibs {}

impl NvdecLibs {
    pub fn load() -> Result<Self> {
        unsafe {
            let cuda_lib = Library::new("nvcuda.dll")
                .context("nvcuda.dll not found (NVIDIA driver required for NVDEC)")?;
            let cuvid_lib = Library::new("nvcuvid.dll")
                .context("nvcuvid.dll not found (NVIDIA driver required for NVDEC)")?;

            macro_rules! load_sym {
                ($lib:expr, $name:literal) => {
                    *$lib
                        .get($name)
                        .with_context(|| format!("Missing symbol {}", String::from_utf8_lossy($name)))?
                };
            }

            let libs = Self {
                cuInit: load_sym!(cuda_lib, b"cuInit\0"),
                cuDeviceGet: load_sym!(cuda_lib, b"cuDeviceGet\0"),
                cuDevicePrimaryCtxRetain: load_sym!(cuda_lib, b"cuDevicePrimaryCtxRetain\0"),
                cuDevicePrimaryCtxRelease: load_sym!(cuda_lib, b"cuDevicePrimaryCtxRelease_v2\0"),
                cuCtxSetCurrent: load_sym!(cuda_lib, b"cuCtxSetCurrent\0"),
                cuStreamCreate: load_sym!(cuda_lib, b"cuStreamCreate\0"),
                cuStreamDestroy: load_sym!(cuda_lib, b"cuStreamDestroy_v2\0"),
                cuStreamSynchronize: load_sym!(cuda_lib, b"cuStreamSynchronize\0"),
                cuMemcpy2DAsync: load_sym!(cuda_lib, b"cuMemcpy2DAsync_v2\0"),
                cuImportExternalMemory: load_sym!(cuda_lib, b"cuImportExternalMemory\0"),
                cuExternalMemoryGetMappedBuffer: load_sym!(
                    cuda_lib,
                    b"cuExternalMemoryGetMappedBuffer\0"
                ),
                cuDestroyExternalMemory: load_sym!(cuda_lib, b"cuDestroyExternalMemory\0"),
                cuMemFree: load_sym!(cuda_lib, b"cuMemFree_v2\0"),

                cuvidCtxLockCreate: load_sym!(cuvid_lib, b"cuvidCtxLockCreate\0"),
                cuvidCtxLockDestroy: load_sym!(cuvid_lib, b"cuvidCtxLockDestroy\0"),
                cuvidCreateVideoParser: load_sym!(cuvid_lib, b"cuvidCreateVideoParser\0"),
                cuvidParseVideoData: load_sym!(cuvid_lib, b"cuvidParseVideoData\0"),
                cuvidDestroyVideoParser: load_sym!(cuvid_lib, b"cuvidDestroyVideoParser\0"),
                cuvidCreateDecoder: load_sym!(cuvid_lib, b"cuvidCreateDecoder\0"),
                cuvidDecodePicture: load_sym!(cuvid_lib, b"cuvidDecodePicture\0"),
                cuvidDestroyDecoder: load_sym!(cuvid_lib, b"cuvidDestroyDecoder\0"),
                cuvidMapVideoFrame64: load_sym!(cuvid_lib, b"cuvidMapVideoFrame64\0"),
                cuvidUnmapVideoFrame64: load_sym!(cuvid_lib, b"cuvidUnmapVideoFrame64\0"),

                _cuda_lib: cuda_lib,
                _cuvid_lib: cuvid_lib,
            };

            let r = (libs.cuInit)(0);
            if r != CUDA_SUCCESS {
                bail!("cuInit failed with CUDA error {r}");
            }
            Ok(libs)
        }
    }
}

pub fn cu_check(res: CUresult, label: &str) -> Result<()> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else {
        bail!("CUDA/NVDEC call `{label}` failed with error code {res}")
    }
}
