pub mod bc7_verify;
pub mod cpu_fallback;
pub mod gpu;
pub mod hap_format;
pub mod media_io;
pub mod mov_demuxer;
pub mod mov_muxer;
pub mod naming;
#[cfg(windows)]
pub mod nvdec;
pub mod pipeline;
pub mod presets;
pub mod types;

pub use gpu::{list_gpu_adapters, FrameTransformSpec, GpuHapEngine, InputPixelFormat, IN_FLIGHT_SLOTS};
pub use media_io::{
    auto_detect_alpha_crop, decode_preview_frame_rgba, detect_image_sequence, export_snapshot_png,
    probe_media,
};
pub use mov_demuxer::{check_smart_render, parse_hap_mov};
pub use naming::{resolve_output_paths, NamingConfig, NamingResolution};
pub use pipeline::{encode_video, RenderControl};
pub use presets::{builtin_presets, match_conditional_preset, ConditionalRule, Preset};
pub use types::*;
