use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// All 6 standard HAP video codecs supported by HAPme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HapCodec {
    /// HAP (BC1 / DXT1 RGB) - FourCC `Hap1`, 8 bytes / 4x4 block
    Hap,
    /// HAP Alpha (BC3 / DXT5 RGBA) - FourCC `Hap5`, 16 bytes / 4x4 block
    HapAlpha,
    /// HAP Q (Scaled YCoCg-DXT5) - FourCC `HapY`, 16 bytes / 4x4 block
    HapQ,
    /// HAP Q Alpha (Scaled YCoCg-DXT5 + BC4 Alpha) - FourCC `HapM`, 16+8 bytes / 4x4 block
    HapQAlpha,
    /// HAP Alpha Only (BC4 / RGTC1) - FourCC `HapA`, 8 bytes / 4x4 block
    HapAlphaOnly,
    /// HAP R (BC7 / BPTC RGBA) - FourCC `Hap7`, 16 bytes / 4x4 block
    HapR,
}

impl HapCodec {
    pub fn fourcc(self) -> [u8; 4] {
        match self {
            HapCodec::Hap => *b"Hap1",
            HapCodec::HapAlpha => *b"Hap5",
            HapCodec::HapQ => *b"HapY",
            HapCodec::HapQAlpha => *b"HapM",
            HapCodec::HapAlphaOnly => *b"HapA",
            HapCodec::HapR => *b"Hap7",
        }
    }

    pub fn from_fourcc(fourcc: [u8; 4]) -> Option<Self> {
        match &fourcc {
            b"Hap1" => Some(HapCodec::Hap),
            b"Hap5" => Some(HapCodec::HapAlpha),
            b"HapY" => Some(HapCodec::HapQ),
            b"HapM" => Some(HapCodec::HapQAlpha),
            b"HapA" => Some(HapCodec::HapAlphaOnly),
            b"Hap7" => Some(HapCodec::HapR),
            _ => None,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            HapCodec::Hap => "HAP",
            HapCodec::HapAlpha => "HAP Alpha",
            HapCodec::HapQ => "HAP Q",
            HapCodec::HapQAlpha => "HAP Q Alpha",
            HapCodec::HapAlphaOnly => "HAP Alpha Only",
            HapCodec::HapR => "HAP R",
        }
    }

    pub fn short_token(self) -> &'static str {
        match self {
            HapCodec::Hap => "HAP",
            HapCodec::HapAlpha => "HAPA",
            HapCodec::HapQ => "HAPQ",
            HapCodec::HapQAlpha => "HAPQA",
            HapCodec::HapAlphaOnly => "HAPAO",
            HapCodec::HapR => "HAPR",
        }
    }

    /// Primary texture format low-nibble per Vidvox HAP spec.
    pub fn primary_format_nibble(self) -> u8 {
        match self {
            HapCodec::Hap => 0x0B,          // RGB DXT1
            HapCodec::HapAlpha => 0x0E,     // RGBA DXT5
            HapCodec::HapQ => 0x0F,         // Scaled YCoCg DXT5
            HapCodec::HapQAlpha => 0x0F,    // Texture 0 = Scaled YCoCg DXT5
            HapCodec::HapAlphaOnly => 0x01, // Alpha RGTC1
            HapCodec::HapR => 0x0C,         // RGBA BPTC UNORM (BC7)
        }
    }

    /// Bytes per 4x4 block for primary texture.
    pub fn primary_block_bytes(self) -> usize {
        match self {
            HapCodec::Hap | HapCodec::HapAlphaOnly => 8,
            HapCodec::HapAlpha | HapCodec::HapQ | HapCodec::HapQAlpha | HapCodec::HapR => 16,
        }
    }

    /// Whether this codec preserves an alpha channel.
    pub fn has_alpha(self) -> bool {
        matches!(
            self,
            HapCodec::HapAlpha | HapCodec::HapQAlpha | HapCodec::HapAlphaOnly | HapCodec::HapR
        )
    }

    /// Whether this codec is dual-texture (HAP Q Alpha).
    pub fn is_dual_texture(self) -> bool {
        matches!(self, HapCodec::HapQAlpha)
    }
}

/// Compression speed vs visual quality preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    Fast,
    Normal,
    Slow,
}

impl QualityPreset {
    pub fn as_u32(self) -> u32 {
        match self {
            QualityPreset::Fast => 0,
            QualityPreset::Normal => 1,
            QualityPreset::Slow => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaConversion {
    Preserve,
    Discard,
    StraightToPremultiplied,
    PremultipliedToStraight,
}

impl Default for AlphaConversion {
    fn default() -> Self {
        Self::Preserve
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleFilter {
    Bilinear,
    Bicubic,
    Lanczos,
}

impl Default for ScaleFilter {
    fn default() -> Self {
        Self::Bicubic
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rotation {
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl Default for Rotation {
    fn default() -> Self {
        Self::Deg0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct TransformConfig {
    pub rotation: Rotation,
    pub flip_horizontal: bool,
    pub flip_vertical: bool,
}

impl TransformConfig {
    pub fn is_identity(&self) -> bool {
        self.rotation == Rotation::Deg0 && !self.flip_horizontal && !self.flip_vertical
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorMatrix {
    Bt709,
    Bt601,
    Bt2020,
}

impl Default for ColorMatrix {
    fn default() -> Self {
        Self::Bt709
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorRange {
    Limited,
    Full,
}

impl Default for ColorRange {
    fn default() -> Self {
        Self::Limited
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CropRegion {
    pub name: String,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub output_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ScaleConfig {
    pub width: u32,
    pub height: u32,
    pub filter: ScaleFilter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioBitDepth {
    Pcm16,
    Pcm24,
    Float32,
}

impl Default for AudioBitDepth {
    fn default() -> Self {
        Self::Pcm16
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub enabled: bool,
    pub embed_in_mov: bool,
    pub write_wav: bool,
    pub write_multi_mono_wav: bool,
    pub sample_rate: u32,
    pub bit_depth: AudioBitDepth,
    pub channels: u16,
    pub gain_db: f32,
    pub normalize_mode: Option<AudioNormalizeMode>,
    pub normalize_target_db: f32,
    pub remove_silent_tracks: bool,
    pub external_wav_path: Option<PathBuf>,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            embed_in_mov: true,
            write_wav: false,
            write_multi_mono_wav: false,
            sample_rate: 48_000,
            bit_depth: AudioBitDepth::Pcm16,
            channels: 2,
            gain_db: 0.0,
            normalize_mode: None,
            normalize_target_db: -1.0,
            remove_silent_tracks: false,
            external_wav_path: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioNormalizeMode {
    TruePeak,
    IntegratedLoudness,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeBackend {
    AutoGpu,
    CpuFallback,
}

impl Default for ComputeBackend {
    fn default() -> Self {
        Self::AutoGpu
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeConfig {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub codec: HapCodec,
    pub quality: QualityPreset,
    pub snappy: bool,
    /// Number of independent HAP compression chunks (1..=64).
    pub chunks: u32,
    pub smart_render: bool,
    pub alpha_conversion: AlphaConversion,
    pub transform: TransformConfig,
    /// Optional single or multiple crop regions (multicrop).
    pub crops: Vec<CropRegion>,
    pub scale: Option<ScaleConfig>,
    pub stretch_to_mult_4: bool,
    pub override_fps: Option<(u32, u32)>,
    pub in_frame: Option<u64>,
    pub out_frame: Option<u64>,
    pub color_matrix: Option<ColorMatrix>,
    pub color_range: Option<ColorRange>,
    pub audio: AudioConfig,
    pub backend: ComputeBackend,
    pub max_frames_limit: Option<u64>,
    pub overwrite: bool,
}

impl EncodeConfig {
    pub fn simple(input_path: PathBuf, output_path: PathBuf, codec: HapCodec) -> Self {
        Self {
            input_path,
            output_path,
            codec,
            quality: QualityPreset::Normal,
            snappy: true,
            chunks: 8,
            smart_render: false,
            alpha_conversion: AlphaConversion::Preserve,
            transform: TransformConfig::default(),
            crops: Vec::new(),
            scale: None,
            stretch_to_mult_4: false,
            override_fps: None,
            in_frame: None,
            out_frame: None,
            color_matrix: None,
            color_range: None,
            audio: AudioConfig::default(),
            backend: ComputeBackend::AutoGpu,
            max_frames_limit: None,
            overwrite: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaProbe {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frame_count: u64,
    pub duration_sec: f64,
    pub video_codec: String,
    pub pix_fmt: String,
    pub has_alpha: bool,
    pub color_matrix: ColorMatrix,
    pub color_range: ColorRange,
    pub timecode: Option<String>,
    pub is_image_sequence: bool,
    pub audio_streams: Vec<AudioStreamProbe>,
}

impl MediaProbe {
    pub fn fps_f64(&self) -> f64 {
        if self.fps_den == 0 {
            30.0
        } else {
            self.fps_num as f64 / self.fps_den as f64
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioStreamProbe {
    pub stream_index: usize,
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub channel_layout: String,
    pub bit_depth: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressUpdate {
    pub frame: u64,
    pub total_frames: u64,
    pub progress_pct: f32,
    pub step: String,
    pub elapsed_ms: u64,
    pub eta_ms: Option<u64>,
    pub process_fps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeStats {
    pub output_paths: Vec<PathBuf>,
    pub frames_encoded: u64,
    pub width: u32,
    pub height: u32,
    pub codec: HapCodec,
    pub quality: QualityPreset,
    pub smart_rendered: bool,
    pub gpu_adapter: String,
    pub elapsed_ms: u64,
    pub avg_fps: f64,
    pub output_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor_id: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartRenderCheck {
    pub eligible: bool,
    pub mode: String, // "remux" | "rechunk" | "tile_crop" | "full_encode"
    pub reasons: Vec<String>,
}

/// Round up dimension to multiple of 4 for DXT/BCn block grid.
#[inline]
pub fn align_to_4(v: u32) -> u32 {
    (v + 3) & !3
}
