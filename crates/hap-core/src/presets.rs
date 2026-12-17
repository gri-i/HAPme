use crate::naming::NamingConfig;
use crate::types::{AlphaConversion, AudioConfig, HapCodec, MediaProbe, QualityPreset};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Preset {
    pub id: String,
    pub name: String,
    pub is_builtin: bool,
    pub ui_level_hint: String, // "basic" | "advanced" | "expert"
    pub codec: HapCodec,
    pub quality: QualityPreset,
    pub snappy: bool,
    pub chunks: u32,
    pub smart_render: bool,
    pub alpha_conversion: AlphaConversion,
    pub audio: AudioConfig,
    pub naming: NamingConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionalRule {
    pub id: String,
    pub priority: i32,
    pub name: String,
    pub enabled: bool,
    pub has_alpha: Option<bool>,
    pub min_width: Option<u32>,
    pub max_width: Option<u32>,
    pub codec_in: Vec<String>,
    pub filename_regex: Option<String>,
    pub preset_id: String,
}

pub fn builtin_presets() -> Vec<Preset> {
    vec![
        Preset {
            id: "builtin-hap-normal".into(),
            name: "HAP — Fast Playback (Normal)".into(),
            is_builtin: true,
            ui_level_hint: "basic".into(),
            codec: HapCodec::Hap,
            quality: QualityPreset::Normal,
            snappy: true,
            chunks: 8,
            smart_render: false,
            alpha_conversion: AlphaConversion::Discard,
            audio: AudioConfig::default(),
            naming: NamingConfig::default(),
        },
        Preset {
            id: "builtin-hapa-normal".into(),
            name: "HAP Alpha — Transparent Overlay".into(),
            is_builtin: true,
            ui_level_hint: "basic".into(),
            codec: HapCodec::HapAlpha,
            quality: QualityPreset::Normal,
            snappy: true,
            chunks: 8,
            smart_render: false,
            alpha_conversion: AlphaConversion::Preserve,
            audio: AudioConfig::default(),
            naming: NamingConfig::default(),
        },
        Preset {
            id: "builtin-hapq-normal".into(),
            name: "HAP Q — High Quality Show Master".into(),
            is_builtin: true,
            ui_level_hint: "basic".into(),
            codec: HapCodec::HapQ,
            quality: QualityPreset::Normal,
            snappy: true,
            chunks: 12,
            smart_render: false,
            alpha_conversion: AlphaConversion::Discard,
            audio: AudioConfig::default(),
            naming: NamingConfig::default(),
        },
        Preset {
            id: "builtin-hapqa-normal".into(),
            name: "HAP Q Alpha — High Quality + Alpha".into(),
            is_builtin: true,
            ui_level_hint: "advanced".into(),
            codec: HapCodec::HapQAlpha,
            quality: QualityPreset::Normal,
            snappy: true,
            chunks: 12,
            smart_render: false,
            alpha_conversion: AlphaConversion::Preserve,
            audio: AudioConfig::default(),
            naming: NamingConfig::default(),
        },
        Preset {
            id: "builtin-hapr-normal".into(),
            name: "HAP R (BC7) — Reference Mastering".into(),
            is_builtin: true,
            ui_level_hint: "advanced".into(),
            codec: HapCodec::HapR,
            quality: QualityPreset::Normal,
            snappy: true,
            chunks: 16,
            smart_render: false,
            alpha_conversion: AlphaConversion::Preserve,
            audio: AudioConfig::default(),
            naming: NamingConfig::default(),
        },
        Preset {
            id: "builtin-hapao-normal".into(),
            name: "HAP Alpha Only — Matte Channel".into(),
            is_builtin: true,
            ui_level_hint: "expert".into(),
            codec: HapCodec::HapAlphaOnly,
            quality: QualityPreset::Normal,
            snappy: true,
            chunks: 8,
            smart_render: false,
            alpha_conversion: AlphaConversion::Preserve,
            audio: AudioConfig {
                enabled: false,
                ..AudioConfig::default()
            },
            naming: NamingConfig::default(),
        },
    ]
}

/// Evaluate conditional rules in priority order and return the first matching preset ID.
pub fn match_conditional_preset<'a>(
    probe: &MediaProbe,
    rules: &'a [ConditionalRule],
) -> Option<&'a str> {
    let mut sorted: Vec<&ConditionalRule> = rules.iter().filter(|r| r.enabled).collect();
    sorted.sort_by_key(|r| r.priority);

    let filename = probe
        .path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    for rule in sorted {
        if let Some(req_alpha) = rule.has_alpha {
            if probe.has_alpha != req_alpha {
                continue;
            }
        }
        if let Some(min_w) = rule.min_width {
            if probe.width < min_w {
                continue;
            }
        }
        if let Some(max_w) = rule.max_width {
            if probe.width > max_w {
                continue;
            }
        }
        if !rule.codec_in.is_empty()
            && !rule
                .codec_in
                .iter()
                .any(|c| c.eq_ignore_ascii_case(&probe.video_codec))
        {
            continue;
        }
        if let Some(ref pat) = rule.filename_regex {
            if !pat.is_empty() {
                let matched = regex::Regex::new(pat)
                    .map(|re| re.is_match(filename))
                    .unwrap_or(false);
                if !matched {
                    continue;
                }
            }
        }
        return Some(&rule.preset_id);
    }
    None
}
