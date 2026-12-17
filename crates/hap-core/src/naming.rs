use crate::types::{CropRegion, HapCodec};
use chrono::Local;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamingConfig {
    pub use_source_folder: bool,
    pub target_folder: Option<PathBuf>,
    pub retain_parent_folders: u32,
    pub pattern: String,
    pub replace_from: String,
    pub replace_to: String,
    pub keep_versioning_at_end: bool,
}

impl Default for NamingConfig {
    fn default() -> Self {
        Self {
            use_source_folder: true,
            target_folder: None,
            retain_parent_folders: 0,
            pattern: "[src_name]_[codec]".into(),
            replace_from: String::new(),
            replace_to: String::new(),
            keep_versioning_at_end: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamingResolution {
    pub outputs: Vec<PathBuf>,
    pub collisions: Vec<String>,
}

pub fn resolve_output_paths(
    source_path: &Path,
    naming: &NamingConfig,
    codec: HapCodec,
    width: u32,
    height: u32,
    chunks: u32,
    audio_channels: u16,
    crops: &[CropRegion],
    ext: &str,
) -> NamingResolution {
    let now = Local::now();
    let date_str = now.format("%Y%m%d").to_string();
    let hour_str = now.format("%H%M%S").to_string();

    let src_stem = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("render");

    // Extract optional trailing version tag `_v01` if keep_versioning_at_end is enabled
    let (base_stem, version_suffix) = if naming.keep_versioning_at_end {
        split_trailing_version(src_stem)
    } else {
        (src_stem.to_string(), String::new())
    };

    let base_dir = if naming.use_source_folder {
        source_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        let mut dir = naming
            .target_folder
            .clone()
            .unwrap_or_else(|| source_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf());
        if naming.retain_parent_folders > 0 {
            let ancestors: Vec<&std::ffi::OsStr> = source_path
                .parent()
                .map(|p| {
                    p.components()
                        .filter_map(|c| match c {
                            std::path::Component::Normal(s) => Some(s),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let take = (naming.retain_parent_folders as usize).min(ancestors.len());
            for comp in &ancestors[ancestors.len() - take..] {
                dir.push(comp);
            }
        }
        dir
    };

    let mut outputs = Vec::new();
    let mut seen = HashSet::new();
    let mut collisions = Vec::new();

    let effective_crops: Vec<(String, usize, u32, u32)> = if crops.is_empty() {
        vec![(String::new(), 0, width, height)]
    } else {
        crops
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.clone(), i + 1, c.width, c.height))
            .collect()
    };

    for (crop_name, crop_idx, cw, ch) in effective_crops {
        let mut name = naming.pattern.clone();
        name = name.replace("[src_name]", &base_stem);
        name = name.replace("[codec]", codec.short_token());
        name = name.replace("[width]", &cw.to_string());
        name = name.replace("[height]", &ch.to_string());
        name = name.replace("[resolution]", &format!("{cw}x{ch}"));
        name = name.replace("[chunks]", &format!("c{chunks}"));
        name = name.replace("[channels]", &format!("{audio_channels}ch"));
        name = name.replace("[date]", &date_str);
        name = name.replace("[hour]", &hour_str);
        name = name.replace("[crop_name]", &crop_name);
        name = name.replace("[crop_index]", &format!("{crop_idx:02}"));

        if !naming.replace_from.is_empty() {
            name = name.replace(&naming.replace_from, &naming.replace_to);
        }
        if !version_suffix.is_empty() {
            name.push_str(&version_suffix);
        }

        // Sanitize invalid Windows/macOS filename characters
        let sanitized: String = name
            .chars()
            .map(|c| {
                if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
                    '_'
                } else {
                    c
                }
            })
            .collect();

        let filename = format!("{}.{ext}", sanitized.trim_end_matches('_'));
        let full = base_dir.join(filename);
        let key = full.to_string_lossy().to_ascii_lowercase();
        if !seen.insert(key) {
            collisions.push(full.display().to_string());
        }
        outputs.push(full);
    }

    NamingResolution {
        outputs,
        collisions,
    }
}

fn split_trailing_version(stem: &str) -> (String, String) {
    if let Ok(re) = regex::Regex::new(r"^(.*?)([_\-\.]v\d+)$") {
        if let Some(caps) = re.captures(stem) {
            return (caps[1].to_string(), caps[2].to_string());
        }
    }
    (stem.to_string(), String::new())
}
