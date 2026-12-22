#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use hap_core::{
    auto_detect_alpha_crop, builtin_presets, check_smart_render, decode_preview_frame_rgba,
    encode_video, export_snapshot_png, list_gpu_adapters, match_conditional_preset, probe_media,
    resolve_output_paths, AlphaConversion, AudioConfig, ColorMatrix, ColorRange, ComputeBackend,
    ConditionalRule, CropRegion, EncodeConfig, GpuAdapterInfo, GpuHapEngine, HapCodec, MediaProbe,
    NamingConfig, Preset, QualityPreset, RenderControl, ScaleConfig, SmartRenderCheck,
    TransformConfig,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_updater::UpdaterExt;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskSettings {
    pub codec: HapCodec,
    pub quality: QualityPreset,
    pub snappy: bool,
    pub chunks: u32,
    pub smart_render: bool,
    pub alpha_conversion: AlphaConversion,
    pub transform: TransformConfig,
    pub crops: Vec<CropRegion>,
    pub scale: Option<ScaleConfig>,
    pub stretch_to_mult_4: bool,
    pub override_fps: Option<(u32, u32)>,
    pub color_matrix: Option<ColorMatrix>,
    pub color_range: Option<ColorRange>,
    pub in_frame: Option<u64>,
    pub out_frame: Option<u64>,
    pub audio: AudioConfig,
    pub naming: NamingConfig,
}

impl From<&Preset> for TaskSettings {
    fn from(p: &Preset) -> Self {
        Self {
            codec: p.codec,
            quality: p.quality,
            snappy: p.snappy,
            chunks: p.chunks,
            smart_render: p.smart_render,
            alpha_conversion: p.alpha_conversion,
            transform: TransformConfig::default(),
            crops: Vec::new(),
            scale: None,
            stretch_to_mult_4: false,
            override_fps: None,
            color_matrix: None,
            color_range: None,
            in_frame: None,
            out_frame: None,
            audio: p.audio.clone(),
            naming: p.naming.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderTask {
    pub id: String,
    pub sort_order: usize,
    pub source_path: PathBuf,
    pub filename: String,
    pub status: String, // "queued" | "running" | "paused" | "completed" | "failed" | "cancelled"
    pub preset_id: Option<String>,
    pub is_custom_modified: bool,
    pub probe: MediaProbe,
    pub settings: TaskSettings,
    pub progress_pct: f32,
    pub current_step: String,
    pub elapsed_ms: u64,
    pub eta_ms: Option<u64>,
    pub process_fps: f64,
    pub resolved_outputs: Vec<PathBuf>,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppPreferences {
    pub default_preset_opaque: String,
    pub default_preset_alpha: String,
    pub default_seq_fps_num: u32,
    pub default_seq_fps_den: u32,
    pub vfr_max_fps: u32,
    pub compute_backend: ComputeBackend,
    pub desktop_notifications: bool,
}

impl Default for AppPreferences {
    fn default() -> Self {
        Self {
            default_preset_opaque: "builtin-hapq-normal".into(),
            default_preset_alpha: "builtin-hapa-normal".into(),
            default_seq_fps_num: 30,
            default_seq_fps_den: 1,
            vfr_max_fps: 60,
            compute_backend: ComputeBackend::AutoGpu,
            desktop_notifications: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedState {
    tasks: Vec<RenderTask>,
    presets: Vec<Preset>,
    conditional_rules: Vec<ConditionalRule>,
    preferences: AppPreferences,
}

struct SharedState {
    data_path: PathBuf,
    state: Mutex<PersistedState>,
    gpu: Arc<OnceLock<Option<GpuHapEngine>>>,
    gpu_adapters: Arc<OnceLock<Vec<GpuAdapterInfo>>>,
    active_control: Mutex<Option<Arc<RenderControl>>>,
    is_running: Mutex<bool>,
}

impl SharedState {
    fn load_or_default(data_dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&data_dir);
        let data_path = data_dir.join("hapme_state.json");
        let mut persisted: PersistedState = fs::read_to_string(&data_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| PersistedState {
                tasks: Vec::new(),
                presets: builtin_presets(),
                conditional_rules: Vec::new(),
                preferences: AppPreferences::default(),
            });

        // Recover any tasks stuck in "running" from a prior crash back to "queued"
        for t in &mut persisted.tasks {
            if t.status == "running" || t.status == "paused" {
                t.status = "queued".into();
                t.progress_pct = 0.0;
                t.current_step = "Queued".into();
            }
        }
        // Ensure all built-in presets exist
        for bp in builtin_presets() {
            if !persisted.presets.iter().any(|p| p.id == bp.id) {
                persisted.presets.push(bp);
            }
        }

        Self {
            data_path,
            state: Mutex::new(persisted),
            gpu: Arc::new(OnceLock::new()),
            gpu_adapters: Arc::new(OnceLock::new()),
            active_control: Mutex::new(None),
            is_running: Mutex::new(false),
        }
    }

    fn persist_locked(&self, st: &PersistedState) {
        if let Ok(json) = serde_json::to_string_pretty(st) {
            let tmp = self.data_path.with_extension("json.tmp");
            if fs::write(&tmp, json).is_ok() {
                let _ = fs::rename(&tmp, &self.data_path);
            }
        }
    }
}

fn recompute_outputs(task: &mut RenderTask) {
    let w = task
        .settings
        .scale
        .map(|s| s.width)
        .unwrap_or(task.probe.width);
    let h = task
        .settings
        .scale
        .map(|s| s.height)
        .unwrap_or(task.probe.height);
    let res = resolve_output_paths(
        &task.source_path,
        &task.settings.naming,
        task.settings.codec,
        w,
        h,
        task.settings.chunks,
        task.settings.audio.channels,
        &task.settings.crops,
        "mov",
    );
    task.resolved_outputs = res.outputs;
}

fn build_encode_config(task: &RenderTask, backend: ComputeBackend) -> EncodeConfig {
    let out = task
        .resolved_outputs
        .first()
        .cloned()
        .unwrap_or_else(|| task.source_path.with_extension("hap.mov"));
    EncodeConfig {
        input_path: task.source_path.clone(),
        output_path: out,
        codec: task.settings.codec,
        quality: task.settings.quality,
        snappy: task.settings.snappy,
        chunks: task.settings.chunks,
        smart_render: task.settings.smart_render,
        alpha_conversion: task.settings.alpha_conversion,
        transform: task.settings.transform,
        crops: task.settings.crops.clone(),
        scale: task.settings.scale,
        stretch_to_mult_4: task.settings.stretch_to_mult_4,
        override_fps: task.settings.override_fps,
        in_frame: task.settings.in_frame,
        out_frame: task.settings.out_frame,
        color_matrix: task.settings.color_matrix,
        color_range: task.settings.color_range,
        audio: task.settings.audio.clone(),
        backend,
        max_frames_limit: None,
        overwrite: true,
    }
}

fn collect_media_paths(inputs: &[String]) -> Vec<PathBuf> {
    const EXTS: &[&str] = &[
        "mov", "mp4", "m4v", "mkv", "avi", "webm", "mxf", "mpg", "mpeg", "ts", "png", "jpg",
        "jpeg", "tif", "tiff",
    ];
    let mut out = Vec::new();
    for raw in inputs {
        let p = PathBuf::from(raw);
        if p.is_file() {
            out.push(p);
        } else if p.is_dir() {
            collect_dir_recursive(&p, EXTS, &mut out);
        }
    }
    out
}

fn collect_dir_recursive(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        let mut seq_seen_dir = false;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_dir_recursive(&p, exts, out);
            } else if p.is_file() {
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "tif" | "tiff") {
                    if !seq_seen_dir {
                        seq_seen_dir = true;
                        out.push(p);
                    }
                } else if exts.contains(&ext.as_str()) {
                    out.push(p);
                }
            }
        }
    }
}

#[derive(Serialize)]
struct ImportResponse {
    added: Vec<RenderTask>,
    skipped: Vec<SkippedItem>,
}

#[derive(Serialize)]
struct SkippedItem {
    path: String,
    reason: String,
}

#[tauri::command]
fn queue_import_paths(
    paths: Vec<String>,
    shared: State<SharedState>,
) -> Result<ImportResponse, String> {
    let candidates = collect_media_paths(&paths);
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    let seq_fps = (
        st.preferences.default_seq_fps_num,
        st.preferences.default_seq_fps_den,
    );

    let mut added = Vec::new();
    let mut skipped = Vec::new();

    for path in candidates {
        match probe_media(&path, seq_fps) {
            Ok(probe) => {
                // Evaluate Conditional Presets first, then default preset by alpha
                let matched_id = match_conditional_preset(&probe, &st.conditional_rules)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| {
                        if probe.has_alpha {
                            st.preferences.default_preset_alpha.clone()
                        } else {
                            st.preferences.default_preset_opaque.clone()
                        }
                    });

                let preset = st
                    .presets
                    .iter()
                    .find(|p| p.id == matched_id)
                    .or_else(|| st.presets.first())
                    .cloned()
                    .unwrap_or_else(|| builtin_presets().remove(0));

                let mut task = RenderTask {
                    id: Uuid::new_v4().to_string(),
                    sort_order: st.tasks.len(),
                    filename: path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("media")
                        .to_string(),
                    source_path: path,
                    status: "queued".into(),
                    preset_id: Some(preset.id.clone()),
                    is_custom_modified: false,
                    probe,
                    settings: TaskSettings::from(&preset),
                    progress_pct: 0.0,
                    current_step: "Queued".into(),
                    elapsed_ms: 0,
                    eta_ms: None,
                    process_fps: 0.0,
                    resolved_outputs: Vec::new(),
                    error_message: None,
                };
                recompute_outputs(&mut task);
                st.tasks.push(task.clone());
                added.push(task);
            }
            Err(err) => {
                skipped.push(SkippedItem {
                    path: path.display().to_string(),
                    reason: err.to_string(),
                });
            }
        }
    }

    shared.persist_locked(&st);
    Ok(ImportResponse { added, skipped })
}

#[tauri::command]
fn queue_pick_files() -> Vec<String> {
    rfd::FileDialog::new()
        .add_filter(
            "Media Files",
            &[
                "mov", "mp4", "m4v", "mkv", "avi", "webm", "mxf", "png", "jpg", "jpeg", "tif",
                "tiff",
            ],
        )
        .pick_files()
        .unwrap_or_default()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect()
}

#[tauri::command]
fn queue_pick_folder() -> Option<String> {
    rfd::FileDialog::new()
        .pick_folder()
        .map(|p| p.display().to_string())
}

#[tauri::command]
fn queue_list(shared: State<SharedState>) -> Result<Vec<RenderTask>, String> {
    let st = shared.state.lock().map_err(|e| e.to_string())?;
    Ok(st.tasks.clone())
}

#[tauri::command]
fn queue_remove(task_ids: Vec<String>, shared: State<SharedState>) -> Result<usize, String> {
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    let before = st.tasks.len();
    st.tasks
        .retain(|t| t.status == "running" || !task_ids.contains(&t.id));
    for (idx, t) in st.tasks.iter_mut().enumerate() {
        t.sort_order = idx;
    }
    let removed = before - st.tasks.len();
    shared.persist_locked(&st);
    Ok(removed)
}

#[tauri::command]
fn queue_reset_tasks(task_ids: Vec<String>, shared: State<SharedState>) -> Result<(), String> {
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    for t in &mut st.tasks {
        if task_ids.contains(&t.id) && t.status != "running" {
            t.status = "queued".into();
            t.progress_pct = 0.0;
            t.current_step = "Queued".into();
            t.elapsed_ms = 0;
            t.eta_ms = None;
            t.process_fps = 0.0;
            t.error_message = None;
        }
    }
    shared.persist_locked(&st);
    Ok(())
}

#[derive(Deserialize)]
struct TaskUpdateRequest {
    task_ids: Vec<String>,
    preset_id: Option<String>,
    settings: TaskSettings,
    is_custom_modified: bool,
}

#[derive(Serialize)]
struct TaskUpdateResponse {
    tasks: Vec<RenderTask>,
    smart_render: Option<SmartRenderCheck>,
}

#[tauri::command]
fn task_update_batch(
    req: TaskUpdateRequest,
    shared: State<SharedState>,
) -> Result<TaskUpdateResponse, String> {
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    let backend = st.preferences.compute_backend;
    let mut updated = Vec::new();
    let mut sr_check = None;

    for t in &mut st.tasks {
        if req.task_ids.contains(&t.id) {
            t.settings = req.settings.clone();
            t.preset_id = req.preset_id.clone();
            t.is_custom_modified = req.is_custom_modified;
            recompute_outputs(t);
            if sr_check.is_none() {
                let cfg = build_encode_config(t, backend);
                sr_check = Some(check_smart_render(&cfg));
            }
            updated.push(t.clone());
        }
    }
    shared.persist_locked(&st);
    Ok(TaskUpdateResponse {
        tasks: updated,
        smart_render: sr_check,
    })
}

#[tauri::command]
fn task_apply_preset(
    task_id: String,
    preset_id: String,
    shared: State<SharedState>,
) -> Result<RenderTask, String> {
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    let preset = st
        .presets
        .iter()
        .find(|p| p.id == preset_id)
        .cloned()
        .ok_or_else(|| "Preset not found".to_string())?;
    let task = st
        .tasks
        .iter_mut()
        .find(|t| t.id == task_id)
        .ok_or_else(|| "Task not found".to_string())?;
    task.preset_id = Some(preset.id.clone());
    task.is_custom_modified = false;
    task.settings = TaskSettings::from(&preset);
    recompute_outputs(task);
    let cloned = task.clone();
    shared.persist_locked(&st);
    Ok(cloned)
}

#[derive(Serialize)]
struct PreviewFrameResponse {
    width: u32,
    height: u32,
    data_url: String,
    frame_index: u64,
}

#[tauri::command]
fn preview_decode_frame(
    task_id: String,
    frame_index: u64,
    max_dim: u32,
    shared: State<SharedState>,
) -> Result<PreviewFrameResponse, String> {
    let (src_path, probe) = {
        let st = shared.state.lock().map_err(|e| e.to_string())?;
        let t = st
            .tasks
            .iter()
            .find(|t| t.id == task_id)
            .ok_or_else(|| "Task not found".to_string())?;
        (t.source_path.clone(), t.probe.clone())
    };
    let (w, h, rgba) =
        decode_preview_frame_rgba(&src_path, &probe, frame_index, max_dim.max(320))
            .map_err(|e| e.to_string())?;
    let img = image::RgbaImage::from_raw(w, h, rgba).ok_or("Invalid RGBA frame buffer")?;
    let mut png_bytes = Cursor::new(Vec::new());
    img.write_to(&mut png_bytes, image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    let b64 = BASE64.encode(png_bytes.into_inner());
    Ok(PreviewFrameResponse {
        width: w,
        height: h,
        data_url: format!("data:image/png;base64,{b64}"),
        frame_index,
    })
}

#[tauri::command]
fn preview_snapshot(
    task_id: String,
    frame_index: u64,
    shared: State<SharedState>,
) -> Result<Option<String>, String> {
    let (src_path, probe, stem) = {
        let st = shared.state.lock().map_err(|e| e.to_string())?;
        let t = st
            .tasks
            .iter()
            .find(|t| t.id == task_id)
            .ok_or_else(|| "Task not found".to_string())?;
        let stem = t
            .source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("snapshot")
            .to_string();
        (t.source_path.clone(), t.probe.clone(), stem)
    };
    let Some(out_path) = rfd::FileDialog::new()
        .set_file_name(format!("{stem}_f{frame_index:05}.png"))
        .add_filter("PNG Image", &["png"])
        .save_file()
    else {
        return Ok(None);
    };
    export_snapshot_png(&src_path, &probe, frame_index, &out_path).map_err(|e| e.to_string())?;
    Ok(Some(out_path.display().to_string()))
}

#[derive(Serialize)]
struct CropRectDto {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[tauri::command]
fn crop_auto_detect(
    task_id: String,
    snap_mult_4: bool,
    shared: State<SharedState>,
) -> Result<CropRectDto, String> {
    let (src_path, probe) = {
        let st = shared.state.lock().map_err(|e| e.to_string())?;
        let t = st
            .tasks
            .iter()
            .find(|t| t.id == task_id)
            .ok_or_else(|| "Task not found".to_string())?;
        (t.source_path.clone(), t.probe.clone())
    };
    let (x, y, width, height) =
        auto_detect_alpha_crop(&src_path, &probe, 8, snap_mult_4).map_err(|e| e.to_string())?;
    Ok(CropRectDto {
        x,
        y,
        width,
        height,
    })
}

#[tauri::command]
fn queue_start(app: AppHandle, shared: State<SharedState>) -> Result<bool, String> {
    {
        let mut running = shared.is_running.lock().map_err(|e| e.to_string())?;
        if *running {
            // If paused, resume!
            if let Some(ref ctrl) = *shared.active_control.lock().map_err(|e| e.to_string())? {
                ctrl.paused.store(false, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(true);
        }
        *running = true;
    }

    let ctrl = RenderControl::new();
    {
        let mut ac = shared.active_control.lock().map_err(|e| e.to_string())?;
        *ac = Some(Arc::clone(&ctrl));
    }

    let app_handle = app.clone();
    thread::spawn(move || {
        loop {
            if ctrl.is_cancelled() {
                break;
            }
            let next_job = {
                let state_ref = app_handle.state::<SharedState>();
                let mut st = state_ref.state.lock().unwrap();
                let backend = st.preferences.compute_backend;
                let found = st.tasks.iter_mut().find(|t| t.status == "queued");
                if let Some(t) = found {
                    t.status = "running".into();
                    t.progress_pct = 0.0;
                    t.current_step = "Starting GPU pipeline...".into();
                    t.error_message = None;
                    let cfg = build_encode_config(t, backend);
                    let id = t.id.clone();
                    state_ref.persist_locked(&st);
                    Some((id, cfg))
                } else {
                    None
                }
            };

            let Some((task_id, cfg)) = next_job else {
                break;
            };

            let _ = app_handle.emit(
                "render:status",
                serde_json::json!({ "task_id": task_id, "status": "running" }),
            );

            let gpu_cell = Arc::clone(&app_handle.state::<SharedState>().gpu);
            let gpu_opt = gpu_cell.get_or_init(|| GpuHapEngine::new().ok());
            let app_prog = app_handle.clone();
            let tid_prog = task_id.clone();

            let result = encode_video(&cfg, gpu_opt.as_ref(), Arc::clone(&ctrl), |p| {
                {
                    let state_ref = app_prog.state::<SharedState>();
                    if let Ok(mut st) = state_ref.state.lock() {
                        if let Some(t) = st.tasks.iter_mut().find(|x| x.id == tid_prog) {
                            t.progress_pct = p.progress_pct;
                            t.current_step = p.step.clone();
                            t.elapsed_ms = p.elapsed_ms;
                            t.eta_ms = p.eta_ms;
                            t.process_fps = p.process_fps;
                        }
                    };
                }
                let _ = app_prog.emit(
                    "render:progress",
                    serde_json::json!({
                        "task_id": tid_prog,
                        "progress_pct": p.progress_pct,
                        "step": p.step,
                        "elapsed_ms": p.elapsed_ms,
                        "eta_ms": p.eta_ms,
                        "process_fps": p.process_fps,
                    }),
                );
            });

            {
                let state_ref = app_handle.state::<SharedState>();
                let mut st = state_ref.state.lock().unwrap();
                if let Some(t) = st.tasks.iter_mut().find(|x| x.id == task_id) {
                    match result {
                        Ok(stats) => {
                            t.status = "completed".into();
                            t.progress_pct = 100.0;
                            t.current_step = format!(
                                "Done — {:.1} fps ({:.1} MB){}",
                                stats.avg_fps,
                                stats.output_bytes as f64 / (1024.0 * 1024.0),
                                if stats.smart_rendered { " [Smart]" } else { "" }
                            );
                            t.elapsed_ms = stats.elapsed_ms;
                            t.eta_ms = Some(0);
                            t.process_fps = stats.avg_fps;
                            t.resolved_outputs = stats.output_paths.clone();
                            let _ = app_handle.emit(
                                "render:status",
                                serde_json::json!({
                                    "task_id": task_id,
                                    "status": "completed",
                                    "stats": stats
                                }),
                            );
                        }
                        Err(err) => {
                            if ctrl.is_cancelled() {
                                t.status = "cancelled".into();
                                t.current_step = "Cancelled".into();
                            } else {
                                t.status = "failed".into();
                                t.current_step = "Failed".into();
                                t.error_message = Some(err.to_string());
                            }
                            let _ = app_handle.emit(
                                "render:status",
                                serde_json::json!({
                                    "task_id": task_id,
                                    "status": t.status,
                                    "error": err.to_string()
                                }),
                            );
                        }
                    };
                }
                state_ref.persist_locked(&st);
            }
        }

        let state_ref = app_handle.state::<SharedState>();
        *state_ref.is_running.lock().unwrap() = false;
        *state_ref.active_control.lock().unwrap() = None;
        let _ = app_handle.emit("queue:idle", true);
    });

    Ok(true)
}

#[tauri::command]
fn queue_pause(shared: State<SharedState>) -> Result<bool, String> {
    if let Some(ref ctrl) = *shared.active_control.lock().map_err(|e| e.to_string())? {
        let was_paused = ctrl.paused.load(std::sync::atomic::Ordering::Relaxed);
        ctrl.paused
            .store(!was_paused, std::sync::atomic::Ordering::Relaxed);
        return Ok(!was_paused);
    }
    Ok(false)
}

#[tauri::command]
fn queue_stop(shared: State<SharedState>) -> Result<bool, String> {
    if let Some(ref ctrl) = *shared.active_control.lock().map_err(|e| e.to_string())? {
        ctrl.cancelled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        ctrl.paused
            .store(false, std::sync::atomic::Ordering::Relaxed);
        return Ok(true);
    }
    Ok(false)
}

#[tauri::command]
fn preset_list(shared: State<SharedState>) -> Result<Vec<Preset>, String> {
    let st = shared.state.lock().map_err(|e| e.to_string())?;
    Ok(st.presets.clone())
}

#[tauri::command]
fn preset_save(preset: Preset, shared: State<SharedState>) -> Result<Preset, String> {
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    let mut saved = preset;
    if saved.id.is_empty() {
        saved.id = Uuid::new_v4().to_string();
    }
    saved.is_builtin = false;
    if let Some(existing) = st.presets.iter_mut().find(|p| p.id == saved.id) {
        *existing = saved.clone();
    } else {
        st.presets.push(saved.clone());
    }
    shared.persist_locked(&st);
    Ok(saved)
}

#[tauri::command]
fn preset_delete(id: String, shared: State<SharedState>) -> Result<bool, String> {
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    let before = st.presets.len();
    st.presets.retain(|p| p.is_builtin || p.id != id);
    shared.persist_locked(&st);
    Ok(st.presets.len() < before)
}

#[tauri::command]
fn conditional_rules_list(shared: State<SharedState>) -> Result<Vec<ConditionalRule>, String> {
    let st = shared.state.lock().map_err(|e| e.to_string())?;
    Ok(st.conditional_rules.clone())
}

#[tauri::command]
fn conditional_rules_save(
    rules: Vec<ConditionalRule>,
    shared: State<SharedState>,
) -> Result<Vec<ConditionalRule>, String> {
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    st.conditional_rules = rules.clone();
    shared.persist_locked(&st);
    Ok(rules)
}

#[derive(Serialize)]
struct PreferencesPayload {
    preferences: AppPreferences,
    gpu_adapters: Vec<GpuAdapterInfo>,
    active_gpu: Option<GpuAdapterInfo>,
    gpu_ready: bool,
}

#[tauri::command]
fn preferences_get(shared: State<SharedState>) -> Result<PreferencesPayload, String> {
    let st = shared.state.lock().map_err(|e| e.to_string())?;
    let gpu_slot = shared.gpu.get();
    let adapters_slot = shared.gpu_adapters.get();
    let active_gpu = gpu_slot
        .and_then(|opt| opt.as_ref())
        .map(|g| g.adapter_info.clone());
    let gpu_adapters = adapters_slot.cloned().unwrap_or_default();
    Ok(PreferencesPayload {
        preferences: st.preferences.clone(),
        gpu_adapters,
        active_gpu,
        gpu_ready: gpu_slot.is_some() && adapters_slot.is_some(),
    })
}

#[tauri::command]
fn preferences_set(
    preferences: AppPreferences,
    shared: State<SharedState>,
) -> Result<AppPreferences, String> {
    let mut st = shared.state.lock().map_err(|e| e.to_string())?;
    st.preferences = preferences.clone();
    shared.persist_locked(&st);
    Ok(preferences)
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateCheckDto {
    pub available: bool,
    pub current_version: String,
    pub version: Option<String>,
    pub notes: Option<String>,
    pub date: Option<String>,
}

#[tauri::command]
async fn updater_check(app: AppHandle) -> Result<UpdateCheckDto, String> {
    let current_version = app.package_info().version.to_string();
    let updater = app.updater().map_err(|e| e.to_string())?;
    match updater.check().await {
        Ok(Some(upd)) => Ok(UpdateCheckDto {
            available: true,
            current_version,
            version: Some(upd.version),
            notes: upd.body,
            date: upd.date.map(|d| d.to_string()),
        }),
        Ok(None) => Ok(UpdateCheckDto {
            available: false,
            current_version,
            version: None,
            notes: None,
            date: None,
        }),
        Err(e) => Err(e.to_string()),
    }
}

#[tauri::command]
async fn updater_install(app: AppHandle) -> Result<bool, String> {
    let updater = app.updater().map_err(|e| e.to_string())?;
    let Some(upd) = updater.check().await.map_err(|e| e.to_string())? else {
        return Ok(false);
    };
    let app_dl = app.clone();
    let app_inst = app.clone();
    let mut downloaded: u64 = 0;

    upd.download_and_install(
        move |chunk_len, content_len| {
            downloaded += chunk_len as u64;
            let pct = content_len
                .filter(|&t| t > 0)
                .map(|t| ((downloaded as f64 / t as f64) * 100.0).min(100.0) as f32)
                .unwrap_or(0.0);
            let _ = app_dl.emit(
                "updater:progress",
                serde_json::json!({
                    "stage": "downloading",
                    "downloaded": downloaded,
                    "total": content_len,
                    "pct": pct,
                }),
            );
        },
        move || {
            let _ = app_inst.emit(
                "updater:progress",
                serde_json::json!({
                    "stage": "installing",
                    "pct": 100.0,
                }),
            );
        },
    )
    .await
    .map_err(|e| e.to_string())?;

    app.restart();
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| PathBuf::from(".hapme_data"));
            let shared = SharedState::load_or_default(data_dir);
            let gpu_cell = Arc::clone(&shared.gpu);
            let adapters_cell = Arc::clone(&shared.gpu_adapters);
            app.manage(shared);

            // Warm up GPU compute pipelines, CUDA/NVDEC context, and adapter list off the startup critical path
            let app_gpu = app.handle().clone();
            thread::spawn(move || {
                let gpu_opt = gpu_cell.get_or_init(|| GpuHapEngine::new().ok());
                let adapters = adapters_cell.get_or_init(list_gpu_adapters);
                let active_gpu = gpu_opt.as_ref().map(|g| g.adapter_info.clone());
                let _ = app_gpu.emit(
                    "gpu:ready",
                    serde_json::json!({
                        "active_gpu": active_gpu,
                        "gpu_adapters": adapters,
                    }),
                );
            });

            // Fit compact initial window cleanly to the active monitor's OS scaling & work area
            if let Some(win) = app.get_webview_window("main") {
                if let Ok(Some(mon)) = win.current_monitor() {
                    let scale = mon.scale_factor().max(1.0);
                    let work = mon.work_area();
                    let avail_w = (work.size.width as f64) / scale;
                    let avail_h = (work.size.height as f64) / scale;

                    let min_w = 760.0_f64.min((avail_w * 0.9).floor()).max(560.0);
                    let min_h = 520.0_f64.min((avail_h * 0.9).floor()).max(420.0);
                    let target_w = 960.0_f64.min((avail_w * 0.85).floor()).max(min_w);
                    let target_h = 620.0_f64.min((avail_h * 0.85).floor()).max(min_h);

                    let _ = win.set_min_size(Some(tauri::LogicalSize::new(min_w, min_h)));
                    let _ = win.set_size(tauri::LogicalSize::new(target_w, target_h));
                    let _ = win.center();
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            queue_import_paths,
            queue_pick_files,
            queue_pick_folder,
            queue_list,
            queue_remove,
            queue_reset_tasks,
            task_update_batch,
            task_apply_preset,
            preview_decode_frame,
            preview_snapshot,
            crop_auto_detect,
            queue_start,
            queue_pause,
            queue_stop,
            preset_list,
            preset_save,
            preset_delete,
            conditional_rules_list,
            conditional_rules_save,
            preferences_get,
            preferences_set,
            updater_check,
            updater_install,
        ])
        .run(tauri::generate_context!())
        .expect("error while running HAPme");
}
