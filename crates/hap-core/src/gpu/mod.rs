use crate::types::{
    align_to_4, AlphaConversion, ColorMatrix, ColorRange, GpuAdapterInfo, HapCodec, QualityPreset,
    Rotation, ScaleFilter, TransformConfig,
};
use anyhow::{anyhow, bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use std::sync::mpsc;
#[cfg(windows)]
use std::sync::Arc;

#[cfg(windows)]
use crate::nvdec::{interop::SharedCudaVulkanBuffer, NvdecRuntime};

pub const IN_FLIGHT_SLOTS: usize = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PreprocessUniform {
    pub src_w: u32,
    pub src_h: u32,
    pub src_format: u32, // 0=RGBA8, 1=NV12, 2=YUV420P, 3=YUV422P
    pub color_matrix: u32,
    pub color_range: u32,
    pub alpha_mode: u32,
    pub rotation: u32,
    pub flip_flags: u32,
    pub crop_x: u32,
    pub crop_y: u32,
    pub crop_w: u32,
    pub crop_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub aligned_w: u32,
    pub aligned_h: u32,
    pub scale_filter: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct EncodeUniform {
    pub width: u32,
    pub height: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub quality: u32,
    pub row_offset: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputPixelFormat {
    Rgba8 = 0,
    Nv12 = 1,
    Yuv420p = 2,
    Yuv422p = 3,
    P016 = 4,
    Bc1 = 5,
    Bc3 = 6,
    YcocgDxt5 = 7,
}

impl InputPixelFormat {
    pub fn frame_bytes(self, w: u32, h: u32) -> usize {
        let w = w as usize;
        let h = h as usize;
        match self {
            InputPixelFormat::Rgba8 => w * h * 4,
            InputPixelFormat::Nv12 | InputPixelFormat::Yuv420p => {
                w * h + 2 * ((w + 1) / 2) * ((h + 1) / 2)
            }
            InputPixelFormat::Yuv422p => w * h + 2 * ((w + 1) / 2) * h,
            InputPixelFormat::P016 => (w * h + 2 * ((w + 1) / 2) * ((h + 1) / 2)) * 2,
            InputPixelFormat::Bc1 => ((w + 3) / 4) * ((h + 3) / 4) * 8,
            InputPixelFormat::Bc3 | InputPixelFormat::YcocgDxt5 => {
                ((w + 3) / 4) * ((h + 3) / 4) * 16
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FrameTransformSpec {
    pub src_w: u32,
    pub src_h: u32,
    pub src_format: InputPixelFormat,
    pub color_matrix: ColorMatrix,
    pub color_range: ColorRange,
    pub alpha_conversion: AlphaConversion,
    pub transform: TransformConfig,
    pub crop_x: u32,
    pub crop_y: u32,
    pub crop_w: u32,
    pub crop_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub scale_filter: ScaleFilter,
}

impl FrameTransformSpec {
    pub fn identity_rgba(w: u32, h: u32) -> Self {
        Self {
            src_w: w,
            src_h: h,
            src_format: InputPixelFormat::Rgba8,
            color_matrix: ColorMatrix::Bt709,
            color_range: ColorRange::Full,
            alpha_conversion: AlphaConversion::Preserve,
            transform: TransformConfig::default(),
            crop_x: 0,
            crop_y: 0,
            crop_w: w,
            crop_h: h,
            out_w: w,
            out_h: h,
            scale_filter: ScaleFilter::Bicubic,
        }
    }

    pub fn is_noop_rgba(&self) -> bool {
        self.src_format == InputPixelFormat::Rgba8
            && self.alpha_conversion == AlphaConversion::Preserve
            && self.transform.is_identity()
            && self.crop_x == 0
            && self.crop_y == 0
            && self.crop_w == self.src_w
            && self.crop_h == self.src_h
            && self.out_w == self.src_w
            && self.out_h == self.src_h
            && self.src_w % 4 == 0
            && self.src_h % 4 == 0
    }

    pub fn to_uniform(&self) -> PreprocessUniform {
        let aligned_w = align_to_4(self.out_w);
        let aligned_h = align_to_4(self.out_h);
        let flip_flags = u32::from(self.transform.flip_horizontal)
            | (u32::from(self.transform.flip_vertical) << 1);
        PreprocessUniform {
            src_w: self.src_w,
            src_h: self.src_h,
            src_format: self.src_format as u32,
            color_matrix: match self.color_matrix {
                ColorMatrix::Bt709 => 0,
                ColorMatrix::Bt601 => 1,
                ColorMatrix::Bt2020 => 2,
            },
            color_range: match self.color_range {
                ColorRange::Limited => 0,
                ColorRange::Full => 1,
            },
            alpha_mode: match self.alpha_conversion {
                AlphaConversion::Preserve => 0,
                AlphaConversion::Discard => 1,
                AlphaConversion::StraightToPremultiplied => 2,
                AlphaConversion::PremultipliedToStraight => 3,
            },
            rotation: match self.transform.rotation {
                Rotation::Deg0 => 0,
                Rotation::Deg90 => 1,
                Rotation::Deg180 => 2,
                Rotation::Deg270 => 3,
            },
            flip_flags,
            crop_x: self.crop_x,
            crop_y: self.crop_y,
            crop_w: self.crop_w,
            crop_h: self.crop_h,
            out_w: self.out_w,
            out_h: self.out_h,
            aligned_w,
            aligned_h,
            scale_filter: match self.scale_filter {
                ScaleFilter::Bilinear => 0,
                ScaleFilter::Bicubic => 1,
                ScaleFilter::Lanczos => 2,
            },
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

pub fn list_gpu_adapters() -> Vec<GpuAdapterInfo> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..Default::default()
    });
    instance
        .enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12)
        .into_iter()
        .map(|a| {
            let info = a.get_info();
            GpuAdapterInfo {
                name: info.name,
                backend: format!("{:?}", info.backend),
                device_type: format!("{:?}", info.device_type),
                vendor_id: info.vendor,
            }
        })
        .collect()
}

pub struct GpuHapEngine {
    pub adapter_info: GpuAdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    #[cfg(windows)]
    nvdec: Option<Arc<NvdecRuntime>>,

    preprocess_pipeline: wgpu::ComputePipeline,
    preprocess_bgl: wgpu::BindGroupLayout,

    dxt_bgl: wgpu::BindGroupLayout,
    bc1_pipeline: wgpu::ComputePipeline,
    bc3_pipeline: wgpu::ComputePipeline,
    bc4_pipeline: wgpu::ComputePipeline,
    ycocg_pipeline: wgpu::ComputePipeline,
    ycocg_alpha_pipeline: wgpu::ComputePipeline,

    bc7_bgl: wgpu::BindGroupLayout,
    bc7_pipeline: wgpu::ComputePipeline,
}

impl GpuHapEngine {
    pub fn new() -> Result<Self> {
        let dbg = std::env::var("HAP_DEBUG").is_ok();
        let backends = wgpu::Backends::from_env()
            .unwrap_or(wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12);
        if dbg { eprintln!("[gpu] creating instance backends={backends:?}"); }
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        if dbg { eprintln!("[gpu] requesting adapter..."); }
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow!("No high-performance Vulkan/Metal/DX12 GPU adapter found"))?;

        let raw_info = adapter.get_info();
        if dbg { eprintln!("[gpu] adapter: {} ({:?})", raw_info.name, raw_info.backend); }
        let adapter_info = GpuAdapterInfo {
            name: raw_info.name.clone(),
            backend: format!("{:?}", raw_info.backend),
            device_type: format!("{:?}", raw_info.device_type),
            vendor_id: raw_info.vendor,
        };

        // Request adapter's max storage buffer limits so 4K/8K frames fit in a single buffer.
        let adapter_limits = adapter.limits();
        let mut required_limits = wgpu::Limits::default();
        required_limits.max_storage_buffer_binding_size =
            adapter_limits.max_storage_buffer_binding_size.min(512 * 1024 * 1024);
        required_limits.max_buffer_size =
            adapter_limits.max_buffer_size.min(512 * 1024 * 1024);

        if dbg { eprintln!("[gpu] requesting device..."); }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("hapme-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .context("Failed to initialize wgpu device")?;

        // Compile WGSL shader modules once
        if dbg { eprintln!("[gpu] compiling preprocess.wgsl..."); }
        let preprocess_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("preprocess.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/preprocess.wgsl").into()),
        });
        if dbg { eprintln!("[gpu] compiling bc_dxt.wgsl..."); }
        let dxt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bc_dxt.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bc_dxt.wgsl").into()),
        });
        if dbg { eprintln!("[gpu] compiling bc7.wgsl..."); }
        let bc7_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bc7.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bc7.wgsl").into()),
        });
        if dbg { eprintln!("[gpu] creating compute pipelines..."); }

        // Preprocess pipeline
        let preprocess_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preprocess_bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro_entry(1),
                storage_rw_entry(2),
            ],
        });
        let preprocess_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("preprocess_pl"),
            bind_group_layouts: &[&preprocess_bgl],
            push_constant_ranges: &[],
        });
        let preprocess_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("preprocess_pipeline"),
            layout: Some(&preprocess_pl),
            module: &preprocess_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // DXT/BC1/BC3/BC4/YCoCg pipelines
        let dxt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dxt_bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro_entry(1),
                storage_rw_entry(2),
                storage_rw_entry(3),
            ],
        });
        let dxt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dxt_pl"),
            bind_group_layouts: &[&dxt_bgl],
            push_constant_ranges: &[],
        });
        let make_dxt = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&dxt_pl),
                module: &dxt_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let bc1_pipeline = make_dxt("encode_bc1");
        let bc3_pipeline = make_dxt("encode_bc3");
        let bc4_pipeline = make_dxt("encode_bc4");
        let ycocg_pipeline = make_dxt("encode_ycocg_dxt5");
        let ycocg_alpha_pipeline = make_dxt("encode_ycocg_dxt5_alpha");

        // BC7 pipeline
        let bc7_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bc7_bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro_entry(1),
                storage_rw_entry(2),
            ],
        });
        let bc7_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bc7_pl"),
            bind_group_layouts: &[&bc7_bgl],
            push_constant_ranges: &[],
        });
        let bc7_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("encode_bc7"),
            layout: Some(&bc7_pl),
            module: &bc7_shader,
            entry_point: Some("encode_bc7"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Initialize persistent NVDEC + CUDA runtime once on NVIDIA Vulkan GPUs (zero per-job overhead!)
        #[cfg(windows)]
        let nvdec = if raw_info.vendor == 0x10DE && raw_info.backend == wgpu::Backend::Vulkan {
            NvdecRuntime::new().ok().map(Arc::new)
        } else {
            None
        };

        Ok(Self {
            adapter_info,
            device,
            queue,
            #[cfg(windows)]
            nvdec,
            preprocess_pipeline,
            preprocess_bgl,
            dxt_bgl,
            bc1_pipeline,
            bc3_pipeline,
            bc4_pipeline,
            ycocg_pipeline,
            ycocg_alpha_pipeline,
            bc7_bgl,
            bc7_pipeline,
        })
    }

    /// Whether zero-copy NVDEC -> CUDA -> Vulkan VRAM decoding is available on this GPU.
    pub fn has_nvdec_zero_copy(&self) -> bool {
        #[cfg(windows)]
        {
            self.nvdec.is_some()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    #[cfg(windows)]
    pub fn nvdec_runtime(&self) -> Option<&Arc<NvdecRuntime>> {
        self.nvdec.as_ref()
    }

    /// Create a pre-allocated triple-buffered GPU session for zero-allocation, zero-stall video encoding!
    pub fn create_session(
        &self,
        transform_spec: FrameTransformSpec,
        codec: HapCodec,
        quality: QualityPreset,
    ) -> Result<GpuEncodeSession<'_>> {
        self.create_session_inner(transform_spec, codec, quality, false)
    }

    /// Create a zero-copy NVDEC-shared GPU session whose input buffers live in Vulkan+CUDA shared VRAM!
    #[cfg(windows)]
    pub fn create_nvdec_session(
        &self,
        transform_spec: FrameTransformSpec,
        codec: HapCodec,
        quality: QualityPreset,
    ) -> Result<GpuEncodeSession<'_>> {
        self.create_session_inner(transform_spec, codec, quality, true)
    }

    fn create_session_inner(
        &self,
        transform_spec: FrameTransformSpec,
        codec: HapCodec,
        quality: QualityPreset,
        use_nvdec_interop: bool,
    ) -> Result<GpuEncodeSession<'_>> {
        let aligned_w = align_to_4(transform_spec.out_w);
        let aligned_h = align_to_4(transform_spec.out_h);
        let blocks_x = aligned_w / 4;
        let blocks_y = aligned_h / 4;
        let total_blocks = (blocks_x as usize) * (blocks_y as usize);

        let src_bytes = round_up_4(transform_spec.src_format.frame_bytes(
            transform_spec.src_w,
            transform_spec.src_h,
        ));
        let rgba_bytes = (aligned_w as usize) * (aligned_h as usize) * 4;
        let primary_bytes = total_blocks * codec.primary_block_bytes();
        let secondary_bytes = if codec.is_dual_texture() {
            total_blocks * 8
        } else {
            16 // minimal dummy binding for non-dual codecs
        };

        let needs_preprocess = !transform_spec.is_noop_rgba();
        let preprocess_uni = transform_spec.to_uniform();

        // Windows TDR safety: split BC7 Slow or >4K frames into row batches so each GPU submission
        // finishes well under Windows' 2-second TDR timeout.
        let rows_per_batch = match (codec, quality) {
            (HapCodec::HapR, QualityPreset::Slow) => 128u32,
            (HapCodec::HapR, QualityPreset::Normal) => 256u32,
            (_, QualityPreset::Slow) if total_blocks > 600_000 => 256u32,
            _ => blocks_y,
        };
        let num_batches = ((blocks_y + rows_per_batch - 1) / rows_per_batch).max(1);

        let mut slots = Vec::with_capacity(IN_FLIGHT_SLOTS);
        for s in 0..IN_FLIGHT_SLOTS {
            #[cfg(windows)]
            let src_input = if use_nvdec_interop {
                let nvdec_rt = self
                    .nvdec
                    .as_ref()
                    .ok_or_else(|| anyhow!("NVDEC runtime not initialized"))?;
                nvdec_rt.bind_current_thread()?;
                let shared = SharedCudaVulkanBuffer::new(
                    &self.device,
                    Arc::clone(&nvdec_rt.libs),
                    src_bytes as u64,
                    &format!("nvdec_shared_src_{s}"),
                )?;
                SlotInputBuffer::NvdecShared(shared)
            } else {
                SlotInputBuffer::Wgpu(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("src_buf_{s}")),
                    size: src_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            };
            #[cfg(not(windows))]
            let src_input = {
                let _ = use_nvdec_interop;
                SlotInputBuffer::Wgpu(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("src_buf_{s}")),
                    size: src_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            };
            let rgba_buf = if needs_preprocess {
                Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("rgba_buf_{s}")),
                    size: rgba_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }))
            } else {
                None
            };
            let out_primary = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("out_primary_{s}")),
                size: primary_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let out_secondary = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("out_secondary_{s}")),
                size: secondary_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_primary = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("readback_primary_{s}")),
                size: primary_bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let readback_secondary = if codec.is_dual_texture() {
                Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("readback_secondary_{s}")),
                    size: secondary_bytes as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            } else {
                None
            };

            let preprocess_uni_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("pre_uni_{s}")),
                size: std::mem::size_of::<PreprocessUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue
                .write_buffer(&preprocess_uni_buf, 0, bytemuck::bytes_of(&preprocess_uni));

            let preprocess_bg = rgba_buf.as_ref().map(|rb| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("preprocess_bg_{s}")),
                    layout: &self.preprocess_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: preprocess_uni_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: src_input.as_wgpu().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: rb.as_entire_binding(),
                        },
                    ],
                })
            });

            let encode_input_buf = rgba_buf.as_ref().unwrap_or_else(|| src_input.as_wgpu());

            // Pre-create one uniform + bind group per TDR row batch so submissions have zero alloc!
            let mut batch_bgs = Vec::with_capacity(num_batches as usize);
            for b in 0..num_batches {
                let row_offset = b * rows_per_batch;
                let batch_rows = (blocks_y - row_offset).min(rows_per_batch);
                let enc_uni = EncodeUniform {
                    width: aligned_w,
                    height: aligned_h,
                    blocks_x,
                    blocks_y,
                    quality: quality.as_u32(),
                    row_offset,
                    _pad0: 0,
                    _pad1: 0,
                };
                let enc_uni_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("enc_uni_{s}_{b}")),
                    size: std::mem::size_of::<EncodeUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue
                    .write_buffer(&enc_uni_buf, 0, bytemuck::bytes_of(&enc_uni));

                let bg = if codec == HapCodec::HapR {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&format!("bc7_bg_{s}_{b}")),
                        layout: &self.bc7_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: enc_uni_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: encode_input_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: out_primary.as_entire_binding(),
                            },
                        ],
                    })
                } else {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&format!("dxt_bg_{s}_{b}")),
                        layout: &self.dxt_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: enc_uni_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: encode_input_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: out_primary.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: out_secondary.as_entire_binding(),
                            },
                        ],
                    })
                };
                batch_bgs.push((bg, batch_rows, enc_uni_buf));
            }

            slots.push(GpuSlot {
                src_input,
                _rgba_buf: rgba_buf,
                out_primary,
                out_secondary,
                readback_primary,
                readback_secondary,
                _preprocess_uni_buf: preprocess_uni_buf,
                preprocess_bg,
                batch_bgs,
                pending_primary: None,
                pending_secondary: None,
            });
        }

        Ok(GpuEncodeSession {
            engine: self,
            codec,
            aligned_w,
            aligned_h,
            blocks_x,
            primary_bytes,
            secondary_bytes,
            slots,
        })
    }

    /// Convenience single-frame synchronous encode (useful for unit tests & benchmarks).
    pub fn encode_single_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        codec: HapCodec,
        quality: QualityPreset,
    ) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
        let mut session = self.create_session(
            FrameTransformSpec::identity_rgba(width, height),
            codec,
            quality,
        )?;
        session.submit_slot(0, rgba)?;
        session.collect_slot(0)
    }
}

enum SlotInputBuffer {
    Wgpu(wgpu::Buffer),
    #[cfg(windows)]
    NvdecShared(SharedCudaVulkanBuffer),
}

impl SlotInputBuffer {
    fn as_wgpu(&self) -> &wgpu::Buffer {
        match self {
            SlotInputBuffer::Wgpu(b) => b,
            #[cfg(windows)]
            SlotInputBuffer::NvdecShared(s) => &s.wgpu_buffer,
        }
    }

    #[cfg(windows)]
    fn cuda_ptr(&self) -> Option<u64> {
        match self {
            SlotInputBuffer::NvdecShared(s) => Some(s.cuda_ptr),
            SlotInputBuffer::Wgpu(_) => None,
        }
    }
}

struct GpuSlot {
    src_input: SlotInputBuffer,
    _rgba_buf: Option<wgpu::Buffer>,
    out_primary: wgpu::Buffer,
    out_secondary: wgpu::Buffer,
    readback_primary: wgpu::Buffer,
    readback_secondary: Option<wgpu::Buffer>,
    _preprocess_uni_buf: wgpu::Buffer,
    preprocess_bg: Option<wgpu::BindGroup>,
    batch_bgs: Vec<(wgpu::BindGroup, u32, wgpu::Buffer)>,
    pending_primary: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    pending_secondary: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

pub struct GpuEncodeSession<'a> {
    engine: &'a GpuHapEngine,
    codec: HapCodec,
    aligned_w: u32,
    aligned_h: u32,
    blocks_x: u32,
    primary_bytes: usize,
    secondary_bytes: usize,
    slots: Vec<GpuSlot>,
}

impl<'a> GpuEncodeSession<'a> {
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn primary_bytes(&self) -> usize {
        self.primary_bytes
    }

    pub fn secondary_bytes(&self) -> usize {
        if self.codec.is_dual_texture() {
            self.secondary_bytes
        } else {
            0
        }
    }

    /// Collect completed raw GPU BCn blocks into caller-supplied recycled buffers so the GPU slot
    /// is unmapped and freed IMMEDIATELY while a multi-frame CPU Snappy worker pool compresses in parallel!
    pub fn collect_slot_into(
        &mut self,
        slot_idx: usize,
        dst_primary: &mut Vec<u8>,
        mut dst_secondary: Option<&mut Vec<u8>>,
    ) -> Result<()> {
        self.collect_slot_with(slot_idx, |p, s| {
            dst_primary.resize(p.len(), 0);
            dst_primary.copy_from_slice(p);
            if let (Some(sec_src), Some(sec_dst)) = (s, dst_secondary.as_deref_mut()) {
                sec_dst.resize(sec_src.len(), 0);
                sec_dst.copy_from_slice(sec_src);
            }
        })
    }

    /// Return the CUDA VRAM pointer aliasing `slot_idx`'s Vulkan input buffer (zero-copy NVDEC!).
    #[cfg(windows)]
    pub fn slot_cuda_ptr(&self, slot_idx: usize) -> Option<u64> {
        self.slots.get(slot_idx).and_then(|s| s.src_input.cuda_ptr())
    }

    /// Upload a CPU frame into `slot_idx`, dispatch preprocess + BCn compute + copy to staging,
    /// and kick off non-blocking `map_async` immediately so GPU & CPU run in parallel!
    pub fn submit_slot(&mut self, slot_idx: usize, raw_input: &[u8]) -> Result<()> {
        {
            let slot = &self.slots[slot_idx];
            if slot.pending_primary.is_some() {
                bail!("GPU slot {slot_idx} still has uncollected readback");
            }
            // Write input frame (pad to 4-byte multiple if needed)
            if raw_input.len() % 4 == 0 {
                self.engine
                    .queue
                    .write_buffer(slot.src_input.as_wgpu(), 0, raw_input);
            } else {
                let mut padded = Vec::with_capacity(round_up_4(raw_input.len()));
                padded.extend_from_slice(raw_input);
                padded.resize(round_up_4(raw_input.len()), 0);
                self.engine
                    .queue
                    .write_buffer(slot.src_input.as_wgpu(), 0, &padded);
            }
        }
        self.submit_slot_vram_ready(slot_idx)
    }

    /// Dispatch preprocess + BCn compute directly on `slot_idx` when its VRAM buffer was already
    /// populated by NVDEC via zero-copy CUDA-Vulkan interop (ZERO CPU upload / ZERO PCIe copy!).
    pub fn submit_slot_vram_ready(&mut self, slot_idx: usize) -> Result<()> {
        let pipeline = self.select_pipeline();
        let slot = &mut self.slots[slot_idx];
        if slot.pending_primary.is_some() {
            bail!("GPU slot {slot_idx} still has uncollected readback");
        }

        let wg_x = (self.blocks_x + 7) / 8;

        // If TDR batching has multiple batches, submit preprocess + each batch separately so Windows
        // resets the TDR watchdog timer between batches.
        let multi_batch = slot.batch_bgs.len() > 1;

        if multi_batch {
            if let Some(ref pre_bg) = slot.preprocess_bg {
                let mut enc = self
                    .engine
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pre_enc"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&self.engine.preprocess_pipeline);
                    pass.set_bind_group(0, pre_bg, &[]);
                    pass.dispatch_workgroups((self.aligned_w + 15) / 16, (self.aligned_h + 15) / 16, 1);
                }
                self.engine.queue.submit(Some(enc.finish()));
            }

            for (i, (bg, batch_rows, _)) in slot.batch_bgs.iter().enumerate() {
                let mut enc = self
                    .engine
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("batch_enc"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(wg_x, (*batch_rows + 7) / 8, 1);
                }
                if i + 1 == slot.batch_bgs.len() {
                    enc.copy_buffer_to_buffer(
                        &slot.out_primary,
                        0,
                        &slot.readback_primary,
                        0,
                        self.primary_bytes as u64,
                    );
                    if let Some(ref rb_sec) = slot.readback_secondary {
                        enc.copy_buffer_to_buffer(
                            &slot.out_secondary,
                            0,
                            rb_sec,
                            0,
                            self.secondary_bytes as u64,
                        );
                    }
                }
                self.engine.queue.submit(Some(enc.finish()));
            }
        } else {
            // Single command buffer: preprocess -> BCn encode -> staging copy (minimal driver overhead!)
            let mut enc = self
                .engine
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frame_enc"),
                });
            if let Some(ref pre_bg) = slot.preprocess_bg {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.engine.preprocess_pipeline);
                pass.set_bind_group(0, pre_bg, &[]);
                pass.dispatch_workgroups((self.aligned_w + 15) / 16, (self.aligned_h + 15) / 16, 1);
            }
            {
                let (bg, batch_rows, _) = &slot.batch_bgs[0];
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_x, (*batch_rows + 7) / 8, 1);
            }
            enc.copy_buffer_to_buffer(
                &slot.out_primary,
                0,
                &slot.readback_primary,
                0,
                self.primary_bytes as u64,
            );
            if let Some(ref rb_sec) = slot.readback_secondary {
                enc.copy_buffer_to_buffer(
                    &slot.out_secondary,
                    0,
                    rb_sec,
                    0,
                    self.secondary_bytes as u64,
                );
            }
            self.engine.queue.submit(Some(enc.finish()));
        }

        // Kick off non-blocking async readback mapping immediately
        let (tx1, rx1) = mpsc::channel();
        slot.readback_primary
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx1.send(res);
            });
        slot.pending_primary = Some(rx1);

        if let Some(ref rb_sec) = slot.readback_secondary {
            let (tx2, rx2) = mpsc::channel();
            rb_sec.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx2.send(res);
            });
            slot.pending_secondary = Some(rx2);
        }

        // Non-blocking poll to flush driver submission queue immediately
        self.engine.device.poll(wgpu::Maintain::Poll);
        Ok(())
    }

    /// Collect the completed compressed blocks from `slot_idx` and pass zero-copy mapped slices
    /// directly into `handler` (eliminates 16.6 MB per-frame CPU memcpy & heap allocation!).
    pub fn collect_slot_with<R, F>(&mut self, slot_idx: usize, handler: F) -> Result<R>
    where
        F: FnOnce(&[u8], Option<&[u8]>) -> R,
    {
        let slot = &mut self.slots[slot_idx];
        let rx1 = slot
            .pending_primary
            .take()
            .ok_or_else(|| anyhow!("GPU slot {slot_idx} has no pending frame"))?;
        let rx2 = slot.pending_secondary.take();

        loop {
            match rx1.try_recv() {
                Ok(res) => {
                    res.context("Primary GPU readback map failed")?;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => {
                    self.engine.device.poll(wgpu::Maintain::Wait);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    bail!("Primary GPU readback callback disconnected");
                }
            }
        }

        if let (Some(rx2), Some(ref rb_sec)) = (rx2, &slot.readback_secondary) {
            loop {
                match rx2.try_recv() {
                    Ok(res) => {
                        res.context("Secondary GPU readback map failed")?;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => {
                        self.engine.device.poll(wgpu::Maintain::Wait);
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        bail!("Secondary GPU readback callback disconnected");
                    }
                }
            }
            let result = {
                let v1 = slot.readback_primary.slice(..).get_mapped_range();
                let v2 = rb_sec.slice(..).get_mapped_range();
                handler(&v1, Some(&v2))
            };
            slot.readback_primary.unmap();
            rb_sec.unmap();
            Ok(result)
        } else {
            let result = {
                let v1 = slot.readback_primary.slice(..).get_mapped_range();
                handler(&v1, None)
            };
            slot.readback_primary.unmap();
            Ok(result)
        }
    }

    /// Collect the completed compressed blocks from `slot_idx` as owned `Vec<u8>`.
    pub fn collect_slot(&mut self, slot_idx: usize) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
        self.collect_slot_with(slot_idx, |p, s| (p.to_vec(), s.map(|v| v.to_vec())))
    }

    fn select_pipeline(&self) -> &'a wgpu::ComputePipeline {
        match self.codec {
            HapCodec::Hap => &self.engine.bc1_pipeline,
            HapCodec::HapAlpha => &self.engine.bc3_pipeline,
            HapCodec::HapAlphaOnly => &self.engine.bc4_pipeline,
            HapCodec::HapQ => &self.engine.ycocg_pipeline,
            HapCodec::HapQAlpha => &self.engine.ycocg_alpha_pipeline,
            HapCodec::HapR => &self.engine.bc7_pipeline,
        }
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_ro_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_rw_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[inline]
fn round_up_4(n: usize) -> usize {
    (n + 3) & !3
}
