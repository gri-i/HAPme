//! Zero-Copy Vulkan ↔ CUDA Shared VRAM Buffer (`VK_KHR_external_memory_win32` NT HANDLE).
//! Allocates a `DEVICE_LOCAL` Vulkan `VkBuffer`, exports its Win32 NT handle, imports it into
//! CUDA as a `CUdeviceptr`, and wraps the `VkBuffer` as a native `wgpu::Buffer`.
//! NVDEC writes directly into this VRAM buffer via 500+ GB/s VRAM-to-VRAM `cuMemcpy2DAsync`,
//! and our WGSL compute shaders (`preprocess.wgsl` + `bc_dxt`/`bc7`) read it with ZERO PCIe copies!

use crate::nvdec::ffi::{
    cu_check, CUdeviceptr, CUexternalMemory, NvdecLibs, CUDA_EXTERNAL_MEMORY_BUFFER_DESC,
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC, CUDA_EXTERNAL_MEMORY_HANDLE_UNION,
    CUDA_EXTERNAL_MEMORY_HANDLE_WIN32, CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
};
use anyhow::{anyhow, bail, Result};
use ash::vk;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::Arc;
use windows_sys::Win32::Foundation::CloseHandle;

pub struct SharedCudaVulkanBuffer {
    /// Native `wgpu::Buffer` bound directly into our WGSL compute shaders!
    pub wgpu_buffer: ManuallyDrop<wgpu::Buffer>,
    /// CUDA device pointer aliasing the EXACT SAME GPU VRAM bytes!
    pub cuda_ptr: CUdeviceptr,
    pub size: u64,

    // Cleanup resources (dropped in strict order: wgpu_buffer -> CUDA -> Win32 HANDLE -> VkDeviceMemory)
    libs: Arc<NvdecLibs>,
    cuda_ext_mem: CUexternalMemory,
    win32_handle: *mut c_void,
    vk_memory: vk::DeviceMemory,
    vk_device: ash::Device,
}

// Handles are thread-safe GPU resource identifiers synchronized by CUDA stream + Vulkan queue
unsafe impl Send for SharedCudaVulkanBuffer {}
unsafe impl Sync for SharedCudaVulkanBuffer {}

impl SharedCudaVulkanBuffer {
    pub fn new(
        wgpu_device: &wgpu::Device,
        libs: Arc<NvdecLibs>,
        size: u64,
        label: &str,
    ) -> Result<Self> {
        let aligned_size = (size + 255) & !255;

        // 1. Allocate exportable DEVICE_LOCAL Vulkan VkBuffer + VkDeviceMemory & export Win32 NT HANDLE
        let (vk_device, vk_buffer, vk_memory, alloc_size, win32_handle) = unsafe {
            wgpu_device.as_hal::<wgpu_hal::api::Vulkan, _, Result<_>>(|hal_dev| {
                let hal_dev = hal_dev
                    .ok_or_else(|| anyhow!("Active wgpu backend is not Vulkan; cannot create CUDA-Vulkan interop buffer"))?;

                let raw_dev: &ash::Device = hal_dev.raw_device();
                let phys_dev: vk::PhysicalDevice = hal_dev.raw_physical_device();
                let raw_inst: &ash::Instance = hal_dev.shared_instance().raw_instance();

                let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
                    .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);

                let buf_info = vk::BufferCreateInfo::default()
                    .size(aligned_size)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .push_next(&mut ext_buf_info);

                let vk_buf = raw_dev
                    .create_buffer(&buf_info, None)
                    .map_err(|e| anyhow!("vkCreateBuffer external failed: {e:?}"))?;

                let mem_req = raw_dev.get_buffer_memory_requirements(vk_buf);
                let mem_props = raw_inst.get_physical_device_memory_properties(phys_dev);

                let mem_type_idx = find_memory_type(
                    mem_req.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    &mem_props,
                )
                .ok_or_else(|| anyhow!("No DEVICE_LOCAL Vulkan memory type found"))?;

                let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
                    .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
                let mut dedicated_alloc = vk::MemoryDedicatedAllocateInfo::default().buffer(vk_buf);

                let alloc_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(mem_req.size)
                    .memory_type_index(mem_type_idx)
                    .push_next(&mut export_alloc)
                    .push_next(&mut dedicated_alloc);

                let vk_mem = match raw_dev.allocate_memory(&alloc_info, None) {
                    Ok(m) => m,
                    Err(e) => {
                        raw_dev.destroy_buffer(vk_buf, None);
                        bail!("vkAllocateMemory external failed: {e:?}");
                    }
                };

                if let Err(e) = raw_dev.bind_buffer_memory(vk_buf, vk_mem, 0) {
                    raw_dev.free_memory(vk_mem, None);
                    raw_dev.destroy_buffer(vk_buf, None);
                    bail!("vkBindBufferMemory failed: {e:?}");
                }

                // Export Win32 NT HANDLE via VK_KHR_external_memory_win32
                let ext_win32 = ash::khr::external_memory_win32::Device::new(raw_inst, raw_dev);
                let handle_info = vk::MemoryGetWin32HandleInfoKHR::default()
                    .memory(vk_mem)
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);

                let handle = match ext_win32.get_memory_win32_handle(&handle_info) {
                    Ok(h) => h as *mut c_void,
                    Err(e) => {
                        raw_dev.free_memory(vk_mem, None);
                        raw_dev.destroy_buffer(vk_buf, None);
                        bail!("vkGetMemoryWin32HandleKHR failed: {e:?}");
                    }
                };

                Ok((raw_dev.clone(), vk_buf, vk_mem, mem_req.size, handle))
            })?
        };

        // 2. Import the Win32 NT HANDLE into CUDA -> CUdeviceptr in VRAM
        let mut cuda_ext_mem: CUexternalMemory = std::ptr::null_mut();
        let mut cuda_ptr: CUdeviceptr = 0;

        let import_res = unsafe {
            let ext_desc = CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
                r#type: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
                handle: CUDA_EXTERNAL_MEMORY_HANDLE_UNION {
                    win32: CUDA_EXTERNAL_MEMORY_HANDLE_WIN32 {
                        handle: win32_handle,
                        name: std::ptr::null(),
                    },
                },
                size: alloc_size,
                flags: 0,
                reserved: [0; 16],
            };
            cu_check(
                (libs.cuImportExternalMemory)(&mut cuda_ext_mem, &ext_desc),
                "cuImportExternalMemory",
            )
            .and_then(|_| {
                let buf_desc = CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
                    offset: 0,
                    size: aligned_size,
                    flags: 0,
                    reserved: [0; 16],
                };
                cu_check(
                    (libs.cuExternalMemoryGetMappedBuffer)(&mut cuda_ptr, cuda_ext_mem, &buf_desc),
                    "cuExternalMemoryGetMappedBuffer",
                )
            })
        };

        if let Err(e) = import_res {
            unsafe {
                if cuda_ptr != 0 {
                    let _ = (libs.cuMemFree)(cuda_ptr);
                }
                if !cuda_ext_mem.is_null() {
                    let _ = (libs.cuDestroyExternalMemory)(cuda_ext_mem);
                }
                if !win32_handle.is_null() {
                    CloseHandle(win32_handle);
                }
                vk_device.destroy_buffer(vk_buffer, None);
                vk_device.free_memory(vk_memory, None);
            }
            return Err(e);
        }

        // 3. Wrap the VkBuffer into a wgpu::Buffer via wgpu_hal::vulkan::Device::buffer_from_raw
        let wgpu_buffer = unsafe {
            let hal_buf = wgpu_hal::vulkan::Device::buffer_from_raw(vk_buffer);
            wgpu_device.create_buffer_from_hal::<wgpu_hal::api::Vulkan>(
                hal_buf,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: aligned_size,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )
        };

        Ok(Self {
            wgpu_buffer: ManuallyDrop::new(wgpu_buffer),
            cuda_ptr,
            size: aligned_size,
            libs,
            cuda_ext_mem,
            win32_handle,
            vk_memory,
            vk_device,
        })
    }
}

impl Drop for SharedCudaVulkanBuffer {
    fn drop(&mut self) {
        unsafe {
            // 1. Destroy & drop wgpu::Buffer first (wgpu_hal::vulkan calls vkDestroyBuffer(vk_buffer) once!)
            self.wgpu_buffer.destroy();
            ManuallyDrop::drop(&mut self.wgpu_buffer);

            // 2. Unmap & release CUDA external memory handle
            if self.cuda_ptr != 0 {
                let _ = (self.libs.cuMemFree)(self.cuda_ptr);
            }
            if !self.cuda_ext_mem.is_null() {
                let _ = (self.libs.cuDestroyExternalMemory)(self.cuda_ext_mem);
            }

            // 3. Close Win32 NT handle & free underlying Vulkan DeviceMemory
            if !self.win32_handle.is_null() {
                CloseHandle(self.win32_handle);
            }
            self.vk_device.free_memory(self.vk_memory, None);
        }
    }
}

fn find_memory_type(
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
    props: &vk::PhysicalDeviceMemoryProperties,
) -> Option<u32> {
    for i in 0..props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Some(i);
        }
    }
    None
}
