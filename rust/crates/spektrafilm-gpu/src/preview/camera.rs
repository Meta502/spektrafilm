use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use super::PreviewResult;

const CAMERA_BUFFER_COUNT: i32 = 4;
const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// API-26+ Camera2 reader. PRIVATE is the documented GPU-sampled allocation.
/// The Vulkan importer validates the actual buffer's YCbCr/external-format
/// contract, including vendor-specific hardware buffer formats.
pub(crate) struct AndroidCameraReader {
    reader: NonNull<ndk_sys::AImageReader>,
    window: NonNull<ndk_sys::ANativeWindow>,
    removed_buffers: Arc<Mutex<Vec<u64>>>,
    listener_context: *const Mutex<Vec<u64>>,
}

impl AndroidCameraReader {
    pub fn new(width: u32, height: u32) -> PreviewResult<Self> {
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err("camera input has invalid dimensions".into());
        }
        let mut reader = std::ptr::null_mut();
        // SAFETY: output pointers are valid and this exact PRIVATE/GPU usage
        // combination is supported by AImageReader_newWithUsage since API 26.
        let status = unsafe {
            ndk_sys::AImageReader_newWithUsage(
                width as i32,
                height as i32,
                ndk_sys::AIMAGE_FORMATS::AIMAGE_FORMAT_PRIVATE.0 as i32,
                ndk_sys::AHardwareBuffer_UsageFlags::AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE.0,
                CAMERA_BUFFER_COUNT,
                &mut reader,
            )
        };
        if status != ndk_sys::media_status_t::AMEDIA_OK {
            return Err(format!(
                "could not create GPU-sampled PRIVATE camera reader: {status:?}"
            ));
        }
        let reader = NonNull::new(reader).ok_or_else(|| "camera reader is null".to_string())?;
        let mut window = std::ptr::null_mut();
        // SAFETY: reader is live and window is its borrowed output handle.
        let status = unsafe { ndk_sys::AImageReader_getWindow(reader.as_ptr(), &mut window) };
        let window = match NonNull::new(window) {
            Some(window) if status == ndk_sys::media_status_t::AMEDIA_OK => window,
            _ => {
                // SAFETY: no window or frame escaped this failed construction.
                unsafe { ndk_sys::AImageReader_delete(reader.as_ptr()) };
                return Err(format!("could not acquire camera input window: {status:?}"));
            }
        };
        let removed_buffers = Arc::new(Mutex::new(Vec::new()));
        let listener_context = Arc::into_raw(Arc::clone(&removed_buffers));
        let mut listener = ndk_sys::AImageReader_BufferRemovedListener {
            context: listener_context as *mut c_void,
            onBufferRemoved: Some(on_buffer_removed),
        };
        // SAFETY: listener_context owns one Arc reference until Drop; the
        // callback only enqueues pointer keys and never touches GPU objects.
        let status = unsafe {
            ndk_sys::AImageReader_setBufferRemovedListener(reader.as_ptr(), &mut listener)
        };
        if status != ndk_sys::media_status_t::AMEDIA_OK {
            unsafe {
                ndk_sys::AImageReader_delete(reader.as_ptr());
                drop(Arc::from_raw(listener_context));
            }
            return Err(format!(
                "could not register camera buffer listener: {status:?}"
            ));
        }
        Ok(Self {
            reader,
            window,
            removed_buffers,
            listener_context,
        })
    }

    pub fn take_removed_buffers(&self) -> Vec<u64> {
        let mut removed = self
            .removed_buffers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut *removed)
    }

    pub fn window(&self) -> NonNull<ndk_sys::ANativeWindow> {
        self.window
    }

    /// Nonblocking acquisition with all supported Android versions using the
    /// same acquire-fence FD contract. No plane data or RGB pixels are touched.
    pub fn acquire_latest(&self) -> PreviewResult<Option<AcquiredFrame>> {
        let mut image = std::ptr::null_mut();
        let mut acquire_fd = -1;
        // SAFETY: reader remains owned by the preview renderer; outputs are valid.
        let status = unsafe {
            ndk_sys::AImageReader_acquireLatestImageAsync(
                self.reader.as_ptr(),
                &mut image,
                &mut acquire_fd,
            )
        };
        if status == ndk_sys::media_status_t::AMEDIA_IMGREADER_NO_BUFFER_AVAILABLE {
            wait_and_close(acquire_fd)?;
            return Ok(None);
        }
        if status != ndk_sys::media_status_t::AMEDIA_OK {
            wait_and_close(acquire_fd)?;
            return Err(format!("could not acquire camera image: {status:?}"));
        }
        let Some(image) = NonNull::new(image) else {
            wait_and_close(acquire_fd)?;
            return Err("camera returned a null image".to_string());
        };
        let mut frame = AcquiredFrame::new(image, acquire_fd);
        // Wait only for producer completion. This never reads pixel data.
        frame.wait_until_ready()?;

        let mut buffer = std::ptr::null_mut();
        // SAFETY: the AImage is acquired and alive.
        let status =
            unsafe { ndk_sys::AImage_getHardwareBuffer(frame.image.as_ptr(), &mut buffer) };
        if status != ndk_sys::media_status_t::AMEDIA_OK {
            return Err(format!("camera image has no HardwareBuffer: {status:?}"));
        }
        let buffer =
            NonNull::new(buffer).ok_or_else(|| "camera HardwareBuffer is null".to_string())?;
        // Mutate this one owner. Do not use struct-update syntax on this RAII
        // type: it would drop the original frame too and double-close AImage.
        frame.buffer = buffer;
        frame.transform = frame_uv_transform(frame.image)?;
        Ok(Some(frame))
    }
}

impl Drop for AndroidCameraReader {
    fn drop(&mut self) {
        // SAFETY: Java closes its camera session/reader before renderer drop,
        // and every acquired AImage is synchronously released after rendering.
        unsafe {
            ndk_sys::AImageReader_setBufferRemovedListener(
                self.reader.as_ptr(),
                std::ptr::null_mut(),
            );
            ndk_sys::AImageReader_delete(self.reader.as_ptr());
            drop(Arc::from_raw(self.listener_context));
        }
    }
}

unsafe extern "C" fn on_buffer_removed(
    context: *mut c_void,
    _reader: *mut ndk_sys::AImageReader,
    buffer: *mut ndk_sys::AHardwareBuffer,
) {
    let Some(queue) = (context as *const Mutex<Vec<u64>>).as_ref() else {
        return;
    };
    if !buffer.is_null() {
        // Deferred eviction is allowed by AImageReader: Vulkan keeps its own
        // imported-buffer references until the render thread drops its cache.
        // A pointer cannot be recycled while that Vulkan reference keeps the
        // allocation alive, so this works before API31's AHardwareBuffer_getId.
        queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(buffer as usize as u64);
    }
}

/// The acquired AImage is returned asynchronously with releaseFenceFd = -1
/// after the caller has synchronously observed Vulkan completion.
pub(crate) struct AcquiredFrame {
    image: NonNull<ndk_sys::AImage>,
    acquire_fd: i32,
    pub buffer: NonNull<ndk_sys::AHardwareBuffer>,
    pub transform: [f32; 16],
}

impl AcquiredFrame {
    fn new(image: NonNull<ndk_sys::AImage>, acquire_fd: i32) -> Self {
        let placeholder = NonNull::dangling();
        Self {
            image,
            acquire_fd,
            buffer: placeholder,
            transform: IDENTITY,
        }
    }

    fn wait_until_ready(&self) -> PreviewResult<()> {
        if self.acquire_fd < 0 {
            return Ok(());
        }
        // SAFETY: acquire_fd belongs to this acquisition and is polled once.
        let waited = unsafe { wait_fd(self.acquire_fd) };
        // SAFETY: poll has completed, so this owner closes its fence FD.
        unsafe { libc::close(self.acquire_fd) };
        match waited {
            Ok(()) => Ok(()),
            Err(error) => Err(error),
        }
    }
}

impl Drop for AcquiredFrame {
    fn drop(&mut self) {
        // No pixel buffers are locked. Vulkan completion was observed before
        // Drop is reached, so the release fence can be the already-signalled -1.
        unsafe { ndk_sys::AImage_deleteAsync(self.image.as_ptr(), -1) };
    }
}

fn wait_and_close(fd: i32) -> PreviewResult<()> {
    if fd >= 0 {
        let result = unsafe { wait_fd(fd) };
        unsafe { libc::close(fd) };
        result
    } else {
        Ok(())
    }
}

/// # Safety
/// `fd` must be an acquired sync-fence descriptor owned by the caller.
unsafe fn wait_fd(fd: i32) -> PreviewResult<()> {
    let mut descriptor = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: descriptor points to one valid pollfd for the duration of poll.
    let result = unsafe { libc::poll(&mut descriptor, 1, -1) };
    if result == 1 {
        Ok(())
    } else {
        Err(format!(
            "camera acquire fence poll failed: {}",
            std::io::Error::last_os_error()
        ))
    }
}

fn frame_uv_transform(image: NonNull<ndk_sys::AImage>) -> PreviewResult<[f32; 16]> {
    let (mut width, mut height) = (0, 0);
    // SAFETY: image is acquired and both integer outputs are valid.
    let width_status = unsafe { ndk_sys::AImage_getWidth(image.as_ptr(), &mut width) };
    // SAFETY: image is acquired and both integer outputs are valid.
    let height_status = unsafe { ndk_sys::AImage_getHeight(image.as_ptr(), &mut height) };
    if width_status != ndk_sys::media_status_t::AMEDIA_OK
        || height_status != ndk_sys::media_status_t::AMEDIA_OK
        || width <= 0
        || height <= 0
    {
        return Err("camera image has invalid dimensions".into());
    }
    let mut crop: ndk_sys::AImageCropRect = unsafe { std::mem::zeroed() };
    // SAFETY: image is live and crop is a valid output rectangle.
    let status = unsafe { ndk_sys::AImage_getCropRect(image.as_ptr(), &mut crop) };
    if status != ndk_sys::media_status_t::AMEDIA_OK {
        return Err(format!("could not query camera crop: {status:?}"));
    }
    if crop.left < 0
        || crop.top < 0
        || crop.right > width
        || crop.bottom > height
        || crop.left >= crop.right
        || crop.top >= crop.bottom
    {
        return Err(format!(
            "camera crop {:?} is outside {width}x{height}",
            crop
        ));
    }
    if crop.left == 0 && crop.top == 0 && crop.right == width && crop.bottom == height {
        return Ok(IDENTITY);
    }
    let width = width as f32;
    let height = height as f32;
    let scale_x = (crop.right - crop.left) as f32 / width;
    let scale_y = (crop.bottom - crop.top) as f32 / height;
    let offset_x = crop.left as f32 / width;
    let offset_y = crop.top as f32 / height;
    Ok([
        scale_x, 0.0, 0.0, 0.0, 0.0, scale_y, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, offset_x, offset_y,
        0.0, 1.0,
    ])
}
