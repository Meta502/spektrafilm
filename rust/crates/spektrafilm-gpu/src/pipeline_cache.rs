//! Device-keyed persistence for Vulkan's opaque driver pipeline-cache blob.
//!
//! The blob accelerates later process launches only. It never contains image,
//! recipe, LUT or prepared-simulation state and is never required for execution.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use spektrafilm::error::{Error, Result};

const HEADER_BYTES: usize = 32;
const HEADER_VERSION_ONE: u32 = 1;
const CACHE_SCHEMA: u32 = 4;

#[derive(Clone, Debug)]
pub(crate) struct CacheIdentity {
    pub vendor: u32,
    pub device: u32,
    pub driver_version: u32,
    pub uuid: [u8; vk::UUID_SIZE],
}

use ash::vk;

/// Validate the fixed `VK_PIPELINE_CACHE_HEADER_VERSION_ONE` prefix before
/// passing untrusted/replaced disk bytes to the driver.
fn compatible_blob(bytes: &[u8], identity: &CacheIdentity) -> bool {
    if bytes.len() < HEADER_BYTES {
        return false;
    }
    let word = |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    word(0) == HEADER_BYTES as u32
        && word(4) == HEADER_VERSION_ONE
        && word(8) == identity.vendor
        && word(12) == identity.device
        && bytes[16..HEADER_BYTES] == identity.uuid
}

pub(crate) struct PersistentPipelineCache {
    path: PathBuf,
    identity: CacheIdentity,
    dirty: AtomicBool,
    blob_bytes: AtomicUsize,
}

impl PersistentPipelineCache {
    pub fn new(directory: &Path, identity: CacheIdentity) -> Self {
        let uuid = identity
            .uuid
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let path = directory.join(format!(
            "spektrafilm-pipelines-v{CACHE_SCHEMA}-{:08x}-{:08x}-{:08x}-{uuid}.bin",
            identity.vendor, identity.device, identity.driver_version
        ));
        Self {
            path,
            identity,
            dirty: AtomicBool::new(false),
            blob_bytes: AtomicUsize::new(0),
        }
    }

    /// Valid initial bytes, or `None` for a cold start. Invalid/replaced files
    /// remain in place until the next successful atomic overwrite.
    pub fn load(&self) -> Result<Option<Vec<u8>>> {
        match std::fs::read(&self.path) {
            Ok(bytes) => {
                if compatible_blob(&bytes, &self.identity) {
                    self.blob_bytes.store(bytes.len(), Ordering::Release);
                    Ok(Some(bytes))
                } else {
                    Ok(None)
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::Internal(format!(
                "could not read persistent Vulkan pipeline cache: {error}"
            ))),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    pub fn blob_bytes(&self) -> usize {
        self.blob_bytes.load(Ordering::Acquire)
    }

    /// Atomically replace only the current device/schema file. The directory
    /// may contain entries for unrelated GPUs, which are never deleted here.
    pub fn persist(&self, bytes: &[u8]) -> Result<()> {
        if !compatible_blob(bytes, &self.identity) {
            self.dirty.store(false, Ordering::Release);
            return Err(Error::Internal(
                "driver returned an incompatible Vulkan pipeline-cache header".to_string(),
            ));
        }
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let temporary = self.path.with_extension("tmp");
        std::fs::write(&temporary, bytes)?;
        if let Err(error) = std::fs::rename(&temporary, &self.path) {
            let _ = std::fs::remove_file(&temporary);
            return Err(error.into());
        }
        self.blob_bytes.store(bytes.len(), Ordering::Release);
        self.dirty.store(false, Ordering::Release);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> CacheIdentity {
        CacheIdentity {
            vendor: 0x1234,
            device: 0x5678,
            driver_version: 42,
            uuid: [0xabu8; vk::UUID_SIZE],
        }
    }

    fn blob(identity: &CacheIdentity) -> Vec<u8> {
        let mut bytes = Vec::new();
        for value in [
            HEADER_BYTES as u32,
            HEADER_VERSION_ONE,
            identity.vendor,
            identity.device,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&identity.uuid);
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        bytes
    }

    #[test]
    fn header_validation_rejects_corruption_and_other_devices() {
        let identity = identity();
        let bytes = blob(&identity);
        assert!(compatible_blob(&bytes, &identity));
        for mutation in [0usize, 4, 8, 12, 16, 31] {
            let mut changed = bytes.clone();
            changed[mutation] ^= 1;
            assert!(!compatible_blob(&changed, &identity), "byte {mutation}");
        }
        assert!(!compatible_blob(&bytes[..HEADER_BYTES - 1], &identity));
    }

    #[test]
    fn persistence_roundtrips_atomically_and_rejects_foreign_bytes() {
        let directory = std::env::temp_dir().join(format!(
            "spektrafilm-pipeline-cache-test-{}",
            std::process::id()
        ));
        let identity = identity();
        let store = PersistentPipelineCache::new(&directory, identity.clone());
        assert_eq!(store.load().unwrap(), None);
        store.mark_dirty();
        store.persist(&blob(&identity)).unwrap();
        assert!(!store.is_dirty());
        assert_eq!(store.load().unwrap().unwrap(), blob(&identity));
        assert_eq!(store.blob_bytes(), blob(&identity).len());

        let other = PersistentPipelineCache::new(
            &directory,
            CacheIdentity {
                uuid: [0xcdu8; vk::UUID_SIZE],
                ..identity.clone()
            },
        );
        // Use the same path to exercise replacement/corruption handling, not the
        // normal filename separation between different devices.
        let store = PersistentPipelineCache {
            path: store.path.clone(),
            ..other
        };
        assert_eq!(store.load().unwrap(), None);
        std::fs::remove_dir_all(directory).ok();
    }
}
