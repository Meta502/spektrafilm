//! Rust port of the spektrafilm reference runtime.
//!
//! The public surface mirrors the Python package:
//!
//! ```no_run
//! use spektrafilm::{init_params, simulate, RgbImage};
//! let params = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
//! let image = RgbImage::filled(16, 16, [0.184, 0.184, 0.184]);
//! let out = simulate(&image, &params).unwrap();
//! ```

pub mod color;
pub mod error;
pub mod generated_data;
pub mod image;
pub mod io;
pub mod model;
pub mod params;
pub mod profile;
pub mod raw;
pub mod runtime;
pub mod tiled;
pub mod util;

pub use error::{Error, Result};
pub use image::RgbImage;
pub use params::*;
pub use profile::{
    list_profiles, load_profile, load_profile_from_str, profiles_catalog, CatalogEntry,
    DensityCurvesModel, Profile, ProfileCatalog, ProfileData, ProfileInfo, ProfileMetadata,
};
pub use runtime::process::{init_params, photo_params, simulate, simulate_preview, Simulator};
pub use tiled::{
    simulate_tiled, simulate_tiled_owned, simulate_tiled_storage, CancelToken, Precision,
    ProgressFn, ProgressUpdate, RgbStorage, TileRect, TiledOptions,
};
