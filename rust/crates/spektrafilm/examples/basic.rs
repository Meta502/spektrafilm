//! Minimal Rust example: render a synthetic gray ramp through Portra 400 /
//! Portra Endura.

use spektrafilm::{init_params, simulate, RgbImage};

fn main() -> spektrafilm::Result<()> {
    let mut params = init_params("kodak_portra_400", "kodak_portra_endura")?;
    // A fast, deterministic render for the example.  Remove these two lines to
    // enable the full spatial and stochastic film model.
    params.debug.deactivate_spatial_effects = true;
    params.debug.deactivate_stochastic_effects = true;

    let width = 64;
    let height = 16;
    let image = RgbImage::from_fn(width, height, |x, _| {
        let v = 0.01 + 0.99 * x as f64 / (width - 1) as f64;
        [v, v, v]
    });

    let out = simulate(&image, &params)?;
    let center = out.pixel(width / 2, height / 2);
    println!("center pixel: {center:?}");
    Ok(())
}
