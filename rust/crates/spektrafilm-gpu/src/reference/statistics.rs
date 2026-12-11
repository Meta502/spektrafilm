//! Full stochastic distribution branches, tested as device-only compute.
//!
//! These kernels model the exact legacy RandomState distribution methods rather
//! than the fast normal approximations in `stochastic.rs`. Philox supplies an
//! independent counter stream: outputs are distribution-equivalent, **not**
//! stream-identical to NumPy legacy RandomState/SciPy. CPU code below only
//! dispatches samples and evaluates independent analytic distribution oracles;
//! it never computes a random variate that is substituted for device work.
//!
//! Supported test-harness domains are explicit: integer binomial `n` and Poisson
//! outputs/counts must be exactly representable by f32 (`n <= 16_777_215`), and
//! Poisson rates are limited to the largest exactly representable integer,
//! `16_777_215`, because their binomial continuation has the same bound.
//! Gamma/beta shapes in `[0.000001, 1_000_000]` are supported. Other values, non-integral binomial bounds, invalid
//! probabilities/scales, watchdog exhaustion, and non-finite arithmetic return
//! errors; they are never replaced with plausible parameters or capped samples.

use super::*;

const STATISTICS_SHADER: &str = include_str!("statistics.wgsl");

const OP_LEGACY_POISSON: u32 = 0;
const OP_LEGACY_BINOMIAL: u32 = 1;
const OP_GAMMA_BETA_GRAIN: u32 = 2;
const OP_GAMMA: u32 = 3;
const OP_BETA: u32 = 4;
const OP_LEGACY_POISSON_BINOMIAL_GRAIN: u32 = 5;

const MAX_EXACT_N: u32 = 16_777_215;
const MAX_LAMBDA: f64 = 16_777_215.0;
const MIN_SHAPE: f64 = 0.000_001;
const MAX_SHAPE: f64 = 1_000_000.0;
const DEFAULT_WATCHDOG: u32 = 65_536;
const WATCHDOG_BITS: u32 = 0x7fc1_0001;
const NUMERIC_BITS: u32 = 0x7fc1_0002;
const UNSUPPORTED_BITS: u32 = 0x7fc1_0003;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct StatisticsParams {
    width: u32,
    height: u32,
    operation: u32,
    reserved: u32,
    seed_lo: u32,
    seed_hi: u32,
    sublayer: u32,
    watchdog: u32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
}

const _: () = assert!(std::mem::size_of::<StatisticsParams>() == 48);

struct Harness {
    // Drop the pipeline before the device that owns it.
    kernel: Kernel,
    context: GpuContext,
}

impl Harness {
    fn new() -> Option<Self> {
        let context = GpuContext::new()?;
        let kernel =
            Kernel::new_conforming(&context, "reference-full-statistics", STATISTICS_SHADER, 2)
                .unwrap();
        Some(Self { kernel, context })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        width: usize,
        height: usize,
        operation: u32,
        a: f32,
        b: f32,
        c: f32,
        d: f32,
        seed: u64,
        sublayer: u32,
        watchdog: u32,
    ) -> Result<Vec<f64>, String> {
        let sample_count = width
            .checked_mul(height)
            .and_then(|count| count.checked_mul(3))
            .ok_or_else(|| "sample dimensions overflow usize".to_string())?;
        if width == 0 || height == 0 || width > u32::MAX as usize || height > u32::MAX as usize {
            return Err("unsupported sample dimensions".to_string());
        }
        let parameters = StatisticsParams {
            width: width as u32,
            height: height as u32,
            operation,
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            sublayer,
            watchdog,
            a,
            b,
            c,
            d,
            ..StatisticsParams::default()
        };
        let uniform = params(&self.context, &parameters);
        let output = std::sync::Arc::new(
            self.context
                .buffer(
                    (sample_count * std::mem::size_of::<f32>()) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let mut graph = ComputeGraph::new(&self.context, 1).unwrap();
        graph
            .dispatch(&self.kernel, &[&uniform, &output], width, height)
            .unwrap();
        let report = graph.finish().unwrap();
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.operations, 1);
        assert_eq!(report.dispatches, 1);
        assert_eq!(report.copies, 0);
        let mut samples = vec![0.0f32; sample_count];
        // Exactly one readback of completed samples; no CPU distribution sampler,
        // histogram dispatch, intermediate buffer, or host-side substitute.
        output.read_f32(&mut samples).unwrap();
        decode_samples(&samples)
    }

    fn poisson(&self, lambda: f64, seed: u64) -> Result<Vec<f64>, String> {
        self.poisson_with_watchdog(lambda, seed, DEFAULT_WATCHDOG)
    }

    fn poisson_with_watchdog(
        &self,
        lambda: f64,
        seed: u64,
        watchdog: u32,
    ) -> Result<Vec<f64>, String> {
        validate_poisson(lambda)?;
        self.dispatch(
            192,
            192,
            OP_LEGACY_POISSON,
            lambda as f32,
            0.0,
            0.0,
            0.0,
            seed,
            0,
            watchdog,
        )
    }

    fn binomial(&self, n: f64, probability: f64, seed: u64) -> Result<Vec<f64>, String> {
        validate_binomial(n, probability)?;
        self.dispatch(
            192,
            192,
            OP_LEGACY_BINOMIAL,
            n as f32,
            probability as f32,
            0.0,
            0.0,
            seed,
            0,
            DEFAULT_WATCHDOG,
        )
    }

    fn gamma(&self, shape: f64, scale: f64, seed: u64) -> Result<Vec<f64>, String> {
        validate_shape(shape, "gamma shape")?;
        if !scale.is_finite() || scale <= 0.0 {
            return Err("gamma scale must be finite and positive".to_string());
        }
        self.dispatch(
            192,
            192,
            OP_GAMMA,
            shape as f32,
            scale as f32,
            0.0,
            0.0,
            seed,
            0,
            DEFAULT_WATCHDOG,
        )
    }

    fn beta(&self, a: f64, b: f64, seed: u64) -> Result<Vec<f64>, String> {
        validate_shape(a, "beta a")?;
        validate_shape(b, "beta b")?;
        self.dispatch(
            192,
            192,
            OP_BETA,
            a as f32,
            b as f32,
            0.0,
            0.0,
            seed,
            0,
            DEFAULT_WATCHDOG,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn grain(
        &self,
        operation: u32,
        probability: f64,
        particles: f64,
        uniformity: f64,
        density_max: f64,
        seed: u64,
    ) -> Result<Vec<f64>, String> {
        validate_grain(operation, probability, particles, uniformity, density_max)?;
        self.dispatch(
            192,
            192,
            operation,
            probability as f32,
            particles as f32,
            uniformity as f32,
            density_max as f32,
            seed,
            0,
            DEFAULT_WATCHDOG,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn channel_batch(
        &self,
        width: usize,
        height: usize,
        operation: u32,
        a: f32,
        b: f32,
        seed: u64,
        sublayer: u32,
    ) -> Result<Vec<f32>, String> {
        let decoded = self.dispatch(
            width,
            height,
            operation,
            a,
            b,
            0.0,
            0.0,
            seed,
            sublayer,
            DEFAULT_WATCHDOG,
        )?;
        Ok(decoded.into_iter().map(|value| value as f32).collect())
    }
}

fn decode_samples(samples: &[f32]) -> Result<Vec<f64>, String> {
    let mut decoded = Vec::with_capacity(samples.len());
    for (index, sample) in samples.iter().enumerate() {
        match sample.to_bits() {
            WATCHDOG_BITS => {
                return Err(format!(
                    "ERROR: stochastic rejection watchdog exhausted at sample {index}"
                ));
            }
            NUMERIC_BITS => {
                return Err(format!(
                    "ERROR: non-finite/invalid stochastic arithmetic at sample {index}"
                ));
            }
            UNSUPPORTED_BITS => {
                return Err(format!(
                    "Unsupported: stochastic parameter/count exceeds the f32 implementation at sample {index}"
                ));
            }
            _ if !sample.is_finite() => {
                return Err(format!(
                    "ERROR: unexpected non-finite stochastic sample at {index}"
                ));
            }
            _ => decoded.push(f64::from(*sample)),
        }
    }
    Ok(decoded)
}

fn validate_poisson(lambda: f64) -> Result<(), String> {
    if !lambda.is_finite() || lambda < 0.0 || lambda > MAX_LAMBDA {
        return Err(format!(
            "Unsupported: legacy Poisson lambda must be finite in [0, {MAX_LAMBDA}], got {lambda}"
        ));
    }
    Ok(())
}

fn validate_binomial(n: f64, probability: f64) -> Result<(), String> {
    if !n.is_finite()
        || n < 0.0
        || n.fract() != 0.0
        || n > f64::from(MAX_EXACT_N)
        || (n as u32) as f64 != n
    {
        return Err(format!(
            "Unsupported: legacy binomial n must be an exactly representable integer in [0, {MAX_EXACT_N}], got {n}"
        ));
    }
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(format!(
            "legacy binomial probability must be finite in [0,1], got {probability}"
        ));
    }
    Ok(())
}

fn validate_shape(shape: f64, name: &str) -> Result<(), String> {
    if !shape.is_finite() || !(MIN_SHAPE..=MAX_SHAPE).contains(&shape) {
        return Err(format!(
            "Unsupported: {name} must be finite in [{MIN_SHAPE}, {MAX_SHAPE}], got {shape}"
        ));
    }
    Ok(())
}

fn validate_grain(
    operation: u32,
    probability: f64,
    particles: f64,
    uniformity: f64,
    density_max: f64,
) -> Result<(), String> {
    if !probability.is_finite()
        || !particles.is_finite()
        || particles < 0.0
        || !uniformity.is_finite()
        || !density_max.is_finite()
        || density_max <= 0.0
    {
        return Err("grain arguments must be finite with n>=0 and density_max>0".to_string());
    }
    let p = (probability as f32).clamp(1.0e-6, 1.0 - 1.0e-6);
    if operation == OP_GAMMA_BETA_GRAIN {
        if particles <= 0.0 {
            return Err("gamma-beta grain needs positive particle count".to_string());
        }
        let scale = 1.0 - uniformity as f32 + 1.0e-6;
        if !scale.is_finite() || scale <= 0.0 {
            return Err("Unsupported: gamma-beta grain has a non-positive gamma scale".to_string());
        }
        let gamma_shape = particles as f32 / scale;
        let beta_a = p * particles as f32;
        let beta_b = (1.0 - p) * particles as f32;
        for (name, shape) in [
            ("seed gamma shape", gamma_shape),
            ("beta a", beta_a),
            ("beta b", beta_b),
        ] {
            validate_shape(f64::from(shape), name)?;
        }
    } else if operation == OP_LEGACY_POISSON_BINOMIAL_GRAIN {
        let saturation = 1.0 - p * uniformity as f32 * (1.0 - 1.0e-6);
        if !saturation.is_finite() || saturation <= 0.0 {
            return Err("legacy grain has a non-positive saturation".to_string());
        }
        validate_poisson(f64::from(particles as f32 / saturation))?;
    } else {
        return Err("unknown full-statistics grain operation".to_string());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Moments {
    mean: f64,
    variance: f64,
    skewness: f64,
    excess_kurtosis: f64,
}

fn central_from_raw(raw: [f64; 4]) -> Moments {
    let [m1, m2, m3, m4] = raw;
    let variance = m2 - m1 * m1;
    let third = m3 - 3.0 * m2 * m1 + 2.0 * m1.powi(3);
    let fourth = m4 - 4.0 * m3 * m1 + 6.0 * m2 * m1 * m1 - 3.0 * m1.powi(4);
    Moments {
        mean: m1,
        variance,
        skewness: third / variance.powf(1.5),
        excess_kurtosis: fourth / (variance * variance) - 3.0,
    }
}

fn moments(values: &[f64]) -> Moments {
    assert!(!values.is_empty());
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mut second = 0.0;
    let mut third = 0.0;
    let mut fourth = 0.0;
    for value in values {
        let delta = value - mean;
        second += delta * delta;
        third += delta.powi(3);
        fourth += delta.powi(4);
    }
    let count = values.len() as f64;
    let variance = second / count;
    Moments {
        mean,
        variance,
        skewness: (third / count) / variance.powf(1.5),
        excess_kurtosis: (fourth / count) / (variance * variance) - 3.0,
    }
}

fn poisson_analytic(lambda: f64) -> Moments {
    Moments {
        mean: lambda,
        variance: lambda,
        skewness: 1.0 / lambda.sqrt(),
        excess_kurtosis: 1.0 / lambda,
    }
}

fn binomial_analytic(n: f64, probability: f64) -> Moments {
    let q = 1.0 - probability;
    let mean = n * probability;
    let variance = mean * q;
    Moments {
        mean,
        variance,
        skewness: (q - probability) / variance.sqrt(),
        excess_kurtosis: (1.0 - 6.0 * probability * q) / variance,
    }
}

fn gamma_raw(shape: f64, scale: f64, order: u32) -> f64 {
    scale.powi(order as i32)
        * (0..order)
            .map(|index| shape + f64::from(index))
            .product::<f64>()
}

fn beta_raw(a: f64, b: f64, order: u32) -> f64 {
    (0..order)
        .map(|index| (a + f64::from(index)) / (a + b + f64::from(index)))
        .product()
}

fn standard_moments_from_raw(raw_fn: impl Fn(u32) -> f64) -> Moments {
    central_from_raw([raw_fn(1), raw_fn(2), raw_fn(3), raw_fn(4)])
}

fn gamma_beta_grain_analytic(
    probability: f64,
    particles: f64,
    uniformity: f64,
    density_max: f64,
) -> Moments {
    let p = probability.clamp(1.0e-6, 1.0 - 1.0e-6);
    let scale = 1.0 - uniformity + 1.0e-6;
    let gamma_shape = particles / scale;
    let od = density_max / particles;
    standard_moments_from_raw(|order| {
        od.powi(order as i32)
            * gamma_raw(gamma_shape, scale, order)
            * beta_raw(p * particles, (1.0 - p) * particles, order)
    })
}

fn legacy_grain_analytic(
    probability: f64,
    particles: f64,
    uniformity: f64,
    density_max: f64,
) -> Moments {
    let p = probability.clamp(1.0e-6, 1.0 - 1.0e-6);
    let saturation = 1.0 - p * uniformity * (1.0 - 1.0e-6);
    let thinned_mean = particles / saturation * p;
    let factor = density_max / particles * saturation;
    let base = poisson_analytic(thinned_mean);
    Moments {
        mean: base.mean * factor,
        variance: base.variance * factor * factor,
        skewness: base.skewness,
        excess_kurtosis: base.excess_kurtosis,
    }
}

fn assert_analytic(
    label: &str,
    actual_values: &[f64],
    expected: Moments,
    variance_relative_tolerance: f64,
    skew_absolute_tolerance: f64,
    kurtosis_absolute_tolerance: f64,
) {
    let actual = moments(actual_values);
    let n = actual_values.len() as f64;
    let fourth_central = expected.variance * expected.variance * (expected.excess_kurtosis + 3.0);
    let mean_tolerance = 9.0 * (expected.variance / n).sqrt() + 1.0e-6;
    let variance_tolerance = (9.0 * ((fourth_central - expected.variance.powi(2)) / n).sqrt())
        .max(variance_relative_tolerance * expected.variance)
        + 1.0e-9;
    eprintln!(
        "{label}: n={} actual mean={:.8} var={:.8} skew={:.6} excess={:.6}; expected mean={:.8} var={:.8} skew={:.6} excess={:.6}; tolerances mean={:.6} var={:.6}",
        actual_values.len(), actual.mean, actual.variance, actual.skewness,
        actual.excess_kurtosis, expected.mean, expected.variance,
        expected.skewness, expected.excess_kurtosis, mean_tolerance, variance_tolerance,
    );
    assert!(
        actual.mean.is_finite() && actual.variance.is_finite(),
        "{label}: non-finite moments"
    );
    assert!(
        (actual.mean - expected.mean).abs() <= mean_tolerance,
        "{label}: mean mismatch, actual={} expected={} tolerance={mean_tolerance}",
        actual.mean,
        expected.mean,
    );
    assert!(
        (actual.variance - expected.variance).abs() <= variance_tolerance,
        "{label}: variance mismatch, actual={} expected={} tolerance={variance_tolerance}",
        actual.variance,
        expected.variance,
    );
    assert!(
        (actual.skewness - expected.skewness).abs()
            <= skew_absolute_tolerance + 9.0 * (6.0 / n).sqrt(),
        "{label}: skewness mismatch, actual={} expected={}",
        actual.skewness,
        expected.skewness,
    );
    assert!(
        (actual.excess_kurtosis - expected.excess_kurtosis).abs()
            <= kurtosis_absolute_tolerance + 9.0 * (24.0 / n).sqrt(),
        "{label}: excess kurtosis mismatch, actual={} expected={}",
        actual.excess_kurtosis,
        expected.excess_kurtosis,
    );
}

fn poisson_pmf(lambda: f64, k: usize) -> f64 {
    if lambda == 0.0 {
        return f64::from(k == 0);
    }
    // The log form remains valid for the large-PTRS/thinning cases where
    // exp(-lambda) underflows before recurrence can reach the mode.
    (-lambda + k as f64 * lambda.ln() - log_factorial(k)).exp()
}

fn log_factorial(n: usize) -> f64 {
    (1..=n).map(|value| (value as f64).ln()).sum()
}

fn binomial_pmf(n: usize, probability: f64, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    if probability == 0.0 {
        return f64::from(k == 0);
    }
    if probability == 1.0 {
        return f64::from(k == n);
    }
    (log_factorial(n) - log_factorial(k) - log_factorial(n - k)
        + k as f64 * probability.ln()
        + (n - k) as f64 * (1.0 - probability).ln())
    .exp()
}

fn assert_pmf(label: &str, values: &[f64], probability: f64) {
    let observed =
        values.iter().filter(|value| **value == 1.0).count() as f64 / values.len() as f64;
    let tolerance = 9.0 * (probability * (1.0 - probability) / values.len() as f64).sqrt() + 1.0e-6;
    eprintln!(
        "{label}: observed={observed:.8}, expected={probability:.8}, tolerance={tolerance:.8}"
    );
    assert!(
        (observed - probability).abs() <= tolerance,
        "{label}: observed={observed}, expected={probability}, tolerance={tolerance}"
    );
}

fn indicator_values(values: &[f64], target: f64) -> Vec<f64> {
    values
        .iter()
        .map(|value| f64::from(*value == target))
        .collect()
}

fn assert_cdf(label: &str, values: &[f64], x: f64, expected: f64) {
    let observed = values.iter().filter(|value| **value <= x).count() as f64 / values.len() as f64;
    let tolerance = 9.0 * (expected * (1.0 - expected) / values.len() as f64).sqrt() + 1.0e-6;
    eprintln!("{label}: CDF({x}) observed={observed:.8}, expected={expected:.8}, tolerance={tolerance:.8}");
    assert!(
        (observed - expected).abs() <= tolerance,
        "{label}: observed={observed}, expected={expected}, tolerance={tolerance}"
    );
}

fn assert_discrete_support(label: &str, values: &[f64], maximum: Option<u32>) {
    for (index, value) in values.iter().enumerate() {
        assert!(
            *value >= 0.0 && value.fract() == 0.0,
            "{label}: non-integer/negative sample {value} at {index}"
        );
        if let Some(maximum) = maximum {
            assert!(
                *value <= f64::from(maximum),
                "{label}: sample {value} exceeds n={maximum} at {index}"
            );
        }
    }
}

fn assert_continuous(label: &str, values: &[f64], unit_interval: bool) {
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{label}: non-finite output"
    );
    assert!(
        values.iter().any(|value| value.fract() != 0.0),
        "{label}: continuous distribution collapsed to integers"
    );
    if unit_interval {
        assert!(
            values.iter().all(|value| (0.0..=1.0).contains(value)),
            "{label}: output outside beta support: min={:?} max={:?}",
            values.iter().copied().reduce(f64::min),
            values.iter().copied().reduce(f64::max),
        );
    }
}

#[test]
fn full_statistics_shader_compiles_as_vulkan_11_spirv() {
    let words = crate::context::compile_vulkan_11_conforming(
        STATISTICS_SHADER,
        "reference-full-statistics",
    )
    .unwrap();
    assert_eq!(words[0], 0x0723_0203);
    assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
    assert_eq!((words[1] >> 8) & 0xff, 3);
}

#[test]
fn parameter_domains_reject_non_integer_counts_and_fake_substitutions() {
    for lambda in [-1.0, f64::NAN, f64::INFINITY, MAX_LAMBDA + 1.0] {
        assert!(validate_poisson(lambda).unwrap_err().contains("Poisson"));
    }
    for n in [-1.0, 0.5, 7.25, f64::NAN, f64::from(MAX_EXACT_N) + 1.0] {
        assert!(validate_binomial(n, 0.5).is_err(), "accepted n={n}");
    }
    for probability in [-1.0e-8, 1.0000001, f64::NAN] {
        assert!(validate_binomial(10.0, probability).is_err());
    }
    validate_binomial(0.0, 0.0).unwrap();
    validate_binomial(f64::from(MAX_EXACT_N), 1.0).unwrap();
    for shape in [0.0, 0.000_000_9, -1.0, MAX_SHAPE + 1.0, f64::NAN] {
        assert!(validate_shape(shape, "shape").is_err());
    }
    validate_grain(OP_GAMMA_BETA_GRAIN, 0.0, 7.5, 0.85, 2.2).unwrap();
    validate_grain(OP_GAMMA_BETA_GRAIN, 1.0, 7.5, 0.85, 2.2).unwrap();
    assert!(validate_grain(OP_GAMMA_BETA_GRAIN, 0.5, 7.5, 1.01, 2.2).is_err());
    assert!(validate_grain(OP_GAMMA_BETA_GRAIN, 0.5, 0.0, 0.9, 2.2).is_err());
}

#[test]
fn watchdog_exhaustion_is_an_error_not_a_capped_sample() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping watchdog GPU test");
        return;
    };
    let error = harness
        .poisson_with_watchdog(9.0, 0x1234_5678_9abc_def0, 0)
        .unwrap_err();
    assert!(error.contains("watchdog"), "unexpected error: {error}");
}

#[test]
fn legacy_poisson_multiplication_and_ptrs_match_exact_distribution() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping legacy Poisson GPU test");
        return;
    };
    let seed = 0x8877_6655_4433_2211;
    for (lambda, histogram_points) in [
        (0.0, vec![0usize, 1]),
        (0.25, vec![0, 1, 2, 3]),
        (7.5, vec![0, 3, 7, 12]),
        (9.999, vec![0, 5, 10, 15]),
        (10.0, vec![0, 5, 10, 15]),
        (35.0, vec![20, 30, 35, 40, 50]),
        (100.0, vec![80, 90, 100, 110, 125]),
    ] {
        let values = harness.poisson(lambda, seed).unwrap();
        assert_eq!(
            values,
            harness.poisson(lambda, seed).unwrap(),
            "same-seed Poisson changed"
        );
        assert_discrete_support("legacy Poisson", &values, None);
        if lambda == 0.0 {
            assert!(values.iter().all(|value| *value == 0.0));
            continue;
        }
        assert_analytic(
            &format!(
                "legacy Poisson lambda={lambda} ({} branch)",
                if lambda < 10.0 {
                    "multiplication"
                } else {
                    "PTRS"
                }
            ),
            &values,
            poisson_analytic(lambda),
            0.025,
            0.035,
            0.12,
        );
        for k in histogram_points {
            assert_pmf(
                &format!("Poisson({lambda}) P(X={k})"),
                &indicator_values(&values, k as f64),
                poisson_pmf(lambda, k),
            );
        }
    }
    let values = harness.poisson(35.0, seed).unwrap();
    assert_ne!(values, harness.poisson(35.0, seed ^ 1).unwrap());
    let other_sublayer = harness
        .dispatch(
            192,
            192,
            OP_LEGACY_POISSON,
            35.0,
            0.0,
            0.0,
            0.0,
            seed,
            1,
            DEFAULT_WATCHDOG,
        )
        .unwrap();
    assert_ne!(values, other_sublayer);
}

#[test]
fn legacy_binomial_inversion_btpe_complements_and_endpoints_match_exact_distribution() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping legacy binomial GPU test");
        return;
    };
    let seed = 0x1357_9bdf_2468_ace0;
    for (label, n, probability) in [
        ("small-n inversion", 12u32, 0.3f64),
        ("mean=30 inversion threshold", 60, 0.5),
        ("mean>30 BTPE", 61, 0.5),
        ("complement inversion", 100, 0.9),
        ("complement BTPE", 400, 0.9),
        ("low-probability inversion", 200, 0.02),
    ] {
        let values = harness.binomial(f64::from(n), probability, seed).unwrap();
        assert_eq!(
            values,
            harness.binomial(f64::from(n), probability, seed).unwrap()
        );
        assert_discrete_support(label, &values, Some(n));
        assert_analytic(
            &format!("legacy binomial {label} n={n} p={probability}"),
            &values,
            binomial_analytic(f64::from(n), probability),
            0.025,
            0.04,
            0.12,
        );
        let mean = f64::from(n) * probability;
        let deviation = (mean * (1.0 - probability)).sqrt();
        let points: Vec<usize> = if n <= 12 {
            (0..=n as usize).collect()
        } else {
            vec![
                0,
                (mean - deviation).round().clamp(0.0, f64::from(n)) as usize,
                mean.round() as usize,
                (mean + deviation).round().clamp(0.0, f64::from(n)) as usize,
                n as usize,
            ]
        };
        for k in points {
            assert_pmf(
                &format!("Binomial(n={n},p={probability}) P(X={k})"),
                &indicator_values(&values, k as f64),
                binomial_pmf(n as usize, probability, k),
            );
        }
    }
    for (n, probability, expected) in [(0u32, 0.4f64, 0.0), (17, 0.0, 0.0), (17, 1.0, 17.0)] {
        let values = harness.binomial(f64::from(n), probability, seed).unwrap();
        assert!(
            values.iter().all(|value| *value == expected),
            "endpoint n={n} p={probability} failed"
        );
    }
    let values = harness.binomial(400.0, 0.9, seed).unwrap();
    assert_ne!(values, harness.binomial(400.0, 0.9, seed ^ 1).unwrap());
}

#[test]
fn gamma_all_rejection_branches_match_scipy_moments_and_histograms() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping gamma GPU test");
        return;
    };
    let seed = 0xdead_beef_0123_4567;
    for (label, shape, scale) in [
        ("Ahrens-Dieter", 0.5f64, 2.25f64),
        ("exponential", 1.0, 0.75),
        ("Marsaglia-Tsang Erlang", 2.0, 0.5),
        ("Marsaglia-Tsang non-integer", 3.5, 0.2),
    ] {
        let values = harness.gamma(shape, scale, seed).unwrap();
        assert_eq!(values, harness.gamma(shape, scale, seed).unwrap());
        assert_continuous(label, &values, false);
        assert!(values.iter().all(|value| *value >= 0.0));
        assert_analytic(
            &format!("SciPy-compatible gamma {label} shape={shape} scale={scale}"),
            &values,
            standard_moments_from_raw(|order| gamma_raw(shape, scale, order)),
            0.05,
            0.10,
            // Shape 0.5 has excess kurtosis 12 and very slow fourth-moment
            // convergence; the other cases use the tighter absolute tolerance.
            if shape == 0.5 { 1.5 } else { 0.45 },
        );
        if shape == 1.0 {
            for x in [0.25, 0.75, 1.5] {
                assert_cdf("Gamma(1, scale=.75)", &values, x, 1.0 - (-x / scale).exp());
            }
        } else if shape == 2.0 {
            for x in [0.25, 0.75, 1.5] {
                assert_cdf(
                    "Gamma(2, scale=.5)",
                    &values,
                    x,
                    1.0 - (-x / scale).exp() * (1.0 + x / scale),
                );
            }
        } else if shape == 0.5 {
            // An independent closed-form arcsine-like special case is not used
            // here; the full first four moments test the non-integer shape.
            assert!(values.iter().any(|value| *value < scale * 0.05));
        }
    }
    let values = harness.gamma(3.5, 0.2, seed).unwrap();
    assert_ne!(values, harness.gamma(3.5, 0.2, seed ^ 1).unwrap());
}

#[test]
fn beta_johnk_and_gamma_ratio_branches_match_scipy_moments_and_cdfs() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping beta GPU test");
        return;
    };
    let seed = 0xfeed_face_cafe_beef;
    for (label, a, b) in [
        ("Johnk arcsine", 0.5f64, 0.5f64),
        ("Johnk uniform", 1.0, 1.0),
        ("gamma ratio beta(2,1)", 2.0, 1.0),
        ("gamma ratio beta(1,2)", 1.0, 2.0),
        ("gamma ratio non-integer", 2.5, 4.0),
    ] {
        let values = harness.beta(a, b, seed).unwrap();
        assert_eq!(values, harness.beta(a, b, seed).unwrap());
        assert_continuous(label, &values, true);
        assert_analytic(
            &format!("SciPy-compatible beta {label} a={a} b={b}"),
            &values,
            standard_moments_from_raw(|order| beta_raw(a, b, order)),
            0.03,
            0.05,
            0.18,
        );
        for x in [0.2f64, 0.5, 0.8] {
            let expected = match (a, b) {
                (0.5, 0.5) => 2.0 / std::f64::consts::PI * x.sqrt().asin(),
                (1.0, 1.0) => x,
                (2.0, 1.0) => x * x,
                (1.0, 2.0) => 1.0 - (1.0 - x) * (1.0 - x),
                _ => continue,
            };
            assert_cdf(&format!("Beta({a},{b})"), &values, x, expected);
        }
    }
    let values = harness.beta(2.5, 4.0, seed).unwrap();
    assert_ne!(values, harness.beta(2.5, 4.0, seed ^ 1).unwrap());
}

#[test]
fn gamma_beta_grain_uses_exact_non_integer_particle_product_distribution() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping gamma-beta grain GPU test");
        return;
    };
    let seed = 0x0123_4567_89ab_cdef;
    for (label, probability, particles, uniformity, density_max) in [
        (
            "non-integer Johnk/gamma product",
            0.3f64,
            7.5f64,
            0.85f64,
            2.2f64,
        ),
        ("larger gamma-ratio product", 0.75, 40.25, 0.98, 2.4),
        ("low uniformity", 0.45, 3.25, 0.1, 1.7),
    ] {
        let arguments = (
            f64::from(probability as f32),
            f64::from(particles as f32),
            f64::from(uniformity as f32),
            f64::from(density_max as f32),
        );
        let values = harness
            .grain(
                OP_GAMMA_BETA_GRAIN,
                probability,
                particles,
                uniformity,
                density_max,
                seed,
            )
            .unwrap();
        assert_eq!(
            values,
            harness
                .grain(
                    OP_GAMMA_BETA_GRAIN,
                    probability,
                    particles,
                    uniformity,
                    density_max,
                    seed
                )
                .unwrap()
        );
        assert_continuous(label, &values, false);
        assert!(values.iter().all(|value| *value >= 0.0));
        assert_analytic(
            &format!("gamma-beta grain {label} p={probability} n={particles} u={uniformity}"),
            &values,
            gamma_beta_grain_analytic(arguments.0, arguments.1, arguments.2, arguments.3),
            0.09,
            0.18,
            0.65,
        );
        // E[beta * seeds * od] = p*density_max; replacing gamma/beta with their
        // means would have zero variance and replacing them with normals alters
        // these higher moments.
        assert!(moments(&values).variance > 1.0e-7);
    }
    for probability in [0.0, 1.0] {
        let values = harness
            .grain(OP_GAMMA_BETA_GRAIN, probability, 7.5, 0.85, 2.2, seed)
            .unwrap();
        assert!(values
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        eprintln!(
            "gamma-beta clipped endpoint p={probability}: mean={}",
            moments(&values).mean
        );
    }
    let values = harness
        .grain(OP_GAMMA_BETA_GRAIN, 0.3, 7.5, 0.85, 2.2, seed)
        .unwrap();
    assert_ne!(
        values,
        harness
            .grain(OP_GAMMA_BETA_GRAIN, 0.3, 7.5, 0.85, 2.2, seed ^ 1)
            .unwrap()
    );
}

#[test]
fn full_legacy_poisson_binomial_grain_is_exact_poisson_thinning_not_fast_normals() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping full legacy grain GPU test");
        return;
    };
    let seed = 0x4242_1234_abcd_9876;
    for (label, probability, particles, uniformity, density_max) in [
        (
            "Poisson seed multiplication/inversion",
            0.3f64,
            7.5f64,
            0.85f64,
            2.2f64,
        ),
        ("Poisson PTRS/binomial BTPE", 0.7, 400.0, 0.98, 2.4),
        ("non-integer particle count", 0.45, 12.75, 0.2, 1.7),
    ] {
        let arguments = (
            f64::from(probability as f32),
            f64::from(particles as f32),
            f64::from(uniformity as f32),
            f64::from(density_max as f32),
        );
        let values = harness
            .grain(
                OP_LEGACY_POISSON_BINOMIAL_GRAIN,
                probability,
                particles,
                uniformity,
                density_max,
                seed,
            )
            .unwrap();
        assert_eq!(
            values,
            harness
                .grain(
                    OP_LEGACY_POISSON_BINOMIAL_GRAIN,
                    probability,
                    particles,
                    uniformity,
                    density_max,
                    seed
                )
                .unwrap()
        );
        let expected = legacy_grain_analytic(arguments.0, arguments.1, arguments.2, arguments.3);
        assert_analytic(
            &format!("full legacy grain {label} p={probability} n={particles}"),
            &values,
            expected,
            0.07,
            0.10,
            0.35,
        );

        let p = arguments.0.clamp(1.0e-6, 1.0 - 1.0e-6);
        let saturation = 1.0 - p * arguments.2 * (1.0 - 1.0e-6);
        let factor = arguments.3 / arguments.1 * saturation;
        let developed: Vec<f64> = values
            .iter()
            .map(|value| (value / factor).round())
            .collect();
        assert_discrete_support("thinned legacy grain", &developed, None);
        for actual in values.iter().zip(&developed) {
            assert!(
                (actual.0 - actual.1 * factor).abs() < 2.0e-5,
                "grain scaling does not preserve integer developed counts"
            );
        }
        let thinned_mean = arguments.1 / saturation * p;
        for k in [
            0usize,
            thinned_mean.round() as usize,
            (thinned_mean + thinned_mean.sqrt()).round() as usize,
        ] {
            assert_pmf(
                &format!("legacy thinned grain mean={thinned_mean:.6} P(X={k})"),
                &indicator_values(&developed, k as f64),
                poisson_pmf(thinned_mean, k),
            );
        }
    }
}

#[test]
fn production_scale_btpe_counts_and_probability_endpoints_do_not_fail() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping large BTPE GPU test");
        return;
    };
    for (n, probability) in [
        (33_938.0, 0.5),
        (66_139.0, 0.9),
        (140_011.0, 0.999_999),
        (282_584.0, 0.1),
        (282_584.0, 0.5),
        (282_584.0, 0.9),
    ] {
        match harness.binomial(n, probability, 0x51a7) {
            Ok(values) => {
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                let expected = n * probability;
                let standard_error =
                    (n * probability * (1.0 - probability)).sqrt() / (values.len() as f64).sqrt();
                assert!(
                    (mean - expected).abs() <= 12.0 * standard_error + 1e-3,
                    "n={n} p={probability}: mean={mean}, expected={expected}"
                );
            }
            Err(error) => {
                panic!("n={n} p={probability}: {error}");
            }
        }
    }
    let mut low_probability_samples = Vec::new();
    for seed in 0..8u64 {
        let values = harness
            .binomial(282_584.0, 0.000_001, 0x51a7 ^ (seed * 0x101))
            .unwrap();
        low_probability_samples.extend(values);
    }
    for k in 0..=6 {
        let expected = binomial_pmf(282_584, 0.000_001, k);
        assert_pmf(
            &format!("large-n low-probability inversion P({k})"),
            &indicator_values(&low_probability_samples, k as f64),
            expected,
        );
    }
    let mean = low_probability_samples.iter().sum::<f64>() / low_probability_samples.len() as f64;
    let expected: f64 = 282_584.0_f64 * 0.000_001_f64;
    let standard_error =
        (expected * (1.0 - 0.000_001)).sqrt() / (low_probability_samples.len() as f64).sqrt();
    println!(
        "large-n low-probability inversion across 8 streams: mean={mean}, expected={expected}"
    );
    assert!(
        (mean - expected).abs() <= 12.0 * standard_error + 1e-4,
        "low-probability inversion has a biased mean: {mean} versus {expected}"
    );

    for probability in [0.5, 0.95, 1.0 - 1.0e-6] {
        match harness.grain(
            OP_LEGACY_POISSON_BINOMIAL_GRAIN,
            probability,
            282_584.0,
            0.97,
            0.563_600_1,
            0x51a7,
        ) {
            Ok(values) => {
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                let expected = probability * 0.563_600_1;
                assert!(
                    (mean - expected).abs() < 0.001,
                    "production grain p={probability}: mean={mean}, expected={expected}"
                );
            }
            Err(error) => {
                panic!("production grain p={probability}: {error}");
            }
        }
    }
}

#[test]
fn counter_dispatch_is_same_seed_stable_and_changes_only_requested_coordinates() {
    let Some(harness) = Harness::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping counter-coordinate GPU test");
        return;
    };
    let seed = 0x0123_4567_89ab_cdef;
    let base = harness
        .channel_batch(127, 31, OP_LEGACY_BINOMIAL, 61.0, 0.5, seed, 0)
        .unwrap();
    assert_eq!(
        base,
        harness
            .channel_batch(127, 31, OP_LEGACY_BINOMIAL, 61.0, 0.5, seed, 0)
            .unwrap()
    );
    assert_ne!(
        base,
        harness
            .channel_batch(127, 31, OP_LEGACY_BINOMIAL, 61.0, 0.5, seed ^ 1, 0)
            .unwrap()
    );
    assert_ne!(
        base,
        harness
            .channel_batch(127, 31, OP_LEGACY_BINOMIAL, 61.0, 0.5, seed, 1)
            .unwrap()
    );
    // RGB channels have their own effect-coordinate stream; equality would mean
    // accidentally sharing one random draw and falsely shrinking image moments.
    for pixel in base.as_chunks::<3>().0.iter().take(100) {
        assert!(pixel[0] != pixel[1] || pixel[1] != pixel[2] || pixel[0] != pixel[2]);
    }
}
