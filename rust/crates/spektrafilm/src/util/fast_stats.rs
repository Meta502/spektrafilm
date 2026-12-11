//! Random variate helpers used by grain and glare.
//!
//! The Python reference has two code paths: SciPy's generators and Numba
//! ports of the same distributions.  The exact stream is tied to NumPy's
//! global RNG, so byte-identical stochastic output across languages is not
//! meaningful.  The algorithms below preserve the same distributions and
//! approximation thresholds; a seeded MT19937 generator makes Rust runs
//! reproducible.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

pub type Rng64 = StdRng;

pub fn seeded(seed: u64) -> Rng64 {
    StdRng::seed_from_u64(seed)
}

/// Numba `fast_poisson` algorithm with a Rust RNG.
pub fn fast_poisson(lam: &[f64], rng: &mut Rng64) -> Vec<i64> {
    let mut out = vec![0i64; lam.len()];
    for (o, l) in out.iter_mut().zip(lam) {
        let lam = *l;
        if lam <= 0.0 {
            *o = 0;
        } else if lam < 30.0 {
            let limit = (-lam).exp();
            let mut p = 1.0;
            let mut k = 0;
            while p > limit {
                k += 1;
                p *= rng.random::<f64>();
            }
            *o = k - 1;
        } else {
            let z: f64 = StandardNormal.sample(rng);
            let sample = lam + lam.sqrt() * z;
            *o = sample.round().max(0.0) as i64;
        }
    }
    out
}

/// Numba `fast_binomial` algorithm with a Rust RNG.
pub fn fast_binomial(n: &[i64], p: &[f64], rng: &mut Rng64) -> Vec<i64> {
    let mut out = vec![0i64; n.len()];
    for i in 0..n.len() {
        let n_val = n[i];
        let p_val = p[i];
        if p_val <= 0.0 {
            out[i] = 0;
        } else if p_val >= 1.0 {
            out[i] = n_val;
        } else if n_val < 25 {
            let mut count = 0;
            for _ in 0..n_val {
                if rng.random::<f64>() < p_val {
                    count += 1;
                }
            }
            out[i] = count;
        } else {
            let mean = n_val as f64 * p_val;
            let var = n_val as f64 * p_val * (1.0 - p_val);
            if var > 10.0 {
                let z: f64 = StandardNormal.sample(rng);
                out[i] = (mean + var.sqrt() * z).round().clamp(0.0, n_val as f64) as i64;
            } else {
                let u = rng.random::<f64>();
                let mut cdf = 0.0;
                let mut prob = (1.0 - p_val).powi(n_val as i32);
                let mut k = 0;
                while cdf < u && k <= n_val {
                    cdf += prob;
                    if k < n_val {
                        prob *= ((n_val - k) as f64 / (k + 1) as f64) * (p_val / (1.0 - p_val));
                    }
                    k += 1;
                }
                out[i] = k - 1;
            }
        }
    }
    out
}

/// In-place variant of [`fast_binomial`] used by grain, avoiding one full
/// `Vec<i64>` allocation per particle layer.
pub fn fast_binomial_in_place(mut n: Vec<i64>, p: &[f64], rng: &mut Rng64) -> Vec<i64> {
    for i in 0..n.len() {
        let n_val = n[i];
        let p_val = p[i];
        n[i] = if p_val <= 0.0 {
            0
        } else if p_val >= 1.0 {
            n_val
        } else if n_val < 25 {
            let mut count = 0;
            for _ in 0..n_val {
                if rng.random::<f64>() < p_val {
                    count += 1;
                }
            }
            count
        } else {
            let mean = n_val as f64 * p_val;
            let var = n_val as f64 * p_val * (1.0 - p_val);
            if var > 10.0 {
                let z: f64 = StandardNormal.sample(rng);
                (mean + var.sqrt() * z).round().clamp(0.0, n_val as f64) as i64
            } else {
                let u = rng.random::<f64>();
                let mut cdf = 0.0;
                let mut prob = (1.0 - p_val).powi(n_val as i32);
                let mut k = 0;
                while cdf < u && k <= n_val {
                    cdf += prob;
                    if k < n_val {
                        prob *= ((n_val - k) as f64 / (k + 1) as f64) * (p_val / (1.0 - p_val));
                    }
                    k += 1;
                }
                k - 1
            }
        };
    }
    n
}

pub fn fast_lognormal_from_mean_std(mean: &[f64], std: &[f64], rng: &mut Rng64) -> Vec<f64> {
    let mut out = vec![0.0; mean.len()];
    for i in 0..mean.len() {
        let m = mean[i];
        let s = std[i];
        if m <= 0.0 {
            out[i] = 0.0;
        } else {
            let sigma2 = (1.0 + (s * s) / (m * m)).ln();
            let sigma = sigma2.sqrt();
            let mu = m.ln() - sigma2 / 2.0;
            let z: f64 = StandardNormal.sample(rng);
            out[i] = (mu + sigma * z).exp();
        }
    }
    out
}
