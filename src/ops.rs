use rayon::prelude::*;

/// Root-mean-square layer normalization, as used in place of LayerNorm in
/// Llama-style transformers (no mean-subtraction, no bias).
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32]) {
    let size = x.len() as f32;
    let mean_sq: f32 = x.iter().map(|v| v * v).sum::<f32>() / size;
    let scale = 1.0 / (mean_sq + 1e-5).sqrt();
    for ((o, &xi), &w) in out.iter_mut().zip(x).zip(weight) {
        *o = w * (scale * xi);
    }
}

pub fn softmax(x: &mut [f32]) {
    let max_val = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// `xout = W @ x`, where `w` is a row-major `(d, n)` matrix stored flat and
/// `x` has length `n`, producing `xout` of length `d`.
///
/// This is the dominant cost of a forward pass (every attention/FFN
/// projection is one of these), so rows are computed in parallel with rayon
/// rather than looping sequentially.
pub fn matmul(xout: &mut [f32], x: &[f32], w: &[f32], n: usize) {
    xout.par_iter_mut().enumerate().for_each(|(i, out)| {
        let row = &w[i * n..i * n + n];
        *out = dot(row, x);
    });
}

/// Single-threaded reference matmul, kept only so the benchmark can show the
/// speedup `matmul` gets from parallelizing over output rows.
pub fn matmul_seq(xout: &mut [f32], x: &[f32], w: &[f32], n: usize) {
    for (i, out) in xout.iter_mut().enumerate() {
        let row = &w[i * n..i * n + n];
        *out = dot(row, x);
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
