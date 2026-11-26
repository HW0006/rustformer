use crate::ops::softmax;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Turns a logit vector into a single next-token choice.
pub struct Sampler {
    temperature: f32,
    topp: f32,
    rng: StdRng,
}

impl Sampler {
    pub fn new(temperature: f32, topp: f32, seed: u64) -> Self {
        Sampler {
            temperature,
            topp,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> usize {
        if self.temperature == 0.0 {
            return argmax(logits);
        }
        for l in logits.iter_mut() {
            *l /= self.temperature;
        }
        softmax(logits);
        if self.topp <= 0.0 || self.topp >= 1.0 {
            sample_from_cdf(logits, self.rng.gen::<f32>())
        } else {
            sample_topp(logits, self.topp, &mut self.rng)
        }
    }
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}

fn sample_from_cdf(probs: &[f32], coin: f32) -> usize {
    let mut cdf = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if coin < cdf {
            return i;
        }
    }
    probs.len() - 1
}

/// Nucleus sampling: restrict to the smallest set of highest-probability
/// tokens whose cumulative probability exceeds `topp`, renormalize, sample.
fn sample_topp(probs: &[f32], topp: f32, rng: &mut StdRng) -> usize {
    let mut indices: Vec<usize> = (0..probs.len()).collect();
    indices.sort_unstable_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());

    let mut cumulative = 0.0;
    let mut cutoff = indices.len();
    for (rank, &idx) in indices.iter().enumerate() {
        cumulative += probs[idx];
        if cumulative > topp {
            cutoff = rank + 1;
            break;
        }
    }
    let top = &indices[..cutoff];
    let total: f32 = top.iter().map(|&i| probs[i]).sum();
    let coin = rng.gen::<f32>() * total;

    let mut cdf = 0.0;
    for &idx in top {
        cdf += probs[idx];
        if coin < cdf {
            return idx;
        }
    }
    top[top.len() - 1]
}
