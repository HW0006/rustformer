use crate::checkpoint::Weights;
use crate::config::Config;
use crate::ops::{matmul, rmsnorm, silu, softmax};

/// Scratch activation buffers and the KV cache, reused across every token
/// generated so the hot loop does no allocation.
pub struct RunState {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    q: Vec<f32>,
    att: Vec<f32>,
    pub logits: Vec<f32>,
    // (n_layers, seq_len, kv_dim)
    key_cache: Vec<f32>,
    value_cache: Vec<f32>,
}

impl RunState {
    fn new(cfg: &Config) -> Self {
        let kv_cache_size = cfg.n_layers * cfg.seq_len * cfg.kv_dim();
        RunState {
            x: vec![0.0; cfg.dim],
            xb: vec![0.0; cfg.dim],
            xb2: vec![0.0; cfg.dim],
            hb: vec![0.0; cfg.hidden_dim],
            hb2: vec![0.0; cfg.hidden_dim],
            q: vec![0.0; cfg.dim],
            att: vec![0.0; cfg.n_heads * cfg.seq_len],
            logits: vec![0.0; cfg.vocab_size],
            key_cache: vec![0.0; kv_cache_size],
            value_cache: vec![0.0; kv_cache_size],
        }
    }
}

pub struct Transformer<'a> {
    pub config: Config,
    weights: Weights<'a>,
    state: RunState,
}

impl<'a> Transformer<'a> {
    pub fn new(config: Config, weights: Weights<'a>) -> Self {
        let state = RunState::new(&config);
        Transformer {
            config,
            weights,
            state,
        }
    }

    /// Runs one token through the full stack of transformer layers at
    /// position `pos` in the sequence, returning logits over the vocabulary.
    /// `pos` also indexes the KV cache, so the attention cost is O(pos), not
    /// O(seq_len^2) recomputed from scratch each step.
    pub fn forward(&mut self, token: usize, pos: usize) -> &[f32] {
        let cfg = &self.config;
        let dim = cfg.dim;
        let kv_dim = cfg.kv_dim();
        let kv_mul = cfg.n_heads / cfg.n_kv_heads;
        let head_size = cfg.head_size();
        let w = &self.weights;
        let s = &mut self.state;

        s.x.copy_from_slice(&w.token_embedding_table[token * dim..token * dim + dim]);

        for l in 0..cfg.n_layers {
            rmsnorm(&mut s.xb, &s.x, &w.rms_att_weight[l * dim..l * dim + dim]);

            matmul(
                &mut s.q,
                &s.xb,
                &w.wq[l * dim * dim..(l + 1) * dim * dim],
                dim,
            );
            let k_cache_layer =
                &mut s.key_cache[l * cfg.seq_len * kv_dim..(l + 1) * cfg.seq_len * kv_dim];
            let v_cache_layer =
                &mut s.value_cache[l * cfg.seq_len * kv_dim..(l + 1) * cfg.seq_len * kv_dim];
            let k_slot = &mut k_cache_layer[pos * kv_dim..pos * kv_dim + kv_dim];
            let v_slot = &mut v_cache_layer[pos * kv_dim..pos * kv_dim + kv_dim];
            matmul(
                k_slot,
                &s.xb,
                &w.wk[l * dim * kv_dim..(l + 1) * dim * kv_dim],
                dim,
            );
            matmul(
                v_slot,
                &s.xb,
                &w.wv[l * dim * kv_dim..(l + 1) * dim * kv_dim],
                dim,
            );

            // RoPE: rotate each consecutive pair of dims in q (and k, up to
            // kv_dim) by an angle proportional to position and inversely
            // proportional to frequency index, giving relative-position-aware
            // dot products in attention without any learned position embedding.
            let mut i = 0;
            while i < dim {
                let head_dim = (i % head_size) as f32;
                let freq = 1.0 / 10000f32.powf(head_dim / head_size as f32);
                let angle = pos as f32 * freq;
                let (fci, fcr) = angle.sin_cos();
                let rotn = if i < kv_dim { 2 } else { 1 };
                for v in 0..rotn {
                    let vec = if v == 0 {
                        &mut s.q[..]
                    } else {
                        &mut k_slot[..]
                    };
                    let v0 = vec[i];
                    let v1 = vec[i + 1];
                    vec[i] = v0 * fcr - v1 * fci;
                    vec[i + 1] = v0 * fci + v1 * fcr;
                }
                i += 2;
            }

            // Multi-head attention. Heads share key/value heads in groups of
            // `kv_mul` when n_kv_heads < n_heads (grouped-query attention).
            for h in 0..cfg.n_heads {
                let q_head = &s.q[h * head_size..h * head_size + head_size];
                let att_head = &mut s.att[h * cfg.seq_len..h * cfg.seq_len + pos + 1];
                for t in 0..=pos {
                    let k_t = &k_cache_layer[t * kv_dim + (h / kv_mul) * head_size
                        ..t * kv_dim + (h / kv_mul) * head_size + head_size];
                    let score: f32 = q_head.iter().zip(k_t).map(|(a, b)| a * b).sum();
                    att_head[t] = score / (head_size as f32).sqrt();
                }
                softmax(att_head);

                let xb_head = &mut s.xb[h * head_size..h * head_size + head_size];
                xb_head.fill(0.0);
                for t in 0..=pos {
                    let v_t = &v_cache_layer[t * kv_dim + (h / kv_mul) * head_size
                        ..t * kv_dim + (h / kv_mul) * head_size + head_size];
                    let a = att_head[t];
                    for (o, &vi) in xb_head.iter_mut().zip(v_t) {
                        *o += a * vi;
                    }
                }
            }

            matmul(
                &mut s.xb2,
                &s.xb,
                &w.wo[l * dim * dim..(l + 1) * dim * dim],
                dim,
            );
            for (x, &d) in s.x.iter_mut().zip(&s.xb2) {
                *x += d;
            }

            rmsnorm(&mut s.xb, &s.x, &w.rms_ffn_weight[l * dim..l * dim + dim]);
            matmul(
                &mut s.hb,
                &s.xb,
                &w.w1[l * dim * cfg.hidden_dim..(l + 1) * dim * cfg.hidden_dim],
                dim,
            );
            matmul(
                &mut s.hb2,
                &s.xb,
                &w.w3[l * dim * cfg.hidden_dim..(l + 1) * dim * cfg.hidden_dim],
                dim,
            );
            // SwiGLU: w2(silu(w1(x)) * w3(x))
            for (a, &b) in s.hb.iter_mut().zip(&s.hb2) {
                *a = silu(*a) * b;
            }
            matmul(
                &mut s.xb,
                &s.hb,
                &w.w2[l * cfg.hidden_dim * dim..(l + 1) * cfg.hidden_dim * dim],
                cfg.hidden_dim,
            );
            for (x, &d) in s.x.iter_mut().zip(&s.xb) {
                *x += d;
            }
        }

        rmsnorm(&mut s.xb, &s.x, w.rms_final_weight);
        matmul(&mut s.logits, &s.xb, w.wcls, dim);
        &s.logits
    }
}
