use crate::config::Config;

/// Borrowed view over every weight tensor in the checkpoint. All slices index
/// into one contiguous `&[f32]` backed by an mmap, so loading a multi-hundred
/// megabyte model costs no copies, just page faults as layers are read.
pub struct Weights<'a> {
    pub token_embedding_table: &'a [f32], // (vocab_size, dim)
    pub rms_att_weight: &'a [f32],        // (n_layers, dim)
    pub wq: &'a [f32],                    // (n_layers, dim, n_heads*head_size)
    pub wk: &'a [f32],                    // (n_layers, dim, n_kv_heads*head_size)
    pub wv: &'a [f32],                    // (n_layers, dim, n_kv_heads*head_size)
    pub wo: &'a [f32],                    // (n_layers, n_heads*head_size, dim)
    pub rms_ffn_weight: &'a [f32],        // (n_layers, dim)
    pub w1: &'a [f32],                    // (n_layers, hidden_dim, dim)
    pub w2: &'a [f32],                    // (n_layers, dim, hidden_dim)
    pub w3: &'a [f32],                    // (n_layers, hidden_dim, dim)
    pub rms_final_weight: &'a [f32],      // (dim,)
    pub wcls: &'a [f32],                  // (vocab_size, dim)
}

/// Splits `data` into `n` elements and the remainder, advancing past them.
fn take<'a>(data: &mut &'a [f32], n: usize) -> &'a [f32] {
    let (head, tail) = data.split_at(n);
    *data = tail;
    head
}

impl<'a> Weights<'a> {
    /// Lays weight tensors out over `data` in the exact order `llama2.c`
    /// writes them. `data` must already have the 7-int header stripped off.
    pub fn from_slice(cfg: &Config, mut data: &'a [f32]) -> Self {
        let head_size = cfg.head_size();
        let kv_dim = cfg.kv_dim();

        let token_embedding_table = take(&mut data, cfg.vocab_size * cfg.dim);
        let rms_att_weight = take(&mut data, cfg.n_layers * cfg.dim);
        let wq = take(
            &mut data,
            cfg.n_layers * cfg.dim * (cfg.n_heads * head_size),
        );
        let wk = take(&mut data, cfg.n_layers * cfg.dim * kv_dim);
        let wv = take(&mut data, cfg.n_layers * cfg.dim * kv_dim);
        let wo = take(
            &mut data,
            cfg.n_layers * (cfg.n_heads * head_size) * cfg.dim,
        );
        let rms_ffn_weight = take(&mut data, cfg.n_layers * cfg.dim);
        let w1 = take(&mut data, cfg.n_layers * cfg.dim * cfg.hidden_dim);
        let w2 = take(&mut data, cfg.n_layers * cfg.hidden_dim * cfg.dim);
        let w3 = take(&mut data, cfg.n_layers * cfg.dim * cfg.hidden_dim);
        let rms_final_weight = take(&mut data, cfg.dim);
        // What used to hold precomputed RoPE sin/cos tables in older
        // checkpoint versions; current ones compute RoPE on the fly, but the
        // slots are still present in the file layout, so skip them.
        let _ = take(&mut data, cfg.seq_len * head_size / 2);
        let _ = take(&mut data, cfg.seq_len * head_size / 2);

        let wcls = if cfg.shared_weights {
            token_embedding_table
        } else {
            take(&mut data, cfg.vocab_size * cfg.dim)
        };

        Weights {
            token_embedding_table,
            rms_att_weight,
            wq,
            wk,
            wv,
            wo,
            rms_ffn_weight,
            w1,
            w2,
            w3,
            rms_final_weight,
            wcls,
        }
    }
}
