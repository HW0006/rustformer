/// Model hyperparameters, read from the 7-`i32` header of a checkpoint file.
///
/// This mirrors the header written by Karpathy's `llama2.c` `export.py`, so
/// checkpoints produced for that project (e.g. `stories15M.bin`) load here
/// unmodified.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
    /// If true, the token embedding table doubles as the output classifier
    /// weights (common for small models to save parameters).
    pub shared_weights: bool,
}

impl Config {
    pub const HEADER_BYTES: usize = 7 * 4;

    pub fn from_header(bytes: &[u8]) -> Self {
        assert!(
            bytes.len() >= Self::HEADER_BYTES,
            "checkpoint too short for header"
        );
        let ints: Vec<i32> = bytes[..Self::HEADER_BYTES]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let raw_vocab_size = ints[5];
        Config {
            dim: ints[0] as usize,
            hidden_dim: ints[1] as usize,
            n_layers: ints[2] as usize,
            n_heads: ints[3] as usize,
            n_kv_heads: ints[4] as usize,
            vocab_size: raw_vocab_size.unsigned_abs() as usize,
            seq_len: ints[6] as usize,
            shared_weights: raw_vocab_size > 0,
        }
    }

    pub fn head_size(&self) -> usize {
        self.dim / self.n_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.dim * self.n_kv_heads / self.n_heads
    }
}
