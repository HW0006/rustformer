pub mod checkpoint;
pub mod config;
pub mod model;
pub mod ops;
pub mod sampler;
pub mod tokenizer;

use anyhow::Result;
use config::Config;
use std::path::Path;

/// Reads a checkpoint file and splits it into its header-derived `Config`
/// and the raw little-endian `f32` weight bytes that follow.
pub fn load_checkpoint_bytes(path: &Path) -> Result<(Config, Vec<f32>)> {
    let bytes = std::fs::read(path)?;
    let config = Config::from_header(&bytes);
    let weights: Vec<f32> = bytes[Config::HEADER_BYTES..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ok((config, weights))
}
