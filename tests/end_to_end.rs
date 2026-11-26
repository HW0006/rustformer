//! Builds a tiny checkpoint + tokenizer with random weights, matching the
//! exact file formats `main.rs` reads, and runs real text generation over
//! them. This exercises the whole pipeline (header parsing, weight layout,
//! forward pass, BPE encode/decode, sampling) without needing a real
//! downloaded model.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustformer::checkpoint::Weights;
use rustformer::config::Config;
use rustformer::model::Transformer;
use rustformer::sampler::Sampler;
use rustformer::tokenizer::Tokenizer;
use std::io::Write;

const DIM: usize = 8;
const HIDDEN_DIM: usize = 16;
const N_LAYERS: usize = 2;
const N_HEADS: usize = 2;
const N_KV_HEADS: usize = 2;
const VOCAB_SIZE: usize = 32;
const SEQ_LEN: usize = 16;

fn write_random_checkpoint(path: &std::path::Path) {
    let mut rng = StdRng::seed_from_u64(42);
    let mut bytes = Vec::new();

    for v in [
        DIM as i32,
        HIDDEN_DIM as i32,
        N_LAYERS as i32,
        N_HEADS as i32,
        N_KV_HEADS as i32,
        VOCAB_SIZE as i32,
        SEQ_LEN as i32,
    ] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }

    let head_size = DIM / N_HEADS;
    let kv_dim = DIM * N_KV_HEADS / N_HEADS;
    let n_layers = N_LAYERS;
    let sizes = [
        VOCAB_SIZE * DIM,                       // token_embedding_table
        n_layers * DIM,                         // rms_att_weight
        n_layers * DIM * (N_HEADS * head_size), // wq
        n_layers * DIM * kv_dim,                // wk
        n_layers * DIM * kv_dim,                // wv
        n_layers * (N_HEADS * head_size) * DIM, // wo
        n_layers * DIM,                         // rms_ffn_weight
        n_layers * DIM * HIDDEN_DIM,            // w1
        n_layers * HIDDEN_DIM * DIM,            // w2
        n_layers * DIM * HIDDEN_DIM,            // w3
        DIM,                                    // rms_final_weight
        SEQ_LEN * head_size / 2,                // freq_cis_real (unused slot)
        SEQ_LEN * head_size / 2,                // freq_cis_imag (unused slot)
    ];
    for size in sizes {
        for _ in 0..size {
            bytes.extend_from_slice(&rng.gen_range(-1.0f32..1.0).to_le_bytes());
        }
    }

    std::fs::write(path, bytes).unwrap();
}

fn write_tokenizer(path: &std::path::Path) {
    let mut rng = StdRng::seed_from_u64(7);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&8i32.to_le_bytes()); // max_token_length, unused by our loader

    // 3 special tokens, 1 byte-fallback token per byte value we actually use below,
    // then enough plain single-char tokens to cover a short ascii prompt.
    let mut pieces: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
    for b in 0..(VOCAB_SIZE - 3 - 5) {
        pieces.push(format!("<0x{:02X}>", b as u8));
    }
    for ch in [' ', 'h', 'i', '!', 'x'] {
        pieces.push(ch.to_string());
    }
    assert_eq!(pieces.len(), VOCAB_SIZE);

    for piece in &pieces {
        let score: f32 = rng.gen_range(-1.0..1.0);
        bytes.extend_from_slice(&score.to_le_bytes());
        let piece_bytes = piece.as_bytes();
        bytes.extend_from_slice(&(piece_bytes.len() as i32).to_le_bytes());
        bytes.extend_from_slice(piece_bytes);
    }

    std::fs::write(path, bytes).unwrap();
}

#[test]
fn generates_tokens_without_panicking() {
    let dir = tempfile::tempdir().unwrap();
    let ckpt_path = dir.path().join("model.bin");
    let tok_path = dir.path().join("tokenizer.bin");
    write_random_checkpoint(&ckpt_path);
    write_tokenizer(&tok_path);

    let bytes = std::fs::read(&ckpt_path).unwrap();
    let config = Config::from_header(&bytes);
    assert_eq!(config.dim, DIM);
    assert_eq!(config.vocab_size, VOCAB_SIZE);
    assert!(
        config.shared_weights,
        "positive vocab_size header means shared weights"
    );

    let weight_floats: Vec<f32> = bytes[Config::HEADER_BYTES..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let weights = Weights::from_slice(&config, &weight_floats);
    let mut transformer = Transformer::new(config, weights);

    let tokenizer = Tokenizer::load(&tok_path, VOCAB_SIZE).unwrap();
    let prompt_tokens = tokenizer.encode("hi!", true, false);
    assert!(!prompt_tokens.is_empty());

    let mut sampler = Sampler::new(0.8, 0.9, 1234);
    let mut token = prompt_tokens[0];
    let mut prev_token = token;
    let mut out = String::new();
    let steps = SEQ_LEN;
    for pos in 0..steps {
        let logits = transformer.forward(token as usize, pos);
        assert_eq!(logits.len(), VOCAB_SIZE);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "logits must not be NaN/inf"
        );

        let next = if pos + 1 < prompt_tokens.len() {
            prompt_tokens[pos + 1]
        } else {
            let mut logits = logits.to_vec();
            sampler.sample(&mut logits) as i32
        };

        out.push_str(&tokenizer.decode(prev_token, token));
        prev_token = token;
        token = next;
    }

    writeln!(std::io::stderr(), "generated: {out:?}").ok();
    assert!(!out.is_empty());
}
