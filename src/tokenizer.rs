use anyhow::{Context, Result};
use std::collections::HashMap;
use std::fs;

/// A byte-pair-encoding tokenizer matching `llama2.c`'s `tokenizer.bin`
/// format: an `i32` max-token-length header, then for each vocab entry a
/// `f32` merge score followed by a length-prefixed UTF-8 (or raw-byte)
/// string.
pub struct Tokenizer {
    vocab: Vec<String>,
    vocab_scores: Vec<f32>,
    lookup: HashMap<String, i32>,
}

impl Tokenizer {
    pub fn load(path: &std::path::Path, vocab_size: usize) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("reading tokenizer {:?}", path))?;
        let mut pos = 4; // skip max_token_length header, unused here
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut vocab_scores = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            let score = f32::from_le_bytes(bytes[pos..pos + 4].try_into()?);
            pos += 4;
            let len = i32::from_le_bytes(bytes[pos..pos + 4].try_into()?) as usize;
            pos += 4;
            let piece = String::from_utf8_lossy(&bytes[pos..pos + len]).into_owned();
            pos += len;
            vocab_scores.push(score);
            vocab.push(piece);
        }
        let lookup = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as i32))
            .collect();
        Ok(Tokenizer {
            vocab,
            vocab_scores,
            lookup,
        })
    }

    /// Encodes `text` into token ids by first mapping every character to a
    /// vocab entry (falling back to raw-byte tokens `<0xXX>` for anything
    /// not already in the vocab), then greedily merging the adjacent pair
    /// with the highest merge score until no merge is found — the standard
    /// BPE encode algorithm.
    pub fn encode(&self, text: &str, bos: bool, eos: bool) -> Vec<i32> {
        let mut tokens: Vec<i32> = Vec::new();
        if bos {
            tokens.push(1);
        }

        // sentencepiece-style models are trained expecting a leading space;
        // mimic that so the first real word tokenizes the way it was trained to.
        let prefixed = if !text.is_empty() {
            format!(" {text}")
        } else {
            text.to_string()
        };

        for ch in prefixed.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.lookup.get(s) {
                tokens.push(id);
            } else {
                for b in s.as_bytes() {
                    // byte-fallback tokens are conventionally placed right after
                    // the 3 special tokens (<unk>, <s>, </s>), one per byte value.
                    tokens.push(*b as i32 + 3);
                }
            }
        }

        loop {
            let mut best: Option<(usize, i32, f32)> = None;
            for i in 0..tokens.len().saturating_sub(1) {
                let merged = format!(
                    "{}{}",
                    self.vocab[tokens[i] as usize],
                    self.vocab[tokens[i + 1] as usize]
                );
                if let Some(&id) = self.lookup.get(&merged) {
                    let score = self.vocab_scores[id as usize];
                    if best.is_none_or(|(_, _, best_score)| score > best_score) {
                        best = Some((i, id, score));
                    }
                }
            }
            match best {
                Some((idx, id, _)) => {
                    tokens[idx] = id;
                    tokens.remove(idx + 1);
                }
                None => break,
            }
        }

        if eos {
            tokens.push(2);
        }
        tokens
    }

    /// Renders a token as text, given the token that preceded it (needed to
    /// strip the artificial leading space sentencepiece adds after `<s>`).
    pub fn decode(&self, prev_token: i32, token: i32) -> String {
        let mut piece = self.vocab[token as usize].as_str();
        if prev_token == 1 && piece.starts_with(' ') {
            piece = &piece[1..];
        }
        if let Some(byte) = parse_byte_token(piece) {
            return char::from(byte).to_string();
        }
        piece.to_string()
    }
}

/// Parses a raw-byte fallback token of the form `<0xXX>` back into its byte.
fn parse_byte_token(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}
