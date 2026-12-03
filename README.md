# rustformer

A Llama2-architecture LLM inference engine written from scratch in safe Rust
— no `unsafe`, no ML framework, no autodiff library. Just the forward pass:
RMSNorm, rotary position embeddings, multi-head (and grouped-query) self
attention with a KV cache, SwiGLU feed-forward blocks, and a hand-written
BPE tokenizer, all wired up by hand.

It's a Rust port of the architecture in Andrej Karpathy's [`llama2.c`](https://github.com/karpathy/llama2.c),
and it is **checkpoint-compatible**: it loads the exact `.bin` / `tokenizer.bin`
files that project produces, so it can run real pretrained weights
(e.g. the `stories15M.bin` / `stories42M.bin` / `stories110M.bin` models
trained on TinyStories), not just synthetic test data.

## What it does

It runs a small AI language model and generates text from a prompt —
the same basic function as ChatGPT, just a much smaller model, with no
Python or PyTorch involved. Give it a prompt like `"Once upon a time"`
and it predicts the next word over and over to produce a story, doing
the neural-network math itself instead of calling an existing AI library.

## Why this exists

Most "I built an LLM" portfolio projects stop at calling a Python
framework. This one implements the actual math — attention, RoPE, KV
caching, nucleus sampling — directly over flat `f32` buffers, and then
makes the resulting matmuls (the dominant cost of every forward pass) run
in parallel across cores with [rayon](https://github.com/rayon-rs/rayon)
instead of single-threaded C.

## Usage

```bash
cargo build --release

# run on a real pretrained checkpoint (llama2.c format)
./target/release/rustformer generate model.bin \
  --tokenizer tokenizer.bin \
  --prompt "Once upon a time" \
  --steps 200 \
  --temperature 0.8

# benchmark the parallel matmul against a sequential baseline
./target/release/rustformer bench --dim 4096 --iters 50
```

To try it on a real model, download one of Karpathy's TinyStories
checkpoints and its tokenizer (both in the exact binary format this reads):

```bash
curl -L -o model.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl -L -o tokenizer.bin https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
```

## Architecture

```
src/
  config.rs      7-int header -> model hyperparameters
  checkpoint.rs  maps the flat weight buffer into typed tensor slices
  tokenizer.rs   BPE encode/decode over the llama2.c tokenizer.bin format
  ops.rs         rmsnorm, softmax, matmul (sequential + rayon-parallel)
  model.rs       the transformer forward pass + KV cache
  sampler.rs     greedy / temperature / nucleus (top-p) sampling
  main.rs        CLI (generate, bench)
```

The forward pass follows the reference C implementation step for step
(RMSNorm -> QKV projection -> RoPE -> attention -> output projection ->
residual -> RMSNorm -> SwiGLU FFN -> residual), but expressed as safe Rust
slices and borrows instead of raw pointer arithmetic.

## Performance

`matmul` (`y = Wx`) dominates the cost of every projection in the model, so
it's parallelized by splitting the output rows of `W` across threads with
rayon, rather than looping over them sequentially. Measured on this
machine (10 threads), multiplying a 4096x4096 matrix by a vector:

```
matmul benchmark: 4096x4096, 50 iterations, 10 threads
  sequential: 0.411s total, 8.22 ms/call, 4.08 GFLOP/s
  parallel:   0.059s total, 1.18 ms/call, 28.34 GFLOP/s
  speedup: 6.94x
```

Run `rustformer bench` yourself to reproduce on your own hardware.

## Testing

`tests/end_to_end.rs` constructs a tiny checkpoint and tokenizer with
random weights, in the exact binary layout `main.rs` expects, and runs a
full generation loop over them — exercising header parsing, weight
layout, the forward pass, BPE encode/decode, and sampling without
requiring a real downloaded model:

```bash
cargo test
```
