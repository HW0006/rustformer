use anyhow::{bail, Result};
use clap::{Args, Parser, Subcommand};
use rustformer::checkpoint::Weights;
use rustformer::load_checkpoint_bytes;
use rustformer::model::Transformer;
use rustformer::ops::{matmul, matmul_seq};
use rustformer::sampler::Sampler;
use rustformer::tokenizer::Tokenizer;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

/// A Llama2-architecture LLM inference engine written from scratch in safe
/// Rust, compatible with llama2.c checkpoints (e.g. Karpathy's stories15M.bin).
#[derive(Parser)]
#[command(name = "rustformer")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate text from a checkpoint
    Generate(GenerateArgs),
    /// Benchmark the parallel matmul against a single-threaded baseline
    Bench(BenchArgs),
}

#[derive(Args)]
struct GenerateArgs {
    /// Path to a llama2.c-format .bin checkpoint
    checkpoint: PathBuf,
    /// Path to a llama2.c-format tokenizer.bin
    #[arg(short, long, default_value = "tokenizer.bin")]
    tokenizer: PathBuf,
    /// Prompt to continue from
    #[arg(short, long, default_value = "")]
    prompt: String,
    /// Sampling temperature; 0 = greedy argmax
    #[arg(short = 'T', long, default_value_t = 1.0)]
    temperature: f32,
    /// Nucleus sampling threshold (ignored if temperature is 0)
    #[arg(long, default_value_t = 0.9)]
    topp: f32,
    /// Number of tokens to generate
    #[arg(short, long, default_value_t = 256)]
    steps: usize,
    /// RNG seed
    #[arg(long)]
    seed: Option<u64>,
}

#[derive(Args)]
struct BenchArgs {
    #[arg(long, default_value_t = 4096)]
    dim: usize,
    #[arg(long, default_value_t = 50)]
    iters: usize,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Generate(args) => generate(args),
        Command::Bench(args) => bench(args),
    }
}

fn generate(args: GenerateArgs) -> Result<()> {
    let (config, weight_floats) = load_checkpoint_bytes(&args.checkpoint)?;
    if args.steps > config.seq_len {
        bail!(
            "steps ({}) exceeds model's max seq_len ({})",
            args.steps,
            config.seq_len
        );
    }
    let weights = Weights::from_slice(&config, &weight_floats);
    let mut transformer = Transformer::new(config, weights);

    let tokenizer = Tokenizer::load(&args.tokenizer, transformer.config.vocab_size)?;
    let seed = args.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    });
    let mut sampler = Sampler::new(args.temperature, args.topp, seed);

    let prompt_tokens = tokenizer.encode(&args.prompt, true, false);
    if prompt_tokens.is_empty() {
        bail!("prompt encoded to zero tokens");
    }

    let start = Instant::now();
    let mut token = prompt_tokens[0];
    let mut prev_token = token;
    for pos in 0..args.steps {
        let logits = transformer.forward(token as usize, pos);

        let next = if pos + 1 < prompt_tokens.len() {
            prompt_tokens[pos + 1]
        } else {
            let mut logits = logits.to_vec();
            sampler.sample(&mut logits) as i32
        };

        print!("{}", tokenizer.decode(prev_token, token));
        std::io::stdout().flush().ok();

        prev_token = token;
        token = next;

        // EOS once we're past the prompt
        if pos + 1 >= prompt_tokens.len() && token == 2 {
            break;
        }
    }
    println!();

    let elapsed = start.elapsed().as_secs_f64();
    eprintln!(
        "\n{:.1} tok/s ({} steps in {:.2}s)",
        args.steps as f64 / elapsed,
        args.steps,
        elapsed
    );
    Ok(())
}

fn bench(args: BenchArgs) -> Result<()> {
    let n = args.dim;
    let d = args.dim;
    let w: Vec<f32> = (0..n * d)
        .map(|i| ((i % 97) as f32 - 48.0) / 48.0)
        .collect();
    let x: Vec<f32> = (0..n).map(|i| ((i % 53) as f32 - 26.0) / 26.0).collect();
    let mut out = vec![0.0; d];

    let t0 = Instant::now();
    for _ in 0..args.iters {
        matmul_seq(&mut out, &x, &w, n);
    }
    let seq_elapsed = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for _ in 0..args.iters {
        matmul(&mut out, &x, &w, n);
    }
    let par_elapsed = t0.elapsed().as_secs_f64();

    let gflops_per_call = 2.0 * (n * d) as f64 / 1e9;
    println!(
        "matmul benchmark: {d}x{n}, {} iterations, {} threads",
        args.iters,
        rayon::current_num_threads()
    );
    println!(
        "  sequential: {:.3}s total, {:.2} ms/call, {:.2} GFLOP/s",
        seq_elapsed,
        seq_elapsed / args.iters as f64 * 1000.0,
        gflops_per_call * args.iters as f64 / seq_elapsed
    );
    println!(
        "  parallel:   {:.3}s total, {:.2} ms/call, {:.2} GFLOP/s",
        par_elapsed,
        par_elapsed / args.iters as f64 * 1000.0,
        gflops_per_call * args.iters as f64 / par_elapsed
    );
    println!("  speedup: {:.2}x", seq_elapsed / par_elapsed);
    Ok(())
}
