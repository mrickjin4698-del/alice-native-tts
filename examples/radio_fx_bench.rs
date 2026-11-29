//! Measure CPU-only radio processing with fixed mono PCM blocks.
use alice_native_tts::audio_fx::{Radio, RadioParams};
use std::hint::black_box;
use std::time::Instant;

fn main() -> alice_native_tts::Result<()> {
    let rate = 48000;
    for ms in [10, 20] {
        let source: Vec<_> = (0..rate * ms / 1000)
            .map(|i| {
                (12_000.0 * (std::f32::consts::TAU * 997.0 * i as f32 / rate as f32).sin()) as i16
            })
            .collect();
        let mut block = source.clone();
        let mut radio = Radio::new(rate, RadioParams::default(), 1234)?;
        for _ in 0..100 {
            block.copy_from_slice(&source);
            radio.process(black_box(&mut block));
        }

        let mut times: Vec<_> = (0..3000)
            .map(|_| {
                block.copy_from_slice(&source);
                let start = Instant::now();
                radio.process(black_box(&mut block));
                black_box(&block);
                start.elapsed().as_secs_f64() * 1_000.0
            })
            .collect();
        times.sort_unstable_by(f64::total_cmp);
        println!(
            "{}",
            serde_json::json!({
                "sample_rate": rate,
                "block_ms": ms,
                "samples_per_block": source.len(),
                "timed_blocks": times.len(),
                "p50_ms": times[times.len() / 2 - 1],
                "p95_ms": times[times.len() * 95 / 100 - 1],
            })
        );
    }
    Ok(())
}
