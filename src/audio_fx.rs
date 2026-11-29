//! Stateful radio coloration for mono PCM16 streams.
use crate::{invalid, Result};

const LOW_HZ: f32 = 300.0;
const HIGH_HZ: f32 = 3_400.0;
const COMPRESS_THRESHOLD: f32 = 0.18;
const PEAK_LIMIT: f32 = 0.94;

/// Controls can be changed between PCM blocks. The radio interpolates them over time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadioParams {
    pub gain_db: f32,
    pub noise_snr_db: Option<f32>,
    pub drive: f32,
    pub compression_ratio: f32,
}

impl Default for RadioParams {
    fn default() -> Self {
        Self {
            gain_db: 3.0,
            noise_snr_db: Some(24.0),
            drive: 1.15,
            compression_ratio: 4.0,
        }
    }
}

#[derive(Clone, Copy)]
struct LinearParams {
    gain: f32,
    noise: f32,
    drive: f32,
    compression: f32,
}

impl LinearParams {
    fn from_params(params: RadioParams) -> Result<Self> {
        if !(-60.0..=24.0).contains(&params.gain_db)
            || !params
                .noise_snr_db
                .is_none_or(|snr| (0.0..=96.0).contains(&snr))
            || !(0.1..=4.0).contains(&params.drive)
            || !(1.0..=20.0).contains(&params.compression_ratio)
        {
            return Err(invalid(
                "radio settings require gain -60..24 dB, SNR 0..96 dB or off, drive 0.1..4, and compression ratio 1..20",
            ));
        }
        Ok(Self {
            gain: 10.0_f32.powf(params.gain_db / 20.0),
            noise: params
                .noise_snr_db
                .map_or(0.0, |snr| 10.0_f32.powf(-snr / 20.0)),
            drive: params.drive,
            compression: 1.0 - params.compression_ratio.recip(),
        })
    }

    fn smooth(&mut self, target: Self, alpha: f32) {
        self.gain += alpha * (target.gain - self.gain);
        self.noise += alpha * (target.noise - self.noise);
        self.drive += alpha * (target.drive - self.drive);
        self.compression += alpha * (target.compression - self.compression);
    }
}

struct Biquad {
    b0: f32,
    b1: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn butterworth(rate: f32, cutoff: f32, high_pass: bool) -> Self {
        // RBJ Audio EQ Cookbook, alternating signs select the high-pass form.
        let (sin, cos) = (std::f32::consts::TAU * cutoff / rate).sin_cos();
        let alpha = sin * std::f32::consts::FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        let sign = if high_pass { -1.0 } else { 1.0 };
        let b0 = (1.0 - sign * cos) / (2.0 * a0);
        Self {
            b0,
            b1: sign * 2.0 * b0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn tick(&mut self, input: f32) -> f32 {
        let output = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * output + self.z2;
        self.z2 = self.b0 * input - self.a2 * output;
        output
    }
}

struct BandPass {
    high: Biquad,
    low: Biquad,
}

impl BandPass {
    fn new(rate: f32) -> Self {
        Self {
            high: Biquad::butterworth(rate, LOW_HZ, true),
            low: Biquad::butterworth(rate, HIGH_HZ, false),
        }
    }

    fn tick(&mut self, input: f32) -> f32 {
        self.low.tick(self.high.tick(input))
    }
}

/// A zero-lookahead postprocessor. Construct one instance for each independent stream.
pub struct Radio {
    voice: BandPass,
    noise: BandPass,
    current: LinearParams,
    target: LinearParams,
    smooth: f32,
    attack: f32,
    release: f32,
    power_smoothing: f32,
    envelope: f32,
    signal_power: f32,
    noise_power: f32,
    rng: u32,
}

impl Radio {
    pub fn new(sample_rate: u32, params: RadioParams, seed: u32) -> Result<Self> {
        if !(8_000..=192_000).contains(&sample_rate) {
            return Err(invalid(
                "radio sample rate must be between 8000 and 192000 Hz",
            ));
        }
        let rate = sample_rate as f32;
        let current = LinearParams::from_params(params)?;
        let smoothing = |seconds: f32| 1.0 - (-1.0 / (seconds * rate)).exp();
        Ok(Self {
            voice: BandPass::new(rate),
            noise: BandPass::new(rate),
            current,
            target: current,
            smooth: smoothing(0.02),
            attack: smoothing(0.004),
            release: smoothing(0.07),
            power_smoothing: smoothing(0.05),
            envelope: 0.0,
            signal_power: 0.0,
            noise_power: 0.15,
            rng: seed.max(1),
        })
    }

    pub fn set_params(&mut self, params: RadioParams) -> Result<()> {
        self.target = LinearParams::from_params(params)?;
        Ok(())
    }

    /// Process samples in place. Filters and noise keep their state across block boundaries.
    pub fn process(&mut self, pcm: &mut [i16]) {
        for sample in pcm {
            self.current.smooth(self.target, self.smooth);
            let input = f32::from(*sample) / 32768.0;
            let band = self.voice.tick(input * self.current.gain);
            let level = band.abs();
            let smoothing = if level > self.envelope {
                self.attack
            } else {
                self.release
            };
            self.envelope += smoothing * (level - self.envelope);
            let overshoot = (self.envelope / COMPRESS_THRESHOLD).max(1.0);
            let speech = band * overshoot.powf(-self.current.compression);

            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            let white = (self.rng >> 8) as f32 / 8388608.0 - 1.0;
            let noise = self.noise.tick(white);
            self.signal_power += self.power_smoothing * (speech * speech - self.signal_power);
            self.noise_power += self.power_smoothing * (noise * noise - self.noise_power);
            let noise_scale =
                self.current.noise * (self.signal_power / self.noise_power.max(1e-5)).sqrt();
            let driven = (speech + noise * noise_scale) * self.current.drive;
            let limited = (driven.tanh() / self.current.drive).clamp(-PEAK_LIMIT, PEAK_LIMIT);
            *sample = (limited * 32767.0).round() as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32) -> Vec<i16> {
        (0..4800)
            .map(|i| (1200.0 * (std::f32::consts::TAU * hz * i as f32 / 48000.0).sin()) as i16)
            .collect()
    }

    #[test]
    fn pcm_is_identical_across_block_boundaries() {
        let input = tone(950.0);
        let mut whole = input.clone();
        let mut blocks = input;
        Radio::new(48000, RadioParams::default(), 12)
            .unwrap()
            .process(&mut whole);
        let mut stream = Radio::new(48000, RadioParams::default(), 12).unwrap();
        for block in blocks.chunks_mut(71) {
            stream.process(block);
        }
        assert_eq!(whole, blocks);
        assert!(whole.iter().all(|sample| sample.unsigned_abs() < 31000));
    }

    #[test]
    fn radio_attenuates_audio_outside_the_speech_band() {
        let rms = |hz| {
            let mut pcm = tone(hz);
            let params = RadioParams {
                gain_db: 0.0,
                noise_snr_db: None,
                ..RadioParams::default()
            };
            Radio::new(48000, params, 1).unwrap().process(&mut pcm);
            let energy: f64 = pcm[2400..].iter().map(|&s| f64::from(s).powi(2)).sum();
            (energy / 2400.0).sqrt()
        };
        assert!(rms(100.0) < 0.2 * rms(1000.0));
        assert!(rms(10000.0) < 0.2 * rms(1000.0));
    }

    #[test]
    fn radio_noise_tracks_the_requested_snr() {
        let input = tone(1000.0).repeat(12);
        let mut clean = input.clone();
        let mut noisy = input;
        let params = RadioParams {
            gain_db: 0.0,
            ..RadioParams::default()
        };
        Radio::new(
            48000,
            RadioParams {
                noise_snr_db: None,
                ..params
            },
            321,
        )
        .unwrap()
        .process(&mut clean);
        Radio::new(48000, params, 321).unwrap().process(&mut noisy);

        let steady = 24000;
        let speech_power: f64 = clean[steady..]
            .iter()
            .map(|&sample| f64::from(sample).powi(2))
            .sum();
        let noise_power: f64 = clean[steady..]
            .iter()
            .zip(&noisy[steady..])
            .map(|(&clean, &noisy)| (f64::from(noisy) - f64::from(clean)).powi(2))
            .sum();
        let snr = 10.0 * (speech_power / noise_power).log10();
        assert!((22.0..=26.0).contains(&snr), "measured SNR was {snr} dB");
    }

    #[test]
    fn parameter_updates_are_validated_and_smoothed() {
        let mut radio = Radio::new(32000, RadioParams::default(), 99).unwrap();
        let before = radio.current.gain;
        let params = RadioParams {
            gain_db: 15.0,
            ..RadioParams::default()
        };
        radio.set_params(params).unwrap();
        radio.process(&mut [1000]);
        assert!(before < radio.current.gain && radio.current.gain < radio.target.gain);
        let target = radio.target.gain;
        assert!(radio
            .set_params(RadioParams {
                gain_db: f32::NAN,
                ..params
            })
            .is_err());
        assert_eq!(radio.target.gain, target);
    }
}
