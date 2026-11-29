use super::{invalid, string, SessionResult};
use alice_native_tts::audio_fx::{Radio, RadioParams};
use std::ffi::OsString;
use std::io::{self, Read, Write};

const HELP: &str = "\
alice-tts fx radio --sample-rate HZ [--gain-db DB] [--snr-db DB|off]
                   [--drive VALUE] [--ratio VALUE] [--seed NUMBER]
alice-tts fx off

Read mono s16le from stdin and write mono s16le to stdout.
";

fn apply(input: impl Read, output: impl Write, mut radio: Option<Radio>) -> io::Result<()> {
    let mut input = input;
    let mut output = output;
    let mut bytes = [0_u8; 2048];
    let mut samples = [0_i16; 1024];
    let mut carry = 0;
    loop {
        let read = match input.read(&mut bytes[carry..]) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if read == 0 {
            if carry != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incomplete s16le sample",
                ));
            }
            return Ok(());
        }

        let length = carry + read;
        let even = length & !1;
        let block = &mut bytes[..even];
        if let Some(radio) = &mut radio {
            let pcm = &mut samples[..even / 2];
            for (sample, chunk) in pcm.iter_mut().zip(block.chunks_exact(2)) {
                *sample = i16::from_le_bytes([chunk[0], chunk[1]]);
            }
            radio.process(pcm);
            for (chunk, sample) in block.chunks_exact_mut(2).zip(pcm) {
                chunk.copy_from_slice(&sample.to_le_bytes());
            }
        }
        output.write_all(block)?;
        output.flush()?;
        carry = length - even;
        if carry != 0 {
            bytes[0] = bytes[even];
        }
    }
}

pub(super) fn run(args: impl IntoIterator<Item = OsString>) -> SessionResult<()> {
    let mut args = args.into_iter();
    let preset = args.next().map(|arg| string(arg, "preset")).transpose()?;
    let radio = match preset.as_deref() {
        None | Some("--help" | "-h") => {
            print!("{HELP}");
            return Ok(());
        }
        Some("off") if args.next().is_none() => None,
        Some("radio") => {
            let mut sample_rate = None;
            let mut params = RadioParams::default();
            let mut seed = 1;
            while let Some(flag) = args.next() {
                let flag = string(flag, "radio option")?;
                let value = string(
                    args.next()
                        .ok_or_else(|| invalid(format!("{flag} requires a value")))?,
                    "radio value",
                )?;
                let parse = || {
                    value
                        .parse::<f32>()
                        .map_err(|_| invalid(format!("{flag} requires a number")))
                };
                match flag.as_str() {
                    "--sample-rate" => {
                        sample_rate =
                            Some(value.parse().map_err(|_| invalid("invalid sample rate"))?);
                    }
                    "--gain-db" => params.gain_db = parse()?,
                    "--snr-db" => {
                        params.noise_snr_db = if value == "off" { None } else { Some(parse()?) }
                    }
                    "--drive" => params.drive = parse()?,
                    "--ratio" => params.compression_ratio = parse()?,
                    "--seed" => seed = value.parse().map_err(|_| invalid("invalid radio seed"))?,
                    _ => return Err(invalid(format!("unknown radio option {flag}"))),
                }
            }
            Some(Radio::new(
                sample_rate.ok_or_else(|| invalid("fx radio requires --sample-rate"))?,
                params,
                seed,
            )?)
        }
        _ => return Err(invalid("use fx radio or fx off")),
    };
    apply(io::stdin().lock(), io::stdout().lock(), radio)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bypass_preserves_unaligned_reads() {
        struct ByteReader<'a>(&'a [u8]);
        impl Read for ByteReader<'_> {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                self.0.read(&mut output[..1])
            }
        }
        let source = [1, 255, 20, 200, 17, 13];
        let mut result = Vec::new();
        apply(ByteReader(&source), &mut result, None).unwrap();
        assert_eq!(result, source);
        assert!(apply(ByteReader(&source[..5]), Vec::new(), None).is_err());
    }
}
