//! Run CPU text/GPT work ahead of the CUDA acoustic consumer for V5.
use super::{
    fragments, milliseconds, prepare_text, AcousticSession, Frontend, OrtGpt, Pack, PreparedText,
    ReferenceInput, Timings, V5_SECOND_PREFIX_TOKENS,
};
use crate::{check, invalid, Error, Result};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

enum AcousticJob {
    Prefix { codes: Vec<i64>, phones: Vec<i64> },
    Complete { codes: Vec<i64>, phones: Vec<i64> },
}

pub(super) fn synthesize(
    gpt: &mut OrtGpt,
    frontend: &mut Frontend,
    acoustic: &mut AcousticSession,
    pack: &Pack,
    reference: &ReferenceInput<'_>,
    text: &str,
    first_tokens: Option<usize>,
    cancel: &impl Fn() -> bool,
    timings: &mut Timings,
    emit: &mut impl FnMut(&[f32]),
) -> Result<()> {
    let stopping = AtomicBool::new(false);
    thread::scope(|scope| {
        let stop = &stopping;
        let (send, receive) = mpsc::sync_channel(2);
        let producer = scope.spawn(move || {
            let cancelled = || stop.load(Ordering::Relaxed);
            let mut frontend_ms = 0.0;
            let mut gpt_ms = 0.0;
            let mut first_fragment = true;
            let send_job = |job| send.send(job).map_err(|_| Error::Cancelled);
            let prefixes = first_tokens.map(|first| (first, V5_SECOND_PREFIX_TOKENS.max(first + 16)));
            for fragment in fragments(text) {
                check(&cancelled)?;
                let started = Instant::now();
                let Some(PreparedText {
                    phones,
                    all_phones,
                    bert,
                }) = prepare_text(frontend, reference.prompt, fragment, &cancelled)?
                else {
                    continue;
                };
                frontend_ms += milliseconds(started);
                let mut started = Instant::now();
                let codes = gpt.synthesize(
                    all_phones,
                    bert,
                    &reference.prompt.codes,
                    &cancelled,
                    |codes| {
                        if first_fragment
                            && prefixes.is_some_and(|(first, second)| matches!(codes.len(), n if n == first || n == second))
                        {
                            gpt_ms += milliseconds(started);
                            send_job(AcousticJob::Prefix {
                                codes: codes.to_vec(),
                                phones: phones.clone(),
                            })?;
                            started = Instant::now();
                            check(&cancelled)?;
                        }
                        Ok(())
                    },
                )?;
                gpt_ms += milliseconds(started);
                send_job(AcousticJob::Complete { codes, phones })?;
                first_fragment = false;
            }
            Ok::<_, Error>((frontend_ms, gpt_ms))
        });

        // Keep polling the caller on its own thread. An error or cancellation drops
        // the receiver before joining, so a queued producer can always stop.
        let cancelled = || {
            if cancel() {
                stopping.store(true, Ordering::Relaxed);
            }
            stopping.load(Ordering::Relaxed)
        };
        let output = (|| {
            let mut seed = 1234u64;
            let mut fragment_seed = seed;
            let mut prefix = None;
            loop {
                check(&cancelled)?;
                let job = match receive.recv_timeout(Duration::from_millis(5)) {
                    Ok(job) => job,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                };
                match job {
                    AcousticJob::Prefix { codes, phones } => acoustic.emit_prefix(
                        reference.acoustics,
                        &mut prefix,
                        &codes,
                        &phones,
                        pack.feature_channels,
                        &mut seed,
                        &cancelled,
                        timings,
                        emit,
                    )?,
                    AcousticJob::Complete { codes, phones } => {
                        acoustic.finish_fragment(
                            reference.acoustics,
                            pack,
                            codes,
                            phones,
                            prefix.take(),
                            fragment_seed,
                            &mut seed,
                            &cancelled,
                            timings,
                            emit,
                        )?;
                        fragment_seed = seed;
                    }
                }
            }
            Ok::<_, Error>(())
        })();
        stopping.store(true, Ordering::Relaxed);
        drop(receive);
        let input = producer.join();
        output?;
        let (frontend_ms, gpt_ms) = input.map_err(|_| invalid("V5 GPT prefetch failed"))??;
        timings.frontend_ms += frontend_ms;
        timings.gpt_ms += gpt_ms;
        Ok(())
    })
}
