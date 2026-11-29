//! Optional native Japanese frontend backed by a local JPreprocess dictionary.

use super::phrase_punctuation;
use crate::{check, invalid, Result};
use jpreprocess::{DefaultTokenizer, JPreprocess, SystemDictionaryConfig};

const DICTIONARY_ENV: &str = "ALICE_NATIVE_TTS_JA_DICTIONARY";

pub(super) struct Japanese(JPreprocess<DefaultTokenizer>);

pub(super) fn enabled() -> bool {
    std::env::var_os(DICTIONARY_ENV).is_some()
}

impl Japanese {
    pub(super) fn configured() -> Result<Option<Self>> {
        std::env::var_os(DICTIONARY_ENV)
            .map(|path| {
                let dictionary =
                    SystemDictionaryConfig::File(path.into())
                        .load()
                        .map_err(|err| {
                            invalid(format!("could not load the Japanese dictionary: {err}"))
                        })?;
                Ok(Self(JPreprocess::with_dictionaries(dictionary, None)))
            })
            .transpose()
    }

    pub(super) fn symbols(&self, text: &str, cancel: &impl Fn() -> bool) -> Result<Vec<String>> {
        let text = text.to_lowercase().replace(['%', '％'], "パーセント");
        let mut symbols = Vec::new();
        let mut start = 0;
        let mut previous_punctuation = false;
        for (index, ch) in text.char_indices() {
            if japanese_letter(ch) {
                previous_punctuation = false;
                continue;
            }
            self.append_symbols(&text[start..index], &mut symbols, cancel)?;
            start = index + ch.len_utf8();
            if let Some(symbol) = phrase_punctuation(ch) {
                if !previous_punctuation {
                    symbols.push(symbol.into());
                }
                previous_punctuation = true;
            } else if !ch.is_whitespace() {
                symbols.push("UNK".into());
            }
        }
        self.append_symbols(&text[start..], &mut symbols, cancel)?;
        if symbols.is_empty() {
            return Err(invalid("Japanese text contains no pronounceable tokens"));
        }
        Ok(symbols)
    }

    fn append_symbols(
        &self,
        text: &str,
        symbols: &mut Vec<String>,
        cancel: &impl Fn() -> bool,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        check(cancel)?;
        let labels = self
            .0
            .extract_fullcontext(text)
            .map_err(|err| invalid(format!("Japanese phonemization failed: {err}")))?;
        for (index, label) in labels.iter().enumerate() {
            let Some(phone) = label.phoneme.c.as_deref() else {
                continue;
            };
            match phone {
                "sil" => continue,
                "pau" => {
                    symbols.push("_".into());
                    continue;
                }
                "A" | "E" | "I" | "O" | "U" => symbols.push(phone.to_ascii_lowercase()),
                _ => symbols.push(phone.to_owned()),
            }
            // Use the phrase boundary and pitch transitions encoded in the
            // Open JTalk full-context labels. The acoustic inventory has no
            // separate boundary mark, so that marker maps to UNK.
            let Some((mora, next)) = label
                .mora
                .as_ref()
                .zip(labels.get(index + 1).and_then(|label| label.mora.as_ref()))
            else {
                continue;
            };
            let current = mora.position_forward;
            let following = next.position_forward;
            if mora.position_backward == 1
                && following == 1
                && matches!(
                    phone,
                    "a" | "e" | "i" | "o" | "u" | "A" | "E" | "I" | "O" | "U" | "N" | "cl"
                )
            {
                symbols.push("UNK".into());
            } else if mora.relative_accent_position == 0
                && following == current.saturating_add(1)
                && label
                    .accent_phrase_curr
                    .as_ref()
                    .is_some_and(|phrase| current != phrase.mora_count)
            {
                symbols.push("]".into());
            } else if current == 1 && following == 2 {
                symbols.push("[".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires ALICE_NATIVE_TTS_JA_DICTIONARY and the matching local NAIST-JDIC"]
    fn japanese_prosody_uses_the_checkpoint_inventory() {
        let japanese = Japanese::configured()
            .unwrap()
            .expect("configure NAIST-JDIC");
        let phones = japanese.symbols("こんにちは。", &|| false).unwrap();
        assert_eq!(
            phones,
            ["k", "o", "[", "N", "n", "i", "ch", "i", "w", "a", "."]
        );
    }
}

fn japanese_letter(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
        || matches!(ch, '\u{3005}' | '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}'
            | '\u{ff10}'..='\u{ff19}' | '\u{ff21}'..='\u{ff3a}' | '\u{ff41}'..='\u{ff5a}'
            | '\u{ff66}'..='\u{ff9f}')
}
