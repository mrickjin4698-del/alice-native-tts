//! Cantonese text-to-phoneme lookup for the GPT-SoVITS v2 phoneme inventory.

use super::{is_han, normalize, phrase_punctuation, Frontend};
use crate::{check, invalid, Result};
use std::{collections::HashMap, sync::LazyLock};

struct Lexicon {
    readings: HashMap<&'static str, &'static str>,
    word_length: usize,
}

static LEXICON: LazyLock<Lexicon> = LazyLock::new(|| {
    let readings: HashMap<_, _> = include_str!("yue-lexicon.tsv")
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .collect();
    let word_length = readings
        .keys()
        .map(|word| word.chars().count())
        .max()
        .unwrap_or(1);
    Lexicon {
        readings,
        word_length,
    }
});

impl Lexicon {
    fn longest_match(&self, text: &str) -> Option<(usize, &'static str)> {
        let mut best = None;
        for (index, ch) in text
            .char_indices()
            .take_while(|(_, ch)| is_han(*ch))
            .take(self.word_length)
        {
            let end = index + ch.len_utf8();
            if let Some(&reading) = self.readings.get(&text[..end]) {
                best = Some((end, reading));
            }
        }
        best
    }
}

// Follow the GPT-SoVITS acoustic symbol split, including vowel-initial
// pseudo-onsets and checked tones.
const PREFIXES: &[&str] = &[
    "aa", "aai", "aak", "aap", "aat", "aau", "ai", "au", "ap", "at", "ak", "a", "p", "b", "e",
    "ts", "t", "dz", "d", "kw", "k", "gw", "g", "f", "h", "l", "m", "ng", "n", "s", "y", "w", "c",
    "z", "j", "ong", "on", "ou", "oi", "ok", "o", "uk", "ung",
];

fn split_syllable(syllable: &str) -> Option<(String, String)> {
    let (tone, stem) = syllable.as_bytes().split_last()?;
    if !matches!(tone, b'1'..=b'6') {
        return None;
    }
    let stem = std::str::from_utf8(stem).ok()?;
    let initial = PREFIXES
        .iter()
        .copied()
        .find(|prefix| stem.starts_with(prefix))?;
    let tail = &stem[initial.len()..];
    let final_ = if tail.is_empty() {
        &initial[initial.len() - 1..]
    } else {
        tail
    };
    Some((
        format!("Y{initial}"),
        format!("Y{final_}{}", char::from(*tone)),
    ))
}

pub(super) fn phones(
    frontend: &Frontend,
    text: &str,
    cancel: &impl Fn() -> bool,
) -> Result<Vec<i64>> {
    let text = normalize(text);
    let mut pending = text.as_str();
    let mut phones = Vec::new();
    let unknown = frontend.phone("UNK")?;
    while let Some(first) = pending.chars().next() {
        check(cancel)?;
        if let Some((end, reading)) = LEXICON.longest_match(pending) {
            for syllable in reading.split_ascii_whitespace() {
                if let Some((initial, final_)) = split_syllable(syllable) {
                    phones.push(frontend.symbols.get(&initial).copied().unwrap_or(unknown));
                    phones.push(frontend.symbols.get(&final_).copied().unwrap_or(unknown));
                } else {
                    phones.push(unknown);
                }
            }
            pending = &pending[end..];
            continue;
        }
        if first.is_ascii_alphabetic() {
            let end = pending
                .bytes()
                .take_while(|byte| byte.is_ascii_alphabetic() || *byte == b'\'')
                .count();
            phones.extend(frontend.english(&pending[..end], cancel)?.0);
            pending = &pending[end..];
            continue;
        }
        if let Some(symbol) = phrase_punctuation(first) {
            phones.push(frontend.phone(symbol)?);
        } else if is_han(first) {
            phones.push(unknown);
        }
        pending = &pending[first.len_utf8()..];
    }
    if phones.is_empty() {
        return Err(invalid("Cantonese text contains no pronounceable tokens"));
    }
    Ok(phones)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_phrase_readings_and_model_tones() {
        let (length, reading) = LEXICON.longest_match("銀行明天開門").unwrap();
        assert_eq!(length, "銀行".len());
        assert_eq!(reading, "ngan4 hong4");
        let (initial, final_) = split_syllable("ngan4").unwrap();
        assert_eq!([initial.as_str(), final_.as_str()], ["Yng", "Yan4"]);
        let (initial, final_) = split_syllable("aa3").unwrap();
        assert_eq!([initial.as_str(), final_.as_str()], ["Yaa", "Ya3"]);
    }
}
