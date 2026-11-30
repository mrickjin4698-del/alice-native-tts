use super::{invalid, SessionResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceTags {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emotion: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pace: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<f32>,
}

impl ReferenceTags {
    pub(super) fn labels(&self) -> [Option<&str>; 3] {
        [
            self.emotion.as_deref(),
            self.pace.as_deref(),
            self.style.as_deref(),
        ]
    }

    pub(super) fn matches(&self, labels: [Option<&str>; 3]) -> bool {
        labels
            .into_iter()
            .zip(self.labels())
            .all(|(requested, present)| requested.is_none() || requested == present)
    }

    pub fn validate(&self) -> SessionResult<()> {
        validate_labels(self.labels())?;
        if self
            .quality
            .is_some_and(|score| !(0.0..=1.0).contains(&score))
        {
            return Err(invalid("reference quality must be between 0 and 1"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceMetadata {
    pub language: String,
    #[serde(default)]
    pub tags: ReferenceTags,
}

impl ReferenceMetadata {
    pub(crate) fn validate(&self) -> SessionResult<()> {
        if !matches!(
            self.language.as_str(),
            "auto" | "zh" | "en" | "yue" | "ja" | "ko"
        ) {
            return Err(invalid("unsupported reference transcript language"));
        }
        self.tags.validate()
    }
}

/// An explicit profile overrides automatic lookup. Omit the expression to keep the default.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceExpression {
    pub profile: Option<String>,
    pub enabled: Option<bool>,
    pub intensity: Option<f32>,
    /// Independently choose the acoustic conditioning for an isolated experiment.
    pub acoustic_profile: Option<String>,
    #[serde(default)]
    pub auto: bool,
    pub emotion: Option<String>,
    pub pace: Option<String>,
    pub style: Option<String>,
    #[serde(default)]
    pub allow_cross_language: bool,
}

impl ReferenceExpression {
    pub fn validate(&self, profiles: &[String]) -> SessionResult<()> {
        if self
            .intensity
            .is_some_and(|value| !(0.0..=1.0).contains(&value))
        {
            return Err(invalid("expression intensity must be between 0 and 1"));
        }
        validate_labels([
            self.emotion.as_deref(),
            self.pace.as_deref(),
            self.style.as_deref(),
        ])?;
        if self.enabled == Some(false) {
            return Ok(());
        }
        if let Some(id) = &self.profile {
            if id != "default" && !profiles.contains(id) {
                return Err(invalid("reference profile is unsupported by this model"));
            }
        } else if !self.auto {
            return Err(invalid("expression requires a profile or auto: true"));
        }
        if let Some(id) = &self.acoustic_profile {
            if id != "default" && !profiles.contains(id) {
                return Err(invalid(
                    "acoustic reference profile is unsupported by this model",
                ));
            }
        }
        Ok(())
    }
}

pub(super) struct ReferenceSelection<'a> {
    pub(super) profile: &'a str,
    pub(super) intensity: f32,
    pub(super) acoustic_profile: Option<&'a str>,
}

pub(super) fn validate_labels(labels: [Option<&str>; 3]) -> SessionResult<()> {
    for label in labels.into_iter().flatten() {
        if label.is_empty()
            || label.len() > 64
            || !label
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'-' | b'_'))
        {
            return Err(invalid("expression labels must be 1–64 lowercase ASCII letters, digits, hyphens or underscores"));
        }
    }
    Ok(())
}

/// Metadata for the prepared references of one loaded voice.
#[derive(Clone, Default)]
pub struct ReferenceBank {
    pub(crate) profiles: BTreeMap<String, ReferenceMetadata>,
    pub(crate) default_language: Option<String>,
}

impl ReferenceBank {
    pub fn profiles(&self) -> &BTreeMap<String, ReferenceMetadata> {
        &self.profiles
    }

    pub fn select<'a>(
        &'a self,
        expression: Option<&'a ReferenceExpression>,
        language: Option<&str>,
        text: &str,
    ) -> (&'a str, f32) {
        let Some(expression) = expression.filter(|value| value.enabled != Some(false)) else {
            return ("default", 1.0);
        };
        let intensity = expression.intensity.unwrap_or(1.0);
        if intensity == 0.0 {
            return ("default", 0.0);
        }
        if let Some(id) = &expression.profile {
            return (id, intensity);
        }
        if !expression.auto {
            return ("default", 1.0);
        }
        let labels = [
            expression.emotion.as_deref(),
            expression.pace.as_deref(),
            expression.style.as_deref(),
        ];
        (
            self.match_profile(labels, language, text, expression.allow_cross_language)
                .unwrap_or("default"),
            intensity,
        )
    }

    pub(super) fn match_profile(
        &self,
        requested: [Option<&str>; 3],
        language: Option<&str>,
        text: &str,
        allow_cross_language: bool,
    ) -> Option<&str> {
        let language = language
            .or(self.default_language.as_deref())
            .filter(|language| *language != "auto")
            .or_else(|| infer_language(text));
        let has_style = requested.iter().any(|tag| tag.is_some());

        let mut selected: Option<(&str, u8, f32)> = None;
        for (id, metadata) in &self.profiles {
            let tags = &metadata.tags;
            if tags.quality.is_some_and(|score| score < 0.6) {
                continue;
            }
            let language_match = match language {
                Some(language) if language == metadata.language => 2,
                _ if metadata.language == "auto" => 1,
                _ if allow_cross_language && has_style => 0,
                _ => continue,
            };
            let matches = if has_style {
                tags.matches(requested)
            } else {
                language_match == 2
                    && tags.emotion.as_deref().is_none_or(|tag| tag == "neutral")
                    && tags.pace.as_deref().is_none_or(|tag| tag == "normal")
                    && tags.style.is_none()
            };
            if matches {
                let quality = tags.quality.unwrap_or(0.0);
                if selected.is_none_or(|(_, rank, best)| {
                    language_match > rank || (language_match == rank && quality > best)
                }) {
                    selected = Some((id, language_match, quality));
                }
            }
        }
        selected.map(|(id, _, _)| id)
    }
}

fn infer_language(text: &str) -> Option<&'static str> {
    let latin = text.bytes().any(|c| c.is_ascii_alphabetic());
    let mut han = false;
    let mut kana = false;
    let mut hangul = false;
    for ch in text.chars() {
        match ch {
            '\u{3040}'..='\u{30ff}' | '\u{ff66}'..='\u{ff9f}' => kana = true,
            '\u{1100}'..='\u{11ff}' | '\u{3130}'..='\u{318f}' | '\u{ac00}'..='\u{d7af}' => {
                hangul = true
            }
            '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{20000}'..='\u{323af}' => {
                han = true
            }
            _ => {}
        }
    }
    match (latin, han, kana, hangul) {
        (false, _, true, false) => Some("ja"),
        (false, _, false, true) => Some("ko"),
        (false, true, false, false) => Some("zh"),
        (true, false, false, false) => Some("en"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_respects_override_quality_language_and_voice_fallback() {
        fn sample(language: &str, emotion: &str, quality: f32) -> ReferenceMetadata {
            ReferenceMetadata {
                language: language.into(),
                tags: ReferenceTags {
                    emotion: Some(emotion.into()),
                    quality: Some(quality),
                    ..ReferenceTags::default()
                },
            }
        }
        let bank = ReferenceBank {
            profiles: BTreeMap::from([
                ("01-noisy".into(), sample("en", "happy", 0.4)),
                ("02-clear".into(), sample("en", "happy", 0.8)),
                ("03-tied".into(), sample("en", "happy", 0.8)),
                ("04-other-language".into(), sample("zh", "happy", 0.95)),
                ("05-neutral".into(), sample("en", "neutral", 0.9)),
            ]),
            default_language: None,
        };
        let mut request = ReferenceExpression {
            auto: true,
            emotion: Some("happy".into()),
            ..ReferenceExpression::default()
        };
        assert_eq!(bank.select(Some(&request), None, "Hello.").0, "02-clear");
        assert_eq!(bank.select(Some(&request), Some("ja"), "").0, "default");
        request.allow_cross_language = true;
        assert_eq!(
            bank.select(Some(&request), Some("ja"), "").0,
            "04-other-language"
        );
        request.profile = Some("01-noisy".into());
        assert_eq!(bank.select(Some(&request), None, "").0, "01-noisy");
        request.intensity = Some(0.0);
        assert_eq!(bank.select(Some(&request), None, "").0, "default");
        request.profile = None;
        request.intensity = None;
        request.emotion = None;
        assert_eq!(bank.select(Some(&request), Some("en"), "").0, "05-neutral");
        assert_eq!(bank.select(Some(&request), None, "Hello 世界").0, "default");
        assert_eq!(bank.select(None, Some("en"), "").0, "default");
    }
}
