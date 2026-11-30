use super::{invalid, reference::validate_labels, ReferenceBank, ReferenceMetadata, SessionError};
use serde::{Deserialize, Serialize};

/// Per-utterance controls mapped to the loaded voice's conditioning.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Delivery {
    pub emotion: Option<String>,
    pub intensity: Option<f32>,
    pub pace: Option<String>,
    pub style: Option<String>,
    pub reference: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryMode {
    Unsupported,
    ReferenceConditioning,
}

#[derive(Debug, Serialize)]
pub struct DeliveryProfile {
    pub id: String,
    #[serde(flatten)]
    pub metadata: Option<ReferenceMetadata>,
}

#[derive(Debug, Serialize)]
pub struct DeliveryCapabilities {
    pub mode: DeliveryMode,
    pub controls: Vec<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intensity_range: Option<[f32; 2]>,
    pub profiles: Vec<DeliveryProfile>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct AppliedDelivery {
    pub reference: String,
    pub intensity: f32,
}

#[derive(Debug, thiserror::Error)]
pub enum DeliveryError {
    #[error("unsupported delivery: {0}")]
    Unsupported(String),
    #[error(transparent)]
    Session(#[from] SessionError),
}

fn unsupported(message: impl Into<String>) -> DeliveryError {
    DeliveryError::Unsupported(message.into())
}

impl ReferenceBank {
    pub(super) fn delivery_capabilities(&self, ids: Vec<String>) -> DeliveryCapabilities {
        let profiles: Vec<_> = ids
            .into_iter()
            .map(|id| DeliveryProfile {
                metadata: self.profiles.get(&id).cloned(),
                id,
            })
            .collect();
        if profiles.is_empty() {
            return DeliveryCapabilities {
                mode: DeliveryMode::Unsupported,
                controls: Vec::new(),
                intensity_range: None,
                profiles,
            };
        }
        let mut labels = [false; 3];
        for profile in profiles
            .iter()
            .filter_map(|profile| profile.metadata.as_ref())
        {
            for (supported, value) in labels.iter_mut().zip(profile.tags.labels()) {
                *supported |= value.is_some();
            }
        }
        let mut controls = vec!["reference", "intensity"];
        controls.extend(
            ["emotion", "pace", "style"]
                .into_iter()
                .zip(labels)
                .filter_map(|(name, supported)| supported.then_some(name)),
        );
        DeliveryCapabilities {
            mode: DeliveryMode::ReferenceConditioning,
            controls,
            intensity_range: Some([0.0, 1.0]),
            profiles,
        }
    }

    pub(super) fn resolve_delivery(
        &self,
        delivery: &Delivery,
        profiles: &[String],
        language: Option<&str>,
        text: &str,
    ) -> Result<AppliedDelivery, DeliveryError> {
        let labels = [
            delivery.emotion.as_deref(),
            delivery.pace.as_deref(),
            delivery.style.as_deref(),
        ];
        validate_labels(labels)?;
        let intensity = delivery.intensity.unwrap_or(1.0);
        if !(0.0..=1.0).contains(&intensity) {
            return Err(invalid("delivery intensity must be between 0 and 1").into());
        }
        let has_labels = labels.iter().any(Option::is_some);
        let neutral = || AppliedDelivery {
            reference: "default".into(),
            intensity: 0.0,
        };
        if !has_labels && delivery.reference.is_none() && delivery.intensity.is_none() {
            return Ok(neutral());
        }
        if profiles.is_empty() {
            return Err(unsupported(
                "the loaded model and voice have no alternate reference profiles",
            ));
        }
        let profile = match delivery.reference.as_deref() {
            Some(id) => {
                if id != "default" && !profiles.iter().any(|profile| profile == id) {
                    return Err(unsupported("the requested reference is unavailable for this voice"));
                }
                if has_labels && !self.profiles.get(id).is_some_and(|meta| meta.tags.matches(labels)) {
                    return Err(unsupported("the requested reference does not match all delivery labels"));
                }
                id
            }
            None if has_labels => self.match_profile(labels, language, text, false)
                .ok_or_else(|| unsupported("no eligible reference matches all delivery labels and the synthesis language"))?,
            None if intensity == 0.0 => return Ok(neutral()),
            None => return Err(unsupported("delivery intensity needs a reference or a matching label")),
        };
        if profile == "default" && intensity > 0.0 && intensity < 1.0 {
            return Err(unsupported(
                "intermediate intensity needs an alternate reference",
            ));
        }
        if profile == "default" || intensity == 0.0 {
            return Ok(neutral());
        }
        Ok(AppliedDelivery {
            reference: profile.into(),
            intensity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::ReferenceTags;

    #[test]
    fn delivery_resolves_reference_and_strength_and_rejects_unavailable_controls() {
        let mut bank = ReferenceBank::default();
        let profiles = vec!["gentle".to_owned(), "plain".to_owned()];
        bank.profiles.insert(
            "gentle".into(),
            ReferenceMetadata {
                language: "en".into(),
                tags: ReferenceTags {
                    emotion: Some("calm".into()),
                    pace: Some("slightly_slow".into()),
                    style: Some("reassuring".into()),
                    quality: Some(0.9),
                },
            },
        );
        let caps = bank.delivery_capabilities(profiles.clone());
        assert_eq!(caps.mode, DeliveryMode::ReferenceConditioning);
        assert_eq!(
            caps.controls,
            ["reference", "intensity", "emotion", "pace", "style"]
        );
        assert_eq!(
            bank.delivery_capabilities(Vec::new()).mode,
            DeliveryMode::Unsupported
        );
        let mut delivery = Delivery {
            emotion: Some("calm".into()),
            pace: Some("slightly_slow".into()),
            style: Some("reassuring".into()),
            intensity: Some(0.35),
            ..Delivery::default()
        };
        assert_eq!(
            bank.resolve_delivery(&delivery, &profiles, Some("en"), "Hello.")
                .unwrap(),
            AppliedDelivery {
                reference: "gentle".into(),
                intensity: 0.35
            }
        );
        assert!(matches!(
            bank.resolve_delivery(&delivery, &profiles, Some("zh"), "你好。"),
            Err(DeliveryError::Unsupported(_))
        ));
        assert!(matches!(
            bank.resolve_delivery(&delivery, &[], Some("en"), "Hello."),
            Err(DeliveryError::Unsupported(_))
        ));
        delivery.reference = Some("plain".into());
        assert!(matches!(
            bank.resolve_delivery(&delivery, &profiles, Some("en"), "Hello."),
            Err(DeliveryError::Unsupported(_))
        ));
        delivery.reference = Some("gentle".into());
        delivery.intensity = Some(0.0);
        assert_eq!(
            bank.resolve_delivery(&delivery, &profiles, Some("en"), "Hello.")
                .unwrap()
                .reference,
            "default"
        );
        delivery.intensity = Some(f32::NAN);
        assert!(matches!(
            bank.resolve_delivery(&delivery, &profiles, Some("en"), "Hello."),
            Err(DeliveryError::Session(SessionError::Invalid(_)))
        ));
    }
}
