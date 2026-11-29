/// Mix channel-major conditioning sequences on the selected reference's time grid.
/// Speaker embeddings use one frame per channel.
pub(crate) fn blend_rows(
    neutral: &[f32],
    selected: &[f32],
    channels: usize,
    intensity: f32,
) -> Vec<f32> {
    let neutral_frames = neutral.len() / channels;
    let frames = selected.len() / channels;
    let scale = (neutral_frames - 1) as f64 / frames.saturating_sub(1).max(1) as f64;
    neutral
        .chunks_exact(neutral_frames)
        .zip(selected.chunks_exact(frames))
        .flat_map(|(source, target)| {
            target.iter().enumerate().map(move |(frame, &value)| {
                let position = frame as f64 * scale;
                let lower = position as usize;
                let upper = (lower + 1).min(neutral_frames - 1);
                let fraction = (position - lower as f64) as f32;
                let resampled = source[lower] * (1.0 - fraction) + source[upper] * fraction;
                resampled * (1.0 - intensity) + value * intensity
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blends_each_channel_on_the_selected_reference_time_grid() {
        let neutral = [0.0, 8.0, 100.0, 108.0];
        let selected = [8.0, 8.0, 8.0, 0.0, 0.0, 0.0];
        assert_eq!(
            blend_rows(&neutral, &selected, 2, 0.5),
            [4.0, 6.0, 8.0, 50.0, 52.0, 54.0]
        );
        assert_eq!(blend_rows(&[1.0, 3.0], &[3.0, 7.0], 2, 0.5), [2.0, 5.0]);
    }
}
