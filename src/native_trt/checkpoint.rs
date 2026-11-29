use super::{c_string_path, check_status, ffi_error, NativeTrtGpt, ERROR_CAPACITY};
use crate::{
    check,
    checkpoint_native::{Initializer, ParameterData, VoiceGraphs},
    invalid, Result,
};
use ort::{
    memory::Allocator,
    session::SessionInputValue,
    value::{DynValue, PrimitiveTensorElementType, Tensor, TensorElementType},
};
use std::{
    borrow::Cow,
    ffi::{c_char, c_void, CStr, CString},
    path::Path,
    ptr::{self, NonNull},
};

#[repr(C)]
struct WeightBinding {
    name: *const c_char,
    data: *const c_void,
    bytes: usize,
}

#[repr(C)]
struct ModelBinding {
    stage: *const c_char,
    path: *const c_char,
    onnx: *const c_void,
    onnx_size: usize,
    weights: *const WeightBinding,
    weight_count: usize,
    optimization_level: i32,
}

#[repr(C)]
struct TensorBinding {
    name: *const c_char,
    data: *const c_void,
    bytes: usize,
    shape: [i64; 8],
    rank: usize,
    kind: i32,
}

unsafe extern "C" {
    fn alice_trt_gpt_create_checkpoint(
        encoder: *const ModelBinding,
        step: *const ModelBinding,
        error: *mut c_char,
        error_capacity: usize,
    ) -> *mut c_void;
    fn alice_trt_checkpoint_create(
        model: *const ModelBinding,
        error: *mut c_char,
        error_capacity: usize,
    ) -> *mut c_void;
    fn alice_trt_checkpoint_run(
        handle: *mut c_void,
        inputs: *const TensorBinding,
        input_count: usize,
        outputs: *mut TensorBinding,
        output_count: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn alice_trt_checkpoint_destroy(handle: *mut c_void);
}

#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Bert,
    G2pw,
    Ssl,
    Spectrogram,
    Speaker,
    Vq,
    GptEncoder,
    GptStep,
    VitsFeatures,
    VitsDecode,
}

impl Stage {
    pub(crate) fn shared(name: &str) -> Result<Self> {
        match name {
            "bert" => Ok(Self::Bert),
            "g2pw" => Ok(Self::G2pw),
            "ssl" => Ok(Self::Ssl),
            "spectrogram" => Ok(Self::Spectrogram),
            "sv_embedding" => Ok(Self::Speaker),
            _ => Err(invalid(format!("unknown shared TensorRT stage {name}"))),
        }
    }

    fn label(self) -> &'static CStr {
        match self {
            Self::Bert => c"bert",
            Self::G2pw => c"g2pw",
            Self::Ssl => c"ssl",
            Self::Spectrogram => c"spectrogram",
            Self::Speaker => c"sv_embedding",
            Self::Vq => c"vq_encoder",
            Self::GptEncoder => c"gpt_encoder",
            Self::GptStep => c"gpt_step",
            Self::VitsFeatures => c"sovits_features",
            Self::VitsDecode => c"sovits_decode",
        }
    }

    fn name(self) -> &'static str {
        self.label().to_str().expect("ASCII stage name")
    }

    fn outputs(self) -> &'static [&'static CStr] {
        match self {
            Self::Bert => &[c"hidden_states"],
            Self::G2pw => &[c"probs"],
            Self::Ssl => &[c"last_hidden_state"],
            Self::Spectrogram => &[c"spectrogram"],
            Self::Speaker => &[c"sv_embedding"],
            Self::Vq => &[c"codes"],
            Self::VitsFeatures => &[c"features", c"condition"],
            Self::VitsDecode => &[c"audio"],
            Self::GptEncoder | Self::GptStep => unreachable!("GPT uses its persistent KV runner"),
        }
    }
}

pub(crate) fn parallel_build_enabled() -> bool {
    std::env::var_os("ALICE_NATIVE_TTS_CHECKPOINT_TRT_PARALLEL_BUILD")
        .is_some_and(|value| value == "1")
}

// Each build owns a builder, configuration and execution context. Only the
// compiled graphs cross threads, after both builders have finished.
pub(crate) fn build_pair<L: Send, R>(
    left: impl FnOnce() -> Result<L> + Send,
    right: impl FnOnce() -> Result<R>,
) -> Result<(L, R)> {
    std::thread::scope(|scope| {
        let pending = std::thread::Builder::new().spawn_scoped(scope, left)?;
        let right = right();
        let left = pending
            .join()
            .map_err(|_| invalid("TensorRT build thread stopped"))?;
        Ok((left?, right?))
    })
}

struct CheckpointModel {
    bytes: &'static [u8],
    parameters: Vec<Initializer>,
    names: Vec<CString>,
    stage: Stage,
    optimization_level: i32,
}

impl CheckpointModel {
    fn read(graphs: &mut VoiceGraphs, stage: Stage, cancel: &impl Fn() -> bool) -> Result<Self> {
        let trace = std::env::var_os("ALICE_NATIVE_TTS_LOAD_TRACE")
            .filter(|value| value == "1")
            .map(|_| std::time::Instant::now());
        if trace.is_some() {
            eprintln!(
                "[alice-tts trt] init stage={} phase=weights event=begin",
                stage.name()
            );
        }
        let (bytes, parameters) = graphs.initializers(stage.name(), cancel)?;
        if let Some(started) = trace {
            eprintln!(
                "[alice-tts trt] init stage={} phase=weights event=end elapsed_ms={:.3}",
                stage.name(),
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let names = parameters
            .iter()
            .map(|p| {
                CString::new(p.name.as_str()).map_err(|_| invalid("invalid ONNX initializer name"))
            })
            .collect::<Result<_>>()?;
        // TensorRT 11.2 can fault enqueuing the FP32 waveform decoder
        // when built at level 1. Level 0 excludes dynamic kernel generation.
        let conservative_decode = matches!(stage, Stage::VitsDecode)
            && graphs.precision == crate::session::NativePrecision::Fp32;
        Ok(Self {
            bytes,
            parameters,
            names,
            stage,
            optimization_level: if conservative_decode { 0 } else { 1 },
        })
    }

    fn with_binding<T>(&self, f: impl FnOnce(&ModelBinding) -> T) -> T {
        let weights: Vec<_> = self
            .parameters
            .iter()
            .zip(&self.names)
            .map(|(p, name)| {
                let (data, bytes) = match &p.data {
                    ParameterData::F32(v) => {
                        (v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
                    }
                    ParameterData::F16(v) => {
                        (v.as_ptr().cast(), std::mem::size_of_val(v.as_slice()))
                    }
                };
                WeightBinding {
                    name: name.as_ptr(),
                    data,
                    bytes,
                }
            })
            .collect();
        f(&ModelBinding {
            stage: self.stage.label().as_ptr(),
            path: ptr::null(),
            onnx: self.bytes.as_ptr().cast(),
            onnx_size: self.bytes.len(),
            weights: weights.as_ptr(),
            weight_count: weights.len(),
            optimization_level: self.optimization_level,
        })
    }
}

fn trace_stages() -> bool {
    std::env::var_os("ALICE_NATIVE_TTS_TRT_TRACE_STAGES").is_some_and(|value| value == "1")
}

impl NativeTrtGpt {
    pub(crate) fn checkpoint(graphs: &mut VoiceGraphs, cancel: &impl Fn() -> bool) -> Result<Self> {
        let encoder = CheckpointModel::read(graphs, Stage::GptEncoder, cancel)?;
        let step = CheckpointModel::read(graphs, Stage::GptStep, cancel)?;
        check(cancel)?;
        let mut error = [0; ERROR_CAPACITY];
        let handle = encoder.with_binding(|encoder| {
            step.with_binding(|step| unsafe {
                alice_trt_gpt_create_checkpoint(encoder, step, error.as_mut_ptr(), error.len())
            })
        });
        NonNull::new(handle)
            .map(|handle| Self {
                handle,
                trace_encoder: trace_stages(),
                trace_step: trace_stages(),
            })
            .ok_or_else(|| ffi_error(&error))
    }
}

pub(crate) struct Graph {
    handle: NonNull<c_void>,
    stage: Stage,
    trace: bool,
}

// An owned execution context is only entered through &mut self. Every run
// selects CUDA device 0 and synchronizes before releasing its borrowed inputs.
unsafe impl Send for Graph {}

impl Graph {
    pub(crate) fn shared(dir: &Path, stage: Stage) -> Result<Self> {
        let path = c_string_path(&dir.join(format!("{}.onnx", stage.name())))?;
        Self::create(
            stage,
            &ModelBinding {
                stage: stage.label().as_ptr(),
                path: path.as_ptr(),
                onnx: ptr::null(),
                onnx_size: 0,
                weights: ptr::null(),
                weight_count: 0,
                optimization_level: 1,
            },
        )
    }

    pub(crate) fn checkpoint(
        graphs: &mut VoiceGraphs,
        stage: Stage,
        cancel: &impl Fn() -> bool,
    ) -> Result<Self> {
        let model = CheckpointModel::read(graphs, stage, cancel)?;
        check(cancel)?;
        Self::build_checkpoint(&model)
    }

    fn build_checkpoint(model: &CheckpointModel) -> Result<Self> {
        model.with_binding(|binding| Self::create(model.stage, binding))
    }

    fn create(stage: Stage, model: &ModelBinding) -> Result<Self> {
        let mut error = [0; ERROR_CAPACITY];
        let handle = unsafe { alice_trt_checkpoint_create(model, error.as_mut_ptr(), error.len()) };
        NonNull::new(handle)
            .map(|handle| Self {
                handle,
                stage,
                trace: trace_stages(),
            })
            .ok_or_else(|| ffi_error(&error))
    }

    pub(crate) fn run(
        &mut self,
        values: &[(Cow<'_, str>, SessionInputValue<'_>)],
    ) -> Result<Vec<(&'static str, DynValue)>> {
        let names = values
            .iter()
            .map(|(name, _)| {
                CString::new(name.as_ref()).map_err(|_| invalid("invalid TensorRT input name"))
            })
            .collect::<Result<Vec<_>>>()?;
        let inputs = names
            .iter()
            .zip(values)
            .map(|(name, (_, value))| match value.dtype().tensor_type() {
                Some(TensorElementType::Float32) => input::<f32>(name, value, 1),
                Some(TensorElementType::Int64) => input::<i64>(name, value, 2),
                Some(TensorElementType::Int32) => input::<i32>(name, value, 3),
                Some(TensorElementType::Float16) => input::<half::f16>(name, value, 4),
                _ => Err(invalid(format!(
                    "unsupported TensorRT input type for {}",
                    name.to_string_lossy()
                ))),
            })
            .collect::<Result<Vec<_>>>()?;
        let output_names = self.stage.outputs();
        let mut outputs: Vec<_> = output_names
            .iter()
            .map(|name| TensorBinding {
                name: name.as_ptr(),
                data: ptr::null(),
                bytes: 0,
                shape: [0; 8],
                rank: 0,
                kind: 0,
            })
            .collect();
        let mut error = [0; ERROR_CAPACITY];
        let status = unsafe {
            alice_trt_checkpoint_run(
                self.handle.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                outputs.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_status(status, &error).map_err(|e| invalid(format!("{}: {e}", self.stage.name())))?;
        if std::mem::take(&mut self.trace) {
            eprintln!("[alice-tts] TensorRT executed {}", self.stage.name());
        }
        output_names
            .iter()
            .zip(&outputs)
            .map(|(name, output)| {
                let name = name.to_str().expect("ASCII output name");
                let tensor = match output.kind {
                    1 => owned_tensor::<f32>(output),
                    2 => owned_tensor::<i64>(output),
                    3 => owned_tensor::<i32>(output),
                    4 => owned_tensor::<half::f16>(output),
                    _ => Err(invalid(format!(
                        "unsupported TensorRT output type for {name}"
                    ))),
                }?;
                Ok((name, tensor))
            })
            .collect()
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { alice_trt_checkpoint_destroy(self.handle.as_ptr()) };
    }
}

fn input<T: PrimitiveTensorElementType>(
    name: &CStr,
    value: &DynValue,
    kind: i32,
) -> Result<TensorBinding> {
    let (dims, data) = value.try_extract_tensor::<T>()?;
    let mut shape = [0; 8];
    if dims.len() > shape.len() {
        return Err(invalid("TensorRT input rank exceeds eight dimensions"));
    }
    shape[..dims.len()].copy_from_slice(dims);
    Ok(TensorBinding {
        name: name.as_ptr(),
        data: data.as_ptr().cast(),
        bytes: std::mem::size_of_val(data),
        shape,
        rank: dims.len(),
        kind,
    })
}

fn owned_tensor<T: PrimitiveTensorElementType + Copy + std::fmt::Debug + 'static>(
    value: &TensorBinding,
) -> Result<DynValue> {
    let dims = value
        .shape
        .get(..value.rank)
        .ok_or_else(|| invalid("invalid TensorRT output rank"))?;
    let len = dims
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(usize::try_from(dim).ok()?))
        .ok_or_else(|| invalid("invalid TensorRT output shape"))?;
    if len.checked_mul(std::mem::size_of::<T>()) != Some(value.bytes)
        || value.data.is_null()
        || value.bytes > isize::MAX as usize
    {
        return Err(invalid("invalid TensorRT output allocation"));
    }
    // The C++ engine owns these buffers until another invocation. Take an
    // owned Rust tensor before Graph::run returns.
    if len == 0 {
        return Ok(Tensor::<T>::new(&Allocator::default(), dims.to_vec())?.into_dyn());
    }
    let data = unsafe { std::slice::from_raw_parts(value.data.cast::<T>(), len) }.to_vec();
    Ok(Tensor::from_array((dims.to_vec(), data))?.into_dyn())
}

pub(crate) struct Vits {
    features: Graph,
    decode: Graph,
}

impl Vits {
    pub(crate) fn load(graphs: &mut VoiceGraphs, cancel: &impl Fn() -> bool) -> Result<Self> {
        if parallel_build_enabled() {
            let features = CheckpointModel::read(graphs, Stage::VitsFeatures, cancel)?;
            let decode = CheckpointModel::read(graphs, Stage::VitsDecode, cancel)?;
            check(cancel)?;
            let (features, decode) = build_pair(
                || Graph::build_checkpoint(&features),
                || Graph::build_checkpoint(&decode),
            )?;
            return Ok(Self { features, decode });
        }
        Ok(Self {
            features: Graph::checkpoint(graphs, Stage::VitsFeatures, cancel)?,
            decode: Graph::checkpoint(graphs, Stage::VitsDecode, cancel)?,
        })
    }

    pub(crate) fn run(
        &mut self,
        mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)>,
    ) -> Result<Vec<(&'static str, DynValue)>> {
        let result = remove_input(&mut inputs, "result_length")?;
        let previous = remove_input(&mut inputs, "overlap_latent")?;
        let (_, tokens) = result.try_extract_tensor::<i64>()?;
        let frames = tokens
            .first()
            .and_then(|&tokens| usize::try_from(tokens).ok())
            .and_then(|tokens| tokens.checked_mul(2))
            .ok_or_else(|| invalid("invalid TensorRT VITS result window"))?;
        let outputs = self.features.run(&inputs)?;
        let [(_, features), (_, condition)] = outputs.as_slice() else {
            return Err(invalid("missing TensorRT VITS latent or speaker condition"));
        };
        let latent = blend_window(features, &previous, frames)?;
        let mut outputs = self.decode.run(&ort::inputs! {
            "latent" => &latent, "condition" => condition
        })?;
        outputs.push(("latent", latent));
        Ok(outputs)
    }
}

fn remove_input<'v>(
    inputs: &mut Vec<(Cow<'_, str>, SessionInputValue<'v>)>,
    name: &str,
) -> Result<SessionInputValue<'v>> {
    let index = inputs
        .iter()
        .position(|(key, _)| key == name)
        .ok_or_else(|| invalid(format!("missing TensorRT VITS input {name}")))?;
    Ok(inputs.remove(index).1)
}

fn blend_window(features: &DynValue, previous: &DynValue, frames: usize) -> Result<DynValue> {
    const CHANNELS: usize = 192;
    let (feature_shape, features) = features.try_extract_tensor::<f32>()?;
    let (previous_shape, previous) = previous.try_extract_tensor::<f32>()?;
    let time = latent_frames(feature_shape)?;
    let overlap = latent_frames(previous_shape)?;
    if frames == 0 || frames > time || overlap > frames {
        return Err(invalid("invalid TensorRT VITS overlap sizes"));
    }
    let mut window = Vec::with_capacity(CHANNELS * frames);
    // The sine/cosine crossfade matches the original streaming graph.
    let blend: Vec<_> = (0..overlap)
        .map(|i| (i as f32 * std::f32::consts::PI / (2 * overlap) as f32).sin_cos())
        .collect();
    for (channel, row) in features.chunks_exact(time).enumerate() {
        let target = &row[time - frames..];
        for (index, &(sin, cos)) in blend.iter().enumerate() {
            window.push(sin * target[index] + cos * previous[channel * overlap + index]);
        }
        window.extend_from_slice(&target[overlap..]);
    }
    Ok(crate::inference::tf(vec![1, CHANNELS, frames], window)?.into_dyn())
}

fn latent_frames(shape: &[i64]) -> Result<usize> {
    let [1, 192, frames] = shape else {
        return Err(invalid("invalid TensorRT VITS latent shape"));
    };
    usize::try_from(*frames).map_err(|_| invalid("invalid TensorRT VITS frame count"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::tf;

    #[test]
    fn window_keeps_the_last_frames_and_blends_with_context() {
        let frame_sequence: Vec<_> = [10.0f32, 20.0, 30.0, 40.0].repeat(192);
        let features = tf(vec![1, 192, 4], frame_sequence).unwrap().into_dyn();
        let empty = Tensor::<f32>::new(&Allocator::default(), [1_i64, 192, 0])
            .unwrap()
            .into_dyn();
        let first = blend_window(&features, &empty, 2).unwrap();
        assert_eq!(
            &first.try_extract_tensor::<f32>().unwrap().1[..2],
            &[30.0, 40.0]
        );

        let previous = tf(vec![1, 192, 2], [50.0f32, 60.0].repeat(192))
            .unwrap()
            .into_dyn();
        let next = blend_window(&features, &previous, 3).unwrap();
        let (_, data) = next.try_extract_tensor::<f32>().unwrap();
        assert_eq!(data[0], 50.0);
        assert!((data[1] - (30.0 + 60.0) * std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert_eq!(data[2], 40.0);
        assert!(blend_window(&features, &previous, 1).is_err());
    }
}
