mod weights;

use crate::{
    check, invalid,
    session::{ModelFamily, NativePrecision},
    Result,
};
use ort::{
    session::{builder::SessionBuilder, Session},
    value::Tensor,
};
use prost::Message;
use std::path::Path;
use weights::{Component, Weights};

const ONNX_FLOAT: i32 = 1;
const ONNX_FLOAT16: i32 = 10;
const ONNX_EXTERNAL: i32 = 1;

const ASSETS: &[&str] = &[
    "config.json",
    "bert.onnx",
    "ssl.onnx",
    "spectrogram.onnx",
    "sv_embedding.onnx",
    "g2pw.onnx",
    "cmudict.json",
    "g2p-en.json",
    "LICENSES.txt",
];

pub(crate) fn validate_assets(dir: &Path) -> Result<()> {
    for name in ASSETS {
        if !dir.join(name).is_file() {
            return Err(invalid(format!(
                "missing shared v2Pro asset {}",
                dir.join(name).display()
            )));
        }
    }
    Ok(())
}

// Select only the ONNX ModelProto fields needed to identify external
// initializers. ONNX Runtime reads the complete operator graph.
#[derive(Message)]
struct ModelProto {
    #[prost(message, optional, tag = "7")]
    graph: Option<GraphProto>,
}

#[derive(Message)]
struct GraphProto {
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<TensorProto>,
}

#[derive(Message)]
struct TensorProto {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(int32, tag = "14")]
    data_location: i32,
}

pub(crate) enum ParameterData {
    F32(Vec<f32>),
    F16(Vec<half::f16>),
}

pub(crate) struct Initializer {
    pub(crate) name: String,
    dims: Vec<usize>,
    pub(crate) data: ParameterData,
}

pub(crate) struct VoiceGraphs {
    gpt: Weights,
    sovits: Weights,
    family: ModelFamily,
    pub(crate) precision: NativePrecision,
}

impl VoiceGraphs {
    pub(crate) fn open(
        gpt: &Path,
        sovits: &Path,
        family: ModelFamily,
        precision: NativePrecision,
        cancel: &impl Fn() -> bool,
    ) -> Result<Self> {
        #[cfg(not(any(feature = "r1-cuda-ep", feature = "r2-trt-native")))]
        if precision == NativePrecision::Fp16 {
            return Err(invalid(
                "native_precision fp16 requires a CUDA or native TensorRT build",
            ));
        }
        check(cancel)?;
        let trace = crate::inference::LoadTrace::begin("checkpoint_gpt_index");
        let gpt = Weights::open(gpt, Component::Gpt)?;
        drop(trace);
        check(cancel)?;
        let component = if family == ModelFamily::V2ProPlus {
            Component::SovitsPlus
        } else {
            Component::Sovits
        };
        let trace = crate::inference::LoadTrace::begin("checkpoint_sovits_index");
        let sovits = Weights::open(sovits, component)?;
        drop(trace);
        Ok(Self {
            gpt,
            sovits,
            family,
            precision,
        })
    }

    pub(crate) fn session(
        &mut self,
        name: &str,
        mut builder: SessionBuilder,
        cancel: &impl Fn() -> bool,
    ) -> Result<Session> {
        let (graph, initializers) = self.initializers(name, cancel)?;
        for tensor in initializers {
            check(cancel)?;
            let weight = match tensor.data {
                ParameterData::F32(values) => Tensor::from_array((tensor.dims, values))?.into_dyn(),
                ParameterData::F16(values) => Tensor::from_array((tensor.dims, values))?.into_dyn(),
            };
            builder = builder
                .with_external_initializer(&tensor.name, weight)
                .map_err(|error| invalid(format!("{name}: {error}")))?;
        }
        Ok(builder.commit_from_memory(graph)?)
    }

    pub(crate) fn initializers(
        &mut self,
        name: &str,
        cancel: &impl Fn() -> bool,
    ) -> Result<(&'static [u8], Vec<Initializer>)> {
        let (graph, weights, prefix) = match name {
            "gpt_encoder" => (
                include_bytes!("graphs/gpt_encoder.onnx").as_slice(),
                &mut self.gpt,
                "t2s_model.",
            ),
            "gpt_step" => (
                include_bytes!("graphs/gpt_step.onnx").as_slice(),
                &mut self.gpt,
                "t2s_model.",
            ),
            "vq_encoder" => (
                include_bytes!("graphs/vq_encoder.onnx").as_slice(),
                &mut self.sovits,
                "vq_model.",
            ),
            #[cfg(feature = "r2-trt-native")]
            "sovits_features" => (
                include_bytes!("graphs/sovits_plus_trt_features.onnx").as_slice(),
                &mut self.sovits,
                "model.",
            ),
            #[cfg(feature = "r2-trt-native")]
            "sovits_decode" => (
                include_bytes!("graphs/sovits_plus_trt_decode.onnx").as_slice(),
                &mut self.sovits,
                "model.",
            ),
            "sovits_stream" => (
                if self.family == ModelFamily::V2ProPlus {
                    include_bytes!("graphs/sovits_plus_stream.onnx").as_slice()
                } else {
                    include_bytes!("graphs/sovits_stream.onnx").as_slice()
                },
                &mut self.sovits,
                "model.",
            ),
            _ => return Err(invalid(format!("no native checkpoint graph for {name}"))),
        };
        let graph = match (self.precision, name) {
            (NativePrecision::Fp16, "gpt_encoder") => {
                include_bytes!("graphs/gpt_encoder_fp16.onnx").as_slice()
            }
            (NativePrecision::Fp16, "gpt_step") => {
                include_bytes!("graphs/gpt_step_fp16.onnx").as_slice()
            }
            #[cfg(feature = "r2-trt-native")]
            (NativePrecision::Fp16, "sovits_features") => {
                include_bytes!("graphs/sovits_plus_trt_features_fp16.onnx").as_slice()
            }
            #[cfg(feature = "r2-trt-native")]
            (NativePrecision::Fp16, "sovits_decode") => {
                include_bytes!("graphs/sovits_plus_trt_decode_fp16.onnx").as_slice()
            }
            (NativePrecision::Fp16, "sovits_stream") => {
                if self.family == ModelFamily::V2ProPlus {
                    include_bytes!("graphs/sovits_plus_stream_fp16.onnx").as_slice()
                } else {
                    include_bytes!("graphs/sovits_stream_fp16.onnx").as_slice()
                }
            }
            _ => graph,
        };
        let model = ModelProto::decode(graph)
            .map_err(|error| invalid(format!("invalid embedded graph {name}: {error}")))?;
        let model = model
            .graph
            .ok_or_else(|| invalid("embedded model graph is missing"))?;
        let mut initializers = Vec::new();
        for tensor in model
            .initializer
            .into_iter()
            .filter(|tensor| tensor.data_location == ONNX_EXTERNAL)
        {
            check(cancel)?;
            let key = tensor
                .name
                .strip_prefix(prefix)
                .ok_or_else(|| invalid("embedded graph contains an unknown weight name"))?;
            let dims: Vec<_> = tensor
                .dims
                .into_iter()
                .map(usize::try_from)
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| invalid("embedded graph contains an invalid weight shape"))?;
            let data = match tensor.data_type {
                ONNX_FLOAT => ParameterData::F32(weights.read(key, &dims)?),
                ONNX_FLOAT16 => ParameterData::F16(weights.read_half(key, &dims)?),
                _ => {
                    return Err(invalid(
                        "embedded graph has an unsupported checkpoint tensor type",
                    ))
                }
            };
            initializers.push(Initializer {
                name: tensor.name,
                dims,
                data,
            });
        }
        Ok((graph, initializers))
    }
}
