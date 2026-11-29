use crate::{inference::open_on, invalid, Backend, Result};
use ort::{
    session::{Session, SessionInputValue, SessionOutputs},
    value::DynValue,
};
use std::{borrow::Cow, path::Path};

#[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
use crate::native_trt::checkpoint::{Graph as TrtGraph, Stage, Vits};

pub(crate) enum TensorSession {
    Ort(Session),
    #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
    TensorRt(Box<TrtGraph>),
    #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
    TensorRtVits(Box<Vits>),
}

impl From<Session> for TensorSession {
    fn from(session: Session) -> Self {
        Self::Ort(session)
    }
}

impl TensorSession {
    pub(crate) fn shared(dir: &Path, name: &str, backend: Backend, full_trt: bool) -> Result<Self> {
        if full_trt {
            #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
            {
                let stage = Stage::shared(name)?;
                return Ok(Self::TensorRt(Box::new(TrtGraph::shared(dir, stage)?)));
            }
            #[cfg(not(all(feature = "raw-checkpoint", feature = "r2-trt-native")))]
            return Err(invalid(
                "full TensorRT requires raw-checkpoint and r2-trt-native",
            ));
        }
        Ok(open_on(dir, name, backend)?.into())
    }

    pub(crate) fn ort_mut(&mut self) -> Result<&mut Session> {
        match self {
            Self::Ort(session) => Ok(session),
            #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
            Self::TensorRt(_) | Self::TensorRtVits(_) => {
                Err(invalid("ORT-only operation on TensorRT checkpoint graph"))
            }
        }
    }

    pub(crate) fn run<'s>(
        &'s mut self,
        values: Vec<(Cow<'_, str>, SessionInputValue<'_>)>,
    ) -> Result<TensorOutputs<'s>> {
        match self {
            Self::Ort(session) => Ok(TensorOutputs::Ort(session.run(values)?)),
            #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
            Self::TensorRt(graph) => graph.run(&values).map(TensorOutputs::TensorRt),
            #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
            Self::TensorRtVits(graph) => graph.run(values).map(TensorOutputs::TensorRt),
        }
    }

    #[cfg(feature = "r0-profiling")]
    pub(crate) fn end_profiling(&mut self) -> Result<Option<std::path::PathBuf>> {
        match self {
            Self::Ort(session) => Ok(Some(session.end_profiling()?.into())),
            #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
            Self::TensorRt(_) | Self::TensorRtVits(_) => Ok(None),
        }
    }
}

pub(crate) enum TensorOutputs<'a> {
    Ort(SessionOutputs<'a>),
    #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
    TensorRt(Vec<(&'static str, DynValue)>),
}

impl TensorOutputs<'_> {
    pub(crate) fn get(&self, name: &str) -> Option<&DynValue> {
        match self {
            Self::Ort(session) => session.get(name),
            #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
            Self::TensorRt(values) => values
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value),
        }
    }

    pub(crate) fn take(&mut self, name: &str) -> Result<DynValue> {
        let value = match self {
            Self::Ort(session) => session.remove(name),
            #[cfg(all(feature = "raw-checkpoint", feature = "r2-trt-native"))]
            Self::TensorRt(values) => values
                .iter()
                .position(|(key, _)| *key == name)
                .map(|index| values.remove(index).1),
        };
        value.ok_or_else(|| invalid(format!("missing graph output {name}")))
    }
}
