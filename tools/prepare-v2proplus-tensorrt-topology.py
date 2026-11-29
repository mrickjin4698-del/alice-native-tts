"""Split the weight-free v2ProPlus VITS template at the streaming latent boundary."""

import argparse
from pathlib import Path
import runpy

import onnx
from onnx import TensorProto, helper
from onnx.utils import Extractor

FEATURES = "/encoder2/Mul_1_output_0"
CONDITION = "/prelu/PRelu_output_0"


def rename(model, names):
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                values[index] = names.get(value, value)
    for values in (model.graph.input, model.graph.output, model.graph.value_info):
        for value in values:
            value.name = names.get(value.name, value.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, required=True)
    args = parser.parse_args()
    model = onnx.load(args.graphs / "sovits_plus_stream.onnx", load_external_data=False)
    model.graph.value_info.extend([
        helper.make_tensor_value_info(FEATURES, TensorProto.FLOAT, [1, 192, "frames"]),
        helper.make_tensor_value_info(CONDITION, TensorProto.FLOAT, [1, 1024, 1]),
        helper.make_tensor_value_info("latent", TensorProto.FLOAT, [1, 192, "window"]),
    ])
    extractor = Extractor(model)
    stages = {
        "sovits_plus_trt_features": extractor.extract_model(
            ["pred_semantic", "text_seq", "refer_spec", "sv_emb"], [FEATURES, CONDITION]
        ),
        "sovits_plus_trt_decode": extractor.extract_model(["latent", CONDITION], ["audio"]),
    }
    convert = runpy.run_path(str(Path(__file__).with_name("generate-v2pro-checkpoint-graphs.py")))
    for name, stage in stages.items():
        rename(stage, {FEATURES: "features", CONDITION: "condition"})
        stage.doc_string = "Weight-free v2ProPlus streaming TensorRT topology."
        onnx.save(stage, args.graphs / f"{name}.onnx")
        convert["write_fp16_graphs"](args.graphs, only=name)


if __name__ == "__main__":
    main()
