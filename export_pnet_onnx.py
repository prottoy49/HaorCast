import argparse
import os

import onnx
import torch

import central_inference as ci


def export_model(output_path):
    spec = next(spec for spec in ci.build_pipeline_specs() if spec["key"] == "pnet_pp")
    model, _, _ = ci.load_any_model(spec, torch.device("cpu"))
    model.eval()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sample = torch.zeros(1, 6, 256, 256, dtype=torch.float32)
    torch.onnx.export(
        model,
        sample,
        output_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(output_path))
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export HaorCast PNet++ for browser inference.")
    parser.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "static",
            "models",
            "pnet_plusplus_tier2_6000.onnx",
        ),
    )
    args = parser.parse_args()
    print(f"Exported PNet++ ONNX model to {export_model(args.output)}")


if __name__ == "__main__":
    main()
