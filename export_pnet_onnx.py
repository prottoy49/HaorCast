import argparse
import gc
import json
import os

import onnx
import torch

import central_inference as ci


def export_models(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    manifest = {"models": [], "pnet_mean": None, "pnet_std": None}

    for spec in ci.build_pipeline_specs():
        output_path = os.path.join(output_dir, f"{spec['key']}.onnx")
        model, params_m, normalization = ci.load_any_model(spec, torch.device("cpu"))
        sample = torch.zeros(1, spec["in_channels"], 256, 256, dtype=torch.float32)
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
        onnx.checker.check_model(output_path)
        manifest["models"].append({
            "key": spec["key"],
            "label": spec["label"],
            "short": spec["short"],
            "in_channels": spec["in_channels"],
            "params_m": round(params_m, 2),
            "file": f"{spec['key']}.onnx",
        })
        if normalization is not None:
            mean, std = normalization
            manifest["pnet_mean"] = mean.reshape(-1).tolist()
            manifest["pnet_std"] = std.reshape(-1).tolist()

        print(f"Exported {spec['label']} to {output_path}", flush=True)
        del model, sample
        gc.collect()

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file)
    print(f"Wrote browser model manifest to {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Export HaorCast models for browser inference.")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "static",
            "models",
        ),
    )
    args = parser.parse_args()
    export_models(args.output_dir)


if __name__ == "__main__":
    main()
