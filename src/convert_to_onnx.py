"""
convert_to_onnx.py
------------------
Export a trained MiDaS PyTorch model to ONNX format for NNGen HLS conversion.

Usage:
    python convert_to_onnx.py [--output models/midas.onnx] [--model_type MiDaS_small]

The exported ONNX model is used as input to nngen_convert.py for FPGA RTL generation.
"""

import argparse
import os
import torch
import onnx


def export_to_onnx(model_type="MiDaS_small", output_path="models/midas.onnx"):
    """
    Load a pretrained MiDaS model from torch.hub and export to ONNX.
    Input shape: (1, 3, 384, 384) — adjust based on model variant.
    """
    print(f"[INFO] Loading model: {model_type}")
    model = torch.hub.load("intel-isl/MiDaS", model_type)
    model.eval()

    # Dummy input: batch=1, channels=3, height=384, width=384
    input_height, input_width = 384, 384
    dummy_input = torch.randn(1, 3, input_height, input_width)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"[INFO] Exporting to ONNX: {output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["depth_map"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "depth_map": {0: "batch_size"},
        },
    )

    # Validate the exported model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print(f"[INFO] ONNX model validated successfully.")
    print(f"[INFO] Saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export MiDaS to ONNX for NNGen HLS")
    parser.add_argument(
        "--output", default="models/midas.onnx", help="Output ONNX file path"
    )
    parser.add_argument(
        "--model_type",
        default="MiDaS_small",
        choices=["MiDaS_small", "DPT_Large", "DPT_Hybrid"],
        help="MiDaS model variant to export",
    )
    args = parser.parse_args()
    export_to_onnx(args.model_type, args.output)


if __name__ == "__main__":
    main()
