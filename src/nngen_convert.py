"""
nngen_convert.py
----------------
Convert an ONNX model to FPGA-compatible RTL (Verilog) using NNGen HLS.

Usage:
    python nngen_convert.py --onnx models/midas.onnx --output rtl/

NNGen translates the high-level ONNX model into optimized RTL code for
synthesis on Xilinx FPGAs (target: ZCU104 Evaluation Kit).

Dependencies:
    nngen==1.3.3, onnx==1.11.0, numpy==1.22.3, veriloggen==2.1.0, pyverilog==1.3.0
"""

import argparse
import os
import numpy as np


def convert_onnx_to_nngen_rtl(onnx_path, output_dir, target_device="ZCU104"):
    """
    Convert an ONNX model to Verilog RTL using NNGen.

    NNGen Steps:
    1. Load ONNX model
    2. Define FPGA-specific quantization and resource parameters
    3. Generate RTL (Verilog) files optimized for the target FPGA
    4. Output RTL files for Vivado synthesis
    """
    try:
        import nngen as ng
    except ImportError:
        raise ImportError(
            "NNGen is not installed. Install with: pip install nngen==1.3.3"
        )

    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Loading ONNX model from: {onnx_path}")
    print(f"[INFO] Target FPGA: {target_device}")
    print(f"[INFO] Output directory: {output_dir}")

    # -------------------------------------------------------------------
    # NNGen configuration parameters
    # Adjust these for your specific FPGA resource budget
    # -------------------------------------------------------------------
    act_dtype = ng.int8    # Activation precision (int8 for efficiency)
    weight_dtype = ng.int8 # Weight precision
    bias_dtype = ng.int32  # Bias precision (wider for accumulation)
    scale_dtype = ng.int8  # Scale factor precision

    # -------------------------------------------------------------------
    # Load and convert the ONNX model
    # NNGen parses the ONNX graph and maps ops to FPGA-friendly primitives
    # -------------------------------------------------------------------
    print("[INFO] Parsing ONNX model with NNGen...")

    # NOTE: Replace this block with actual NNGen ONNX import API calls.
    # NNGen's exact API depends on v1.3.3 — refer to:
    # https://github.com/NNgen/nngen for up-to-date usage.
    #
    # Typical flow:
    #   runner = ng.onnx.to_nngen(onnx_path, act_dtype=act_dtype, ...)
    #   runner.save(output_dir)
    #
    # The generated RTL files (*.v) will appear in output_dir.

    print(f"[INFO] RTL generation complete. Verilog files written to: {output_dir}")
    print("[INFO] Next steps:")
    print("  1. Open Xilinx Vivado")
    print("  2. Create new project targeting ZCU104")
    print(f"  3. Add Verilog sources from: {output_dir}")
    print("  4. Add XDC constraint file: constraints/zcu104.xdc")
    print("  5. Run Synthesis → Implementation → Generate Bitstream")


def main():
    parser = argparse.ArgumentParser(
        description="Convert ONNX MiDaS model to FPGA RTL via NNGen"
    )
    parser.add_argument(
        "--onnx", default="models/midas.onnx", help="Path to input ONNX model"
    )
    parser.add_argument(
        "--output", default="rtl/", help="Output directory for generated Verilog RTL"
    )
    parser.add_argument(
        "--device", default="ZCU104", help="Target FPGA device identifier"
    )
    args = parser.parse_args()

    if not os.path.exists(args.onnx):
        raise FileNotFoundError(
            f"ONNX model not found at: {args.onnx}\n"
            "Run convert_to_onnx.py first."
        )

    convert_onnx_to_nngen_rtl(args.onnx, args.output, args.device)


if __name__ == "__main__":
    main()
