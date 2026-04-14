# Single Image Depth Estimation on FPGA using High Level Synthesis (SIDE)

> **B.Tech Final Year Project**  
> Design and Implementation of Single Image Depth Estimation on FPGA using High Level Synthesis

---

## 📌 Abstract

Single image depth estimation is a fundamental task in computer vision with applications in robotics, augmented reality, and autonomous navigation. This project implements a CNN-based depth estimation pipeline (MiDaS) accelerated on an FPGA using NNGen High Level Synthesis (HLS), targeting the **Xilinx ZCU104 Evaluation Kit**.

The system leverages FPGA parallelism to achieve real-time inference with low power consumption compared to traditional CPU/GPU-based approaches.

---

## 🎯 Aim & Objectives

**Aim:** To design and develop a High Level Synthesis based CNN architecture for estimating depth using a single 2D image and implementing it on FPGA.

**Objectives:**
1. Perform literature survey on depth estimation, CNN, FPGA, and HLS
2. Implement and verify depth estimation using the MiDaS CNN algorithm
3. Convert developed Python code to NNGen-compatible Python code
4. Verify the converted NNGen-based Python code for single image depth estimation
5. Implement and verify the design on a Xilinx FPGA Board

---

## 🏗️ System Architecture

```
Input RGB Image
      │
      ▼
┌─────────────────────┐
│  Image Preprocessing │  ← Normalization, noise reduction
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│   MiDaS CNN Encoder  │  ← Pretrained backbone (ImageNet)
│  (Feature Extraction)│    Multi-scale feature maps
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│   Decoder + Upsample │  ← Skip connections, bilinear upsampling
│   (Depth Regression) │    Multi-scale fusion
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│     Depth Map        │  ← Dense per-pixel depth (0–1 normalized)
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  NNGen HLS / ONNX    │  ← PyTorch → ONNX → NNGen RTL
│  RTL Code Generation │
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Vivado Synthesis &  │  ← XDC constraints, Place & Route
│  Bitstream Generation│    Static Timing Analysis
└─────────────────────┘
      │
      ▼
   ZCU104 FPGA
```

---

## 🛠️ Tech Stack

| Component | Tool/Library |
|---|---|
| Deep Learning Framework | PyTorch |
| Depth Estimation Model | MiDaS (Monocular Depth) |
| Model Export | `torch.onnx.export` → ONNX |
| HLS Tool | NNGen v1.3.3 |
| RTL Simulation | Verilog / Pyverilog |
| FPGA Synthesis | Xilinx Vivado |
| Target Board | Xilinx ZCU104 Evaluation Kit |

---

## 📦 Dependencies

```bash
Python==3.8.2
nngen==1.3.3
numpy==1.22.3
onnx==1.11.0
pyverilog==1.3.0
torch==1.11.0
veriloggen==2.1.0
```

Install with:

```bash
pip install -r requirements.txt
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/SIDE-FPGA-Depth-Estimation.git
cd SIDE-FPGA-Depth-Estimation
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Depth Estimation (Software)

```bash
python src/depth_estimation.py --input <path_to_image>
```

### 4. Convert Model to ONNX

```bash
python src/convert_to_onnx.py --weights midas_weights.pt --output models/midas.onnx
```

### 5. Generate RTL using NNGen

```bash
python src/nngen_convert.py --onnx models/midas.onnx --output rtl/
```

### 6. Synthesize in Vivado

- Open Vivado and create a new project targeting **ZCU104**
- Add generated Verilog RTL files from `rtl/`
- Add constraint file from `constraints/zcu104.xdc`
- Run Synthesis → Implementation → Generate Bitstream

---

## 📊 Results

| Metric | Value |
|---|---|
| Target Board | Xilinx ZCU104 |
| Implementation | Vivado HLS + NNGen |
| Output | Dense Depth Map per input RGB image |
| Power Summary | See `results/power_summary.png` |
| Utilization Report | See `results/utilization_report.png` |
| Timing Report | See `results/timing_report.png` |

Sample outputs (Input → Depth Map):

| Input | Depth Map |
|---|---|
| `results/input1.jpg` | `results/depth1.jpg` |
| `results/input2.jpg` | `results/depth2.jpg` |

---

## 📁 Project Structure

```
SIDE-FPGA-Depth-Estimation/
├── src/
│   ├── depth_estimation.py      # MiDaS inference (software)
│   ├── preprocess.py            # Image normalization & augmentation
│   ├── convert_to_onnx.py       # PyTorch → ONNX export
│   └── nngen_convert.py         # ONNX → NNGen RTL generation
├── models/
│   └── midas.onnx               # Exported ONNX model (add after training)
├── rtl/                         # NNGen-generated Verilog RTL files
├── constraints/
│   └── zcu104.xdc               # Vivado constraint file for ZCU104
├── results/
│   ├── utilization_report.png
│   ├── timing_report.png
│   └── power_summary.png
├── docs/
│   └── project_report.docx
├── requirements.txt
└── README.md
```

---

## 🔑 Key Concepts

### MiDaS Network
- **Encoder:** Pretrained backbone (e.g., ResNet/EfficientNet) extracts multi-scale feature maps
- **Decoder:** Progressive upsampling with skip connections for fine-grained depth recovery
- **Loss Function:** MAE / RMSE between predicted and ground truth depth maps

### NNGen HLS Flow
1. Train MiDaS model in PyTorch
2. Export to ONNX intermediate representation
3. Use NNGen APIs to generate FPGA-optimized RTL (Verilog/VHDL)
4. Synthesize and implement in Vivado targeting ZCU104

---

## 📄 Conclusion

The ZCU104-based single image depth estimation system demonstrates real-time depth perception with energy efficiency. FPGA parallelism enables significant speedup over CPU-only implementations, making this approach viable for edge deployment in robotics, AR/VR, and autonomous systems.

---

## 📚 References

- MiDaS: Towards Robust Monocular Depth Estimation (Ranftl et al.)
- NNGen: Neural Network Generator for Xilinx FPGAs
- Xilinx ZCU104 Evaluation Kit Documentation
- NYU Depth V2 Dataset / KITTI Depth Dataset

---

## 👤 Author

**Paulette**  
B.Tech Final Year Project  
