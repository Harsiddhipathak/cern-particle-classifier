# LHC Particle Collision Event Classifier & C++17 Kinematics Engine

End-to-end High-Energy Physics (HEP) machine learning and high-throughput C++17 data processing pipeline built on **CERN's ColliderML Release-1** dataset (14 TeV proton-proton collisions).

## Overview
- **Objective:** Classify rare **Higgs Boson (`ggF`)** signal events against **Top-Quark Pair (`ttbar`)** background collisions using truth-level particle 4-vectors and detector track parameters (`d0`, `z0`, `qop`).
- **Hybrid C++17 & Python Stack:** Combines a native `-O3` compiled **C++17 relativistic 4-vector kinematics engine** with **Polars**, **XGBoost**, and a **PyTorch Deep Neural Network**.

## Benchmark Results

| Component / Model | Metric | Performance |
| :--- | :--- | :--- |
| **XGBoost Classifier** | Test Accuracy / F1-Score | **93.00%** / **0.93** |
| **PyTorch Deep Neural Net** | Architecture | BatchNorm + SiLU + Dropout (`AdamW`) |
| **C++17 Kinematics Engine (`-O3`)** | Throughput | **2.40M particles/sec** (9.78M 4-vectors in 4.07s) |

![Model Evaluation and Physics Feature Importance](results/model_evaluation.png)

## Repository Structure
- `explore_data.py` — Inspects CERN ColliderML Apache Parquet schemas (`ggf` and `ttbar` channels).
- `train_classifier.py` — Extracts physics features ($p_T$, $H_T$, $\eta$, track impact parameters), trains XGBoost & PyTorch models, and generates evaluation curves.
- `export_for_cpp.py` — Streams particle 4-vectors $(p_x, p_y, p_z, E)$ from Parquet to CSV for C++ benchmarking.
- `cpp_kinematics.cpp` — Native C++17 relativistic 4-vector kinematics and throughput benchmark engine.

## Quickstart (Linux / WSL)
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
colliderml download --channels ttbar --pileup pu0 --objects particles,tracks --max-events 1000
colliderml download --channels ggf --pileup pu0 --objects particles,tracks --max-events 1000
python3 train_classifier.py
python3 export_for_cpp.py && g++ -O3 -std=c++17 cpp_kinematics.cpp -o cpp_kinematics && ./cpp_kinematics


