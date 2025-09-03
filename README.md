# RawFormer STM32 Deployment

This repository provides a deployment-ready, STM32-compatible version of the RawFormer model for low-light RAW image enhancement. The original PyTorch-based model has been reimplemented in TensorFlow, modified with STM32-compatible operators, quantized to TFLite, and benchmarked on multiple STM32 boards. Additionally, a Python-based automation tool is included to analyze TFLite model compatibility with STM32Cube.AI and assist in model refactoring.

---

## 📁 Project Structure

├── modified_rawformer/ # TensorFlow implementation with STM32-compatible ops

├── TFlite_model/ # Quantized TFLite model (3.25 MB)

├── automation_tool/ # Operator checker and auto-suggestion tool

## 🛠️ Requirements

find the requirements in requirements.txt file inside Automation_tool and Modified_rawformer folder
