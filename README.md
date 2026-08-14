# Indian Traffic AI: Edge-Optimized Distilled YOLOv11 & SUMO Digital Twin

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![YOLO](https://img.shields.io/badge/YOLO-v11-orange)
![SUMO](https://img.shields.io/badge/SUMO-TraCI-green)

This repository contains the deployment pipeline for a Deep Learning Traffic Management System specifically engineered for the chaotic, dense traffic typical in Indian cities.

By integrating a custom-distilled YOLOv11m computer vision model with Slicing Aided Hyper Inference (SAHI) and an advanced Reinforcement Learning (DQN) control agent, this system serves as a real-time smart intersection manager.

## 🌟 Highlights

* **Edge-Optimized Knowledge Distillation:** We trained a YOLOv11m "student" model using a massive YOLOv11x "teacher" model. By employing custom Kullback-Leibler Divergence (KLD) loss, we achieved ~60% mAP50 while shrinking the model footprint to just **29MB**.
* **Ultra-Low Latency:** Optimized for edge hardware (like the NVIDIA Jetson Nano), achieving **9.7ms inference latency** at 1280px resolution.
* **CBAM Attention Mechanism:** Custom Convolutional Block Attention Modules incorporated directly into the P2 head (small object detection), allowing the model to isolate overlapping auto-rickshaws and motorcycles in dense clusters.
* **DQN Agent Control:** A PyTorch Deep Q-Network acts as the brain, bridging visual cues into optimal traffic light phase adjustments, improving intersection throughput by over 33% compared to industry-standard vehicle-actuated systems.

## 🏗️ Architecture

### SAHI (Slicing Aided Hyper Inference)
Processing high-resolution (1280px or 4K) traffic feeds directly heavily compresses small objects. To combat this without retraining the model on massive tiles, we implemented the `sahi` pipeline. 
SAHI slices the input frame into 640x640 overlapping tiles, performs inference on each, and logically merges them. This is mandatory to consistently detect heavily occluded 2-wheelers and 3-wheelers.

### SUMO Digital Twin (TraCI Bridge)
The visual output of the SAHI pipeline isn't just recorded; it is natively mapped to a digital twin using the SUMO (Simulation of Urban MObility) engine via the `traci` Python library. 
Live bounding boxes are assigned to lane regions (North, South, East, West), mathematically converted into vehicle queue density tensors, and fed into the DQN agent. The agent then dynamically pushes optimal phase timings back into the SUMO twin.

## 🚀 Usage

### Dataset & Pre-trained Weights

The custom dataset and pre-trained model weights used for this project are publicly available. Please download the weights and place them inside the `models/` directory before running the deployment pipeline.

*   **Dataset:** [Download from Google Drive](https://drive.google.com/file/d/14agFUtavCnNSWXXxJ13kIy3gMMHv5hMI/view?usp=drive_link)
*   **YOLOv11m Student Weights (`best.pt`):** [Download from Google Drive](https://drive.google.com/file/d/1aG0ZoSBTacy1j1o8SQj9orS6XnQpm1VS/view?usp=sharing)
*   **DQN Agent Weights (`dqn_traffic_model.pth`):** [Download from Google Drive](https://drive.google.com/file/d/1wbC4qWAUjKsg56m6SXlZX0g_7oDnnnoH/view?usp=sharing)
### 1. Installation

Clone this repository and install the dependencies:
```bash
git clone https://github.com/your-username/indian-traffic-ai.git
cd indian-traffic-ai
pip install -r requirements.txt
```

### 2. Running the Deployment Pipeline

To run the ultimate deployment logic combining SAHI vision processing with the SUMO RL agent:

```bash
python main_deployment.py
```

This will automatically:
1. Boot the SAHI YOLO instance.
2. Boot the headless SUMO environment via TraCI.
3. Stream the video feed, classify vehicles, apply dynamic confidence filters, and adjust traffic lights frame-by-frame.
