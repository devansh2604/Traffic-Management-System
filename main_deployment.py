import os
import sys
import cv2
import torch
import torch.nn as nn
import numpy as np

# ==========================================
# TRT-Compatible CBAM Injection (Required for Unpickling)
# ==========================================
class CBAM(nn.Module):
    def __init__(self, c1, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, max(1, c1 // ratio), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, c1 // ratio), c1, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_attention(x)
        x = x * ca
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        mean_out = torch.mean(x, dim=1, keepdim=True)
        sa = torch.cat([max_out, mean_out], dim=1)
        sa = self.spatial_attention(sa)
        return x * sa

import ultralytics.nn.modules as modules
import ultralytics.nn.tasks as tasks
modules.CBAM = CBAM
tasks.CBAM = CBAM
# ==========================================

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from core.dqn_model import DQN

from pathlib import Path

# --- CONFIGURATION ---
MODELS_DIR = Path("models")
SUMO_DIR = Path("sumo")
INPUT_VIDEO = Path("videos/yolo input.mp4")
SUMO_BINARY = "sumo" # headless simulation
YELLOW_TIME = 4

LANE_REGIONS = {
    "north": (426, 0, 853, 240),
    "south": (426, 480, 853, 720),
    "east": (853, 240, 1280, 480),
    "west": (0, 240, 426, 480),
    "center": (426, 240, 853, 480)
}
# ---------------------

if 'SUMO_HOME' in os.environ:
    sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
import traci

def is_in_region(box, region):
    """Check if bbox center is within the defined region."""
    center_x = (box[0] + box[2]) / 2.0
    center_y = (box[1] + box[3]) / 2.0
    return (region[0] <= center_x <= region[2]) and (region[1] <= center_y <= region[3])

def load_dqn_model(model_path):
    print(f"[AI] Loading Production DQN Model from {model_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Expected state size is 9 (density and queue ratio for 4 edges + time in phase)
    input_size = 9
    model = DQN(input_size=input_size).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model, device

def main():
    print("="*60)
    print(" Indian Traffic AI: SAHI + SUMO Digital Twin Deployment")
    print("="*60)

    # 1. Initialize SAHI Model
    model_path = str(MODELS_DIR / "best.pt")
    if not os.path.exists(model_path):
        print(f"[ERROR] YOLO model not found at {model_path}. Please ensure best.pt is in models/.")
        return

    print("[Vision] Initializing SAHI with distilled YOLOv11m weights...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type='yolov8',
        model_path=model_path,
        confidence_threshold=0.20,
        device="cuda:0" if torch.cuda.is_available() else "cpu"
    )

    # 2. Initialize DQN Model
    dqn_model, device = load_dqn_model(str(MODELS_DIR / "dqn_traffic_model.pth"))

    # 3. Start SUMO
    sumo_cfg = str(SUMO_DIR / "demo_sumo_config.sumocfg")
    sumo_cmd = [
        SUMO_BINARY,
        "-c", sumo_cfg,
        "--no-step-log", "true",
        "--waiting-time-memory", "10000"
    ]
    
    print("[Simulation] Starting SUMO via TraCI...")
    try:
        traci.start(sumo_cmd)
        tl_id = traci.trafficlight.getIDList()[0]
        num_phases = 4
    except Exception as e:
        print(f"[ERROR] Failed to start SUMO: {e}")
        return

    # 4. Open Video Stream
    video_path = str(INPUT_VIDEO)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video {video_path}")
        traci.close()
        return

    print("[System] Entering Live Deployment Loop. Press Ctrl+C to stop.\n")
    
    step = 0
    time_in_phase = 0
    current_phase = 0
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[Video] Stream ended.")
                break
                
            # --- SAHI Sliced Inference ---
            result = get_sliced_prediction(
                frame,
                detection_model,
                slice_height=640,
                slice_width=640,
                overlap_height_ratio=0.2,
                overlap_width_ratio=0.2,
                verbose=0
            )
            
            # --- Dynamic Confidence Filtering & Binning ---
            counts = {"north": 0, "east": 0, "south": 0, "west": 0, "center": 0}
            
            for obj in result.object_prediction_list:
                cls_id = obj.category.id
                conf = obj.score.value
                
                # Class 2 = 4-wheeler/Heavy Vehicles (require conf >= 0.35)
                # Class 0, 1, 3 = 2-wheeler, 3-wheeler, unknown (require conf >= 0.20)
                if cls_id == 2 and conf < 0.35:
                    continue
                elif cls_id in [0, 1, 3] and conf < 0.20:
                    continue
                    
                bbox = [obj.bbox.minx, obj.bbox.miny, obj.bbox.maxx, obj.bbox.maxy]
                
                for region_name, coords in LANE_REGIONS.items():
                    if is_in_region(bbox, coords):
                        counts[region_name] += 1
                        break
            
            # --- Bridge to SUMO (9-Dimensional State) ---
            incoming_edges = ["n_in", "e_in", "s_in", "w_in"]
            idx_map = {"n_in": "north", "e_in": "east", "s_in": "south", "w_in": "west"}
            dqn_state = []
            
            for edge in incoming_edges:
                try:
                    # Incorporate live video counts as the 'halting' queue
                    video_count = counts[idx_map[edge]]
                    veh_count = traci.edge.getLastStepVehicleNumber(edge)
                    
                    # Ensure simulation vehicle pool matches visual pool conceptually
                    effective_veh_count = max(veh_count, video_count)
                    
                    lane_count = traci.edge.getLaneNumber(edge)
                    edge_len = traci.lane.getLength(f"{edge}_0")
                    max_capacity = (edge_len / 7.5) * lane_count
                    
                    density = min(1.0, effective_veh_count / max_capacity) if max_capacity > 0 else 0.0
                    queue_ratio = min(1.0, video_count / effective_veh_count) if effective_veh_count > 0 else 0.0
                    
                    dqn_state.extend([density, queue_ratio])
                except:
                    dqn_state.extend([0.0, 0.0])
                    
            dqn_state.append(float(time_in_phase) / 60.0)
            
            # --- DQN Agent Decision ---
            state_tensor = torch.FloatTensor(dqn_state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = dqn_model(state_tensor).argmax().item()
                
            # Action 0 = Keep Green, Action 1 = Switch Phase
            switch = (action == 1) or (time_in_phase >= 60)
            
            if switch:
                yellow_phase = (current_phase + 1) % num_phases
                green_phase = (current_phase + 2) % num_phases
                
                traci.trafficlight.setPhase(tl_id, yellow_phase)
                for _ in range(YELLOW_TIME): # Yellow duration
                    traci.simulationStep()
                    step += 1
                
                traci.trafficlight.setPhase(tl_id, green_phase)
                current_phase = green_phase
                time_in_phase = 0
            else:
                traci.trafficlight.setPhase(tl_id, current_phase)
                traci.simulationStep()
                time_in_phase += 1
                step += 1
                
            print(f"Step {step:04d} | Live Lane Counts: [N:{counts['north']}, E:{counts['east']}, S:{counts['south']}, W:{counts['west']}] | Action: {'SWITCH' if switch else 'KEEP'} (Phase {current_phase})")
            
    except KeyboardInterrupt:
        print("\n[System] Interrupted by user. Shutting down gracefully...")
    except Exception as e:
        print(f"\n[ERROR] Fatal error in deployment loop: {e}")
    finally:
        cap.release()
        try:
            traci.close()
        except:
            pass
        print("Deployment pipeline terminated successfully.")

if __name__ == "__main__":
    main()
