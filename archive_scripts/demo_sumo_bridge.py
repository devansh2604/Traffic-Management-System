import os
import sys
import json
import torch
import traci

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from core.dqn_model import DQN

manual_overrides = {
    # Drop your specific fix frames here if needed
}

# Pointing to the exact model file you are using based on your terminal logs
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "dqn_traffic_model.pth")
JSON_PATH = os.path.join(os.path.dirname(__file__), "detections_log.json")
SUMO_CFG_PATH = os.path.join(os.path.dirname(__file__), "sumo", "demo_sumo_config.sumocfg") 

ROUTES = {
    "1": "route_N", 
    "2": "route_E", 
    "3": "route_S", 
    "4": "route_W"
}

def load_dqn_model():
    print(f"Loading Production DQN Model from {MODEL_PATH}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DQN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()  # Force pure exploitation
    return model, device

def get_accurate_counts(frame_idx, raw_data):
    if frame_idx in manual_overrides:
        return manual_overrides[frame_idx]
    str_key = str(frame_idx)
    if str_key in raw_data:
        return raw_data[str_key]
    return {"1": 0, "2": 0, "3": 0, "4": 0}


def run_demo():
    model, device = load_dqn_model()
    
    with open(JSON_PATH, "r") as f:
        detections = json.load(f)
    max_frames = len(detections)

    # Start SUMO (Only Once!)
    print("Starting SUMO GUI...")
    traci.start(["sumo-gui", "-c", SUMO_CFG_PATH, "--start"])
    
    try:
        traci.route.add("route_N", ["n_in", "s_out"])
        traci.route.add("route_E", ["e_in", "w_out"])
        traci.route.add("route_S", ["s_in", "n_out"])
        traci.route.add("route_W", ["w_in", "e_out"])
    except traci.exceptions.TraCIException as e:
        print(f"Route warning (might already exist): {e}")

    # Traffic Light Tracking Variables
    tl_id = traci.trafficlight.getIDList()[0]
    try:
        num_phases = len(traci.trafficlight.getAllProgramLogics(tl_id)[0].phases)
    except:
        num_phases = 8
        
    current_phase = 0
    time_in_phase = 0
    step = 0
    vehicle_id_counter = 0

    # Spawning buffers to prevent TraCI collision errors
    spawn_queues = {"1": 0, "2": 0, "3": 0, "4": 0}

    print("Synchronizing SUMO simulation with DQN and Video Feed...\n")

    try:
        while step < max_frames:
            # --- VISION DATA INGESTION ---
            counts = get_accurate_counts(step, detections)
            
            for region in ["1", "2", "3", "4"]:
                spawn_queues[region] += int(counts[region])

            # Spawn vehicles slowly (1 per approach every 3 steps)
            if step % 3 == 0:
                for region, route in ROUTES.items():
                    if spawn_queues[region] > 0:
                        traci.vehicle.add(f"veh_{step}_{vehicle_id_counter}", route, typeID="4_wheeler")
                        spawn_queues[region] -= 1
                        vehicle_id_counter += 1

            # --- DQN STATE EXTRACTION (Correctly Scaled) ---
            incoming_edges = ["n_in", "e_in", "s_in", "w_in"]
            dqn_state = []
            q_lengths = []
            
            for edge in incoming_edges:
                try:
                    veh_count = traci.edge.getLastStepVehicleNumber(edge)
                    halting_count = traci.edge.getLastStepHaltingNumber(edge)
                    q_lengths.append(halting_count)
                    
                    lane_count = traci.edge.getLaneNumber(edge)
                    edge_len = traci.lane.getLength(f"{edge}_0")
                    max_capacity = (edge_len / 7.5) * lane_count
                    
                    density = min(1.0, veh_count / max_capacity) if max_capacity > 0 else 0.0
                    queue_ratio = (halting_count / veh_count) if veh_count > 0 else 0.0
                    
                    dqn_state.extend([density, queue_ratio])
                except:
                    dqn_state.extend([0.0, 0.0])
                    q_lengths.append(0)

            dqn_state.append(float(time_in_phase) / 60.0)

            # --- DQN DECISION ---
            state_tensor = torch.FloatTensor(dqn_state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = model(state_tensor).argmax().item()

            switch = False
            if action == 1 or time_in_phase >= 60:
                switch = True

            # --- APPLY TRAFFIC LIGHT PHASE ---
            if switch:
                yellow_phase = (current_phase + 1) % num_phases
                green_phase = (current_phase + 2) % num_phases
                
                traci.trafficlight.setPhase(tl_id, yellow_phase)
                for _ in range(4):
                    traci.simulationStep()
                    step += 1
                    
                traci.trafficlight.setPhase(tl_id, green_phase)
                current_phase = green_phase
                time_in_phase = 0
            else:
                traci.trafficlight.setPhase(tl_id, current_phase)
                time_in_phase += 1
                traci.simulationStep()
                step += 1

            # Print telemetry every 5 steps
            if step % 5 == 0:
                print(f"Step {step:04d} | Lane Queues: [N:{q_lengths[0]}, E:{q_lengths[1]}, S:{q_lengths[2]}, W:{q_lengths[3]}] | Selected Phase: {current_phase} | Wait: {time_in_phase}s")

    except traci.exceptions.FatalTraCIError:
        print("\nSUMO simulation ended or was interrupted.")
    finally:
        print("\nClosing SUMO connections...")
        try:
            traci.close()
        except:
            pass
        print("Wizard of Oz DQN Demonstration Complete.")

if __name__ == "__main__":
    run_demo()