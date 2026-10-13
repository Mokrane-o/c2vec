**Project Summary**

- **Name:** CARLA Hardware-in-the-Loop (HIL) Autonomous Driving System
- **Top-level README:** [README.md](README.md)
- **Workspace root:** /home/ros2/carla_control_ws

**Chat History Source**:

- **Copilot debug log:** `/home/ros2/.config/Code/User/workspaceStorage/8390d326d5f6c8b0e760f2db7021595e/GitHub.copilot-chat/debug-logs/e23c1c29-2441-4909-88cd-f72bcf63324b`
  - `main.jsonl` content: contains a `session_start` event only (no full chat transcript available in this file)
  - `models.json` contains model metadata used by Copilot (list of available model capabilities/limits)

**High-Level Description**

- **Goal:** Provide a ROS 2 based HIL integration between CARLA simulator and edge hardware (K230 control board, Jetson Nano perception). Enables running real board inference in the simulation loop.
- **Architecture:** Server-client model where CARLA is the simulator server, the CARLA Ubuntu host runs ROS 2 bridge nodes, the K230 provides control inference (small core + big core), and Jetson Nano provides perception inference.

**Packages (repo/src)**

- **carla_msgs**: ROS 2 message definitions used across the stack.
- **carla_spawner**: Python node that spawns the ego vehicle and sensors. Main entry: [src/carla_spawner/carla_spawner/spawn_ego.py](src/carla_spawner/carla_spawner/spawn_ego.py)
- **carla_input_bridge**: Extracts controller features from CARLA and publishes the 11-float feature vector. Main entry: [src/carla_input_bridge/carla_input_bridge/controller_input_node.py](src/carla_input_bridge/carla_input_bridge/controller_input_node.py)
- **carla_perception**: Bridge that sends images/pointclouds to a remote perception server (Jetson) and publishes detections. Main entry: [src/carla_perception/carla_perception/perception_bridge_node.py](src/carla_perception/carla_perception/perception_bridge_node.py)
- **carla_sensor_fusion**: Perception fusion routines and nodes (setup present in src).
- **carla_controller**: C++ ROS 2 nodes that bridge to K230; builds `carla_controller_node`, `controller_bridge`, and `perception_bridge_k230_rvv`. See [src/carla_controller/CMakeLists.txt](src/carla_controller/CMakeLists.txt)
- **carla_benchmark**: Latency benchmarking utilities and nodes (setup present in src).

**Notable code & runtime behaviors**

- `carla_spawner` runs in synchronous CARLA mode by default and attaches camera + LiDAR sensors.
- `carla_input_bridge` computes path-tracking features, scales them using a joblib scaler, and publishes on `/carla_controller/input` (Float32MultiArray).
- `carla_controller` implements host-side TCP forward to K230 small core (default port `5005`) and embeds SAC/PID C sources for local builds (see `SAC_MODEL_DIR` in CMakeLists).
- `carla_perception` encodes images as JPEG base64, optionally packages pointcloud slices, sends over TCP to remote perception server, and publishes detections to `/carla_perception/detections` as JSON strings.
- Benchmarking tools measure round-trip latency and decompose `jetson_compute_ms`, `jetson_transport_ms`, and `k230_round_trip` components (see README examples and `carla_benchmark` nodes).

**Build & Run (from README)**

- Build command (colcon):

```bash
cd /home/ros2/carla_control_ws
colcon build --packages-up-to carla_spawner carla_perception carla_input_bridge carla_controller carla_benchmark
source install/setup.bash
```

- Example run order for HIL:
  - Start CARLA (CarlaUE4)
  - `ros2 run carla_spawner spawn_ego`
  - `ros2 run carla_input_bridge controller_input_node`
  - `ros2 run carla_perception perception_bridge_node --ros-args -p remote_host:=10.0.0.2 -p remote_port:=65433`
  - `ros2 run carla_controller carla_controller_node --ros-args -p k230_host:=141.83.204.50 -p k230_port:=5005`

**Key configuration & paths**

- Default K230 IP: 141.83.204.50 (configurable)
- Default Jetson perception port: 65433 (configurable)
- Scaler path used by `carla_input_bridge`: `/home/ros2/riscv_perception_carla/riscar_perception/src/resources/scalers/all_towns_scalar.pkl` (fallbacks and warnings handled in code)
- SAC model C sources referenced by `carla_controller` via `SAC_MODEL_DIR` CMake cache variable

**Important files to inspect**

- [README.md](README.md)
- [src/carla_spawner/carla_spawner/spawn_ego.py](src/carla_spawner/carla_spawner/spawn_ego.py)
- [src/carla_input_bridge/carla_input_bridge/controller_input_node.py](src/carla_input_bridge/carla_input_bridge/controller_input_node.py)
- [src/carla_perception/carla_perception/perception_bridge_node.py](src/carla_perception/carla_perception/perception_bridge_node.py)
- [src/carla_controller/CMakeLists.txt](src/carla_controller/CMakeLists.txt)

**Repository notes & findings from scan**

- The Copilot debug `main.jsonl` present in the local VS Code workspace storage only has a `session_start` record; a full chat transcript JSON was not found in that location.
- `models.json` in the same debug folder documents available model capabilities and limits (not project-specific but useful metadata about the environment where the request originated).
- The README is comprehensive and contains instructions, latency analysis, and plots in `results/` referenced by path.

**Next suggestions**

- If you want a deeper machine-readable extraction (e.g., an inventory CSV of all Python/C++ nodes and their topics/params), I can parse each package and produce structured output.
- If you can point to the exact JSON export of the chat transcript (if different from the Copilot debug logs), I will parse it and append a detailed chronological chat summary into this file.

---

Generated by repository scan on 2026-05-18.
