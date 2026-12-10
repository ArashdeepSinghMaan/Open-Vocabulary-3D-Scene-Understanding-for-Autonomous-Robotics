# Deployment

* CPU measurements of every fusion head (PyTorch FP32/BF16, ONNX Runtime FP32/INT8): `experiments/deployment/run_benchmark.py` -> `results/deployment/`.
* ONNX export of a trained head: `deployment/onnx/export_fusion.py`.
* TensorRT engine build recipe (not run here): `deployment/tensorrt/build_engines.sh`.
* Jetson AGX Orin notes and memory budget: `deployment/jetson/README.md`.
* ROS 2: `cd ros2_ws && colcon build && source install/setup.bash && export OVP_ROOT=$PWD/.. &&
  ros2 launch foundation_model_perception perception_mapping.launch.py` (Humble; untested in this environment).
