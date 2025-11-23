#pragma once

#include <torch/script.h>
#include <torch/torch.h>
#include <vector>
#include <string>
#include <memory>

class InferenceEngine {
public:
    /**
     * Constructor.
     * 
     * @param model_path Path to TorchScript model
     * @param device Device to run on ("cpu" or "cuda")
     */
    InferenceEngine(const std::string& model_path, const std::string& device = "cuda");
    
    /**
     * Run inference.
     * 
     * @param camera_data Camera image data [H, W, 3]
     * @param lidar_data LiDAR point cloud [N, 4]
     * @param velocity Velocity vector [3]
     * @param acceleration Acceleration vector [3]
     * @return Action [steering, throttle, brake]
     */
    std::vector<float> infer(
        const std::vector<uint8_t>& camera_data,
        const std::vector<float>& lidar_data,
        const std::vector<float>& velocity,
        const std::vector<float>& acceleration
    );
    
    /**
     * Get inference latency in milliseconds.
     */
    double getLatency() const { return latency_ms_; }

private:
    torch::jit::script::Module model_;
    torch::Device device_;
    double latency_ms_;
    
    // Image dimensions
    int camera_height_ = 600;
    int camera_width_ = 800;
    int num_lidar_points_ = 32768;
};






