#include "inference_engine.hpp"
#include <chrono>
#include <iostream>

InferenceEngine::InferenceEngine(const std::string& model_path, const std::string& device)
    : device_(device == "cuda" ? torch::kCUDA : torch::kCPU),
      latency_ms_(0.0)
{
    try {
        // Load model
        model_ = torch::jit::load(model_path);
        model_.to(device_);
        model_.eval();
        
        std::cout << "Model loaded successfully from " << model_path << std::endl;
        std::cout << "Running on device: " << device << std::endl;
    } catch (const c10::Error& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        throw;
    }
}

std::vector<float> InferenceEngine::infer(
    const std::vector<uint8_t>& camera_data,
    const std::vector<float>& lidar_data,
    const std::vector<float>& velocity,
    const std::vector<float>& acceleration
) {
    auto start = std::chrono::high_resolution_clock::now();
    
    // Prepare camera tensor [1, 3, H, W]
    auto camera_tensor = torch::from_blob(
        const_cast<uint8_t*>(camera_data.data()),
        {1, camera_height_, camera_width_, 3},
        torch::kUInt8
    ).to(device_);
    
    // Convert to float and normalize
    camera_tensor = camera_tensor.to(torch::kFloat32) / 255.0;
    camera_tensor = camera_tensor.permute({0, 3, 1, 2});  // [1, 3, H, W]
    
    // Prepare LiDAR tensor [1, N, 4]
    auto lidar_tensor = torch::from_blob(
        const_cast<float*>(lidar_data.data()),
        {1, num_lidar_points_, 4},
        torch::kFloat32
    ).to(device_);
    
    // Prepare velocity tensor [1, 3]
    auto velocity_tensor = torch::from_blob(
        const_cast<float*>(velocity.data()),
        {1, 3},
        torch::kFloat32
    ).to(device_);
    
    // Prepare acceleration tensor [1, 3]
    auto acceleration_tensor = torch::from_blob(
        const_cast<float*>(acceleration.data()),
        {1, 3},
        torch::kFloat32
    ).to(device_);
    
    // Run inference
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(camera_tensor);
    inputs.push_back(lidar_tensor);
    inputs.push_back(velocity_tensor);
    inputs.push_back(acceleration_tensor);
    
    torch::jit::IValue output;
    {
        torch::NoGradGuard no_grad;
        output = model_.forward(inputs);
    }
    
    // Extract action
    auto action_tensor = output.toTensor();
    action_tensor = action_tensor.to(torch::kCPU);
    
    std::vector<float> action(3);
    action[0] = action_tensor[0][0].item<float>();  // steering
    action[1] = action_tensor[0][1].item<float>();  // throttle
    action[2] = action_tensor[0][2].item<float>();  // brake
    
    // Compute latency
    auto end = std::chrono::high_resolution_clock::now();
    latency_ms_ = std::chrono::duration<double, std::milli>(end - start).count();
    
    return action;
}





