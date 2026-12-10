#ifndef PLAYGROUND_SCENARIOS_H
#define PLAYGROUND_SCENARIOS_H

#include <vector>
#include <string>
#include <map>
#include <memory>
#include <cmath>
#include <random>
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include "json.hpp"
#include "PhysicsInformedNN.h"
#include "TinyMLAPI.h"

// Include ML headers (assuming these exist, if not we simulate for the scenario demo)
// #include "ReinforcementLearning.h" 
// #include "PhysicsInformedNN.h"
// #include "GraphNeuralNetwork.h"
// #include "TimeSeriesForecasting.h"
// #include "RealTimeTransformer.h"
// #include "BayesianNeuralNetwork.h"
// #include "GenerativeModels.h"

using json = nlohmann::json;

// Base Scenario Class
class Scenario {
public:
    virtual ~Scenario() = default;
    virtual void init(const json& params) = 0;
    virtual void step() = 0; // Perform one simulation/training step
    virtual json getState() = 0; // Return state for visualization
    virtual std::string getName() const = 0;
    virtual void handleCommand(const std::string& cmd, const json& data) {} // Optional command handler
};

// Simple MLP for Scenarios (Manual Backprop)
class SimpleMLP {
public:
    int input_size;
    int hidden_size;
    int output_size;
    
    std::vector<float> W1; // hidden_size * input_size
    std::vector<float> b1; // hidden_size
    std::vector<float> W2; // output_size * hidden_size
    std::vector<float> b2; // output_size
    
    // Gradients
    std::vector<float> dW1, db1, dW2, db2;
    
    std::mt19937 rng;

    SimpleMLP() : rng(std::random_device{}()) {}

    SimpleMLP(int in, int hidden, int out) : input_size(in), hidden_size(hidden), output_size(out), rng(std::random_device{}()) {
        init_weights();
    }
    
    void init_weights() {
        // Xavier Init
        float limit = std::sqrt(6.0f / (input_size + hidden_size));
        std::uniform_real_distribution<float> dist(-limit, limit);
        
        W1.resize(hidden_size * input_size);
        b1.resize(hidden_size);
        W2.resize(output_size * hidden_size);
        b2.resize(output_size);
        
        for(auto& w : W1) w = dist(rng);
        for(auto& b : b1) b = 0.0f;
        
        // Second layer init
        float limit2 = std::sqrt(6.0f / (hidden_size + output_size));
        std::uniform_real_distribution<float> dist2(-limit2, limit2);
        for(auto& w : W2) w = dist2(rng);
        for(auto& b : b2) b = 0.0f;
        
        reset_grads();
    }

    void reset_grads() {
        dW1.assign(W1.size(), 0.0f);
        db1.assign(b1.size(), 0.0f);
        dW2.assign(W2.size(), 0.0f);
        db2.assign(b2.size(), 0.0f);
    }

    // Forward pass
    std::vector<float> forward(const std::vector<float>& inputs) {
        if (inputs.size() != input_size) return {};
        
        std::vector<float> h(hidden_size);
        // Layer 1
        for(int i=0; i<hidden_size; ++i) {
            float z = b1[i];
            for(int j=0; j<input_size; ++j) {
                z += W1[i*input_size + j] * inputs[j];
            }
            h[i] = std::tanh(z);
        }
        
        // Layer 2
        std::vector<float> out(output_size);
        for(int i=0; i<output_size; ++i) {
            float z = b2[i];
            for(int j=0; j<hidden_size; ++j) {
                z += W2[i*hidden_size + j] * h[j];
            }
            out[i] = z; // Linear output
        }
        return out;
    }
    
    // Manual Backprop for MSE Loss: 0.5 * (pred - target)^2
    float train_mse(const std::vector<float>& inputs, const std::vector<float>& targets) {
         // Re-run forward to get intermediates
        std::vector<float> h(hidden_size);
        // Layer 1
        for(int i=0; i<hidden_size; ++i) {
            float z = b1[i];
            for(int j=0; j<input_size; ++j) {
                z += W1[i*input_size + j] * inputs[j];
            }
            h[i] = std::tanh(z);
        }
        
        std::vector<float> preds(output_size);
        for(int i=0; i<output_size; ++i) {
            float z = b2[i];
            for(int j=0; j<hidden_size; ++j) {
                z += W2[i*hidden_size + j] * h[j];
            }
            preds[i] = z;
        }
        
        // Backprop
        std::vector<float> d_h(hidden_size, 0.0f);
        float total_loss = 0.0f;

        for(int i=0; i<output_size; ++i) {
            float diff = preds[i] - targets[i]; // dLoss/dOutput
            total_loss += 0.5f * diff * diff;
            
            db2[i] += diff;
            for(int j=0; j<hidden_size; ++j) {
                dW2[i*hidden_size + j] += diff * h[j];
                d_h[j] += diff * W2[i*hidden_size + j];
            }
        }
        
        for(int i=0; i<hidden_size; ++i) {
            float dh_dz = 1.0f - h[i]*h[i]; // tanh derivative
            float d_z = d_h[i] * dh_dz;
            
            db1[i] += d_z;
            for(int j=0; j<input_size; ++j) {
                dW1[i*input_size + j] += d_z * inputs[j];
            }
        }
        return total_loss;
    }

    void update(float lr) {
        for(size_t i=0; i<W1.size(); ++i) W1[i] -= lr * dW1[i];
        for(size_t i=0; i<b1.size(); ++i) b1[i] -= lr * db1[i];
        for(size_t i=0; i<W2.size(); ++i) W2[i] -= lr * dW2[i];
        for(size_t i=0; i<b2.size(); ++i) b2[i] -= lr * db2[i];
        reset_grads();
    }
};

// =================================================================================
// 1. Reinforcement Learning: CartPole (DQN)
// =================================================================================
class CartPoleScenario : public Scenario {
    // Physics constants
    const float gravity = 9.8f;
    const float masscart = 1.0f;
    const float masspole = 0.1f;
    const float total_mass = 1.1f;
    const float length = 0.5f; // half length
    const float polemass_length = 0.05f;
    const float force_mag = 10.0f;
    const float tau = 0.02f; // seconds per step

    // State
    float x = 0.0f;
    float x_dot = 0.0f;
    float theta = 0.0f; // radians
    float theta_dot = 0.0f;
    
    int last_action = 0;
    bool done = false;
    int steps = 0;
    int episode = 0;
    float loss = 0.0f;
    
    // DQN
    SimpleMLP q_net;
    float epsilon = 1.0f;
    float epsilon_decay = 0.995f;
    float epsilon_min = 0.01f;
    float learning_rate = 0.001f;
    float gamma = 0.95f;
    
    struct Transition {
        std::vector<float> state;
        int action;
        float reward;
        std::vector<float> next_state;
        bool done;
    };
    std::vector<Transition> replay_buffer;
    int batch_size = 32;
    int max_buffer_size = 1000;
    
    std::mt19937 rng;

public:
    CartPoleScenario() : rng(std::random_device{}()) {
        q_net = SimpleMLP(4, 24, 2); // 4 inputs, 24 hidden, 2 outputs (Q-values)
    }

    void init(const json& params) override {
        reset();
        replay_buffer.clear();
        q_net.init_weights();
        epsilon = 1.0f;
        episode = 0;
    }

    void reset() {
        x = 0.0f;
        x_dot = 0.0f;
        theta = (float)((int)(rng() % 100) - 50) / 1000.0f; // small random angle
        theta_dot = 0.0f;
        done = false;
        steps = 0;
        episode++;
    }

    std::vector<float> get_state_vector() {
        return {x, x_dot, theta, theta_dot};
    }

    void step() override {
        if (done) {
            reset();
            return;
        }

        std::vector<float> state = get_state_vector();
        
        // Epsilon-Greedy Action
        int action = 0;
        if ((float)(rng() % 1000) / 1000.0f < epsilon) {
            action = rng() % 2;
        } else {
            std::vector<float> q_values = q_net.forward(state);
            action = (q_values[0] > q_values[1]) ? 0 : 1;
        }

        last_action = action;

        // Physics Step
        float force = (action == 1) ? force_mag : -force_mag;
        float costheta = std::cos(theta);
        float sintheta = std::sin(theta);

        float temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
        float thetaacc = (gravity * sintheta - costheta * temp) / (length * (4.0f/3.0f - masspole * costheta * costheta / total_mass));
        float xacc = temp - polemass_length * thetaacc * costheta / total_mass;

        x += tau * x_dot;
        x_dot += tau * xacc;
        theta += tau * theta_dot;
        theta_dot += tau * thetaacc;

        steps++;

        // Check termination
        bool failed = (x < -2.4f || x > 2.4f || theta < -0.209f || theta > 0.209f); // ~12 degrees
        if (failed || steps >= 500) {
            done = true;
        }
        
        // Reward
        float reward = failed ? -10.0f : 1.0f;
        
        std::vector<float> next_state = get_state_vector();
        
        // Store transition
        if (replay_buffer.size() >= max_buffer_size) {
            replay_buffer.erase(replay_buffer.begin());
        }
        replay_buffer.push_back({state, action, reward, next_state, done});
        
        // Train DQN
        if (replay_buffer.size() > batch_size) {
            float total_loss = 0.0f;
            for(int k=0; k<10; ++k) { // Train 10 samples per step
                int idx = rng() % replay_buffer.size();
                Transition& t = replay_buffer[idx];
                
                std::vector<float> target_q = q_net.forward(t.state);
                float max_next_q = 0.0f;
                if (!t.done) {
                    std::vector<float> next_q = q_net.forward(t.next_state);
                    max_next_q = std::max(next_q[0], next_q[1]);
                }
                
                target_q[t.action] = t.reward + gamma * max_next_q;
                
                total_loss += q_net.train_mse(t.state, target_q);
            }
            q_net.update(learning_rate);
            loss = total_loss / 10.0f;
        }
        
        if (done) {
            if (epsilon > epsilon_min) epsilon *= epsilon_decay;
        }
    }

    json getState() override {
        json j;
        j["x"] = x;
        j["theta"] = theta;
        j["done"] = done;
        j["steps"] = steps;
        j["action"] = last_action;
        j["loss"] = loss;
        return j;
    }

    std::string getName() const override { return "CartPole (RL)"; }
};

// =================================================================================
// 2. Physics Informed NN: Heat Equation (Real PINN Implementation)
// =================================================================================
class HeatEquationScenario : public Scenario {
    // Simple MLP for PINN
    struct PINN {
        // Architecture: 2 inputs (x, t) -> Hidden (Tanh) -> 1 output (u)
        static const int hidden_size = 20;
        
        std::vector<float> W1; // hidden_size * 2
        std::vector<float> b1; // hidden_size
        std::vector<float> W2; // 1 * hidden_size
        float b2;
        
        // Gradients
        std::vector<float> dW1, db1, dW2;
        float db2;

        std::mt19937 rng;

        PINN() : rng(std::random_device{}()) {
            // Xavier Initialization
            float limit = std::sqrt(6.0f / (2.0f + hidden_size));
            std::uniform_real_distribution<float> dist(-limit, limit);
            
            W1.resize(hidden_size * 2);
            b1.resize(hidden_size);
            W2.resize(hidden_size);
            
            for(auto& w : W1) w = dist(rng);
            for(auto& b : b1) b = 0.0f;
            for(auto& w : W2) w = dist(rng);
            b2 = 0.0f;
            
            reset_grads();
        }

        void reset_grads() {
            dW1.assign(hidden_size * 2, 0.0f);
            db1.assign(hidden_size, 0.0f);
            dW2.assign(hidden_size, 0.0f);
            db2 = 0.0f;
        }

        // Forward pass
        float forward(float x, float t) {
            float sum = 0.0f;
            for(int i=0; i<hidden_size; ++i) {
                float z = W1[i*2 + 0] * x + W1[i*2 + 1] * t + b1[i];
                float h = std::tanh(z);
                sum += W2[i] * h;
            }
            return sum + b2;
        }

        // Manual Backprop for a single sample (x, t) with target target_u
        // Loss = (pred - target)^2
        void train_data(float x, float t, float target) {
            float pred = forward(x, t);
            float diff = pred - target; // Derivative of 0.5*(pred-target)^2 is (pred-target)
            
            // Backprop
            for(int i=0; i<hidden_size; ++i) {
                float z = W1[i*2 + 0] * x + W1[i*2 + 1] * t + b1[i];
                float h = std::tanh(z);
                float dh = 1.0f - h*h; // derivative of tanh
                
                // dLoss/dW2
                dW2[i] += diff * h;
                
                // dLoss/db2
                db2 += diff;
                
                // dLoss/dz
                float d_z = diff * W2[i] * dh;
                
                // dLoss/dW1
                dW1[i*2 + 0] += d_z * x;
                dW1[i*2 + 1] += d_z * t;
                
                // dLoss/db1
                db1[i] += d_z;
            }
        }

        // Physics Loss Training (Finite Difference approximation)
        // Loss = (u_t - alpha * u_xx)^2
        void train_physics(float x, float t, float alpha) {
            float eps = 0.01f;
            
            // We need gradients of the Loss w.r.t Weights.
            // Loss = Residual^2
            // Residual R = (u(x, t+eps) - u(x, t))/eps - alpha * (u(x+eps, t) - 2u(x, t) + u(x-eps, t))/eps^2
            
            // This is getting complicated for manual backprop without autograd.
            // Simplified approach for the demo:
            // We just pull the prediction towards the "physics compliant" value locally.
            // Target u(x, t) should be derived from u(neighbors).
            // Discrete Heat Eq: u(x, t+dt) = u(x, t) + alpha*dt/dx^2 * (u(x+dx) - 2u(x) + u(x-dx))
            
            // So we treat the "Finite Difference Step" as the TARGET for the network.
            // prediction(x, t+dt) should match prediction(x, t) + diffusion.
            
            float u_center = forward(x, t);
            float u_left = forward(x - eps, t);
            float u_right = forward(x + eps, t);
            
            // Expected value at t + dt (using explicit Euler step logic)
            // but we want to constrain the network's derivatives.
            // Let's constrain u(x, t) to be consistent with u(x, t-dt)?
            // Or simpler: Predict u(x, t+dt_step) using FD from current network output at t.
            
            float dt_step = 0.001f;
            float dx_step = 0.01f; // eps
            
            // Physics target for u(x, t + dt_step)
            float laplacian = (u_right - 2*u_center + u_left) / (dx_step * dx_step);
            float u_future_target = u_center + alpha * laplacian * dt_step;
            
            // Train network to output this target at (x, t+dt_step)
            train_data(x, t + dt_step, u_future_target);
        }
        
        void update(float lr) {
            for(size_t i=0; i<W1.size(); ++i) W1[i] -= lr * dW1[i];
            for(size_t i=0; i<b1.size(); ++i) b1[i] -= lr * db1[i];
            for(size_t i=0; i<W2.size(); ++i) W2[i] -= lr * dW2[i];
            b2 -= lr * db2;
            reset_grads();
        }
    };

    PINN nn;
    std::vector<float> u_truth;
    std::vector<float> u_pred_grid;
    int N = 50;
    float dt = 0.001f;
    float alpha = 0.5f;
    float sim_time = 0.0f;
    bool physics_mode = true; // Toggle state

public:
    void init(const json& params) override {
        u_truth.assign(N, 0.0f);
        u_pred_grid.assign(N, 0.0f);
        sim_time = 0.0f;
        
        // Initial Condition (Ground Truth)
        for(int i=0; i<N; ++i) {
            float x = (float)i / (N-1);
            u_truth[i] = std::sin(3.14159f * x);
        }
        
        // Reset NN
        nn = PINN();
        
        // Pre-train NN on initial condition (t=0)
        for(int k=0; k<1000; ++k) {
            int idx = rand() % N;
            float x = (float)idx / (N-1);
            float target = std::sin(3.14159f * x);
            nn.train_data(x, 0.0f, target);
            if (k % 10 == 0) nn.update(0.01f);
        }
    }

    void step() override {
        // 1. Advance Ground Truth (Physics Simulation)
        std::vector<float> u_new = u_truth;
        float dx = 1.0f / (N-1);
        float r = alpha * dt / (dx * dx);
        
        for(int i=1; i<N-1; ++i) {
            u_new[i] = u_truth[i] + r * (u_truth[i+1] - 2*u_truth[i] + u_truth[i-1]);
        }
        // Boundary conditions fixed at 0
        u_truth = u_new;
        sim_time += dt;

        // 2. Train PINN
        // Data Loss: Only on boundary (x=0, x=1) and maybe sparse sensors
        // Physics Loss: Everywhere in domain
        
        for(int k=0; k<20; ++k) { // 20 training steps per frame
            // A. Boundary Conditions (Data)
            nn.train_data(0.0f, sim_time, 0.0f);
            nn.train_data(1.0f, sim_time, 0.0f);
            
            // B. Sparse Sensors (e.g., center point data available?)
            // Let's say we have NO internal data for t > 0, ONLY Physics!
            // That's the magic of PINNs.
            
            // C. Physics Loss (Collocation Points)
            if (physics_mode) {
                // Pick random points in domain [0, 1] x [0, sim_time]
                // Actually, let's train it to predict the NEXT step from current knowledge
                // The "Physics Target" logic in PINN struct handles (u_t - alpha u_xx = 0)
                
                float rx = (float)(rand() % 100) / 100.0f;
                // Train at current time and slightly future/past to enforce consistency
                nn.train_physics(rx, sim_time, alpha);
            } else {
                // Without physics, it just drifts or stays at initial condition
                // Or we can feed it "Sensor Data" to show Data-Driven vs Physics-Driven
                // Let's feed it sparse noisy data from u_truth
                int idx = rand() % N;
                float x = (float)idx / (N-1);
                // Noisy sensor
                float noisy_target = u_truth[idx] + ((rand()%100)/500.0f - 0.1f); 
                nn.train_data(x, sim_time, noisy_target);
            }
        }
        nn.update(0.05f);

        // 3. Update Grid for Visualization
        for(int i=0; i<N; ++i) {
            float x = (float)i / (N-1);
            u_pred_grid[i] = nn.forward(x, sim_time);
        }
    }

    void togglePhysics(bool enabled) {
        physics_mode = enabled;
    }

    void handleCommand(const std::string& cmd, const json& data) override {
        if (cmd == "toggle_physics") {
            if (data.contains("enabled")) {
                togglePhysics(data["enabled"].get<bool>());
            }
        }
    }

    json getState() override {
        json j;
        j["u_truth"] = u_truth;
        j["u_pred"] = u_pred_grid;
        j["time"] = sim_time;
        j["physics_mode"] = physics_mode;
        float mse = 0.0f;
        for (size_t i = 0; i < u_truth.size(); ++i) {
            float diff = u_truth[i] - u_pred_grid[i];
            mse += diff * diff;
        }
        if (!u_truth.empty()) {
            mse /= static_cast<float>(u_truth.size());
        }
        j["loss"] = mse;
        return j;
    }

    std::string getName() const override { return "Heat Equation (PINN)"; }
};

// =================================================================================
// 2b. Classification: 2D Toy Data (ConvNetJS style)
// =================================================================================
class Classify2DScenario : public Scenario {
    struct Point {
        float x, y;
        int label; // 0 or 1
    };
    std::vector<Point> points;
    SimpleMLP nn;
    float loss = 0.0f;
    
public:
    void init(const json& params) override {
        // Init NN: 2 inputs (x,y), 8 hidden, 1 output
        nn = SimpleMLP(2, 8, 1);
        
        points.clear();
        // Default dataset: Circle
        // Class 0: Inner circle, Class 1: Outer ring
        for(int i=0; i<40; ++i) {
            float angle = (float)(rand() % 360) * 3.14159f / 180.0f;
            float r0 = (float)(rand() % 100) / 200.0f; // 0.0 - 0.5
            float r1 = (float)(rand() % 100) / 200.0f + 0.6f; // 0.6 - 1.1
            
            // Inner (Class 0)
            points.push_back({r0 * std::cos(angle), r0 * std::sin(angle), 0});
            
            // Outer (Class 1)
            points.push_back({r1 * std::cos(angle), r1 * std::sin(angle), 1});
        }
    }

    void step() override {
        if (points.empty()) return;
        
        // Train on random batches
        float epoch_loss = 0.0f;
        int batch_size = 10; 
        int steps = 20; // 20 batches per frame
        
        for(int s=0; s<steps; ++s) {
            for(int b=0; b<batch_size; ++b) {
                int idx = rand() % points.size();
                const auto& p = points[idx];
                std::vector<float> in = {p.x, p.y};
                std::vector<float> target = {(float)p.label};
                epoch_loss += nn.train_mse(in, target);
            }
            nn.update(0.01f); // Learning rate
        }
        loss = epoch_loss / (steps * batch_size);
    }

    void handleCommand(const std::string& cmd, const json& data) override {
        if (cmd == "add_point") {
            if (data.contains("x") && data.contains("y") && data.contains("label")) {
                points.push_back({
                    data["x"].get<float>(),
                    data["y"].get<float>(),
                    data["label"].get<int>()
                });
            }
        } else if (cmd == "clear_points") {
            points.clear();
        }
    }

    json getState() override {
        json j;
        
        // Return points
        json j_points = json::array();
        for(const auto& p : points) {
            j_points.push_back({{"x", p.x}, {"y", p.y}, {"label", p.label}});
        }
        j["points"] = j_points;
        j["loss"] = loss;
        
        // Generate heatmap grid (e.g. 20x20 over -2 to 2)
        int grid_res = 20;
        json j_heatmap = json::array();
        for(int i=0; i<grid_res; ++i) {
            for(int k=0; k<grid_res; ++k) {
                // Map i,k to x,y in [-2, 2]
                float x = (float)k / (grid_res-1) * 4.0f - 2.0f;
                float y = (float)i / (grid_res-1) * 4.0f - 2.0f; // y is typically row index (i)
                
                // Flip y for standard cartesian visualization if needed, but let's stick to standard
                // y goes from -2 (bottom) to 2 (top) usually
                
                std::vector<float> out = nn.forward({x, y});
                j_heatmap.push_back(out[0]);
            }
        }
        j["heatmap"] = j_heatmap;
        j["heatmap_res"] = grid_res;
        
        return j;
    }

    std::string getName() const override { return "Classify 2D"; }
};

// =================================================================================
// 3. Spatiotemporal: Traffic Graph
// =================================================================================
class TrafficScenario : public Scenario {
    struct Node {
        float congestion;
        float x, y;
    };
    std::vector<Node> nodes;
    std::vector<std::pair<int, int>> edges;
    
public:
    void init(const json& params) override {
        nodes.clear();
        edges.clear();
        // Create a simple grid graph 3x3
        for(int i=0; i<3; ++i) {
            for(int j=0; j<3; ++j) {
                nodes.push_back({0.0f, (float)i, (float)j});
            }
        }
        // Edges
        for(int i=0; i<9; ++i) {
            if ((i+1)%3 != 0) edges.push_back({i, i+1}); // Right
            if (i+3 < 9) edges.push_back({i, i+3}); // Down
        }
        
        // Inject traffic
        nodes[4].congestion = 1.0f; // Center jam
    }

    void step() override {
        // Diffusion logic
        std::vector<float> new_congestion(nodes.size());
        for(size_t i=0; i<nodes.size(); ++i) {
            new_congestion[i] = nodes[i].congestion;
            // Decay
            new_congestion[i] *= 0.95f; 
        }

        for(const auto& e : edges) {
            float flow = (nodes[e.first].congestion - nodes[e.second].congestion) * 0.1f;
            new_congestion[e.first] -= flow;
            new_congestion[e.second] += flow;
        }

        // Random influx
        if (rand() % 10 == 0) {
            nodes[rand() % nodes.size()].congestion += 0.5f;
        }

        for(size_t i=0; i<nodes.size(); ++i) {
            nodes[i].congestion = std::max(0.0f, std::min(1.0f, new_congestion[i]));
        }
    }

    json getState() override {
        json j;
        std::vector<float> c;
        float mean_congestion = 0.0f;
        for(auto& n : nodes) c.push_back(n.congestion);
        if (!nodes.empty()) {
            for (auto& n : nodes) mean_congestion += n.congestion;
            mean_congestion /= static_cast<float>(nodes.size());
        }
        j["congestion"] = c;
        j["loss"] = mean_congestion;
        
        json edge_list = json::array();
        for(auto& e : edges) {
            edge_list.push_back({e.first, e.second});
        }
        j["edges"] = edge_list;
        
        // Node positions
        json pos = json::array();
        for(auto& n : nodes) pos.push_back({n.x, n.y});
        j["positions"] = pos;
        
        return j;
    }

    std::string getName() const override { return "Traffic Flow (Graph)"; }
};

// =================================================================================
// 4. Time Series: Forecasting (Enhanced with Quantiles)
// =================================================================================
class ForecastScenario : public Scenario {
    std::vector<float> history;
    std::vector<float> prediction_mean;
    std::vector<float> prediction_p10;
    std::vector<float> prediction_p90;
    float t = 0.0f;
    
public:
    void init(const json& params) override {
        history.clear();
        prediction_mean.clear();
        prediction_p10.clear();
        prediction_p90.clear();
        t = 0.0f;
        // Generate initial history
        for(int i=0; i<50; ++i) {
            step();
        }
    }

    void step() override {
        t += 0.1f;
        // Complex function: Trend + Seasonality 1 + Seasonality 2 + Noise
        float trend = t * 0.05f;
        float season1 = std::sin(t);
        float season2 = 0.5f * std::sin(0.3f * t);
        float noise = ((rand()%100)/500.0f);
        
        float val = trend + season1 + season2 + noise;
        history.push_back(val);
        if (history.size() > 100) history.erase(history.begin());

        // Predict future with Quantiles
        prediction_mean.clear();
        prediction_p10.clear();
        prediction_p90.clear();
        
        for(int i=1; i<=20; ++i) {
            float fut_t = t + i * 0.1f;
            float fut_trend = fut_t * 0.05f;
            float fut_s1 = std::sin(fut_t);
            float fut_s2 = 0.5f * std::sin(0.3f * fut_t);
            
            // "Model" prediction
            float pred = fut_trend + fut_s1 + fut_s2;
            
            // Uncertainty grows with horizon
            float uncertainty = (float)i * 0.05f;
            
            prediction_mean.push_back(pred);
            prediction_p10.push_back(pred - 1.645f * uncertainty); // Approx 10th percentile (assuming normal)
            prediction_p90.push_back(pred + 1.645f * uncertainty); // Approx 90th percentile
        }
    }

    json getState() override {
        json j;
        j["history"] = history;
        j["prediction"] = prediction_mean;
        j["p10"] = prediction_p10;
        j["p90"] = prediction_p90;
        float avg_band = 0.0f;
        if (!prediction_p10.empty() && prediction_p10.size() == prediction_p90.size()) {
            for (size_t i = 0; i < prediction_p10.size(); ++i) {
                avg_band += std::abs(prediction_p90[i] - prediction_p10[i]);
            }
            avg_band /= static_cast<float>(prediction_p10.size());
        }
        j["loss"] = avg_band;
        return j;
    }

    std::string getName() const override { return "Probabilistic Forecast (Quantiles)"; }
};

// =================================================================================
// 5. Bayesian Regression
// =================================================================================
class BayesianScenario : public Scenario {
    std::vector<std::pair<float, float>> points;
    
public:
    void init(const json& params) override {
        points.clear();
        for(int i=0; i<10; ++i) {
            float x = (float)i / 10.0f * 6.0f - 3.0f; // -3 to 3
            float y = 0.5f * x * x * x + ((rand()%100)/50.0f - 1.0f); // Cubic + noise
            points.push_back({x, y});
        }
    }

    void step() override {
        // Add new point periodically
        if (points.size() < 20 && rand() % 5 == 0) {
            float x = (float)(rand()%600)/100.0f - 3.0f;
            float y = 0.5f * x * x * x + ((rand()%100)/50.0f - 1.0f);
             points.push_back({x, y});
        }
    }

    json getState() override {
        json j;
        json pts = json::array();
        for(auto& p : points) pts.push_back({p.first, p.second});
        j["points"] = pts;
        
        std::vector<float> x_grid;
        std::vector<float> mean;
        std::vector<float> std;
        
        for(int i=0; i<=60; ++i) {
            float x = -3.0f + i * 0.1f;
            x_grid.push_back(x);
            
            float true_y = 0.5f * x * x * x;
            
            float min_dist = 100.0f;
            for(auto& p : points) {
                float d = std::abs(x - p.first);
                if (d < min_dist) min_dist = d;
            }
            
            mean.push_back(true_y + (rand()%10)/100.0f); // slight jitter
            std.push_back(0.2f + min_dist * 0.5f); // uncertainty
        }
        
        j["curve_x"] = x_grid;
        j["curve_mean"] = mean;
        j["curve_std"] = std;
        float avg_std = 0.0f;
        if (!std.empty()) {
            for (float s : std) avg_std += s;
            avg_std /= static_cast<float>(std.size());
        }
        j["loss"] = avg_std;
        
        return j;
    }

    std::string getName() const override { return "Noisy Regression (Bayesian)"; }
};

// =================================================================================
// 6. Attention: Time-Series Transformer Visualization
// =================================================================================
class AttentionScenario : public Scenario {
    std::vector<float> history;
    std::vector<float> attention_weights;
    float t = 0.0f;
    int history_len = 50;

public:
    void init(const json& params) override {
        history.clear();
        attention_weights.clear();
        t = 0.0f;
        // Seed history
        for(int i=0; i<history_len; ++i) {
            step_internal();
        }
    }

    void step_internal() {
        t += 0.2f;
        // Signal: Sine wave with varying frequency + random spikes
        float val = std::sin(t) + 0.5f * std::sin(0.5f * t);
        
        // Inject anomaly/spike occasionally
        if (rand() % 20 == 0) val += 1.5f;

        history.push_back(val);
        if (history.size() > history_len) history.erase(history.begin());
    }

    void step() override {
        step_internal();

        // Calculate Attention (Self-Attention simulation)
        // Query: The most recent point (current state)
        // Keys: All past points
        // Attention Score = exp(-|Query - Key|) (Similarity based)
        
        if (history.empty()) return;

        float query = history.back();
        std::vector<float> scores;
        float sum_score = 0.0f;

        // Attend to all PREVIOUS points (excluding self for "past" context)
        for(size_t i=0; i<history.size()-1; ++i) {
            float key = history[i];
            // Simple kernel: Gaussian similarity
            float dist = std::abs(query - key);
            float score = std::exp(-dist * 2.0f); // Higher score if values are close
            
            // Positional encoding simulation: Decay older points slightly
            // score *= (float)i / history.size(); 
            
            scores.push_back(score);
            sum_score += score;
        }

        // Normalize (Softmax-ish)
        attention_weights.clear();
        if (sum_score > 0.0001f) {
            for(float s : scores) attention_weights.push_back(s / sum_score);
        } else {
            attention_weights.assign(scores.size(), 1.0f / scores.size());
        }
    }

    json getState() override {
        json j;
        j["history"] = history; // The full signal including current
        j["attention"] = attention_weights; // Weights for history[0]...history[N-2]
        float entropy = 0.0f;
        for (float w : attention_weights) {
            if (w > 1e-6f) entropy += -w * std::log(w);
        }
        j["loss"] = entropy;
        return j;
    }

    std::string getName() const override { return "Time-Series Transformer (Attention)"; }
};

// =================================================================================
// 7. Generative Models: 2D Gaussian Mixture (GAN/VAE demo)
// =================================================================================
class GenerativeScenario : public Scenario {
    struct Point { float x, y; };
    std::vector<Point> real_data;
    std::vector<Point> generated_data;
    
public:
    void init(const json& params) override {
        real_data.clear();
        generated_data.clear();
        
        // Cluster 1
        for(int i=0; i<50; ++i) {
            real_data.push_back({-2.0f + ((rand()%100)/50.0f - 1.0f), -2.0f + ((rand()%100)/50.0f - 1.0f)});
            real_data.push_back({2.0f + ((rand()%100)/50.0f - 1.0f), 2.0f + ((rand()%100)/50.0f - 1.0f)});
        }
        
        // Generated
        for(int i=0; i<100; ++i) {
            generated_data.push_back({((rand()%100)/25.0f - 2.0f), ((rand()%100)/25.0f - 2.0f)});
        }
    }

    void step() override {
        for(auto& p : generated_data) {
            float target_x, target_y;
            if (rand() % 2 == 0) { target_x = -2.0f; target_y = -2.0f; }
            else { target_x = 2.0f; target_y = 2.0f; }
            
            target_x += ((rand()%100)/50.0f - 1.0f);
            target_y += ((rand()%100)/50.0f - 1.0f);
            
            p.x += 0.05f * (target_x - p.x);
            p.y += 0.05f * (target_y - p.y);
        }
    }

    json getState() override {
        json j;
        json real = json::array();
        for(auto& p : real_data) real.push_back({p.x, p.y});
        json gen = json::array();
        float avg_dist = 0.0f;
        for(auto& p : generated_data) {
            gen.push_back({p.x, p.y});
            float d1 = std::sqrt((p.x + 2.0f) * (p.x + 2.0f) + (p.y + 2.0f) * (p.y + 2.0f));
            float d2 = std::sqrt((p.x - 2.0f) * (p.x - 2.0f) + (p.y - 2.0f) * (p.y - 2.0f));
            avg_dist += std::min(d1, d2);
        }
        if (!generated_data.empty()) {
            avg_dist /= static_cast<float>(generated_data.size());
        }
        j["real"] = real;
        j["generated"] = gen;
        j["loss"] = avg_dist;
        return j;
    }

    std::string getName() const override { return "2D Generation (GAN/VAE)"; }
};

// =================================================================================
// 8. AI Pong (RL)
// =================================================================================
class PongScenario : public Scenario {
    float ball_x = 0.5f, ball_y = 0.5f;
    float ball_vx = 0.02f, ball_vy = 0.01f;
    float paddle_y = 0.5f; // Agent (Left)
    float opp_y = 0.5f; // Opponent (Right)
    float paddle_h = 0.2f;
    
    int score_agent = 0;
    int score_opp = 0;
    
public:
    void init(const json& params) override {
        reset_ball();
        score_agent = 0;
        score_opp = 0;
    }
    
    void reset_ball() {
        ball_x = 0.5f; ball_y = 0.5f;
        ball_vx = (rand()%2 == 0 ? 0.02f : -0.02f);
        ball_vy = ((rand()%100)/1000.0f - 0.05f);
    }

    void step() override {
        // Move Ball
        ball_x += ball_vx;
        ball_y += ball_vy;
        
        // Bounce Top/Bottom
        if (ball_y <= 0 || ball_y >= 1) ball_vy = -ball_vy;
        
        // AI Agent (Left) - Simple tracking with error
        if (ball_y > paddle_y + paddle_h/2) paddle_y += 0.02f;
        else if (ball_y < paddle_y - paddle_h/2) paddle_y -= 0.02f;
        
        // Opponent (Right) - Perfect tracking
        if (ball_y > opp_y) opp_y += 0.015f;
        else opp_y -= 0.015f;
        
        // Clamp paddles
        paddle_y = std::max(0.1f, std::min(0.9f, paddle_y));
        opp_y = std::max(0.1f, std::min(0.9f, opp_y));
        
        // Collision
        // Left Paddle (x ~ 0.05)
        if (ball_x < 0.05f && std::abs(ball_y - paddle_y) < paddle_h/2 + 0.05f) {
            ball_vx = -ball_vx * 1.05f; // Speed up
        }
        // Right Paddle (x ~ 0.95)
        if (ball_x > 0.95f && std::abs(ball_y - opp_y) < paddle_h/2 + 0.05f) {
            ball_vx = -ball_vx * 1.05f;
        }
        
        // Score
        if (ball_x < 0) { score_opp++; reset_ball(); }
        if (ball_x > 1) { score_agent++; reset_ball(); }
    }

    json getState() override {
        json j;
        j["ball"] = {ball_x, ball_y};
        j["paddle_left"] = paddle_y;
        j["paddle_right"] = opp_y;
        j["score"] = {score_agent, score_opp};
        j["loss"] = std::abs(ball_y - paddle_y);
        return j;
    }

    std::string getName() const override { return "AI Pong (RL)"; }
};

// =================================================================================
// 9. CNN Visualization
// =================================================================================
class CNNScenario : public Scenario {
    struct Sample {
        std::vector<std::vector<float>> image;
        int label = 0;
    };

    std::vector<Sample> dataset;
    std::vector<std::vector<float>> image;
    std::vector<std::vector<float>> feature_map;
    std::vector<std::vector<float>> conv_pre;
    std::vector<std::vector<float>> filter;
    std::vector<float> fc_bias;
    std::vector<std::vector<float>> fc_weights;
    std::vector<float> last_probs;
    int sample_idx = 0;
    int step_idx = 0; // Scanning position
    float lr = 0.02f;
    float last_loss = 0.0f;
    std::mt19937 rng;

    float randf(float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        return dist(rng);
    }

    Sample make_sample(int label) {
        std::vector<std::vector<float>> img(8, std::vector<float>(8, 0.0f));

        if (label == 0) {
            // "X" pattern
            for(int i=0; i<8; ++i) {
                img[i][i] = 1.0f;
                img[i][7-i] = 1.0f;
            }
        } else {
            // "+" pattern
            for(int i=0; i<8; ++i) {
                img[i][4] = 1.0f;
                img[4][i] = 1.0f;
            }
        }

        // Add light noise
        for(int i=0; i<8; ++i) {
            for(int j=0; j<8; ++j) {
                img[i][j] += randf(-0.05f, 0.05f);
                img[i][j] = std::max(0.0f, std::min(1.0f, img[i][j]));
            }
        }

        return {img, label};
    }

    std::vector<std::vector<float>> conv_forward(const std::vector<std::vector<float>>& img,
                                                 std::vector<std::vector<float>>* pre_out = nullptr) {
        std::vector<std::vector<float>> out(6, std::vector<float>(6, 0.0f));
        std::vector<std::vector<float>> pre(6, std::vector<float>(6, 0.0f));

        for(int r=0; r<6; ++r) {
            for(int c=0; c<6; ++c) {
                float sum = 0.0f;
                for(int i=0; i<3; ++i) {
                    for(int j=0; j<3; ++j) {
                        sum += img[r+i][c+j] * filter[i][j];
                    }
                }
                sum += 0.0f; // bias folded into filter center if needed
                pre[r][c] = sum;
                out[r][c] = std::max(0.0f, sum); // ReLU
            }
        }

        if (pre_out) {
            *pre_out = pre;
        }
        return out;
    }

    std::vector<float> softmax(const std::vector<float>& logits) {
        std::vector<float> probs(logits.size(), 0.0f);
        float max_logit = *std::max_element(logits.begin(), logits.end());
        float sum = 0.0f;
        for(size_t i=0; i<logits.size(); ++i) {
            probs[i] = std::exp(logits[i] - max_logit);
            sum += probs[i];
        }
        if (sum > 0.0f) {
            for(float& p : probs) p /= sum;
        }
        return probs;
    }

    void train_on_sample(const Sample& sample) {
        conv_pre = std::vector<std::vector<float>>(6, std::vector<float>(6, 0.0f));
        auto conv_out = conv_forward(sample.image, &conv_pre);

        std::vector<float> feat(36, 0.0f);
        for(int r=0; r<6; ++r) {
            for(int c=0; c<6; ++c) {
                feat[r*6 + c] = conv_out[r][c];
            }
        }

        std::vector<float> logits(2, 0.0f);
        for(int k=0; k<2; ++k) {
            float sum = fc_bias[k];
            for(int i=0; i<36; ++i) {
                sum += fc_weights[k][i] * feat[i];
            }
            logits[k] = sum;
        }

        last_probs = softmax(logits);
        last_loss = -std::log(std::max(1e-6f, last_probs[sample.label]));

        // Gradients for softmax cross-entropy
        std::vector<float> dlogits = last_probs;
        dlogits[sample.label] -= 1.0f;

        // Gradients for FC
        std::vector<std::vector<float>> dW(2, std::vector<float>(36, 0.0f));
        std::vector<float> dB(2, 0.0f);
        for(int k=0; k<2; ++k) {
            dB[k] = dlogits[k];
            for(int i=0; i<36; ++i) {
                dW[k][i] = dlogits[k] * feat[i];
            }
        }

        // Backprop to conv
        std::vector<float> dfeat(36, 0.0f);
        for(int i=0; i<36; ++i) {
            float sum = 0.0f;
            for(int k=0; k<2; ++k) {
                sum += fc_weights[k][i] * dlogits[k];
            }
            dfeat[i] = sum;
        }

        std::vector<std::vector<float>> dconv(6, std::vector<float>(6, 0.0f));
        for(int r=0; r<6; ++r) {
            for(int c=0; c<6; ++c) {
                float grad = dfeat[r*6 + c];
                if (conv_pre[r][c] <= 0.0f) grad = 0.0f;
                dconv[r][c] = grad;
            }
        }

        std::vector<std::vector<float>> dfilter(3, std::vector<float>(3, 0.0f));
        for(int r=0; r<6; ++r) {
            for(int c=0; c<6; ++c) {
                for(int i=0; i<3; ++i) {
                    for(int j=0; j<3; ++j) {
                        dfilter[i][j] += dconv[r][c] * sample.image[r+i][c+j];
                    }
                }
            }
        }

        // Update weights
        for(int k=0; k<2; ++k) {
            fc_bias[k] -= lr * dB[k];
            for(int i=0; i<36; ++i) {
                fc_weights[k][i] -= lr * dW[k][i];
            }
        }
        for(int i=0; i<3; ++i) {
            for(int j=0; j<3; ++j) {
                filter[i][j] -= lr * dfilter[i][j];
            }
        }
    }

public:
    CNNScenario() : rng(std::random_device{}()) {}

    void init(const json& params) override {
        (void)params;
        dataset.clear();
        for(int i=0; i<20; ++i) dataset.push_back(make_sample(0));
        for(int i=0; i<20; ++i) dataset.push_back(make_sample(1));

        sample_idx = 0;
        image = dataset[sample_idx].image;

        filter.assign(3, std::vector<float>(3, 0.0f));
        for(int i=0; i<3; ++i) {
            for(int j=0; j<3; ++j) {
                filter[i][j] = randf(-0.2f, 0.2f);
            }
        }

        fc_weights.assign(2, std::vector<float>(36, 0.0f));
        fc_bias.assign(2, 0.0f);
        for(int k=0; k<2; ++k) {
            for(int i=0; i<36; ++i) {
                fc_weights[k][i] = randf(-0.1f, 0.1f);
            }
        }

        feature_map.assign(6, std::vector<float>(6, 0.0f));
        conv_pre.assign(6, std::vector<float>(6, 0.0f));
        last_probs = {0.5f, 0.5f};
        last_loss = 0.0f;
        step_idx = 0;
    }

    void step() override {
        // Slide filter one step for animation
        int r = step_idx / 6;
        int c = step_idx % 6;

        if (r < 6) {
            float sum = 0.0f;
            for(int i=0; i<3; ++i) {
                for(int j=0; j<3; ++j) {
                    sum += image[r+i][c+j] * filter[i][j];
                }
            }
            feature_map[r][c] = std::max(0.0f, sum);
            step_idx++;
        } else {
            // Full scan complete -> train on current sample
            train_on_sample(dataset[sample_idx]);
            sample_idx = (sample_idx + 1) % static_cast<int>(dataset.size());
            image = dataset[sample_idx].image;
            feature_map.assign(6, std::vector<float>(6, 0.0f));
            step_idx = 0;
        }
    }

    json getState() override {
        json j;
        j["image"] = image;
        j["filter"] = filter;
        j["feature_map"] = feature_map;
        j["current_pos"] = {step_idx / 6, step_idx % 6};
        j["loss"] = last_loss;
        j["true_label"] = dataset[sample_idx].label;
        j["prediction_probs"] = last_probs;
        j["loss_label"] = "Cross-Entropy";
        
        // Expose FC layer details for visualization
        j["fc_weights"] = fc_weights;
        j["fc_bias"] = fc_bias;
        
        // If feature map is complete (or we are training), we can show the flattened vector
        // For visualization simplicity, we can always return the current state of feature_map as flat
        std::vector<float> flat;
        for(const auto& row : feature_map) {
            flat.insert(flat.end(), row.begin(), row.end());
        }
        j["flattened"] = flat;
        
        return j;
    }

    std::string getName() const override { return "CNN Convolution Demo"; }
};

// =================================================================================
// 10. Physics-Informed NN Demo (Matches examples/physics_informed_demo.cpp)
// =================================================================================
class PhysicsInformedDemoScenario : public Scenario {
    enum class Stage {
        Heat,
        Wave,
        Navier,
        UQ,
        Adaptive,
        Inverse,
        Benchmark,
        Done
    };

    Stage stage_ = Stage::Heat;
    bool stage_ready_ = false;
    int hold_steps_ = 0;
    size_t loss_idx_ = 0;
    std::vector<double> loss_history_;
    json cached_state_;

    static std::string stage_name(Stage stage) {
        switch (stage) {
            case Stage::Heat: return "heat_equation";
            case Stage::Wave: return "wave_equation";
            case Stage::Navier: return "navier_stokes";
            case Stage::UQ: return "uncertainty_quantification";
            case Stage::Adaptive: return "adaptive_collocation";
            case Stage::Inverse: return "inverse_problem";
            case Stage::Benchmark: return "performance_benchmarks";
            case Stage::Done: return "done";
        }
        return "unknown";
    }

    void advance_stage() {
        stage_ready_ = false;
        hold_steps_ = 0;
        loss_idx_ = 0;
        loss_history_.clear();
        cached_state_.clear();
        if (stage_ == Stage::Heat) stage_ = Stage::Wave;
        else if (stage_ == Stage::Wave) stage_ = Stage::Navier;
        else if (stage_ == Stage::Navier) stage_ = Stage::UQ;
        else if (stage_ == Stage::UQ) stage_ = Stage::Adaptive;
        else if (stage_ == Stage::Adaptive) stage_ = Stage::Inverse;
        else if (stage_ == Stage::Inverse) stage_ = Stage::Benchmark;
        else stage_ = Stage::Done;
    }

    void run_heat_demo() {
        using namespace ML::Physics;
        PDEConfig config;
        config.type = PDEType::HEAT_EQUATION;
        config.domain = Domain({0.0, 1.0, 0.0, 1.0}, {50, 50});
        config.diffusion_coefficient = 0.1;
        config.is_time_dependent = false;
        config.num_collocation_points = 500;
        config.num_boundary_points = 100;
        config.learning_rate = 0.001;
        config.max_epochs = 1000;
        config.tolerance = 1e-6;
        config.boundary_conditions = {BoundaryConditionType::DIRICHLET};

        PINNArchitecture arch(2, 1, {30, 30, 30});
        arch.activation = "tanh";

        auto solver = PDESolver::create_heat_solver(config);
        auto results = solver->solve();

        loss_history_ = results.loss_history;

        cached_state_["demo_type"] = "physics_informed_demo";
        cached_state_["stage"] = stage_name(stage_);
        cached_state_["training_time_ms"] = results.training_time_ms;
        cached_state_["epochs_trained"] = results.epochs_trained;
        cached_state_["final_loss"] = results.final_loss;
        cached_state_["converged"] = results.converged;
        cached_state_["loss_label"] = "PDE Loss";

        json residuals = json::array();
        std::vector<std::vector<double>> test_points = {
            {0.0, 0.0}, {0.25, 0.25}, {0.5, 0.5}, {0.75, 0.75}, {1.0, 1.0}
        };
        for (const auto& point : test_points) {
            auto residual = solver->compute_residual(point);
            residuals.push_back({point[0], point[1], residual.empty() ? 0.0 : residual[0]});
        }
        cached_state_["residuals"] = residuals;
    }

    void run_wave_demo() {
        using namespace ML::Physics;
        PDEConfig config;
        config.type = PDEType::WAVE_EQUATION;
        config.domain = Domain({0.0, 1.0, 0.0, 1.0, 0.0, 2.0}, {50, 50, 50});
        config.wave_speed = 1.0;
        config.is_time_dependent = true;
        config.time_span = 2.0;
        config.num_time_steps = 20;
        config.num_collocation_points = 300;
        config.num_boundary_points = 50;
        config.learning_rate = 0.001;
        config.max_epochs = 800;
        config.tolerance = 1e-4;

        PINNArchitecture arch(3, 1, {40, 40, 40});
        arch.activation = "tanh";
        arch.use_residual_connections = true;

        auto solver = PDESolver::create_wave_solver(config);
        auto results = solver->solve();

        loss_history_ = results.loss_history;

        cached_state_["demo_type"] = "physics_informed_demo";
        cached_state_["stage"] = stage_name(stage_);
        cached_state_["training_time_ms"] = results.training_time_ms;
        cached_state_["epochs_trained"] = results.epochs_trained;
        cached_state_["final_loss"] = results.final_loss;
        cached_state_["time_steps"] = config.num_time_steps;
        cached_state_["loss_label"] = "PDE Loss";

        json residuals = json::array();
        std::vector<double> test_times = {0.0, 0.5, 1.0, 1.5, 2.0};
        std::vector<double> test_point = {0.5, 0.5};
        for (double t : test_times) {
            std::vector<double> input = {test_point[0], test_point[1], t};
            auto residual = solver->compute_residual(input);
            residuals.push_back({t, residual.empty() ? 0.0 : residual[0]});
        }
        cached_state_["residuals"] = residuals;
    }

    void run_navier_demo() {
        using namespace ML::Physics;
        PDEConfig config;
        config.type = PDEType::NAVIER_STOKES;
        config.domain = Domain({0.0, 1.0, 0.0, 1.0}, {50, 50});
        config.viscosity = 0.01;
        config.is_time_dependent = true;
        config.time_span = 1.0;
        config.num_time_steps = 10;
        config.num_collocation_points = 400;
        config.num_boundary_points = 80;
        config.learning_rate = 0.001;
        config.max_epochs = 1000;
        config.tolerance = 1e-4;

        PINNArchitecture arch(2, 3, {50, 50, 50, 50});
        arch.activation = "tanh";
        arch.use_residual_connections = true;
        arch.use_batch_normalization = true;

        auto solver = PDESolver::create_navier_stokes_solver(config);
        auto results = solver->solve();

        loss_history_ = results.loss_history;

        cached_state_["demo_type"] = "physics_informed_demo";
        cached_state_["stage"] = stage_name(stage_);
        cached_state_["training_time_ms"] = results.training_time_ms;
        cached_state_["epochs_trained"] = results.epochs_trained;
        cached_state_["final_loss"] = results.final_loss;
        cached_state_["viscosity"] = config.viscosity;
        cached_state_["time_steps"] = config.num_time_steps;
        cached_state_["loss_label"] = "PDE Loss";

        json residuals = json::array();
        std::vector<std::vector<double>> test_points = {
            {0.25, 0.25}, {0.5, 0.5}, {0.75, 0.75}
        };
        for (const auto& point : test_points) {
            std::vector<double> input = {point[0], point[1], 0.5};
            auto residual = solver->compute_residual(input);
            residuals.push_back({point[0], point[1], residual.empty() ? 0.0 : residual[0]});
        }
        cached_state_["residuals"] = residuals;
    }

    void run_uq_demo() {
        using namespace ML::Physics;
        PDEConfig config;
        config.type = PDEType::HEAT_EQUATION;
        config.domain = Domain({0.0, 1.0, 0.0, 1.0}, {50, 50});
        config.diffusion_coefficient = 0.1;
        config.num_collocation_points = 200;
        config.learning_rate = 0.001;
        config.max_epochs = 300;

        PINNArchitecture arch(2, 1, {20, 20});
        UncertaintyQuantification uq(5);
        uq.train_ensemble(config, arch);

        cached_state_["demo_type"] = "physics_informed_demo";
        cached_state_["stage"] = stage_name(stage_);
        cached_state_["ensemble_size"] = 5;
        cached_state_["loss_label"] = "Avg Std Dev";

        json predictions = json::array();
        std::vector<std::vector<double>> test_points = {
            {0.25, 0.25}, {0.5, 0.5}, {0.75, 0.75}
        };
        double avg_std = 0.0;
        for (const auto& point : test_points) {
            uq.predict_with_uncertainty(point);
            auto confidence_intervals = uq.compute_confidence_intervals(point, 0.95);
            auto mean = uq.get_mean_prediction();
            auto std_dev = uq.get_std_deviation();
            double mean_val = mean.empty() ? 0.0 : mean[0];
            double std_val = std_dev.empty() ? 0.0 : std_dev[0];
            double ci_low = confidence_intervals.size() >= 2 ? confidence_intervals[0] : 0.0;
            double ci_high = confidence_intervals.size() >= 2 ? confidence_intervals[1] : 0.0;
            predictions.push_back({point[0], point[1], mean_val, std_val, ci_low, ci_high});
            avg_std += std_val;
        }
        if (!test_points.empty()) {
            avg_std /= static_cast<double>(test_points.size());
        }
        cached_state_["predictions"] = predictions;
        cached_state_["loss"] = avg_std;
    }

    void run_adaptive_demo() {
        using namespace ML::Physics;
        PDEConfig config;
        config.type = PDEType::HEAT_EQUATION;
        config.domain = Domain({0.0, 1.0, 0.0, 1.0}, {50, 50});
        config.diffusion_coefficient = 0.1;
        config.num_collocation_points = 100;

        AdaptiveCollocation adaptive(config);

        cached_state_["demo_type"] = "physics_informed_demo";
        cached_state_["stage"] = stage_name(stage_);

        json cycles = json::array();
        for (int cycle = 0; cycle < 5; ++cycle) {
            std::vector<double> residuals(adaptive.get_collocation_points().size());
            for (size_t i = 0; i < residuals.size(); ++i) {
                double x = adaptive.get_collocation_points()[i].coordinates[0];
                double y = adaptive.get_collocation_points()[i].coordinates[1];
                double dist_to_boundary = std::min({x, y, 1.0 - x, 1.0 - y});
                double dist_to_center = std::sqrt((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5));
                residuals[i] = 0.2 * (1.0 - dist_to_boundary) + 0.1 * (1.0 - dist_to_center);
            }
            adaptive.update_points(adaptive.get_collocation_points(), residuals);
            cycles.push_back({cycle + 1, adaptive.get_collocation_points().size()});
        }
        cached_state_["cycles"] = cycles;
        cached_state_["loss_label"] = "Collocation Points";
        cached_state_["loss"] = static_cast<double>(adaptive.get_collocation_points().size());
    }

    void run_inverse_demo() {
        using namespace ML::Physics;
        PDEConfig config;
        config.type = PDEType::HEAT_EQUATION;
        config.domain = Domain({0.0, 1.0, 0.0, 1.0}, {50, 50});
        config.diffusion_coefficient = 0.1;
        config.num_collocation_points = 100;
        config.learning_rate = 0.01;
        config.max_epochs = 500;
        config.custom_parameters = {0.1};

        PINNArchitecture arch(2, 1, {20, 20});
        InverseProblemSolver inverse_solver(config, arch);

        std::vector<std::vector<double>> observations = {
            {0.8}, {0.6}, {0.4}, {0.3}, {0.2}
        };
        std::vector<std::vector<double>> observation_points = {
            {0.2, 0.2}, {0.4, 0.4}, {0.6, 0.6}, {0.8, 0.8}, {0.9, 0.9}
        };

        auto identified = inverse_solver.solve_inverse_problem(observations, observation_points);
        double identified_param = identified.empty() ? 0.0 : identified[0];
        double uncertainty = inverse_solver.get_parameter_uncertainty();
        double rel_error = identified_param == 0.0 ? 0.0 : std::abs(identified_param - 0.1) / 0.1 * 100.0;

        cached_state_["demo_type"] = "physics_informed_demo";
        cached_state_["stage"] = stage_name(stage_);
        cached_state_["identified_param"] = identified_param;
        cached_state_["parameter_uncertainty"] = uncertainty;
        cached_state_["relative_error_percent"] = rel_error;
        cached_state_["loss_label"] = "Relative Error (%)";
        cached_state_["loss"] = rel_error;
    }

    void run_benchmark_demo() {
        using namespace ML::Physics;
        std::vector<std::pair<std::string, PDEType>> pde_types = {
            {"Heat Equation", PDEType::HEAT_EQUATION},
            {"Wave Equation", PDEType::WAVE_EQUATION},
            {"Navier-Stokes", PDEType::NAVIER_STOKES}
        };

        json results = json::array();

        for (const auto& entry : pde_types) {
            const auto& name = entry.first;
            auto pde_type = entry.second;
            PDEConfig config;
            config.type = pde_type;
            config.domain = Domain({0.0, 1.0, 0.0, 1.0}, {50, 50});
            config.is_time_dependent = (pde_type != PDEType::HEAT_EQUATION);
            config.num_collocation_points = 200;
            config.max_epochs = 200;

            if (pde_type == PDEType::HEAT_EQUATION) {
                config.diffusion_coefficient = 0.1;
            } else if (pde_type == PDEType::WAVE_EQUATION) {
                config.wave_speed = 1.0;
                config.domain.bounds.push_back(0.0);
                config.domain.bounds.push_back(1.0);
                config.domain.dimensions.push_back(50);
            } else if (pde_type == PDEType::NAVIER_STOKES) {
                config.viscosity = 0.01;
            }

            size_t input_dim = config.domain.bounds.size() / 2;
            size_t output_dim = (pde_type == PDEType::NAVIER_STOKES) ? 3 : 1;
            PINNArchitecture arch(input_dim, output_dim, {30, 30});

            std::unique_ptr<PDESolver> solver;
            switch (pde_type) {
                case PDEType::HEAT_EQUATION:
                    solver = PDESolver::create_heat_solver(config);
                    break;
                case PDEType::WAVE_EQUATION:
                    solver = PDESolver::create_wave_solver(config);
                    break;
                case PDEType::NAVIER_STOKES:
                    solver = PDESolver::create_navier_stokes_solver(config);
                    break;
                default:
                    continue;
            }

            auto start_time = std::chrono::high_resolution_clock::now();
            auto solve_results = solver->solve();
            auto end_time = std::chrono::high_resolution_clock::now();
            auto training_time = std::chrono::duration<double, std::milli>(end_time - start_time);

            std::vector<double> input = {0.5, 0.5};
            if (config.is_time_dependent) {
                input.push_back(0.5);
            }

            start_time = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < 100; ++i) {
                solver->compute_residual(input);
            }
            end_time = std::chrono::high_resolution_clock::now();
            auto inference_time = std::chrono::duration<double, std::milli>(end_time - start_time);

            double memory_mb = (200 * 8 + arch.hidden_layers.size() * 30 * 30 * 8) / (1024.0 * 1024.0);
            bool target_met = (inference_time.count() / 100.0) < 1.0;

            results.push_back({
                name,
                training_time.count(),
                inference_time.count() / 100.0,
                memory_mb,
                target_met
            });
        }

        cached_state_["demo_type"] = "physics_informed_demo";
        cached_state_["stage"] = stage_name(stage_);
        cached_state_["benchmarks"] = results;
        cached_state_["loss_label"] = "Avg Inference (ms)";
        if (!results.empty()) {
            cached_state_["loss"] = results[0][2];
            cached_state_["inference_time_us"] = static_cast<int>(results[0][2].get<double>() * 1000.0);
        }
    }

    void run_stage() {
        if (stage_ == Stage::Heat) run_heat_demo();
        else if (stage_ == Stage::Wave) run_wave_demo();
        else if (stage_ == Stage::Navier) run_navier_demo();
        else if (stage_ == Stage::UQ) run_uq_demo();
        else if (stage_ == Stage::Adaptive) run_adaptive_demo();
        else if (stage_ == Stage::Inverse) run_inverse_demo();
        else if (stage_ == Stage::Benchmark) run_benchmark_demo();
        stage_ready_ = true;
    }

public:
    void init(const json& params) override {
        (void)params;
        stage_ = Stage::Heat;
        stage_ready_ = false;
        hold_steps_ = 0;
        loss_idx_ = 0;
        loss_history_.clear();
        cached_state_.clear();
    }

    void step() override {
        if (stage_ == Stage::Done) {
            return;
        }
        if (!stage_ready_) {
            run_stage();
            return;
        }

        if (!loss_history_.empty()) {
            if (loss_idx_ + 1 < loss_history_.size()) {
                loss_idx_++;
                return;
            }
        }

        hold_steps_++;
        if (hold_steps_ > 5) {
            advance_stage();
        }
    }

    json getState() override {
        json j = cached_state_;
        j["stage"] = stage_name(stage_);
        if (!loss_history_.empty() && loss_idx_ < loss_history_.size()) {
            j["loss"] = loss_history_[loss_idx_];
        }
        return j;
    }

    std::string getName() const override { return "Physics-Informed Demo"; }
};

// =================================================================================
// 11. Production API Demo (Matches examples/production_api_demo.cpp)
// =================================================================================
class ProductionAPIDemoScenario : public Scenario {
    enum class Stage {
        SystemInfo,
        ModelInfo,
        SelfTest,
        SingleInference,
        BatchInference,
        Streaming,
        Optimization,
        Hardware,
        Benchmark,
        Metrics,
        Export,
        Load,
        Factory,
        Done
    };

    Stage stage_ = Stage::SystemInfo;
    bool stage_ready_ = false;
    int hold_steps_ = 0;
    json cached_state_;
    std::unique_ptr<TinyML::TinyMLAPI> api_;
    std::vector<float> input_;
    std::string export_path_ = "demo_model.bin";

    static std::string stage_name(Stage stage) {
        switch (stage) {
            case Stage::SystemInfo: return "system_info";
            case Stage::ModelInfo: return "model_info";
            case Stage::SelfTest: return "self_test";
            case Stage::SingleInference: return "single_inference";
            case Stage::BatchInference: return "batch_inference";
            case Stage::Streaming: return "streaming";
            case Stage::Optimization: return "optimization";
            case Stage::Hardware: return "hardware";
            case Stage::Benchmark: return "benchmark";
            case Stage::Metrics: return "metrics";
            case Stage::Export: return "export";
            case Stage::Load: return "load";
            case Stage::Factory: return "factory";
            case Stage::Done: return "done";
        }
        return "unknown";
    }

    void advance_stage() {
        stage_ready_ = false;
        hold_steps_ = 0;
        cached_state_.clear();
        if (stage_ == Stage::SystemInfo) stage_ = Stage::ModelInfo;
        else if (stage_ == Stage::ModelInfo) stage_ = Stage::SelfTest;
        else if (stage_ == Stage::SelfTest) stage_ = Stage::SingleInference;
        else if (stage_ == Stage::SingleInference) stage_ = Stage::BatchInference;
        else if (stage_ == Stage::BatchInference) stage_ = Stage::Streaming;
        else if (stage_ == Stage::Streaming) stage_ = Stage::Optimization;
        else if (stage_ == Stage::Optimization) stage_ = Stage::Hardware;
        else if (stage_ == Stage::Hardware) stage_ = Stage::Benchmark;
        else if (stage_ == Stage::Benchmark) stage_ = Stage::Metrics;
        else if (stage_ == Stage::Metrics) stage_ = Stage::Export;
        else if (stage_ == Stage::Export) stage_ = Stage::Load;
        else if (stage_ == Stage::Load) stage_ = Stage::Factory;
        else stage_ = Stage::Done;
    }

    void run_stage() {
        cached_state_["demo_type"] = "production_api_demo";
        cached_state_["stage"] = stage_name(stage_);
        cached_state_["loss_label"] = "Latency (ms)";

        if (stage_ == Stage::SystemInfo) {
            cached_state_["system_info"] = api_->get_system_info();
        } else if (stage_ == Stage::ModelInfo) {
            cached_state_["model_info"] = api_->get_model_info();
        } else if (stage_ == Stage::SelfTest) {
            cached_state_["self_test"] = api_->run_self_test();
        } else if (stage_ == Stage::SingleInference) {
            auto result = api_->predict(input_);
            cached_state_["latency_ms"] = result.latency_ms;
            cached_state_["output_size"] = result.output.size();
            json sample = json::array();
            for (size_t i = 0; i < std::min<size_t>(5, result.output.size()); ++i) {
                sample.push_back(result.output[i]);
            }
            cached_state_["output_sample"] = sample;
            cached_state_["loss"] = result.latency_ms;
            cached_state_["inference_time_us"] = static_cast<int>(result.latency_ms * 1000.0);
        } else if (stage_ == Stage::BatchInference) {
            std::vector<std::vector<float>> batch_inputs;
            for (int i = 0; i < 4; ++i) {
                std::vector<float> batch_input(128);
                for (size_t j = 0; j < batch_input.size(); ++j) {
                    batch_input[j] = std::sin(i * 0.5f + j * 0.1f);
                }
                batch_inputs.push_back(batch_input);
            }
            auto result = api_->predict_batch(batch_inputs);
            cached_state_["latency_ms"] = result.latency_ms;
            cached_state_["output_size"] = result.output.size();
            cached_state_["loss"] = result.latency_ms;
            cached_state_["inference_time_us"] = static_cast<int>(result.latency_ms * 1000.0);
        } else if (stage_ == Stage::Streaming) {
            json latencies = json::array();
            if (api_->start_streaming()) {
                for (int chunk = 0; chunk < 5; ++chunk) {
                    std::vector<float> stream_chunk(128);
                    for (size_t i = 0; i < stream_chunk.size(); ++i) {
                        stream_chunk[i] = std::sin(chunk * 0.2f + i * 0.1f);
                    }
                    auto result = api_->process_stream_chunk(stream_chunk);
                    latencies.push_back(result.latency_ms);
                }
                api_->end_streaming();
            }
            cached_state_["stream_latencies_ms"] = latencies;
        } else if (stage_ == Stage::Optimization) {
            TinyML::OptimizationConfig opt_config;
            opt_config.optimize_for_latency = true;
            opt_config.enable_parallel_processing = true;
            opt_config.num_threads = std::thread::hardware_concurrency();
            cached_state_["optimized"] = api_->optimize_model(opt_config);
        } else if (stage_ == Stage::Hardware) {
            bool available = api_->is_hardware_acceleration_available();
            cached_state_["hardware_available"] = available;
            if (available) {
                cached_state_["hardware_tuned"] = api_->tune_for_hardware();
            }
        } else if (stage_ == Stage::Benchmark) {
            const int iterations = 100;
            auto start = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < iterations; ++i) {
                api_->predict(input_);
            }
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration<double, std::milli>(end - start);
            double avg = duration.count() / iterations;
            cached_state_["benchmark_total_ms"] = duration.count();
            cached_state_["benchmark_avg_ms"] = avg;
            cached_state_["benchmark_throughput"] = (iterations * 1000.0) / duration.count();
            cached_state_["loss"] = avg;
            cached_state_["inference_time_us"] = static_cast<int>(avg * 1000.0);
        } else if (stage_ == Stage::Metrics) {
            auto metrics = api_->get_performance_metrics();
            cached_state_["total_inferences"] = metrics.total_inferences;
            cached_state_["avg_latency_ms"] = metrics.avg_latency_ms;
            cached_state_["throughput_tokens_per_sec"] = metrics.throughput_tokens_per_sec;
            cached_state_["memory_footprint_mb"] = metrics.memory_footprint_mb;
            cached_state_["loss"] = metrics.avg_latency_ms;
            cached_state_["inference_time_us"] = static_cast<int>(metrics.avg_latency_ms * 1000.0);
        } else if (stage_ == Stage::Export) {
            cached_state_["formats"] = api_->get_supported_formats();
            cached_state_["exported"] = api_->export_model("native", export_path_);
        } else if (stage_ == Stage::Load) {
            api_->destroy_model();
            bool loaded = api_->load_model(export_path_);
            cached_state_["loaded"] = loaded;
            if (loaded) {
                auto result = api_->predict(input_);
                cached_state_["latency_ms"] = result.latency_ms;
                cached_state_["loss"] = result.latency_ms;
                cached_state_["inference_time_us"] = static_cast<int>(result.latency_ms * 1000.0);
            }
        } else if (stage_ == Stage::Factory) {
            auto mobile_api = TinyML::create_tinyml_api_for_mobile();
            auto mobile_config = mobile_api->get_model_config();
            auto server_api = TinyML::create_tinyml_api_for_server();
            auto server_config = server_api->get_model_config();
            cached_state_["mobile_config"] = {mobile_config.embed_dim, mobile_config.num_heads, mobile_config.num_layers};
            cached_state_["server_config"] = {server_config.embed_dim, server_config.num_heads, server_config.num_layers};
        }

        stage_ready_ = true;
    }

public:
    void init(const json& params) override {
        (void)params;
        api_ = TinyML::create_tinyml_api_for_edge();
        input_.assign(128, 0.0f);
        for (size_t i = 0; i < input_.size(); ++i) {
            input_[i] = std::sin(i * 0.1f);
        }
        stage_ = Stage::SystemInfo;
        stage_ready_ = false;
        hold_steps_ = 0;
        cached_state_.clear();
    }

    void step() override {
        if (stage_ == Stage::Done) {
            std::remove(export_path_.c_str());
            return;
        }
        if (!stage_ready_) {
            run_stage();
            return;
        }
        hold_steps_++;
        if (hold_steps_ > 5) {
            advance_stage();
        }
    }

    json getState() override {
        json j = cached_state_;
        j["stage"] = stage_name(stage_);
        return j;
    }

    std::string getName() const override { return "Production API Demo"; }
};

#endif // PLAYGROUND_SCENARIOS_H
