#ifndef MODEL_MANAGER_H
#define MODEL_MANAGER_H

#include <memory>
#include <mutex>
#include <map>
#include <string>
#include <functional>
#include <iostream>

// Include model headers
#include "Perceptron.h"
#include "BayesianNeuralNetwork.h"
#include "GenerativeModels.h"
#include "RealTimeTransformer.h"
#include "Scenarios.h"

class ModelManager {
public:
    static ModelManager& getInstance() {
        static ModelManager instance;
        return instance;
    }

    // Delete copy constructor and assignment
    ModelManager(const ModelManager&) = delete;
    ModelManager& operator=(const ModelManager&) = delete;

    // --- Scenario Management ---
    void registerScenario(const std::string& name, std::function<std::unique_ptr<Scenario>()> factory) {
        std::lock_guard<std::mutex> lock(mutex_);
        scenario_factory_[name] = factory;
    }

    std::vector<std::string> getScenarioList() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> names;
        for (const auto& pair : scenario_factory_) {
            names.push_back(pair.first);
        }
        return names;
    }

    Scenario* getCurrentScenario() {
        // Warning: Returns raw pointer. Caller must ensure thread safety if modifying.
        // In this simple server, we assume sequential processing per request or quick access.
        // Ideally, return a locked handle.
        return current_scenario_.get();
    }

    void startScenario(const std::string& name) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (scenario_factory_.find(name) != scenario_factory_.end()) {
            current_scenario_ = scenario_factory_[name]();
            // Initialize with default params if needed
            current_scenario_->init({});
            std::cout << "Started scenario: " << name << std::endl;
        } else {
            throw std::runtime_error("Scenario not found: " + name);
        }
    }

    // --- Model Management (Lazy Initialization) ---
    
    ML::Models::Perceptron* getPerceptron(size_t input_size) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!perceptron_ || perceptron_->getTopology()[0] != input_size) {
            perceptron_ = std::make_unique<ML::Models::Perceptron>(std::vector<unsigned>{(unsigned)input_size, 1});
        }
        return perceptron_.get();
    }

    ML::Bayesian::BayesianNeuralNetwork* getBayesian(size_t input_size, const ML::Bayesian::BayesianConfig& config) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Simple check: reset if input size changes (or we could keep a map of configs)
        if (!bayesian_ || bayesian_->get_input_dim() != input_size) {
             bayesian_ = ML::Bayesian::BayesianNetworkFactory::create_mlp({input_size, 5, 1}, config);
        }
        return bayesian_.get();
    }

    ML::Generative::VAE* getVAE(const ML::Generative::VAE::Config& config) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!vae_) {
            vae_ = ML::Generative::GenerativeModelFactory::create_vae(config);
        }
        return vae_.get();
    }

    TinyML::RealTimeTransformer* getTransformer(size_t embed_dim) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!transformer_ || transformer_embed_dim_ != embed_dim) {
            size_t num_heads = 1;
            if (embed_dim % 4 == 0) {
                num_heads = 4;
            } else if (embed_dim % 2 == 0) {
                num_heads = 2;
            }
            size_t num_layers = 2;
            transformer_ = std::make_unique<TinyML::RealTimeTransformer>(embed_dim, num_heads, num_layers);
            transformer_embed_dim_ = embed_dim;
        }
        return transformer_.get();
    }

private:
    ModelManager() = default;

    std::mutex mutex_;
    
    // Scenarios
    std::map<std::string, std::function<std::unique_ptr<Scenario>()>> scenario_factory_;
    std::unique_ptr<Scenario> current_scenario_;

    // Models
    std::unique_ptr<ML::Models::Perceptron> perceptron_;
    std::unique_ptr<ML::Bayesian::BayesianNeuralNetwork> bayesian_;
    std::unique_ptr<ML::Generative::VAE> vae_;
    std::unique_ptr<TinyML::RealTimeTransformer> transformer_;
    size_t transformer_embed_dim_ = 0;
};

#endif // MODEL_MANAGER_H
