#include <iostream>
#include <sstream>
#include <filesystem>
#include <chrono>
#include <thread>
#include <random>
#include "httplib.h"
#include "json.hpp"
#include "ModelManager.h"
#include <mutex>

static std::mutex bayesian_mutex;

using json = nlohmann::json;

void register_scenarios() {
    auto& mgr = ModelManager::getInstance();
    mgr.registerScenario("cartpole", []() { return std::make_unique<CartPoleScenario>(); });
    mgr.registerScenario("pinn", []() { return std::make_unique<HeatEquationScenario>(); });
    mgr.registerScenario("classify2d", []() { return std::make_unique<Classify2DScenario>(); });
    mgr.registerScenario("traffic", []() { return std::make_unique<TrafficScenario>(); });
    mgr.registerScenario("forecast", []() { return std::make_unique<ForecastScenario>(); });
    mgr.registerScenario("bayesian_reg", []() { return std::make_unique<BayesianScenario>(); });
    mgr.registerScenario("attention", []() { return std::make_unique<AttentionScenario>(); });
    mgr.registerScenario("generative_2d", []() { return std::make_unique<GenerativeScenario>(); });
    mgr.registerScenario("pong", []() { return std::make_unique<PongScenario>(); });
    mgr.registerScenario("cnn", []() { return std::make_unique<CNNScenario>(); });
    mgr.registerScenario("physics_informed_demo", []() { return std::make_unique<PhysicsInformedDemoScenario>(); });
    mgr.registerScenario("production_api_demo", []() { return std::make_unique<ProductionAPIDemoScenario>(); });
}

int main() {
    register_scenarios();
    httplib::Server svr;

    auto add_cors_headers = [](httplib::Response &res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Headers", "Content-Type");
        res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
    };

    // Serve static files
    const auto playground_dir = std::filesystem::path(__FILE__).parent_path();
    const auto project_root = playground_dir.parent_path();
    auto ret = svr.set_mount_point("/", project_root.string().c_str());
    if (!ret) {
        std::cerr << "Failed to set mount point!" << std::endl;
        return 1;
    }

    // Redirect / to /playground/index.html
    svr.Get("/", [](const httplib::Request &, httplib::Response &res) {
        res.set_redirect("/playground/index.html");
    });

    // Asset: serve logo explicitly to avoid filename space issues
    svr.Get("/assets/logo", [project_root](const httplib::Request &, httplib::Response &res) {
        try {
            auto logo_path = project_root / "playground/assets/logo.png";
            std::ifstream file(logo_path, std::ios::binary);
            if (!file) {
                res.status = 404;
                res.set_content("Not Found", "text/plain");
                return;
            }
            std::ostringstream oss;
            oss << file.rdbuf();
            auto data = oss.str();
            res.set_content_provider(
                data.size(), "image/png",
                [data](size_t offset, size_t length, httplib::DataSink &sink) {
                    sink.write(data.data() + offset, length);
                    return true;
                }
            );
        } catch (...) {
            res.status = 500;
            res.set_content("Server Error", "text/plain");
        }
    });

    // API endpoint for running models
    svr.Post("/run/:model_name", [add_cors_headers](const httplib::Request &req, httplib::Response &res) {
        add_cors_headers(res);
        auto model_name = req.path_params.at("model_name");
        std::cout << "Received run request for model: " << model_name << std::endl;

        try {
            if (model_name == "perceptron") {
                auto req_json = json::parse(req.body);
                auto input_str = req_json["inputs"]["input_vector"].get<std::string>();
                
                std::vector<double> input_vector;
                std::stringstream ss(input_str);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    input_vector.push_back(std::stod(item));
                }

                auto* perceptron = ModelManager::getInstance().getPerceptron(input_vector.size());
                
                auto start = std::chrono::high_resolution_clock::now();
                auto result = perceptron->process(input_vector);
                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

                json res_json;
                res_json["output"] = result;
                res_json["inference_time_us"] = duration;
                res_json["weights"] = perceptron->getWeights();
                res_json["activations"] = perceptron->getActivations();
                res.set_content(res_json.dump(), "application/json");

            } else if (model_name == "bayesian") {
                std::lock_guard<std::mutex> lock(bayesian_mutex);
                auto req_json = json::parse(req.body);
                auto input_str = req_json["inputs"]["input_vector"].get<std::string>();
                auto dropout_rate = std::stof(req_json["inputs"]["dropout_rate"].get<std::string>());
                auto mc_samples = std::stoi(req_json["inputs"]["mc_samples"].get<std::string>());

                std::vector<float> input_vector;
                std::stringstream ss(input_str);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    input_vector.push_back(std::stof(item));
                }

                ML::Bayesian::BayesianConfig config;
                config.use_monte_carlo_dropout = true;
                config.dropout_rate = dropout_rate;
                config.mc_samples = mc_samples;

                auto* bayesian = ModelManager::getInstance().getBayesian(input_vector.size(), config);

                float mean, uncertainty;
                auto start = std::chrono::high_resolution_clock::now();
                bayesian->forward_with_uncertainty(input_vector.data(), &mean, &uncertainty);
                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

                json res_json;
                res_json["mean"] = mean;
                res_json["uncertainty"] = uncertainty;
                res_json["inference_time_us"] = duration;
                res_json["weights"] = bayesian->get_weights();
                res_json["activations"] = bayesian->get_activations(input_vector.data());
                res.set_content(res_json.dump(), "application/json");

            } else if (model_name == "generative") {
                auto req_json = json::parse(req.body);
                auto latent_str = req_json["inputs"]["latent_vector"].get<std::string>();
                auto latent_dim = std::stoul(req_json["inputs"]["latent_dim"].get<std::string>());

                std::vector<float> latent_vector;
                std::stringstream ss(latent_str);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    latent_vector.push_back(std::stof(item));
                }

                if (latent_vector.size() != latent_dim) {
                    throw std::runtime_error("Latent vector size does not match latent dimension.");
                }

                ML::Generative::VAE::Config vae_config;
                vae_config.input_dim = 10;
                vae_config.latent_dim = latent_dim;
                vae_config.hidden_dim = 5;
                
                auto* vae = ModelManager::getInstance().getVAE(vae_config);

                ML::Generative::Tensor generated_output;
                auto start = std::chrono::high_resolution_clock::now();
                vae->generate(latent_vector, generated_output);
                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
                
                json res_json;
                res_json["output"] = generated_output;
                res_json["inference_time_us"] = duration;
                res.set_content(res_json.dump(), "application/json");

            } else if (model_name == "transformer") {
                auto req_json = json::parse(req.body);
                auto seq_str = req_json["inputs"]["sequence"].get<std::string>();

                std::vector<float> sequence;
                std::stringstream ss(seq_str);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    if (!item.empty()) {
                        sequence.push_back(std::stof(item));
                    }
                }

                if (sequence.empty()) {
                    throw std::runtime_error("Sequence input is empty.");
                }

                auto* transformer = ModelManager::getInstance().getTransformer(sequence.size());

                auto start = std::chrono::high_resolution_clock::now();
                auto output = transformer->forward(sequence);
                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

                json res_json;
                res_json["output"] = output;
                res_json["inference_time_us"] = duration;
                res_json["activations"] = transformer->get_activations(sequence);
                res_json["weights"] = transformer->get_weights_structured();
                res.set_content(res_json.dump(), "application/json");

            } else {
                throw std::runtime_error("Unknown model: " + model_name);
            }
        } catch (const std::exception& e) {
            res.status = 400;
            json err_json; err_json["error"] = e.what();
            res.set_content(err_json.dump(), "application/json");
        }
    });

    // API endpoint for training models
    svr.Post("/train/:model_name", [add_cors_headers](const httplib::Request &req, httplib::Response &res) {
        add_cors_headers(res);
        auto model_name = req.path_params.at("model_name");
        
        try {
            if (model_name == "perceptron") {
                auto req_json = json::parse(req.body);
                auto input_str = req_json["inputs"]["input_vector"].get<std::string>();
                auto target_str = req_json["inputs"]["target"].get<std::string>();
                auto lr = std::stod(req_json["inputs"]["learning_rate"].get<std::string>());
                
                std::vector<double> input_vector;
                std::stringstream ss(input_str);
                std::string item;
                while (std::getline(ss, item, ',')) input_vector.push_back(std::stod(item));
                
                std::vector<double> target_vector;
                std::stringstream ss2(target_str);
                while (std::getline(ss2, item, ',')) target_vector.push_back(std::stod(item));

                auto* perceptron = ModelManager::getInstance().getPerceptron(input_vector.size());
                
                // Training step
                perceptron->process(input_vector); // Forward
                perceptron->backPropagate(target_vector); // Backward
                // Note: Perceptron usually updates weights inside backPropagate or separate update call
                // Assuming backPropagate updates them for this simplified model

                json res_json;
                res_json["weights"] = perceptron->getWeights();
                res_json["activations"] = perceptron->getActivations();
                res_json["loss"] = perceptron->getRecentAverageError(); 
                res.set_content(res_json.dump(), "application/json");
            } else if (model_name == "bayesian") {
                std::lock_guard<std::mutex> lock(bayesian_mutex);
                auto req_json = json::parse(req.body);
                std::cout << "Received train request for bayesian: " << req.body << std::endl; // Debug logging

                if (!req_json.contains("inputs")) {
                    throw std::runtime_error("Missing 'inputs' object");
                }
                
                auto& inputs = req_json["inputs"];
                if (!inputs.contains("input_vector") || inputs["input_vector"].is_null()) {
                     throw std::runtime_error("Missing 'input_vector'");
                }
                auto input_str = inputs["input_vector"].get<std::string>();

                // Check for target safely
                std::string target_str;
                if (inputs.contains("target") && !inputs["target"].is_null()) {
                    target_str = inputs["target"].get<std::string>();
                } else {
                    // Fallback or error
                    throw std::runtime_error("Missing 'target' input. Please reload the page to get the latest UI.");
                }
                
                std::vector<float> input_vector;
                std::stringstream ss(input_str);
                std::string item;
                while (std::getline(ss, item, ',')) input_vector.push_back(std::stof(item));
                
                std::vector<float> target_vector;
                std::stringstream ss2(target_str);
                while (std::getline(ss2, item, ',')) target_vector.push_back(std::stof(item));

                // Config (reuse default or parse if needed)
                ML::Bayesian::BayesianConfig config; 
                config.use_monte_carlo_dropout = true;

                auto* bayesian = ModelManager::getInstance().getBayesian(input_vector.size(), config);
                
                // Create dataset for single step
                ML::Bayesian::Dataset dataset;
                dataset.input_dim = input_vector.size();
                dataset.output_dim = target_vector.size();
                dataset.add_sample(input_vector.data(), target_vector[0]); // Assuming scalar target for simplicity or modify add_sample

                // Train step
                bayesian->train_epoch(dataset);
                
                json res_json;
                res_json["loss"] = bayesian->compute_loss(dataset);
                res_json["weights"] = bayesian->get_weights();
                res.set_content(res_json.dump(), "application/json");

            } else if (model_name == "generative") {
                auto req_json = json::parse(req.body);
                // VAE trains on input data to reconstruct it
                auto input_str = req_json["inputs"]["input_vector"].get<std::string>();
                
                std::vector<float> input_vector;
                std::stringstream ss(input_str);
                std::string item;
                while (std::getline(ss, item, ',')) input_vector.push_back(std::stof(item));
                
                // Config
                ML::Generative::VAE::Config vae_config;
                vae_config.input_dim = 10;
                vae_config.latent_dim = 2; // Default from run handler
                vae_config.hidden_dim = 5;
                
                auto* vae = ModelManager::getInstance().getVAE(vae_config);
                
                // Train step
                float loss = vae->train_step(input_vector);
                
                json res_json;
                res_json["loss"] = loss;
                res_json["reconstruction_loss"] = vae->get_reconstruction_loss();
                res_json["kl_loss"] = vae->get_kl_loss();
                res.set_content(res_json.dump(), "application/json");

            } else if (model_name == "transformer") {
                auto req_json = json::parse(req.body);
                // Sequence is the input
                auto seq_str = req_json["inputs"]["sequence"].get<std::string>();
                std::vector<float> sequence;
                std::stringstream ss(seq_str);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    if (!item.empty()) sequence.push_back(std::stof(item));
                }

                // Target (next token or same sequence for auto-encoding)
                // If target is not provided, we can assume auto-regressive training (target = shifted input)
                // But for simplicity, let's look for a target field, or use input as target
                std::vector<float> target_seq;
                if (req_json["inputs"].contains("target") && !req_json["inputs"]["target"].is_null()) {
                     auto target_str = req_json["inputs"]["target"].get<std::string>();
                     std::stringstream ss2(target_str);
                     while (std::getline(ss2, item, ',')) {
                         if (!item.empty()) target_seq.push_back(std::stof(item));
                     }
                } else {
                    // Self-supervised: predict next token (simplified to same sequence reconstruction for demo)
                    target_seq = sequence;
                }

                if (sequence.empty()) {
                     throw std::runtime_error("Sequence input is empty.");
                }

                auto* transformer = ModelManager::getInstance().getTransformer(sequence.size());
                
                // Perform a training step (Evolution Strategy or similar)
                float loss = transformer->train_step(sequence, target_seq);

                json res_json;
                res_json["status"] = "trained";
                res_json["loss"] = loss;
                res_json["activations"] = transformer->get_activations(sequence); // Update viz
                res_json["weights"] = transformer->get_weights_structured(); // Update weights viz
                res.set_content(res_json.dump(), "application/json");
            }
            // Add other training handlers here...
            else {
                 res.status = 400;
                 json err; err["error"] = "Training not implemented for this model yet";
                 res.set_content(err.dump(), "application/json");
            }

        } catch (const std::exception& e) {
            res.status = 400;
            json err_json; err_json["error"] = e.what();
            res.set_content(err_json.dump(), "application/json");
        }
    });

    // --- Scenario Endpoints ---

    svr.Get("/scenario/list", [add_cors_headers](const httplib::Request &, httplib::Response &res) {
        add_cors_headers(res);
        auto names = ModelManager::getInstance().getScenarioList();
        json j = names;
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/scenario/start/:name", [add_cors_headers](const httplib::Request &req, httplib::Response &res) {
        add_cors_headers(res);
        auto name = req.path_params.at("name");
        try {
            ModelManager::getInstance().startScenario(name);
            json j; j["status"] = "started"; j["name"] = name;
            res.set_content(j.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 404;
            json j; j["error"] = e.what();
            res.set_content(j.dump(), "application/json");
        }
    });

    svr.Post("/scenario/step", [add_cors_headers](const httplib::Request &, httplib::Response &res) {
        add_cors_headers(res);
        auto* scenario = ModelManager::getInstance().getCurrentScenario();
        if (scenario) {
            auto start = std::chrono::high_resolution_clock::now();
            scenario->step();
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
            json j = scenario->getState();
            j["inference_time_us"] = duration;
            res.set_content(j.dump(), "application/json");
        } else {
            res.status = 400;
            json j; j["error"] = "No scenario running";
            res.set_content(j.dump(), "application/json");
        }
    });

    svr.Get("/scenario/state", [add_cors_headers](const httplib::Request &, httplib::Response &res) {
        add_cors_headers(res);
        auto* scenario = ModelManager::getInstance().getCurrentScenario();
        if (scenario) {
            json j = scenario->getState();
            res.set_content(j.dump(), "application/json");
        } else {
            json j; j["status"] = "idle";
            res.set_content(j.dump(), "application/json");
        }
    });

    svr.Post("/scenario/command", [add_cors_headers](const httplib::Request &req, httplib::Response &res) {
        add_cors_headers(res);
        try {
            auto j = json::parse(req.body);
            std::string cmd = j["command"];
            json data = j.value("data", json::object());
            
            auto* scenario = ModelManager::getInstance().getCurrentScenario();
            if (scenario) {
                scenario->handleCommand(cmd, data);
                json resp; resp["status"] = "ok";
                res.set_content(resp.dump(), "application/json");
            } else {
                res.status = 400;
                json resp; resp["error"] = "No scenario running";
                res.set_content(resp.dump(), "application/json");
            }
        } catch (const std::exception& e) {
            res.status = 400;
            json resp; resp["error"] = e.what();
            res.set_content(resp.dump(), "application/json");
        }
    });

    svr.Options(R"(/.*)", [add_cors_headers](const httplib::Request &, httplib::Response &res) {
        add_cors_headers(res);
        res.status = 204;
    });

    std::cout << "Server listening on http://localhost:8081" << std::endl;
    svr.listen("0.0.0.0", 8081);
}
