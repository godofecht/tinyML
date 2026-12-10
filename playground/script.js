document.addEventListener('DOMContentLoaded', () => {
    const modelList = document.getElementById('model-list');
    const scenarioList = document.getElementById('scenario-list');
    const currentModelTitle = document.getElementById('current-model-title');
    const modelDescription = document.getElementById('model-description');
    const inputArea = document.getElementById('input-area');
    const runButton = document.getElementById('run-button');
    const trainButton = document.getElementById('train-button');
    const loopTrainButton = document.getElementById('loop-train-button');
    const outputContent = document.getElementById('output-content');
    const statusMessage = document.getElementById('status-message');
    const chartCanvas = document.getElementById('output-chart');
    const benchmarkCanvas = document.getElementById('benchmark-chart');
    const lossCanvas = document.getElementById('loss-chart');
    const networkCanvas = document.getElementById('network-canvas');
    const lossTitle = document.getElementById('loss-title');
    const benchmarkTitle = document.getElementById('benchmark-title');

    const API_BASE_URL = (() => {
        const params = new URLSearchParams(window.location.search);
        return params.get('api_url') || 'http://localhost:8081';
    })();

    let currentModel = null;
    let currentScenario = null;
    let outputChart = null;
    let benchmarkChart = null;
    let lossChart = null;
    let lossHistory = [];
    let totalTrainingSteps = 0;
    let lossChartLabel = 'Training Loss';
    let benchmarkTitleLabel = 'Performance Benchmark (Latency in µs)';
    let animationId = null;
    let isRunning = false;
    let isLooping = false;
    let flashStartTime = 0;

    function resizeNetworkCanvas() {
        if (!networkCanvas) return;
        const container = networkCanvas.parentElement;
        networkCanvas.width = container.clientWidth;
        networkCanvas.height = container.clientHeight;
        drawNetwork();
    }

    // Event listener for adding points in Classify 2D
    networkCanvas.addEventListener('mousedown', (e) => {
        if (currentScenario !== 'classify2d') return;
        
        const rect = networkCanvas.getBoundingClientRect();
        const mouseX = e.clientX - rect.left;
        const mouseY = e.clientY - rect.top;
        
        // Map to [-2, 2]
        // In drawing:
        // x pixel = (x_model + 2) / 4 * width
        // y pixel = height - (y_model + 2) / 4 * height
        
        // Inverse:
        // x_model = (mouseX / width) * 4 - 2
        // y_model = ((height - mouseY) / height) * 4 - 2
        
        const width = networkCanvas.width;
        const height = networkCanvas.height;
        
        const x_model = (mouseX / width) * 4 - 2;
        const y_model = ((height - mouseY) / height) * 4 - 2;
        
        const label = e.shiftKey ? 1 : 0;
        
        fetch(`${API_BASE_URL}/scenario/command`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                command: 'add_point',
                data: { x: x_model, y: y_model, label: label }
            })
        });
    });

    window.addEventListener('resize', resizeNetworkCanvas);

    let lastWeights = null;

    function getWeightColor(weight) {
        const magnitude = Math.abs(weight);
        const intensity = Math.min(1, Math.max(0.2, magnitude)); // Min 0.2 alpha for visibility
        
        if (weight > 0) {
            return `rgba(0, 123, 255, ${intensity})`; // Blue
        } else {
            return `rgba(220, 53, 69, ${intensity})`; // Red
        }
    }

    let lastActivations = null;

    function getActivationColor(val) {
        // Map activation value to color intensity
        const intensity = Math.min(Math.abs(val), 1);
        if (val > 0) {
            // White to Red
            const r = 255;
            const gb = Math.floor(255 * (1 - intensity));
            return `rgb(${r}, ${gb}, ${gb})`;
        } else {
            // White to Blue
            const b = 255;
            const rg = Math.floor(255 * (1 - intensity));
            return `rgb(${rg}, ${rg}, ${b})`;
        }
    }

    function drawNetwork(weights, activations) {
        if (!networkCanvas || !currentModel) return;

        const ctx = networkCanvas.getContext('2d');
        const width = networkCanvas.width;
        const height = networkCanvas.height;
        
        ctx.clearRect(0, 0, width, height);

        // Normalize activations for visualization
        let vizActivations = activations;
        if (activations && activations.length > 0 && currentModel.id === 'bayesian') {
             const inputVal = document.getElementById('input_vector')?.value || '0,0';
             const inputVec = inputVal.split(',').map(s => parseFloat(s.trim()) || 0);
             vizActivations = [inputVec, ...activations];
        }
        
        // Define layers based on current model (Dynamic sizing)
        let layers = [];
        if (currentModel.id === 'perceptron') {
            const inputVal = document.getElementById('input_vector')?.value || '0,0';
            const inputSize = inputVal.split(',').filter(s => s.trim()).length || 2;
            layers = [inputSize, 1];
        } else if (currentModel.id === 'bayesian') {
            const inputVal = document.getElementById('input_vector')?.value || '0,0';
            const inputSize = inputVal.split(',').filter(s => s.trim()).length || 2;
            layers = [inputSize, 5, 1];
        } else if (currentModel.id === 'generative') {
            const latentVal = document.getElementById('latent_vector')?.value || '0,0,0';
            const inputSize = latentVal.split(',').filter(s => s.trim()).length || 3;
            layers = [inputSize, 5, 10]; // Latent, Hidden, Output
        } else if (currentModel.id === 'transformer') {
            layers = [4, 4, 4, 4]; 
        }

        // Override layers if activations are provided
        if (vizActivations && vizActivations.length > 0) {
            if (currentModel.id === 'perceptron') {
                layers = vizActivations.map(a => Math.max(0, a.length - 1));
            } else {
                layers = vizActivations.map(a => a.length);
            }
        }

        // Auto-layout calculations
        const layerGap = (width - 100) / Math.max(1, layers.length - 1);
        const startX = 50;
        
        // Find max layer size to determine node radius
        const maxLayerSize = Math.max(...layers);
        const availableH = height - 40; // Top/bottom padding
        // Calculate dynamic radius: fit within height divided by max nodes, but cap at reasonable size
        // spacing * maxLayerSize <= availableH
        // spacing >= 2 * radius + gap
        // So (2 * radius + gap) * maxLayerSize <= availableH
        
        let nodeRadius = Math.min(width, height) / 40; // Initial guess
        let spacing = availableH / Math.max(1, maxLayerSize);
        
        // Adjust radius if spacing is too tight
        if (spacing < nodeRadius * 2.5) {
            nodeRadius = spacing / 2.5;
        }
        // Clamp radius
        nodeRadius = Math.max(2, Math.min(20, nodeRadius));
        
        // Re-calculate spacing based on clamped radius if needed to be prettier
        // But better to use distributed spacing
        
        // Helper to get node position
        function getNodePos(layerIndex, nodeIndex, layerSize) {
            const x = startX + layerIndex * layerGap;
            
            // Distribute nodes vertically centered
            const totalLayerH = (layerSize - 1) * spacing;
            // If layer is small, we can increase spacing up to a limit
            const effectiveSpacing = layerSize > 1 ? Math.min(spacing, 60) : 0;
            const actualTotalH = (layerSize - 1) * effectiveSpacing;
            
            const startY = (height - actualTotalH) / 2;
            const y = startY + nodeIndex * effectiveSpacing;
            return { x, y };
        }

        // Draw connections
        for (let l = 0; l < layers.length - 1; l++) {
            const currentLayerSize = layers[l];
            const nextLayerSize = layers[l + 1];
            
            let layerWeights = null;
            if (weights && weights[l]) {
                layerWeights = weights[l];
            }

            for (let i = 0; i < currentLayerSize; i++) {
                const srcPos = getNodePos(l, i, currentLayerSize);

                for (let j = 0; j < nextLayerSize; j++) {
                    const dstPos = getNodePos(l + 1, j, nextLayerSize);

                    if (layerWeights) {
                        let wVal = 0;
                        if (Array.isArray(layerWeights)) {
                             const idx = i * nextLayerSize + j;
                             if (idx < layerWeights.length) wVal = layerWeights[idx];
                        }
                        ctx.strokeStyle = getWeightColor(wVal);
                        ctx.lineWidth = Math.min(5, Math.abs(wVal) * 2 + 1);
                    } else {
                        ctx.strokeStyle = '#e0e0e0';
                        ctx.lineWidth = 1;
                    }

                    ctx.beginPath();
                    ctx.moveTo(srcPos.x, srcPos.y);
                    ctx.lineTo(dstPos.x, dstPos.y);
                    ctx.stroke();

                    // Animation: moving pulses
                    if (isRunning) {
                        const time = Date.now() / 1000;
                        const offset = (time * 2 + i * 0.2 + j * 0.3) % 1;
                        const pulseX = srcPos.x + (dstPos.x - srcPos.x) * offset;
                        const pulseY = srcPos.y + (dstPos.y - srcPos.y) * offset;

                        ctx.beginPath();
                        ctx.arc(pulseX, pulseY, Math.max(1, nodeRadius / 3), 0, Math.PI * 2);
                        ctx.fillStyle = '#007bff';
                        ctx.fill();
                    }
                }
            }
        }

        // Draw nodes
        for (let l = 0; l < layers.length; l++) {
            const layerSize = layers[l];

            for (let i = 0; i < layerSize; i++) {
                const pos = getNodePos(l, i, layerSize);

                ctx.beginPath();
                ctx.arc(pos.x, pos.y, nodeRadius, 0, Math.PI * 2);
                
                // Color nodes based on activation
                let nodeColor = '#fff';
                if (vizActivations && vizActivations[l] && vizActivations[l][i] !== undefined) {
                    nodeColor = getActivationColor(vizActivations[l][i]);
                }
                
                ctx.fillStyle = nodeColor;
                ctx.fill();
                ctx.strokeStyle = '#333';
                ctx.lineWidth = 2;
                ctx.stroke();
                
                // Show value text inside/near node
                if (vizActivations && vizActivations[l] && vizActivations[l][i] !== undefined) {
                    ctx.fillStyle = '#000';
                    ctx.font = `${Math.max(8, nodeRadius)}px Arial`; // Scale font
                    ctx.textAlign = 'center';
                    // Only draw text if enough space
                    if (nodeRadius > 8) {
                        ctx.fillText(vizActivations[l][i].toFixed(2), pos.x, pos.y + nodeRadius * 0.4);
                    }
                }
            }

            // Layer labels
            const pos = getNodePos(l, 0, layerSize); // Use first node x
            ctx.fillStyle = '#000';
            ctx.font = '12px Arial';
            ctx.textAlign = 'center';
            let label = "Hidden";
            if (l === 0) label = "Input";
            else if (l === layers.length - 1) label = "Output";
            
            if (currentModel.id === 'generative') {
                if (l === 0) label = "Latent";
                if (l === layers.length - 1) label = "Generated";
            }
            
            ctx.fillText(label, pos.x, height - 10);
        }

        if (isRunning || Date.now() - flashStartTime < 500) {
            animationId = requestAnimationFrame(() => drawNetwork(weights, activations)); 
        }
    }


    function updateStatus(text, isError = false) {
        if (!statusMessage) {
            return;
        }
        statusMessage.textContent = text;
        statusMessage.classList.toggle('status-error', Boolean(isError));
    }

    updateStatus(`All requests go to ${API_BASE_URL}`);

    const models = [
        {
            id: 'perceptron',
            name: 'Perceptron',
            description: 'A simple single-layer neural network.',
            inputs: [
                { id: 'input_vector', name: 'Input Vector (comma-separated)', type: 'text', default: '0.5, 0.8' },
                { id: 'target', name: 'Target (for training)', type: 'text', default: '1.0' },
                { id: 'learning_rate', name: 'Learning Rate', type: 'number', default: 0.1 }
            ]
        },
        {
            id: 'bayesian',
            name: 'Bayesian NN',
            description: 'A neural network that uses Bayesian inference to model uncertainty.',
            inputs: [
                { id: 'input_vector', name: 'Input Vector (comma-separated)', type: 'text', default: '0.5, 0.8' },
                { id: 'target', name: 'Target (for training)', type: 'text', default: '1.0' },
                { id: 'dropout_rate', name: 'Dropout Rate', type: 'number', default: 0.1 },
                { id: 'mc_samples', name: 'MC Samples', type: 'number', default: 20 }
            ]
        },
        {
            id: 'generative',
            name: 'Generative Model (VAE)',
            description: 'A Variational Autoencoder that generates data from a latent vector.',
            inputs: [
                { id: 'latent_vector', name: 'Latent Vector (comma-separated)', type: 'text', default: '0.1, 0.2, 0.3' },
                { id: 'latent_dim', name: 'Latent Dimension', type: 'number', default: 3 }
            ]
        },
        {
            id: 'transformer',
            name: 'Streaming Transformer',
            description: 'A real-time transformer model for streaming data.',
            inputs: [
                { id: 'sequence', name: 'Input Sequence (comma-separated)', type: 'text', default: '0.1, 0.2, 0.3, 0.4, 0.5' }
            ]
        }
    ];

    function highlightSelected(modelId) {
        const items = modelList.querySelectorAll('li');
        items.forEach((item) => {
            item.classList.toggle('active', item.dataset.modelId === modelId);
        });
    }

    function loadModels() {
        modelList.innerHTML = '';
        models.forEach((model) => {
            const li = document.createElement('li');
            li.textContent = model.name;
            li.dataset.modelId = model.id;
            li.addEventListener('click', () => selectModel(model.id));
            modelList.appendChild(li);
        });
    }

    function loadScenarios() {
        fetch(`${API_BASE_URL}/scenario/list`)
            .then(res => res.json())
            .then(scenarios => {
                scenarioList.innerHTML = '';
                scenarioList.style.listStyle = 'none'; // Remove bullets
                scenarioList.style.padding = '0';
                
                scenarios.forEach(name => {
                    const li = document.createElement('li');
                    li.style.marginBottom = '5px';
                    
                    const btn = document.createElement('button');
                    btn.textContent = name;
                    btn.dataset.scenarioName = name;
                    btn.className = 'scenario-btn';
                    // Inline styles for now to ensure it looks like a button
                    btn.style.width = '100%';
                    btn.style.padding = '8px 12px';
                    btn.style.textAlign = 'left';
                    btn.style.backgroundColor = '#f8f9fa';
                    btn.style.border = '1px solid #ddd';
                    btn.style.borderRadius = '4px';
                    btn.style.cursor = 'pointer';
                    btn.style.fontSize = '14px';
                    
                    btn.addEventListener('click', () => selectScenario(name));
                    
                    // Hover effect
                    btn.onmouseover = () => btn.style.backgroundColor = '#e2e6ea';
                    btn.onmouseout = () => {
                        if (currentScenario !== name) btn.style.backgroundColor = '#f8f9fa';
                        else btn.style.backgroundColor = '#007bff';
                    };
                    
                    li.appendChild(btn);
                    scenarioList.appendChild(li);
                });
            })
            .catch(err => {
                console.error("Failed to load scenarios:", err);
            });
    }

    function selectScenario(name) {
        currentScenario = name;
        currentModel = null;
        
        // Update UI
        const mItems = modelList.querySelectorAll('li');
        mItems.forEach(item => item.classList.remove('active'));
        
        // Update buttons active state
        const sBtns = scenarioList.querySelectorAll('.scenario-btn');
        sBtns.forEach(btn => {
            if (btn.dataset.scenarioName === name) {
                btn.style.backgroundColor = '#007bff';
                btn.style.color = 'white';
                btn.style.borderColor = '#007bff';
            } else {
                btn.style.backgroundColor = '#f8f9fa';
                btn.style.color = 'black';
                btn.style.borderColor = '#ddd';
            }
        });

        currentModelTitle.textContent = `Scenario: ${name}`;
        modelDescription.textContent = "Real-time simulation. Click 'Loop Run' to visualize.";
        inputArea.innerHTML = '';
        
        // Add specific controls for PINN
         if (name === 'pinn') {
              const div = document.createElement('div');
              div.style.marginTop = '10px';
             
             const label = document.createElement('label');
             label.style.display = 'flex';
             label.style.alignItems = 'center';
             label.style.gap = '8px';
             label.style.cursor = 'pointer';
             
             const checkbox = document.createElement('input');
             checkbox.type = 'checkbox';
             checkbox.checked = true; // Default to true as per C++
             checkbox.id = 'pinn-physics-toggle';
             
             checkbox.addEventListener('change', (e) => {
                 fetch(`${API_BASE_URL}/scenario/command`, {
                     method: 'POST',
                     headers: { 'Content-Type': 'application/json' },
                     body: JSON.stringify({
                         command: 'toggle_physics',
                         data: { enabled: e.target.checked }
                     })
                 }).catch(err => console.error(err));
             });
             
             const span = document.createElement('span');
             span.textContent = "Enable Physics Loss (PINN)";
             span.style.fontWeight = "bold";
             
             label.appendChild(checkbox);
             label.appendChild(span);
             div.appendChild(label);
             
             const desc = document.createElement('p');
             desc.style.fontSize = '12px';
             desc.style.color = '#666';
             desc.style.marginTop = '4px';
             desc.textContent = "When enabled, the network learns from the Heat Equation (Physics). When disabled, it only sees boundary data.";
             div.appendChild(desc);
             
             inputArea.appendChild(div);
        } else if (name === 'classify2d') {
            const div = document.createElement('div');
            div.innerHTML = `
                <p><strong>Controls:</strong> Click to add Red (Class 0), Shift+Click to add Blue (Class 1).</p>
                <button id="clear-points-btn" style="padding: 5px 10px; margin-top: 5px;">Clear Points</button>
            `;
            inputArea.appendChild(div);
            document.getElementById('clear-points-btn').addEventListener('click', () => {
                fetch(`${API_BASE_URL}/scenario/command`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ command: 'clear_points' })
                });
            });
        }
        
        runButton.style.display = 'none';
        trainButton.style.display = 'block'; 
        trainButton.textContent = "Step"; // Reuse train button as Step
        loopTrainButton.style.display = 'block';
        loopTrainButton.textContent = "Loop Run";
        
        // Update Card Titles/Visibility
        document.querySelector('.network-card h3').textContent = "Scenario Visualization";
        
        // Hide/Clear irrelevant charts
        if (outputChart) { outputChart.destroy(); outputChart = null; }
        if (lossChart) { lossChart.destroy(); lossChart = null; }
        if (benchmarkChart) { benchmarkChart.destroy(); benchmarkChart = null; }
        lossHistory = [];
        totalTrainingSteps = 0;
        lossChartLabel = 'Training Loss';
        benchmarkTitleLabel = 'Performance Benchmark (Latency in µs)';
        if (lossTitle) lossTitle.textContent = lossChartLabel;
        if (benchmarkTitle) benchmarkTitle.textContent = benchmarkTitleLabel;
        renderLossChart(null);
        renderBenchmark(0);
        
        // Clear canvases
        const clearCanvas = (id) => {
            const cvs = document.getElementById(id);
            if(cvs) {
                const ctx = cvs.getContext('2d');
                ctx.clearRect(0, 0, cvs.width, cvs.height);
            }
        };
        clearCanvas('loss-chart');
        clearCanvas('benchmark-chart');
        clearCanvas('output-chart');
        
        // Start scenario
        fetch(`${API_BASE_URL}/scenario/start/${name}`, { method: 'POST' })
            .then(res => res.json())
            .then(res => {
                updateStatus(`Scenario ${name} started.`);
                // Get initial state
                return fetch(`${API_BASE_URL}/scenario/state`);
            })
            .then(res => res.json())
            .then(state => {
                renderScenarioState(state);
            })
            .catch(err => {
                updateStatus(`Error starting scenario: ${err.message}`, true);
            });
    }

    function selectModel(modelId) {
        currentModel = models.find((m) => m.id === modelId);
        if (!currentModel) {
            return;
        }
        currentScenario = null;
        
        // Deselect scenarios
        const sItems = scenarioList.querySelectorAll('li');
        sItems.forEach(item => item.classList.remove('active'));

        highlightSelected(modelId);
        currentModelTitle.textContent = currentModel.name;
        modelDescription.textContent = currentModel.description;
        runButton.style.display = 'block';
        trainButton.style.display = 'block';
        trainButton.textContent = "Train Step"; // Reset text
        loopTrainButton.style.display = 'block';
        loopTrainButton.textContent = "Loop Train"; // Reset text
        
        // Reset visualization
        lossHistory = [];
        totalTrainingSteps = 0;
        lossChartLabel = 'Training Loss';
        benchmarkTitleLabel = 'Performance Benchmark (Latency in µs)';
        if (lossTitle) lossTitle.textContent = lossChartLabel;
        if (benchmarkTitle) benchmarkTitle.textContent = benchmarkTitleLabel;
        if (lossChart) {
            lossChart.destroy();
            lossChart = null;
        }
        renderLossChart(null);

        inputArea.innerHTML = '';
        currentModel.inputs.forEach((input) => {
            const label = document.createElement('label');
            label.htmlFor = input.id;
            label.textContent = input.name;

            const inputEl = document.createElement('input');
            inputEl.type = input.type;
            inputEl.id = input.id;
            if (input.default !== undefined) {
                inputEl.value = input.default;
            }

            inputArea.appendChild(label);
            inputArea.appendChild(inputEl);
            // Spacing handled by CSS now
        });

        // Initial draw & Resize
        resizeNetworkCanvas();
        
        // Reset charts
        renderChart(null);
        renderBenchmark(0);

        // Add listeners to update viz on input change
        const inputIds = currentModel.inputs.map(i => i.id);
        inputIds.forEach(id => {
            const el = document.getElementById(id);
            if (el && (id === 'input_vector' || id === 'latent_vector')) {
                el.addEventListener('input', () => drawNetwork(lastWeights));
            }
        });
    }

    function getVisualizationPayload(result) {
        if (!currentModel) {
            return null;
        }

        if (currentModel.id === 'perceptron') {
            const values = Array.isArray(result.output) ? result.output.map(Number) : [];
            if (!values.length) {
                return null;
            }
            return {
                label: 'Perceptron output',
                labels: values.map((_, index) => `Neuron ${index + 1}`),
                data: values
            };
        }

        if (currentModel.id === 'bayesian') {
            const mean = Number(result.mean ?? 0);
            const uncertainty = Number(result.uncertainty ?? 0);
            return {
                label: 'Bayesian stats',
                labels: ['Mean', 'Uncertainty'],
                data: [mean, uncertainty]
            };
        }

        if (currentModel.id === 'generative') {
            const values = Array.isArray(result.output) ? result.output.map(Number) : [];
            if (!values.length) {
                return null;
            }
            return {
                label: 'Generated tensor',
                labels: values.map((_, index) => `Dim ${index + 1}`),
                data: values
            };
        }

        if (currentModel.id === 'transformer') {
            const values = Array.isArray(result.output) ? result.output.map(Number) : [];
            return {
                label: 'Output Logits',
                labels: values.map((_, index) => `Token ${index + 1}`),
                data: values
            };
        }

        return null;
    }

    function renderLossChart(newLoss, label) {
        if (newLoss !== null && newLoss !== undefined && !isNaN(newLoss)) {
            lossHistory.push(newLoss);
            totalTrainingSteps++;
            if (lossHistory.length > 200) lossHistory.shift(); // Keep last 200 points
        }

        if (!lossCanvas) return;
        if (label) {
            lossChartLabel = label;
            if (lossTitle) lossTitle.textContent = label;
        }
        if (typeof Chart === 'undefined') {
            renderLossChartCanvas();
            return;
        }

        const startStep = Math.max(1, totalTrainingSteps - lossHistory.length + 1);
        const labels = lossHistory.map((_, i) => startStep + i);

        if (lossChart) {
            lossChart.data.labels = labels;
            lossChart.data.datasets[0].data = lossHistory;
            lossChart.update();
        } else {
            lossChart = new Chart(lossCanvas, {
                type: 'line',
                data: {
                    labels: labels,
                    datasets: [{
                        label: lossChartLabel,
                        data: lossHistory,
                        borderColor: 'rgb(255, 99, 132)',
                        tension: 0.1,
                        fill: false
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            beginAtZero: true,
                            title: { display: true, text: lossChartLabel }
                        },
                        x: {
                            title: { display: true, text: 'Step' }
                        }
                    },
                    plugins: {
                        legend: { display: false }
                    }
                }
            });
        }
    }

    function renderChart(payload) {
        if (!chartCanvas || typeof Chart === 'undefined') {
            if (outputChart) {
                outputChart.destroy();
                outputChart = null;
            }
            return;
        }

        if (!payload) {
            if (outputChart) {
                outputChart.destroy();
                outputChart = null;
            }
            return;
        }

        const dataset = {
            label: payload.label,
            data: payload.data,
            backgroundColor: 'rgba(54, 162, 235, 0.5)',
            borderColor: 'rgba(54, 162, 235, 1)',
            borderWidth: 1
        };

        if (outputChart) {
            outputChart.data.labels = payload.labels;
            outputChart.data.datasets = [dataset];
            outputChart.update();
        } else {
            outputChart = new Chart(chartCanvas, {
                type: 'bar',
                data: {
                    labels: payload.labels,
                    datasets: [dataset]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            beginAtZero: true
                        }
                    },
                    plugins: {
                        legend: {
                            display: false
                        }
                    }
                }
            });
        }
    }

    function renderBenchmark(myTimeUs, titleLabel) {
        // Reference values (microseconds)
        // These are estimates based on typical performance for similar small models
        const benchmarks = [
            { label: 'TensorFlow Lite', time: 1500, color: 'rgba(255, 99, 132, 0.5)', border: 'rgba(255, 99, 132, 1)' },
            { label: 'RTNeural', time: 350, color: 'rgba(255, 206, 86, 0.5)', border: 'rgba(255, 206, 86, 1)' },
            { label: 'ANIRA', time: 800, color: 'rgba(75, 192, 192, 0.5)', border: 'rgba(75, 192, 192, 1)' },
            { label: 'tinyML (Yours)', time: myTimeUs || 0, color: 'rgba(54, 162, 235, 0.8)', border: 'rgba(54, 162, 235, 1)' }
        ];

        if (!benchmarkCanvas) return;
        if (titleLabel) {
            benchmarkTitleLabel = titleLabel;
            if (benchmarkTitle) benchmarkTitle.textContent = titleLabel;
        }
        if (typeof Chart === 'undefined') {
            renderBenchmarkCanvas(benchmarks);
            return;
        }

        const labels = benchmarks.map(b => b.label);
        const data = benchmarks.map(b => b.time);
        const backgroundColors = benchmarks.map(b => b.color);
        const borderColors = benchmarks.map(b => b.border);

        if (benchmarkChart) {
            benchmarkChart.data.datasets[0].data = data;
            benchmarkChart.update();
        } else {
            benchmarkChart = new Chart(benchmarkCanvas, {
                type: 'bar',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Inference Time (µs)',
                        data: data,
                        backgroundColor: backgroundColors,
                        borderColor: borderColors,
                        borderWidth: 1
                    }]
                },
                options: {
                    indexAxis: 'y', // Horizontal bar chart
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: {
                            beginAtZero: true,
                            title: {
                                display: true,
                                text: 'Time (microseconds) - Lower is Better'
                            }
                        }
                    },
                    plugins: {
                        legend: {
                            display: false
                        }
                    }
                }
            });
        }
    }

    function resizeChartCanvas(canvas) {
        if (!canvas || !canvas.parentElement) return;
        const width = canvas.parentElement.clientWidth || canvas.width;
        const height = canvas.parentElement.clientHeight || canvas.height;
        if (width > 0 && height > 0) {
            canvas.width = width;
            canvas.height = height;
        }
    }

    function renderLossChartCanvas() {
        resizeChartCanvas(lossCanvas);
        const ctx = lossCanvas.getContext('2d');
        const width = lossCanvas.width;
        const height = lossCanvas.height;
        ctx.clearRect(0, 0, width, height);

        const padding = 30;
        const chartW = width - padding * 2;
        const chartH = height - padding * 2;

        ctx.strokeStyle = '#333';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padding, padding);
        ctx.lineTo(padding, padding + chartH);
        ctx.lineTo(padding + chartW, padding + chartH);
        ctx.stroke();

        if (lossHistory.length < 2) return;

        const minVal = Math.min(...lossHistory);
        const maxVal = Math.max(...lossHistory);
        const range = maxVal - minVal || 1;

        ctx.strokeStyle = 'rgb(255, 99, 132)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        lossHistory.forEach((val, i) => {
            const x = padding + (i / (lossHistory.length - 1)) * chartW;
            const y = padding + chartH - ((val - minVal) / range) * chartH;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();
    }

    function renderBenchmarkCanvas(benchmarks) {
        resizeChartCanvas(benchmarkCanvas);
        const ctx = benchmarkCanvas.getContext('2d');
        const width = benchmarkCanvas.width;
        const height = benchmarkCanvas.height;
        ctx.clearRect(0, 0, width, height);

        const padding = 30;
        const chartW = width - padding * 2;
        const chartH = height - padding * 2;
        const barGap = 10;
        const barH = Math.max(12, (chartH - barGap * (benchmarks.length - 1)) / benchmarks.length);
        const maxTime = Math.max(...benchmarks.map(b => b.time), 1);

        ctx.font = '12px Arial';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';

        benchmarks.forEach((b, i) => {
            const y = padding + i * (barH + barGap);
            const barW = (b.time / maxTime) * chartW;
            ctx.fillStyle = b.color;
            ctx.fillRect(padding, y, barW, barH);
            ctx.strokeStyle = b.border;
            ctx.strokeRect(padding, y, barW, barH);
            ctx.fillStyle = '#222';
            ctx.fillText(`${b.label} (${Math.round(b.time)}µs)`, padding + 4, y + barH / 2);
        });
    }

    runButton.addEventListener('click', async () => {
        if (!currentModel) {
            return;
        }

        const inputs = {};
        currentModel.inputs.forEach((input) => {
            const inputEl = document.getElementById(input.id);
            if (inputEl) {
                inputs[input.id] = inputEl.value;
            }
        });

        updateStatus(`Running Inference on ${currentModel.name}…`);
        outputContent.textContent = 'Running Inference…';
        
        // Start animation
        isRunning = true;
        if (animationId) cancelAnimationFrame(animationId);
        drawNetwork(lastWeights); // Keep existing weights during animation

        try {
            const response = await fetch(`${API_BASE_URL}/run/${currentModel.id}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ inputs }),
                mode: 'cors'
            });

            if (!response.ok) {
                const errorBody = await response.text();
                throw new Error(`${response.status} ${response.statusText}: ${errorBody}`);
            }

            const result = await response.json();
            outputContent.textContent = JSON.stringify(result, null, 2);
            updateStatus(`Inference succeeded. Time: ${result.inference_time_us}µs`);
            const payload = getVisualizationPayload(result);
            renderChart(payload);
            renderBenchmark(result.inference_time_us);
            
            // Update weights and activations
            if (result.weights) {
                lastWeights = result.weights;
                flashStartTime = Date.now();
            }
            if (result.activations) {
                lastActivations = result.activations;
            }
            drawNetwork(lastWeights, lastActivations);

        } catch (error) {
            outputContent.textContent = `Error: ${error.message}`;
            updateStatus(`Backend error: ${error.message}`, true);
            renderChart(null);
            renderBenchmark(null);
        } finally {
            // Stop animation after a short delay
            setTimeout(() => {
                isRunning = false;
                if (animationId) cancelAnimationFrame(animationId);
                animationId = null;
                drawNetwork(lastWeights, lastActivations);
            }, 1000);
        }
    });

    async function runTrainingStep(keepAnimating = false) {
        if (!currentModel) return;

        const inputs = {};
        currentModel.inputs.forEach((input) => {
            const inputEl = document.getElementById(input.id);
            if (inputEl) inputs[input.id] = inputEl.value;
        });

        updateStatus(`Training ${currentModel.name}… (Updating weights)`);
        outputContent.textContent = 'Training…';
        
        // Start animation
        isRunning = true;
        if (animationId) cancelAnimationFrame(animationId);
        drawNetwork(lastWeights, lastActivations);

        try {
            const response = await fetch(`${API_BASE_URL}/train/${currentModel.id}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ inputs }),
                mode: 'cors'
            });

            if (!response.ok) {
                const errorBody = await response.text();
                throw new Error(`${response.status} ${response.statusText}: ${errorBody}`);
            }

            const result = await response.json();
            outputContent.textContent = JSON.stringify(result, null, 2);
            updateStatus(`Training Step Completed.`);

            if (result.weights) {
                lastWeights = result.weights;
                flashStartTime = Date.now();
            }
            if (result.activations) {
                lastActivations = result.activations;
            }
            
            if (result.loss !== undefined) {
                renderLossChart(result.loss);
            }
            
            drawNetwork(lastWeights, lastActivations);

        } catch (error) {
            outputContent.textContent = `Training Error: ${error.message}`;
            updateStatus(`Training failed: ${error.message}`, true);
        } finally {
            if (!keepAnimating) {
                setTimeout(() => {
                    isRunning = false;
                    if (animationId) cancelAnimationFrame(animationId);
                    animationId = null;
                    drawNetwork(lastWeights, lastActivations);
                }, 500);
            }
        }
    }

    function renderScenarioState(state) {
        if (!currentScenario) return;
        
        // Avoid dumping full JSON text which looks "pure text"
        // Just show a status summary
        let summary = `Scenario: ${currentScenario}\n`;
        if (state.steps !== undefined) summary += `Step: ${state.steps}\n`;
        if (state.time !== undefined) summary += `Time: ${state.time.toFixed(3)}\n`;
        if (state.loss !== undefined) {
            const label = state.loss_label || 'Metric';
            summary += `${label}: ${state.loss.toFixed(6)}\n`;
        }
        if (state.true_label !== undefined && state.prediction_probs) {
            const probs = state.prediction_probs.map(p => Number(p).toFixed(3)).join(', ');
            summary += `Label: ${state.true_label} | Probs: [${probs}]\n`;
        }
        outputContent.textContent = summary;
        if (state.loss !== undefined) {
            renderLossChart(state.loss, state.loss_label);
        }
        if (state.inference_time_us !== undefined) {
            renderBenchmark(state.inference_time_us);
        }
        
        // Custom visualization per scenario
        const ctx = networkCanvas.getContext('2d');
        const width = networkCanvas.width;
        const height = networkCanvas.height;
        ctx.clearRect(0, 0, width, height);
        
        // Helper for drawing charts on canvas
        const drawLineChart = (title, datasets, xLabels) => {
             const padding = 40;
             const chartW = width - 2 * padding;
             const chartH = height - 2 * padding;
             const startX = padding;
             const startY = height - padding;
             
             // Find min/max y
             let minY = Infinity, maxY = -Infinity;
             datasets.forEach(ds => {
                 ds.data.forEach(v => {
                     if (v !== null && v !== undefined) {
                         if (v < minY) minY = v;
                         if (v > maxY) maxY = v;
                     }
                 });
             });
             // Add margin
             const range = maxY - minY || 1;
             minY -= range * 0.1;
             maxY += range * 0.1;
             
             // Draw Axes
             ctx.strokeStyle = "#000";
             ctx.lineWidth = 2;
             ctx.beginPath();
             ctx.moveTo(startX, padding);
             ctx.lineTo(startX, startY);
             ctx.lineTo(startX + chartW, startY);
             ctx.stroke();
             
             // Title
             ctx.fillStyle = "#000";
             ctx.font = "16px Arial";
             ctx.textAlign = "center";
             ctx.fillText(title, width/2, padding - 10);
             
             // Draw Datasets
             datasets.forEach((ds, idx) => {
                 ctx.strokeStyle = ds.color || "blue";
                 ctx.lineWidth = 2;
                 ctx.beginPath();
                 
                 let first = true;
                 ds.data.forEach((val, i) => {
                     if (val === null || val === undefined) return;
                     const x = startX + (i / (ds.data.length - 1)) * chartW;
                     const y = startY - ((val - minY) / (maxY - minY)) * chartH;
                     
                     if (first) { ctx.moveTo(x, y); first = false; }
                     else ctx.lineTo(x, y);
                 });
                 ctx.stroke();
                 
                 // Legend
                 ctx.fillStyle = ds.color || "blue";
                 ctx.textAlign = "left";
                 ctx.fillText(ds.label, startX + 20, padding + 20 + idx * 20);
             });
        };

        if (currentScenario === 'physics_informed_demo' || currentScenario === 'production_api_demo') {
            ctx.fillStyle = "#000";
            ctx.textAlign = "center";
            ctx.font = "18px Arial";
            ctx.fillText("Example Demo", width / 2, 40);
            ctx.font = "14px Arial";
            const lines = [];
            if (state.stage) lines.push(`Stage: ${state.stage}`);
            if (state.final_loss !== undefined) lines.push(`Final Loss: ${state.final_loss.toFixed(6)}`);
            if (state.training_time_ms !== undefined) lines.push(`Training: ${state.training_time_ms.toFixed(1)} ms`);
            if (state.latency_ms !== undefined) lines.push(`Latency: ${state.latency_ms.toFixed(3)} ms`);
            if (state.avg_latency_ms !== undefined) lines.push(`Avg Latency: ${state.avg_latency_ms.toFixed(3)} ms`);
            if (state.converged !== undefined) lines.push(`Converged: ${state.converged ? 'Yes' : 'No'}`);
            lines.forEach((line, idx) => {
                ctx.fillText(line, width / 2, 80 + idx * 20);
            });
        }
        else if (currentScenario === 'classify2d') {
            // Draw Heatmap
            const res = state.heatmap_res || 20;
            const cellW = width / res;
            const cellH = height / res;
            
            if (state.heatmap) {
                state.heatmap.forEach((val, i) => {
                    const r = Math.floor(i / res);
                    const c = i % res;
                    
                    // x, y from 0 to res-1
                    // draw rect
                    
                    // Color mapping: 0 -> Red, 1 -> Blue
                    // Val is output of NN. If linear, could be <0 or >1.
                    // Clamp to 0-1 for visualization
                    let v = Math.max(0, Math.min(1, val));
                    
                    // Interpolate color: Red (255, 0, 0) to Blue (0, 0, 255)
                    // Or simpler: Red background with varying alpha? 
                    // Let's do Red to Blue.
                    // White at 0.5?
                    // 0: Red, 0.5: White, 1: Blue
                    
                    let r_val, g_val, b_val;
                    if (v < 0.5) {
                        // Red to White
                        // v=0 -> 255,0,0
                        // v=0.5 -> 255,255,255
                        r_val = 255;
                        g_val = Math.floor(255 * (v * 2));
                        b_val = Math.floor(255 * (v * 2));
                    } else {
                        // White to Blue
                        // v=0.5 -> 255,255,255
                        // v=1.0 -> 0,0,255
                        r_val = Math.floor(255 * (2 - v * 2));
                        g_val = Math.floor(255 * (2 - v * 2));
                        b_val = 255;
                    }
                    
                    ctx.fillStyle = `rgb(${r_val},${g_val},${b_val})`;
                    
                    // Note: y in grid is typically row, which corresponds to y-coordinate.
                    // My backend logic: y goes from -2 to 2 as i goes from 0 to res.
                    // Screen y goes 0 to height (top to bottom).
                    // So row 0 (y=-2) should be at bottom?
                    // Backend: y = i/(res-1)*4 - 2.
                    // If i=0, y=-2.
                    // If I want y=-2 at bottom, I need to draw at y_screen = height - ...
                    
                    // Actually, let's just draw row i at screen y corresponding to i.
                    // If backend generates y from -2 to 2, and i=0 is y=-2.
                    // If I draw i=0 at top, then top is y=-2. That's inverted.
                    // So I should draw row i at bottom.
                    
                    const y_screen = height - (r + 1) * cellH; 
                    const x_screen = c * cellW;
                    
                    ctx.fillRect(x_screen, y_screen, cellW, cellH);
                });
            }
            
            // Draw Points
            if (state.points) {
                state.points.forEach(p => {
                    const x_px = (p.x + 2) / 4 * width;
                    const y_px = height - (p.y + 2) / 4 * height;
                    
                    ctx.beginPath();
                    ctx.arc(x_px, y_px, 5, 0, 2 * Math.PI);
                    ctx.fillStyle = p.label === 0 ? 'red' : 'blue';
                    ctx.fill();
                    ctx.strokeStyle = 'white';
                    ctx.stroke();
                });
            }
        }
        else if (currentScenario === 'cartpole') {
            // Visualize CartPole
            const x = state.x;
            const theta = state.theta;
            
            const scale = 100;
            const centerX = width / 2;
            const centerY = height * 0.7;
            
            const cartX = centerX + x * scale;
            const cartY = centerY;
            const cartW = 50;
            const cartH = 30;
            
            // Draw Track
            ctx.strokeStyle = "#888";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(0, centerY + 20);
            ctx.lineTo(width, centerY + 20);
            ctx.stroke();

            // Draw Cart
            ctx.fillStyle = "#333";
            ctx.fillRect(cartX - cartW/2, cartY - cartH/2, cartW, cartH);
            
            // Draw Pole
            const poleLen = 100;
            const poleX = cartX + Math.sin(theta) * poleLen;
            const poleY = cartY - Math.cos(theta) * poleLen;
            
            ctx.strokeStyle = "#d63384";
            ctx.lineWidth = 6;
            ctx.beginPath();
            ctx.moveTo(cartX, cartY);
            ctx.lineTo(poleX, poleY);
            ctx.stroke();
            
            // Pivot point
            ctx.fillStyle = "#d63384";
            ctx.beginPath();
            ctx.arc(cartX, cartY, 5, 0, Math.PI*2);
            ctx.fill();
            
            // Info
            ctx.fillStyle = "#000";
            ctx.font = "14px Arial";
            ctx.textAlign = "left";
            ctx.fillText(`Step: ${state.steps}`, 10, 20);
            ctx.fillText(`Action: ${state.action === 0 ? 'Left' : 'Right'}`, 10, 40);
            ctx.fillText(`Angle: ${(theta * 180 / Math.PI).toFixed(1)}°`, 10, 60);
        }
        else if (currentScenario === 'pinn') {
            // Heat Equation: Draw on Canvas instead of Chart.js
            drawLineChart("Heat Equation: 1D Diffusion", [
                { label: "Ground Truth", data: state.u_truth, color: "green" },
                { label: "Prediction (PINN)", data: state.u_pred, color: "blue" }
            ]);
            ctx.textAlign = "left";
            ctx.fillStyle = "#000";
            ctx.font = "14px Arial";
            ctx.fillText(`Time: ${state.time.toFixed(3)}`, 10, height - 30);
            
            const modeText = state.physics_mode ? "ON" : "OFF";
            const modeColor = state.physics_mode ? "green" : "red";
            ctx.fillStyle = "#000";
            ctx.fillText(`Physics Mode: `, 10, height - 10);
            ctx.fillStyle = modeColor;
            ctx.fillText(modeText, 110, height - 10);
            
            // Sync checkbox if it exists (in case state changed from backend or init)
            const checkbox = document.getElementById('pinn-physics-toggle');
            if (checkbox && state.physics_mode !== undefined) {
                // Only update if different to avoid event loops or cursor jumps (though it's a checkbox)
                if (checkbox.checked !== state.physics_mode) {
                    checkbox.checked = state.physics_mode;
                }
            }
        }
        else if (currentScenario === 'traffic') {
            // Graph visualization
            const nodes = state.positions;
            const congestion = state.congestion;
            const edges = state.edges;
            
            // Scale positions to canvas
            const scale = Math.min(width, height) / 4;
            const offsetX = width / 2 - scale; // Center it
            const offsetY = height / 2 - scale;
            
            // Draw edges
            ctx.strokeStyle = "#ccc";
            ctx.lineWidth = 4;
            edges.forEach(e => {
                const n1 = nodes[e[0]];
                const n2 = nodes[e[1]];
                ctx.beginPath();
                ctx.moveTo(offsetX + n1[0]*scale, offsetY + n1[1]*scale);
                ctx.lineTo(offsetX + n2[0]*scale, offsetY + n2[1]*scale);
                ctx.stroke();
            });
            
            // Draw nodes
            nodes.forEach((n, i) => {
                const cx = offsetX + n[0]*scale;
                const cy = offsetY + n[1]*scale;
                const val = congestion[i];
                
                // Color by congestion (Green -> Red)
                // 0.0 -> Green, 1.0 -> Red
                const r = Math.floor(val * 255);
                const g = Math.floor((1-val) * 255);
                
                ctx.beginPath();
                ctx.arc(cx, cy, 20, 0, Math.PI*2);
                ctx.fillStyle = `rgb(${r}, ${g}, 0)`;
                ctx.fill();
                ctx.lineWidth = 2;
                ctx.strokeStyle = "#333";
                ctx.stroke();
                
                ctx.fillStyle = "#fff";
                ctx.font = "bold 12px Arial";
                ctx.textAlign = "center";
                ctx.fillText(val.toFixed(1), cx, cy+4);
            });
            
            ctx.fillStyle = "#000";
            ctx.textAlign = "left";
            ctx.fillText("Traffic Congestion Map", 10, 20);
        }
        else if (currentScenario === 'forecast') {
            // Time series with Quantiles
            const hist = state.history;
            const pred = state.prediction;
            const p10 = state.p10 || [];
            const p90 = state.p90 || [];
            
            // Coordinate system
            const padding = 40;
            const chartW = width - 2 * padding;
            const chartH = height - 2 * padding;
            const startX = padding;
            const startY = height - padding;
            
            // Determine range
            let allValues = [...hist, ...pred, ...p10, ...p90];
            let minVal = Math.min(...allValues);
            let maxVal = Math.max(...allValues);
            let range = maxVal - minVal || 1;
            minVal -= range * 0.1;
            maxVal += range * 0.1;
            
            const mapX = (idx, total) => startX + (idx / (total - 1)) * chartW;
            const mapY = (val) => startY - ((val - minVal) / (maxVal - minVal)) * chartH;
            
            const totalLen = hist.length + pred.length;
            
            // Draw Axes
            ctx.strokeStyle = "#000";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(startX, padding);
            ctx.lineTo(startX, startY);
            ctx.lineTo(startX + chartW, startY);
            ctx.stroke();
            
            // Title
            ctx.fillStyle = "#000";
            ctx.font = "16px Arial";
            ctx.textAlign = "center";
            ctx.fillText("Probabilistic Forecast (Quantiles)", width/2, padding - 10);

            // Draw Confidence Interval (P10-P90)
            if (p10.length > 0 && p90.length > 0) {
                ctx.fillStyle = "rgba(255, 0, 0, 0.2)";
                ctx.beginPath();
                
                // Top edge (P90)
                // Starts at end of history
                let startIdx = hist.length;
                
                // Move to start of prediction
                ctx.moveTo(mapX(startIdx - 1, totalLen), mapY(hist[hist.length-1]));
                
                for(let i=0; i<p90.length; ++i) {
                    ctx.lineTo(mapX(startIdx + i, totalLen), mapY(p90[i]));
                }
                
                // Bottom edge (P10) - reverse
                for(let i=p10.length-1; i>=0; --i) {
                    ctx.lineTo(mapX(startIdx + i, totalLen), mapY(p10[i]));
                }
                
                // Close back to start
                ctx.lineTo(mapX(startIdx - 1, totalLen), mapY(hist[hist.length-1]));
                ctx.fill();
            }

            // Draw History
            ctx.strokeStyle = "black";
            ctx.lineWidth = 2;
            ctx.beginPath();
            hist.forEach((val, i) => {
                const x = mapX(i, totalLen);
                const y = mapY(val);
                if (i===0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            });
            ctx.stroke();
            
            // Draw Prediction Mean
            ctx.strokeStyle = "red";
            ctx.setLineDash([5, 5]);
            ctx.beginPath();
            // Start from last history point to connect
            ctx.moveTo(mapX(hist.length-1, totalLen), mapY(hist[hist.length-1]));
            pred.forEach((val, i) => {
                const x = mapX(hist.length + i, totalLen);
                const y = mapY(val);
                ctx.lineTo(x, y);
            });
            ctx.stroke();
            ctx.setLineDash([]);
            
            // Legend
            ctx.fillStyle = "black";
            ctx.fillText("History", startX + 30, padding + 20);
            ctx.fillStyle = "red";
            ctx.fillText("Forecast (Mean)", startX + 30, padding + 40);
            ctx.fillStyle = "rgba(255, 0, 0, 0.5)";
            ctx.fillText("P10-P90 Uncertainty", startX + 30, padding + 60);
        }
        else if (currentScenario === 'bayesian_reg') {
            const pts = state.points;
            const curveX = state.curve_x;
            const curveMean = state.curve_mean;
            const curveStd = state.curve_std;
            
            // Coordinate system: x[-3, 3] -> width, y[-3, 3] -> height
            const xRange = 6;
            const yRange = 6;
            const mapX = (x) => (x + 3) / xRange * width;
            const mapY = (y) => height - (y + 3) / yRange * height;
            
            // Draw uncertainty band
            ctx.fillStyle = "rgba(100, 100, 255, 0.2)";
            ctx.beginPath();
            // Top edge
            for(let i=0; i<curveX.length; ++i) {
                const x = mapX(curveX[i]);
                const y = mapY(curveMean[i] + curveStd[i]);
                if (i==0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            }
            // Bottom edge (reverse)
            for(let i=curveX.length-1; i>=0; --i) {
                const x = mapX(curveX[i]);
                const y = mapY(curveMean[i] - curveStd[i]);
                ctx.lineTo(x, y);
            }
            ctx.fill();
            
            // Draw mean line
            ctx.strokeStyle = "blue";
            ctx.lineWidth = 2;
            ctx.beginPath();
            for(let i=0; i<curveX.length; ++i) {
                const x = mapX(curveX[i]);
                const y = mapY(curveMean[i]);
                if (i==0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            }
            ctx.stroke();
            
            // Draw points
            ctx.fillStyle = "red";
            pts.forEach(p => {
                ctx.beginPath();
                ctx.arc(mapX(p[0]), mapY(p[1]), 4, 0, Math.PI*2);
                ctx.fill();
            });
            
            ctx.fillStyle = "#000";
            ctx.textAlign = "left";
            ctx.fillText("Bayesian Regression (Uncertainty)", 10, 20);
        }
        else if (currentScenario === 'attention') {
            const history = state.history;
            const attn = state.attention;
            
            // Layout: Top 60% Signal, Bottom 40% Heatmap
            const padding = 40;
            const signalH = height * 0.6;
            const heatH = height * 0.2;
            const startX = padding;
            const endX = width - padding;
            const chartW = endX - startX;
            
            // Min/Max for signal
            let minVal = Math.min(...history);
            let maxVal = Math.max(...history);
            let range = maxVal - minVal || 1;
            minVal -= range * 0.1;
            maxVal += range * 0.1;
            
            const mapX = (idx) => startX + (idx / (history.length - 1)) * chartW;
            const mapY = (val) => (signalH - padding) - ((val - minVal) / (maxVal - minVal)) * (signalH - 2*padding) + padding;

            // Draw Signal
            ctx.strokeStyle = "#333";
            ctx.lineWidth = 2;
            ctx.beginPath();
            history.forEach((val, i) => {
                const x = mapX(i);
                const y = mapY(val);
                if (i===0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            });
            ctx.stroke();
            
            // Draw Query Point (Last)
            const lastIdx = history.length - 1;
            const qX = mapX(lastIdx);
            const qY = mapY(history[lastIdx]);
            
            ctx.fillStyle = "blue";
            ctx.beginPath();
            ctx.arc(qX, qY, 6, 0, Math.PI*2);
            ctx.fill();
            ctx.fillText("Query", qX - 20, qY - 10);

            // Draw Attention Lines & Heatmap
            const heatY = signalH + 20;
            const cellW = chartW / (history.length - 1); // -1: the last point is the query, and the earlier points are the keys.
            // Actually attention is usually over context. In our C++ we attend to all previous points.
            // attn size is history.size() - 1.
            
            for(let i=0; i<attn.length; ++i) {
                const weight = attn[i];
                const intensity = Math.min(1.0, weight * 5.0); // Amplify for visibility
                
                // Heatmap Cell
                const c = Math.floor((1.0 - intensity) * 255);
                ctx.fillStyle = `rgb(255, ${c}, ${c})`; // White to Red
                ctx.fillRect(startX + i*cellW, heatY, cellW, heatH);
                ctx.strokeStyle = "#eee";
                ctx.strokeRect(startX + i*cellW, heatY, cellW, heatH);
                
                // Connection Line (Curved?)
                if (weight > 0.01) {
                    const kX = mapX(i);
                    const kY = mapY(history[i]);
                    
                    ctx.strokeStyle = `rgba(255, 0, 0, ${intensity * 0.8})`;
                    ctx.lineWidth = intensity * 4;
                    ctx.beginPath();
                    ctx.moveTo(qX, qY);
                    // Quadratic curve for style
                    ctx.quadraticCurveTo((qX + kX)/2, height/2, kX, kY);
                    ctx.stroke();
                }
            }
            
            ctx.fillStyle = "#000";
            ctx.textAlign = "center";
            ctx.font = "16px Arial";
            ctx.fillText("Time-Series Transformer Attention", width/2, 20);
            ctx.font = "12px Arial";
            ctx.fillText("Red lines show attention from current state (Query) to past states (Keys)", width/2, 40);
        }
        else if (currentScenario === 'pong') {
            const ball = state.ball;
            const paddleL = state.paddle_left;
            const paddleR = state.paddle_right;
            const score = state.score;
            
            // Field
            const pad = 20;
            const fieldW = width - 2*pad;
            const fieldH = height - 2*pad;
            const sx = pad;
            const sy = pad;
            
            ctx.fillStyle = "#000";
            ctx.fillRect(sx, sy, fieldW, fieldH);
            
            // Center Line
            ctx.strokeStyle = "#fff";
            ctx.setLineDash([5, 15]);
            ctx.beginPath();
            ctx.moveTo(sx + fieldW/2, sy);
            ctx.lineTo(sx + fieldW/2, sy + fieldH);
            ctx.stroke();
            ctx.setLineDash([]);
            
            // Paddles
            const pW = 10;
            const pH = fieldH * 0.2; // 0.2 from C++
            
            // Left
            ctx.fillStyle = "#fff";
            ctx.fillRect(sx + 10, sy + paddleL*fieldH - pH/2, pW, pH);
            
            // Right
            ctx.fillRect(sx + fieldW - 10 - pW, sy + paddleR*fieldH - pH/2, pW, pH);
            
            // Ball
            ctx.beginPath();
            ctx.arc(sx + ball[0]*fieldW, sy + ball[1]*fieldH, 6, 0, Math.PI*2);
            ctx.fill();
            
            // Score
            ctx.font = "30px Arial";
            ctx.fillText(score[0], sx + fieldW/4, sy + 40);
            ctx.fillText(score[1], sx + 3*fieldW/4, sy + 40);
        }
        else if (currentScenario === 'cnn') {
            const img = state.image;
            const filter = state.filter;
            const feat = state.feature_map;
            const pos = state.current_pos; // [r, c]
            
            // Layout: Image (Left), Filter (Center), Feature Map (Right)
            const blkSize = Math.min(width, height) / 12;

            const normalizeMatrix = (data) => {
                let minVal = Infinity;
                let maxVal = -Infinity;
                data.forEach(row => row.forEach(v => {
                    if (v < minVal) minVal = v;
                    if (v > maxVal) maxVal = v;
                }));
                const range = maxVal - minVal || 1;
                return data.map(row => row.map(v => (v - minVal) / range));
            };

            const drawGrid = (data, ox, oy, label, hlR=-1, hlC=-1) => {
                const normalized = normalizeMatrix(data);
                const rows = data.length;
                const cols = data[0].length;
                
                ctx.fillStyle = "#000";
                ctx.textAlign = "center";
                ctx.font = "14px Arial";
                ctx.fillText(label, ox + (cols*blkSize)/2, oy - 10);
                
                for(let i=0; i<rows; ++i) {
                    for(let j=0; j<cols; ++j) {
                        const val = normalized[i][j];
                        const c = Math.floor((1-val)*255);
                        ctx.fillStyle = `rgb(${c}, ${c}, ${c})`;
                        ctx.fillRect(ox + j*blkSize, oy + i*blkSize, blkSize, blkSize);
                        ctx.strokeStyle = "#888";
                        ctx.strokeRect(ox + j*blkSize, oy + i*blkSize, blkSize, blkSize);
                        
                        if (i >= hlR && i < hlR+3 && j >= hlC && j < hlC+3) {
                            ctx.strokeStyle = "red";
                            ctx.lineWidth = 2;
                            ctx.strokeRect(ox + j*blkSize, oy + i*blkSize, blkSize, blkSize);
                            ctx.lineWidth = 1;
                        }
                    }
                }
            };
            
            const startY = (height - 8*blkSize)/2;
            
            // Input Image
            drawGrid(img, 20, startY, "Input (8x8)", pos[0], pos[1]);
            
            // Filter
            const filterX = 20 + 8*blkSize + 20;
            drawGrid(filter, filterX, startY + 2*blkSize, "Filter (3x3)");
            
            // Feature Map
            const featX = filterX + 3*blkSize + 20;
            // Feature map is 6x6
            // Highlight the pixel being computed
            const featRows = feat.length;
            const featCols = feat[0].length;
             
            ctx.fillStyle = "#000";
            ctx.textAlign = "center";
            ctx.fillText("Feature Map (6x6)", featX + (featCols*blkSize)/2, startY - 10);
            
            for(let i=0; i<featRows; ++i) {
                for(let j=0; j<featCols; ++j) {
                    const val = feat[i][j];
                    // Normalize for display (approx 0-3 range)
                    const nVal = Math.min(1.0, val / 3.0);
                    const c = Math.floor((1-nVal)*255);
                    ctx.fillStyle = `rgb(${c}, ${c}, ${c})`;
                    ctx.fillRect(featX + j*blkSize, startY + i*blkSize, blkSize, blkSize);
                    ctx.strokeStyle = "#888";
                    ctx.strokeRect(featX + j*blkSize, startY + i*blkSize, blkSize, blkSize);
                    
                    if (i === pos[0] && j === pos[1]) {
                        ctx.strokeStyle = "blue";
                        ctx.lineWidth = 3;
                        ctx.strokeRect(featX + j*blkSize, startY + i*blkSize, blkSize, blkSize);
                        ctx.lineWidth = 1;
                    }
                }
            }

            // FC Layer Visualization
            if (state.fc_weights && state.flattened) {
                const fcX = featX + featCols*blkSize + 60;
                const weights = state.fc_weights;
                const outNodes = [
                    {x: fcX + 80, y: startY + 2*blkSize, label: "0 (X)"}, 
                    {x: fcX + 80, y: startY + 5*blkSize, label: "1 (+)"}
                ];

                ctx.textAlign = "left";
                outNodes.forEach((node, k) => {
                    // Connections from Feature Map
                    for(let i=0; i<36; ++i) {
                        const r = Math.floor(i/6);
                        const c = i%6;
                        const srcX = featX + c*blkSize + blkSize/2;
                        const srcY = startY + r*blkSize + blkSize/2;
                        
                        const w = weights[k][i];
                        if (Math.abs(w) > 0.05) { // Threshold
                            ctx.beginPath();
                            ctx.moveTo(srcX, srcY);
                            ctx.lineTo(node.x - 15, node.y);
                            ctx.strokeStyle = w > 0 ? `rgba(255, 100, 100, ${Math.abs(w)})` : `rgba(100, 100, 255, ${Math.abs(w)})`;
                            ctx.lineWidth = Math.min(2, Math.abs(w)*3);
                            ctx.stroke();
                        }
                    }

                    // Node
                    ctx.beginPath();
                    ctx.arc(node.x, node.y, 15, 0, Math.PI*2);
                    ctx.fillStyle = k === state.true_label ? "#aaf" : "#eee";
                    ctx.fill();
                    ctx.strokeStyle = "#000";
                    ctx.lineWidth = 2;
                    ctx.stroke();
                    ctx.lineWidth = 1;

                    ctx.fillStyle = "#000";
                    ctx.fillText(node.label, node.x + 20, node.y + 5);

                    // Probability Bar
                    if (state.prediction_probs) {
                        const prob = state.prediction_probs[k];
                        ctx.fillStyle = "#ddd";
                        ctx.fillRect(node.x + 70, node.y - 10, 100, 20);
                        ctx.fillStyle = "rgba(0, 150, 0, 0.7)";
                        ctx.fillRect(node.x + 70, node.y - 10, prob * 100, 20);
                        ctx.fillStyle = "#000";
                        ctx.fillText((prob*100).toFixed(1) + "%", node.x + 180, node.y + 5);
                    }
                });
                
                ctx.textAlign = "center";
                ctx.fillStyle = "#000";
                ctx.fillText("FC Layer & Output", fcX + 80, startY - 10);
            }
        }
        else if (currentScenario === 'generative_2d') {
            const real = state.real;
            const gen = state.generated;
            
            // Map [-4, 4] to canvas
            const mapX = (x) => (x + 4) / 8 * width;
            const mapY = (y) => height - (y + 4) / 8 * height;
            
            // Draw real data
            ctx.fillStyle = "rgba(0, 200, 0, 0.6)";
            real.forEach(p => {
                ctx.beginPath();
                ctx.arc(mapX(p[0]), mapY(p[1]), 4, 0, Math.PI*2);
                ctx.fill();
            });
            
            // Draw generated data
            ctx.fillStyle = "rgba(0, 0, 255, 0.6)";
            gen.forEach(p => {
                ctx.beginPath();
                ctx.arc(mapX(p[0]), mapY(p[1]), 4, 0, Math.PI*2);
                ctx.fill();
            });
            
            // Legend
            ctx.font = "14px Arial";
            ctx.textAlign = "left";
            
            ctx.fillStyle = "rgba(0, 200, 0, 1)";
            ctx.beginPath(); ctx.arc(20, 30, 5, 0, Math.PI*2); ctx.fill();
            ctx.fillStyle = "#000";
            ctx.fillText("Real Data Distribution", 35, 34);
            
            ctx.fillStyle = "rgba(0, 0, 255, 1)";
            ctx.beginPath(); ctx.arc(20, 50, 5, 0, Math.PI*2); ctx.fill();
            ctx.fillStyle = "#000";
            ctx.fillText("Generated Samples (Learning...)", 35, 54);
        }
    }

    async function runScenarioStep(keepAnimating = false) {
        if (!currentScenario) return;
        
        try {
            const response = await fetch(`${API_BASE_URL}/scenario/step`, { method: 'POST' });
            if (!response.ok) throw new Error("Step failed");
            const state = await response.json();
            renderScenarioState(state);
        } catch(e) {
            updateStatus("Scenario error: " + e.message, true);
            isLooping = false; // Stop loop on error
        }
    }

    async function runStep(keepAnimating) {
        if (currentScenario) {
            await runScenarioStep(keepAnimating);
        } else {
            await runTrainingStep(keepAnimating);
        }
    }

    // Update event listeners to use generic runStep
    trainButton.addEventListener('click', () => runStep(false));

    loopTrainButton.addEventListener('click', async () => {
        isLooping = !isLooping;
        if (isLooping) {
            loopTrainButton.textContent = "Stop Loop";
            loopTrainButton.style.backgroundColor = "#dc3545"; // Red
            loopTrainButton.style.color = "#fff";
            
            while (isLooping) {
                await runStep(true);
                // Small delay to prevent UI freeze and allow other events
                await new Promise(r => setTimeout(r, 100));
            }
        } else {
            loopTrainButton.textContent = currentScenario ? "Loop Run" : "Loop Train";
            loopTrainButton.style.backgroundColor = "#ffc107"; // Yellow
            loopTrainButton.style.color = "#000";
            
            // Stop animation gracefully
            isRunning = false;
            if (animationId) cancelAnimationFrame(animationId);
            animationId = null;
            if (currentModel) drawNetwork(lastWeights, lastActivations);
        }
    });

    // Initial draw
    resizeNetworkCanvas();
    loadModels();
    loadScenarios();
    selectModel(models[0].id);


    // Resize handler
    window.addEventListener('resize', () => {
        resizeNetworkCanvas();
        drawNetwork(lastWeights, lastActivations);
    });
});
