document.addEventListener('DOMContentLoaded', () => {
    const chatForm = document.getElementById('chat-form');
    const messageInput = document.getElementById('message-input');
    const chatMessages = document.getElementById('chat-messages');
    const trainBtn = document.getElementById('train-btn');
    const statusIndicator = document.getElementById('status-indicator');

    const API_BASE_URL = 'http://localhost:8081';

    // Auto-focus input
    messageInput.focus();

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const message = messageInput.value.trim();
        if (!message) return;

        // Add user message
        addMessage(message, 'user');
        messageInput.value = '';
        messageInput.disabled = true;

        // Show typing indicator (optional, implied by waiting)
        
        try {
            const response = await fetch(`${API_BASE_URL}/chat`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ message: message })
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const data = await response.json();
            addMessage(data.response, 'bot');
        } catch (error) {
            console.error('Error:', error);
            addMessage('Error: Could not connect to the model.', 'system');
        } finally {
            messageInput.disabled = false;
            messageInput.focus();
        }
    });

    trainBtn.addEventListener('click', async () => {
        if (trainBtn.classList.contains('training')) return;
        
        trainBtn.classList.add('training');
        trainBtn.innerHTML = '<span class="icon">⚙️</span> Training...';

        try {
            // Trigger a training step on the server
            const response = await fetch(`${API_BASE_URL}/train/transformer`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ 
                    inputs: { 
                        sequence: "0,0,0,0" // Dummy input for training trigger
                    } 
                })
            });
            
            const data = await response.json();
            
            // Show a system message about training
            addMessage(`Training step completed. Loss: ${data.loss.toFixed(4)}`, 'system');
            
        } catch (error) {
            console.error('Training Error:', error);
            addMessage('Training failed.', 'system');
        } finally {
            trainBtn.classList.remove('training');
            trainBtn.innerHTML = '<span class="icon">⚙️</span> Train Model';
        }
    });

    function addMessage(text, type) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', type);
        
        const contentDiv = document.createElement('div');
        contentDiv.classList.add('message-content');
        contentDiv.textContent = text;
        
        messageDiv.appendChild(contentDiv);
        chatMessages.appendChild(messageDiv);
        
        // Scroll to bottom
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }
});
