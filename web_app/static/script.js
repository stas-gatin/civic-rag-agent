// Session Management
function getOrCreateUserId() {
    let userId = sessionStorage.getItem('civicRagAgentUserId');
    if (!userId) {
        userId = 'xxxx-xxxx-4xxx-yxxx'.replace(/[xy]/g, function (c) {
            let r = Math.random() * 16 | 0, v = c == 'x' ? r : (r & 0x3 | 0x8);
            return v.toString(16);
        });
        sessionStorage.setItem('civicRagAgentUserId', userId);
    }
    return userId;
}

const userId = getOrCreateUserId();
const setupForm = document.getElementById('setup-form');
const setupContainer = document.getElementById('setup-container');
const chatContainer = document.getElementById('chat-container');
const chatForm = document.getElementById('chat-form');
const userInput = document.getElementById('user-input');
const chatbox = document.getElementById('chatbox');
const sendBtn = document.getElementById('send-button');
const predefinedQueriesContainer = document.getElementById('predefined-queries');

let selectedRegion = 'Comunidad de Madrid';
let selectedCategory = 'Salud';
let lastUserQuery = ''; // Store for regeneration
let botName = 'civic-rag-agent'; // Default

async function fetchBotConfig() {
    try {
        const res = await fetch('/api/config');
        const data = await res.json();
        if (data.bot_name) {
            botName = data.bot_name;
            updateBotNameUI();
        }
    } catch (err) {
        console.error("Could not fetch bot name:", err);
    }
}

function updateBotNameUI() {
    // Update elements that show bot name
    const setupTitle = document.querySelector('.setup-container h2');
    if (setupTitle) setupTitle.innerText = `Bienvenido a ${botName}`;

    const subtitle = document.getElementById('chat-subtitle');
    if (subtitle) subtitle.innerText = `${botName} Agent`;

    const setupAvatar = document.querySelector('.avatar-circle.setup-avatar');
    if (setupAvatar) setupAvatar.innerText = botName.substring(0, 2).toUpperCase();
}

fetchBotConfig();

// Predefined Queries Config
const queriesData = {
    'Salud': [
        '¿Cómo solicitar la tarjeta sanitaria?',
        '¿Cuáles son los tiempos de espera?',
        '¿Qué derechos tienen los pacientes?'
    ],
    'Educación': [
        '¿Cómo funciona la admisión escolar?',
        '¿Qué becas universitarias hay?',
        '¿Qué es la evaluación continua?'
    ]
};

// Input Handling: Auto-resize and Button State
userInput.addEventListener('input', function () {
    // 1. Auto-resize
    this.style.height = 'auto';
    const newHeight = Math.min(this.scrollHeight, 200);
    this.style.height = newHeight + 'px';

    // 2. Active Send Button state
    if (this.value.trim().length > 0) {
        sendBtn.classList.add('active');
    } else {
        sendBtn.classList.remove('active');
    }
});

setupForm.addEventListener('submit', (e) => {
    e.preventDefault();
    selectedRegion = document.getElementById('region-select').value;
    selectedCategory = document.getElementById('category-select').value;

    document.getElementById('chat-subtitle').innerText = `${selectedCategory} • ${selectedRegion}`;

    // Transition with effect
    setupContainer.style.opacity = '0';
    setTimeout(() => {
        setupContainer.style.display = 'none';
        chatContainer.style.display = 'flex';
        chatContainer.style.opacity = '0';
        requestAnimationFrame(() => {
            chatContainer.style.transition = 'opacity 0.5s ease';
            chatContainer.style.opacity = '1';
        });

        // Show AI Initial greeting
        // Show AI Initial greeting
        appendToChat(`¡Hola! Soy ${botName}. Estoy lista para asistirte con información oficial sobre **${selectedCategory}** en **${selectedRegion}**. ¿En qué puedo ayudarte?`, false); renderPredefinedQueries(selectedCategory);
    }, 500);
});

function renderPredefinedQueries(category) {
    if (!predefinedQueriesContainer) return;
    predefinedQueriesContainer.innerHTML = '';
    const queries = queriesData[category] || [];

    queries.forEach(queryText => {
        const chip = document.createElement('button');
        chip.className = 'query-chip';
        chip.textContent = queryText;
        chip.onclick = () => {
            userInput.value = queryText;
            userInput.dispatchEvent(new Event('input')); // Trigger button state & resize
            chatForm.dispatchEvent(new Event('submit'));
        };
        predefinedQueriesContainer.appendChild(chip);
    });
}

function appendToChat(text, isUser) {
    const row = document.createElement('div');
    row.className = `message-row ${isUser ? 'user' : 'agent'}`;

    const wrapper = document.createElement('div');
    wrapper.className = 'message-content-wrapper';

    // Avatar
    const avatar = document.createElement('div');
    avatar.className = 'avatar-mini';
    avatar.innerText = isUser ? 'U' : botName.substring(0, 2).toUpperCase();

    // Text Block
    const textBlock = document.createElement('div');
    textBlock.className = 'text-block';

    // Render Markdown or Plain
    if (isUser) {
        textBlock.innerText = text;
    } else {
        if (window.marked) {
            textBlock.innerHTML = marked.parse(text);
        } else {
            const formatted = text.replace(/\n\n/g, '</p><p>').replace(/\n/g, '<br/>');
            textBlock.innerHTML = `<p>${formatted}</p>`;
        }
    }

    wrapper.appendChild(avatar);
    wrapper.appendChild(textBlock);

    // Add Copy/Regenerate buttons for Agent messages
    if (!isUser) {
        const actions = document.createElement('div');
        actions.className = 'message-actions';

        // Copy Button
        const copyBtn = document.createElement('button');
        copyBtn.className = 'action-btn';
        copyBtn.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
            </svg>
            <span>Copiar</span>
        `;
        copyBtn.onclick = () => {
            navigator.clipboard.writeText(text);
            const span = copyBtn.querySelector('span');
            span.innerText = '¡Copiado!';
            setTimeout(() => span.innerText = 'Copiar', 2000);
        };

        // Regenerate Button
        const regenBtn = document.createElement('button');
        regenBtn.className = 'action-btn';
        regenBtn.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <polyline points="23 4 23 10 17 10"></polyline>
                <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
            </svg>
            <span>Regenerar</span>
        `;
        regenBtn.onclick = () => {
            if (lastUserQuery) {
                userInput.value = lastUserQuery;
                userInput.dispatchEvent(new Event('input'));
                chatForm.dispatchEvent(new Event('submit'));
            }
        };

        actions.appendChild(copyBtn);
        actions.appendChild(regenBtn);
        textBlock.appendChild(actions);
    }

    row.appendChild(wrapper);
    chatbox.appendChild(row);

    chatbox.scrollTo({ top: chatbox.scrollHeight, behavior: 'smooth' });
}

function addTypingIndicator() {
    const row = document.createElement('div');
    row.className = 'message-row agent typing-row';
    row.id = 'current-typing-indicator';

    const wrapper = document.createElement('div');
    wrapper.className = 'message-content-wrapper';

    const avatar = document.createElement('div');
    avatar.className = 'avatar-mini';
    avatar.innerText = botName.substring(0, 2).toUpperCase();

    const dots = document.createElement('div');
    dots.className = 'typing-dots';
    for (let i = 0; i < 3; i++) {
        const dot = document.createElement('div');
        dot.className = 'dot';
        dots.appendChild(dot);
    }

    wrapper.appendChild(avatar);
    wrapper.appendChild(dots);
    row.appendChild(wrapper);
    chatbox.appendChild(row);
    chatbox.scrollTo({ top: chatbox.scrollHeight, behavior: 'smooth' });
}

function removeTypingIndicator() {
    const ind = document.getElementById('current-typing-indicator');
    if (ind) ind.remove();
}

chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = userInput.value.trim();
    if (!query) return;

    lastUserQuery = query; // Persist for regeneration
    // Reset UI for next message
    appendToChat(query, true);
    userInput.value = '';
    userInput.style.height = 'auto';
    sendBtn.classList.remove('active');

    if (predefinedQueriesContainer) {
        predefinedQueriesContainer.style.display = 'none';
    }

    addTypingIndicator();

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                user_id: userId,
                question: query,
                region: selectedRegion,
                category: selectedCategory
            })
        });

        const data = await response.json();
        removeTypingIndicator();

        if (data.reply) {
            appendToChat(data.reply, false);
        } else {
            appendToChat("Lo siento, no he podido recuperar la información necesaria.", false);
        }
    } catch (err) {
        removeTypingIndicator();
        appendToChat("Error de comunicación: El servidor no responde.", false);
        console.error(err);
    }
});

// Submit on Enter (without Shift)
userInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        chatForm.dispatchEvent(new Event('submit'));
    }
});
