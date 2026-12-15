        const ws = new WebSocket(`ws://${location.host}/ws_lg`);

        let lastLLMBlock = null;
        let llmBuffer = "";
        let renderScheduled = false;
        let isGenerating = false;
        let generationTimer = null;

        const chat = document.getElementById("chat");
        const promptInput = document.getElementById("prompt");
        const sendBtn = document.getElementById("send-btn");

        const THINKING_HTML = `
            <div class="thinking-pendulum" role="status" aria-label="Думаю…">
                <span class="pendulum-track"><span class="pendulum-dot"></span></span>
                <span class="thinking-label">Думаю…</span>
            </div>`;

        // ========== РЕНДЕР MARKDOWN ==========
        function scheduleRender() {
            if (renderScheduled) return;
            renderScheduled = true;
            setTimeout(() => {
                if (lastLLMBlock && llmBuffer) {
                    lastLLMBlock.innerHTML = marked.parse(llmBuffer);
                    chat.scrollTop = chat.scrollHeight;
                }
                renderScheduled = false;
            }, 60);
        }

        function createAssistantBlock() {
            const block = document.createElement("div");
            block.className = "msg llm";
            block.innerHTML = THINKING_HTML;
            chat.appendChild(block);
            chat.scrollTop = chat.scrollHeight;
            return block;
        }

        // ========== WEBSOCKET ==========
        ws.onmessage = (event) => {
            // Пустой кадр — сервер закончил ответ (в т.ч. потоковый #9).
            if (event.data === "") {
                finishGeneration();
                return;
            }
            if (!lastLLMBlock) {
                lastLLMBlock = createAssistantBlock();
                llmBuffer = "";
            }
            llmBuffer += event.data;
            scheduleRender();

            // Страховочный таймер на случай клиента без маркера конца.
            if (generationTimer) clearTimeout(generationTimer);
            generationTimer = setTimeout(finishGeneration, 4000);
        };

        ws.onopen = () => console.log("ws_lg connected");

        ws.onclose = () => {
            console.log("ws_lg closed");
            sendBtn.disabled = true;
            sendBtn.textContent = "Offline";
            promptInput.disabled = true;
        };

        ws.onerror = (e) => console.error("ws_lg error", e);

        // ========== КНОПКА «КОПИРОВАТЬ» ==========
        function addCopyButton(block) {
            if (block.querySelector(".copy-btn")) return;
            const btn = document.createElement("button");
            btn.className = "copy-btn";
            btn.textContent = "📋 Копировать";
            btn.onclick = (e) => {
                e.stopPropagation();
                navigator.clipboard.writeText(llmBuffer).then(() => {
                    btn.textContent = "✓ Скопировано";
                    btn.classList.add("copied");
                    setTimeout(() => {
                        btn.textContent = "📋 Копировать";
                        btn.classList.remove("copied");
                    }, 1500);
                });
            };
            block.appendChild(btn);
        }

        // ========== ЗАВЕРШЕНИЕ ГЕНЕРАЦИИ ==========
        function finishGeneration() {
            if (!isGenerating) return;
            clearTimeout(generationTimer);
            generationTimer = null;
            isGenerating = false;
            sendBtn.disabled = false;
            sendBtn.textContent = "Отправить";
            if (lastLLMBlock) {
                if (llmBuffer.trim()) {
                    lastLLMBlock.innerHTML = marked.parse(llmBuffer);
                    addCopyButton(lastLLMBlock);
                } else {
                    lastLLMBlock.innerHTML = "";
                    lastLLMBlock.remove();
                    lastLLMBlock = null;
                }
                chat.scrollTop = chat.scrollHeight;
            }
            promptInput.focus();
        }

        // ========== ОТПРАВКА ==========
        function sendMessage() {
            const prompt = promptInput.value.trim();
            if (!prompt || isGenerating) return;

            ws.send(prompt);

            // блок пользователя
            const you = document.createElement("div");
            you.className = "msg you";
            you.textContent = prompt;
            chat.appendChild(you);

            // блок ассистента с анимацией ожидания: виден сразу после отправки,
            // ещё до первого токена модели
            lastLLMBlock = createAssistantBlock();
            llmBuffer = "";
            isGenerating = true;
            if (generationTimer) clearTimeout(generationTimer);
            generationTimer = null;

            // очистка поля
            promptInput.value = "";
            autoResize();
            chat.scrollTop = chat.scrollHeight;

            // блокировка кнопки
            sendBtn.disabled = true;
            sendBtn.textContent = "Думаю…";
        }

        // ========== ENTER / SHIFT+ENTER ==========
        promptInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        // ========== АВТО-РАЗМЕР TEXTAREA ==========
        function autoResize() {
            promptInput.style.height = "auto";
            promptInput.style.height = Math.min(promptInput.scrollHeight, 160) + "px";
        }
        promptInput.addEventListener("input", autoResize);

        // ========== FOCUS ==========
        promptInput.focus();
