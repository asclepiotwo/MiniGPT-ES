(() => {
  "use strict";

  const STORAGE_KEY = "minigpt_es_studio_prefs_v1";

  const state = {
    messages: [],
    isStreaming: false,
    abortController: null,
    pinnedTokenSpan: null,
    liveTokenData: null,
    logCounter: 0,
    prefs: {
      temperature: 0.8,
      topK: 40,
      maxNewTokens: 64,
      panelCollapsed: false,
    },
  };

  const els = {
    workspace: document.getElementById("workspace"),
    statusBadge: document.getElementById("statusBadge"),
    paramsInfo: document.getElementById("paramsInfo"),
    stageInfo: document.getElementById("stageInfo"),
    reloadBtn: document.getElementById("reloadBtn"),
    clearBtn: document.getElementById("clearBtn"),
    exportJsonBtn: document.getElementById("exportJsonBtn"),
    exportTxtBtn: document.getElementById("exportTxtBtn"),
    toggleXrayBtn: document.getElementById("toggleXrayBtn"),
    messagesList: document.getElementById("messagesList"),
    emptyState: document.getElementById("emptyState"),
    chatForm: document.getElementById("chatForm"),
    promptInput: document.getElementById("promptInput"),
    sendBtn: document.getElementById("sendBtn"),
    stopBtn: document.getElementById("stopBtn"),
    tempSlider: document.getElementById("tempSlider"),
    tempValue: document.getElementById("tempValue"),
    topKSlider: document.getElementById("topKSlider"),
    topKValue: document.getElementById("topKValue"),
    maxTokensSlider: document.getElementById("maxTokensSlider"),
    maxTokensValue: document.getElementById("maxTokensValue"),
    xrayModeLabel: document.getElementById("xrayModeLabel"),
    resumeLiveBtn: document.getElementById("resumeLiveBtn"),
    selectedTokenMeta: document.getElementById("selectedTokenMeta"),
    topKList: document.getElementById("topKList"),
    metricTps: document.getElementById("metricTps"),
    metricTokens: document.getElementById("metricTokens"),
    metricLatency: document.getElementById("metricLatency"),
    logsConsole: document.getElementById("logsConsole"),
    logCount: document.getElementById("logCount"),
    clearLogsBtn: document.getElementById("clearLogsBtn"),
  };

  function formatVisibleToken(text) {
    if (text === "") return "∅";
    return text.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "→");
  }

  function addLog(message, level = "info") {
    state.logCounter += 1;
    els.logCount.textContent = String(state.logCounter);
    const entry = document.createElement("div");
    entry.className = level === "error" ? "log-entry-error" : "log-entry-info";
    const stamp = new Date().toLocaleTimeString("es-ES", { hour12: false });
    entry.textContent = `[${stamp}] ${message}`;
    els.logsConsole.appendChild(entry);
    els.logsConsole.scrollTop = els.logsConsole.scrollHeight;
  }

  function loadPrefs() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        Object.assign(state.prefs, JSON.parse(raw));
      }
    } catch (_) {
      // Ignorar almacenamiento corrupto
    }

    els.tempSlider.value = String(state.prefs.temperature);
    els.topKSlider.value = String(state.prefs.topK);
    els.maxTokensSlider.value = String(state.prefs.maxNewTokens);
    syncSliderLabels();
    applyPanelCollapse(Boolean(state.prefs.panelCollapsed));
  }

  function savePrefs() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.prefs));
    } catch (_) {
      // Ignorar si localStorage no está disponible
    }
  }

  function syncSliderLabels() {
    els.tempValue.textContent = Number(els.tempSlider.value).toFixed(2);
    els.topKValue.textContent = String(els.topKSlider.value);
    els.maxTokensValue.textContent = String(els.maxTokensSlider.value);
  }

  function applyPanelCollapse(collapsed) {
    state.prefs.panelCollapsed = collapsed;
    els.workspace.classList.toggle("panel-collapsed", collapsed);
    els.toggleXrayBtn.setAttribute("aria-expanded", String(!collapsed));
    savePrefs();
  }

  function formatParamsCount(count) {
    if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)}M parámetros`;
    if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K parámetros`;
    return `${count} parámetros`;
  }

  async function refreshStatus(endpoint = "/api/status", method = "GET") {
    try {
      const res = await fetch(endpoint, { method });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const status = await res.json();

      const isTrained = status.mode === "trained";
      els.statusBadge.textContent = isTrained ? "Entrenado" : "Modo Demo";
      els.statusBadge.className = `badge ${isTrained ? "badge-trained" : "badge-demo"}`;
      els.paramsInfo.textContent = formatParamsCount(status.num_parameters || 0);
      els.stageInfo.textContent = isTrained
        ? `Etapa: ${status.stage} (paso ${status.step})`
        : "Etapa: demo aleatoria";

      addLog(
        `Estado cargado: modo=${status.mode}, params=${status.num_parameters}, dispositivo=${status.device}`
      );
    } catch (err) {
      addLog(`Error al consultar ${endpoint}: ${err.message}`, "error");
    }
  }

  function renderXray(tokenData, label = "Modo en vivo") {
    if (!tokenData) return;
    els.xrayModeLabel.textContent = label;
    els.selectedTokenMeta.textContent = `ID ${tokenData.token_id} · ${tokenData.latency_ms} ms`;
    els.metricLatency.textContent = `${tokenData.latency_ms} ms`;

    els.topKList.innerHTML = "";
    for (const cand of tokenData.top_k || []) {
      const pct = Math.max(0, Math.min(100, cand.prob * 100));
      const row = document.createElement("div");
      row.className = `topk-row${cand.token_id === tokenData.token_id ? " is-chosen" : ""}`;

      const meta = document.createElement("div");
      meta.className = "topk-meta";

      const tokLabel = document.createElement("span");
      tokLabel.className = "topk-token";
      tokLabel.textContent = `${formatVisibleToken(cand.text)} (#${cand.token_id})`;

      const probLabel = document.createElement("span");
      probLabel.className = "mono";
      probLabel.textContent = `${pct.toFixed(1)}%`;

      meta.appendChild(tokLabel);
      meta.appendChild(probLabel);

      const track = document.createElement("div");
      track.className = "prob-bar-track";
      const fill = document.createElement("div");
      fill.className = "prob-bar-fill";
      fill.style.width = `${pct.toFixed(2)}%`;
      track.appendChild(fill);

      row.appendChild(meta);
      row.appendChild(track);
      els.topKList.appendChild(row);
    }
  }

  function unpinToken() {
    if (state.pinnedTokenSpan) {
      state.pinnedTokenSpan.classList.remove("selected");
      state.pinnedTokenSpan = null;
    }
    els.resumeLiveBtn.classList.add("hidden");
    if (state.liveTokenData) {
      renderXray(state.liveTokenData, "Modo en vivo");
    } else {
      els.xrayModeLabel.textContent = "Modo en vivo";
    }
  }

  function appendMessageBubble(role, initialText = "") {
    els.emptyState.classList.add("hidden");
    const wrapper = document.createElement("div");
    wrapper.className = `message ${role === "user" ? "message-user" : "message-assistant"}`;

    const roleLabel = document.createElement("span");
    roleLabel.className = "message-role";
    roleLabel.textContent = role === "user" ? "Tú" : "MiniGPT-ES";

    const body = document.createElement("div");
    body.className = "message-body";
    if (initialText) {
      body.textContent = initialText;
    }

    wrapper.appendChild(roleLabel);
    wrapper.appendChild(body);
    els.messagesList.appendChild(wrapper);
    els.messagesList.scrollTop = els.messagesList.scrollHeight;
    return body;
  }

  function setStreamingUi(active) {
    state.isStreaming = active;
    els.sendBtn.disabled = active;
    els.promptInput.disabled = active;
    els.stopBtn.classList.toggle("hidden", !active);
  }

  async function sendPrompt(rawText) {
    const content = rawText.trim();
    if (!content || state.isStreaming) return;

    state.messages.push({ role: "user", content });
    appendMessageBubble("user", content);
    const assistantBody = appendMessageBubble("assistant", "");

    const assistantRecord = { role: "assistant", content: "" };
    state.messages.push(assistantRecord);

    els.promptInput.value = "";
    unpinToken();
    els.metricTokens.textContent = "0";
    els.metricTps.textContent = "— tok/s";
    setStreamingUi(true);

    const controller = new AbortController();
    state.abortController = controller;
    let tokenIndex = 0;

    const payload = {
      messages: state.messages.slice(0, -1),
      temperature: Number(els.tempSlider.value),
      top_k: Number(els.topKSlider.value),
      max_new_tokens: Number(els.maxTokensSlider.value),
    };

    addLog(
      `Iniciando stream SSE (temp=${payload.temperature}, top_k=${payload.top_k}, max_tokens=${payload.max_new_tokens})`
    );

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        throw new Error(`Error del servidor HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const rawEvent of events) {
          if (!rawEvent.trim()) continue;
          let eventType = "message";
          let dataLine = "";

          for (const line of rawEvent.split("\n")) {
            if (line.startsWith("event:")) {
              eventType = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLine += line.slice(5).trim();
            }
          }

          if (!dataLine) continue;
          const parsed = JSON.parse(dataLine);

          if (eventType === "token") {
            tokenIndex += 1;
            const currentIdx = tokenIndex;
            assistantRecord.content += parsed.text;
            state.liveTokenData = parsed;

            const span = document.createElement("span");
            span.className = "token-span";
            span.textContent = parsed.text;
            span.title = `Token #${currentIdx} · ID ${parsed.token_id} (${parsed.latency_ms} ms)`;
            span.addEventListener("click", () => {
              if (state.pinnedTokenSpan) {
                state.pinnedTokenSpan.classList.remove("selected");
              }
              span.classList.add("selected");
              state.pinnedTokenSpan = span;
              els.resumeLiveBtn.classList.remove("hidden");
              renderXray(parsed, `Fijado en token #${currentIdx}`);
            });

            assistantBody.appendChild(span);
            els.messagesList.scrollTop = els.messagesList.scrollHeight;
            els.metricTokens.textContent = String(currentIdx);

            if (!state.pinnedTokenSpan) {
              renderXray(parsed, "Modo en vivo");
            }
          } else if (eventType === "done") {
            els.metricTps.textContent = `${parsed.tokens_per_sec} tok/s`;
            els.metricTokens.textContent = String(parsed.total_tokens);
            addLog(
              `Stream finalizado: ${parsed.total_tokens} tokens, ${parsed.tokens_per_sec} tok/s (motivo=${parsed.stopped_reason})`
            );
          } else if (eventType === "error") {
            addLog(`Error SSE: ${parsed.message}`, "error");
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        addLog("Generación detenida por el usuario.");
      } else {
        addLog(`Fallo en streaming: ${err.message}`, "error");
        if (!assistantRecord.content) {
          assistantBody.textContent = `[Error: ${err.message}]`;
        }
      }
    } finally {
      state.abortController = null;
      setStreamingUi(false);
      els.promptInput.focus();
    }
  }

  function downloadFile(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }

  function clearConversation() {
    if (state.isStreaming && state.abortController) {
      state.abortController.abort();
    }
    state.messages = [];
    state.liveTokenData = null;
    unpinToken();
    els.messagesList.innerHTML = "";
    els.messagesList.appendChild(els.emptyState);
    els.emptyState.classList.remove("hidden");
    els.topKList.innerHTML =
      '<p class="muted-placeholder">Genera una respuesta o haz clic en un token del chat para ver sus probabilidades.</p>';
    els.selectedTokenMeta.textContent = "Sin selección";
    els.metricTps.textContent = "— tok/s";
    els.metricTokens.textContent = "0";
    els.metricLatency.textContent = "— ms";
    addLog("Conversación limpiada.");
  }

  // Listeners
  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendPrompt(els.promptInput.value);
  });

  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt(els.promptInput.value);
    }
  });

  els.stopBtn.addEventListener("click", () => {
    if (state.abortController) {
      state.abortController.abort();
    }
  });

  els.reloadBtn.addEventListener("click", async () => {
    els.reloadBtn.disabled = true;
    await refreshStatus("/api/reload", "POST");
    els.reloadBtn.disabled = false;
  });

  els.clearBtn.addEventListener("click", clearConversation);

  els.exportJsonBtn.addEventListener("click", () => {
    downloadFile(
      "minigpt_es_chat.json",
      JSON.stringify(state.messages, null, 2),
      "application/json"
    );
    addLog("Conversación exportada en formato JSON.");
  });

  els.exportTxtBtn.addEventListener("click", () => {
    const txt = state.messages
      .map((m) => `[${m.role === "user" ? "Usuario" : "MiniGPT-ES"}]\n${m.content}`)
      .join("\n\n");
    downloadFile("minigpt_es_chat.txt", txt, "text/plain;charset=utf-8");
    addLog("Conversación exportada en formato TXT.");
  });

  els.toggleXrayBtn.addEventListener("click", () => {
    applyPanelCollapse(!state.prefs.panelCollapsed);
  });

  els.resumeLiveBtn.addEventListener("click", unpinToken);

  els.clearLogsBtn.addEventListener("click", () => {
    els.logsConsole.innerHTML = "";
    state.logCounter = 0;
    els.logCount.textContent = "0";
  });

  for (const chip of document.querySelectorAll(".chip")) {
    chip.addEventListener("click", () => {
      sendPrompt(chip.getAttribute("data-prompt") || "");
    });
  }

  for (const slider of [els.tempSlider, els.topKSlider, els.maxTokensSlider]) {
    slider.addEventListener("input", () => {
      state.prefs.temperature = Number(els.tempSlider.value);
      state.prefs.topK = Number(els.topKSlider.value);
      state.prefs.maxNewTokens = Number(els.maxTokensSlider.value);
      syncSliderLabels();
      savePrefs();
    });
  }

  loadPrefs();
  refreshStatus("/api/status", "GET");
})();
