const bootstrap = window.APP_BOOTSTRAP || {};
const modelCatalog = Array.isArray(bootstrap.modelCatalog) ? bootstrap.modelCatalog : [];
const catalogById = Object.fromEntries(modelCatalog.map((item) => [item.id, item]));
const preferredModeKey = "emergency-triage:model-mode";

const stateNode = document.getElementById("request-state");
const form = document.getElementById("triage-form");
const textarea = document.getElementById("complaint-text");
const clearButton = document.getElementById("clear-button");
const modelSelect = document.getElementById("model-mode");
const sampleButtons = document.querySelectorAll(".sample-chip");

const modeSummaryNode = document.getElementById("mode-summary");
const modeTitleNode = document.getElementById("mode-title");
const modeModelNameNode = document.getElementById("mode-model-name");
const modeRecommendationNode = document.getElementById("mode-recommendation");
const modeSpeedNode = document.getElementById("mode-speed");
const modeQualityNode = document.getElementById("mode-quality");
const modeDescriptionNode = document.getElementById("mode-description");
const modeQualityNoteNode = document.getElementById("mode-quality-note");

const urgencyCardNode = document.getElementById("urgency-card");
const urgencyLabelNode = document.getElementById("urgency-label");
const urgencyMetaNode = document.getElementById("urgency-meta");
const urgencyScoresNode = document.getElementById("urgency-scores");
const injuryLabelNode = document.getElementById("injury-label");
const injuryMetaNode = document.getElementById("injury-meta");
const injuryScoresNode = document.getElementById("injury-scores");

const serviceNoteNode = document.getElementById("service-note");
const requestPreviewNode = document.getElementById("request-preview");
const resultModeBadgeNode = document.getElementById("result-mode-badge");
const lastModelBadgeNode = document.getElementById("last-model-badge");
const headerRecommendedModeNode = document.getElementById("header-recommended-mode");
const headerActiveModelNode = document.getElementById("header-active-model");

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function setState(message, mode = "") {
  if (!stateNode) {
    return;
  }
  stateNode.textContent = message;
  stateNode.className = "request-state";
  if (mode) {
    stateNode.classList.add(mode);
  }
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatScore(value) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "F1 недоступен";
  }
  return `F1 ${value.toFixed(3)}`;
}

function getModeLabel(modeId) {
  return catalogById[modeId]?.short_label || catalogById[modeId]?.label || modeId;
}

function getSelectedMode() {
  return modelSelect?.value || bootstrap.requestedServiceMode || "auto";
}

function rememberMode(modeId) {
  try {
    localStorage.setItem(preferredModeKey, modeId);
  } catch (error) {
    void error;
  }
}

function restoreMode() {
  if (!modelSelect) {
    return;
  }

  let storedMode = "";
  try {
    storedMode = localStorage.getItem(preferredModeKey) || "";
  } catch (error) {
    storedMode = "";
  }

  const candidate = storedMode || bootstrap.requestedServiceMode || "auto";
  if (catalogById[candidate]) {
    modelSelect.value = candidate;
  }
}

function renderModeSummary(modeId) {
  const mode = catalogById[modeId] || catalogById.auto;
  if (
    !mode ||
    !modeSummaryNode ||
    !modeTitleNode ||
    !modeModelNameNode ||
    !modeRecommendationNode ||
    !modeSpeedNode ||
    !modeQualityNode ||
    !modeDescriptionNode ||
    !modeQualityNoteNode
  ) {
    return;
  }

  modeTitleNode.textContent = mode.label;
  modeModelNameNode.textContent = mode.model_name || "";
  modeSpeedNode.textContent = `Скорость: ${mode.speed_label || "не указана"}`;
  modeQualityNode.textContent = formatScore(mode.quality_score);
  modeDescriptionNode.textContent = mode.description || "";
  modeQualityNoteNode.textContent = mode.quality_note || "";
  modeRecommendationNode.textContent = mode.recommended ? "Рекомендуется" : "По выбору";
  modeSummaryNode.classList.toggle("is-recommended", Boolean(mode.recommended));
}

function getTopScore(scores) {
  if (!scores) {
    return null;
  }

  const entries = Object.entries(scores);
  if (!entries.length) {
    return null;
  }

  return entries.sort((a, b) => b[1] - a[1])[0];
}

function renderScores(node, scores, limit = 5) {
  if (!node) {
    return;
  }
  if (!scores || !Object.keys(scores).length) {
    node.innerHTML = '<div class="empty-state">Подробные вероятности для этого режима недоступны.</div>';
    return;
  }

  const sortedEntries = Object.entries(scores)
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit);

  node.innerHTML = sortedEntries
    .map(([label, score]) => {
      const width = Math.max(score * 100, 3);
      return `
        <div class="score-row">
          <div class="score-header">
            <span>${escapeHtml(label)}</span>
            <strong>${formatPercent(score)}</strong>
          </div>
          <div class="score-track">
            <div class="score-fill" style="width: ${width}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function formatUrgencyLabel(label) {
  return /^\d+$/.test(String(label)) ? `Уровень ${label}` : String(label);
}

function updateUrgencyLevel(label) {
  if (!urgencyCardNode) {
    return;
  }
  const level = /^\d+$/.test(String(label)) ? String(label) : "unknown";
  urgencyCardNode.dataset.level = level;
}

function renderResult(result, originalText) {
  const urgencyTop = getTopScore(result.urgency.scores);
  const injuryTop = getTopScore(result.injury.scores);
  const servedMode = getModeLabel(result.served_service_mode);

  if (urgencyLabelNode) {
    urgencyLabelNode.textContent = formatUrgencyLabel(result.urgency.label);
  }
  if (urgencyMetaNode) {
    urgencyMetaNode.textContent = urgencyTop
      ? `Код: ${result.urgency.id} · уверенность ${formatPercent(urgencyTop[1])}`
      : `Код: ${result.urgency.id}`;
  }
  updateUrgencyLevel(result.urgency.label);
  renderScores(urgencyScoresNode, result.urgency.scores, 4);

  if (injuryLabelNode) {
    injuryLabelNode.textContent = result.injury.label;
  }
  if (injuryMetaNode) {
    injuryMetaNode.textContent = injuryTop
      ? `Класс: ${result.injury.id} · уверенность ${formatPercent(injuryTop[1])}`
      : `Класс: ${result.injury.id}`;
  }
  renderScores(injuryScoresNode, result.injury.scores, 6);

  if (requestPreviewNode) {
    requestPreviewNode.textContent = originalText;
  }
  if (resultModeBadgeNode) {
    resultModeBadgeNode.textContent = servedMode;
  }
  if (lastModelBadgeNode) {
    lastModelBadgeNode.textContent = result.model_name;
  }
  if (headerActiveModelNode) {
    headerActiveModelNode.textContent = result.model_name;
  }

  const modeNote = result.mode_fallback
    ? `Запрошенный режим недоступен, использован резервный: ${servedMode}.`
    : result.requested_service_mode === "auto"
      ? `Режим выбран автоматически: ${servedMode}.`
      : `Режим выполнения: ${servedMode}.`;

  if (serviceNoteNode) {
    serviceNoteNode.textContent = `${modeNote} Модель: ${result.model_name}.`;
  }
}

sampleButtons.forEach((button) => {
  button.addEventListener("click", () => {
    if (!textarea) {
      return;
    }
    textarea.value = button.dataset.sample || "";
    textarea.focus();
  });
});

clearButton?.addEventListener("click", () => {
  if (textarea) {
    textarea.value = "";
    textarea.focus();
  }
  setState("");
});

modelSelect?.addEventListener("change", () => {
  const selectedMode = getSelectedMode();
  rememberMode(selectedMode);
  renderModeSummary(selectedMode);
});

form?.addEventListener("submit", async (event) => {
  event.preventDefault();

  const text = textarea?.value.trim() || "";
  const modelMode = getSelectedMode();
  if (!text) {
    setState("Нужно заполнить текст жалобы.", "is-error");
    textarea?.focus();
    return;
  }

  setState("Идёт расчёт по выбранному режиму...", "is-loading");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ text, model_mode: modelMode })
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Не удалось получить ответ от сервиса.");
    }

    renderResult(payload, text);
    setState(`Ответ получен: ${getModeLabel(payload.served_service_mode)}.`, "is-success");
  } catch (error) {
    setState(error.message || "Произошла ошибка при запросе.", "is-error");
  }
});

restoreMode();
renderModeSummary(getSelectedMode());
if (headerRecommendedModeNode) {
  headerRecommendedModeNode.textContent = getModeLabel(bootstrap.recommendedServiceMode || "auto");
}
if (resultModeBadgeNode) {
  resultModeBadgeNode.textContent = getModeLabel(bootstrap.activeServiceMode || "auto");
}
if (lastModelBadgeNode) {
  lastModelBadgeNode.textContent = bootstrap.activeModelName || "не загружено";
}
if (headerActiveModelNode) {
  headerActiveModelNode.textContent = bootstrap.activeModelName || "не загружено";
}
