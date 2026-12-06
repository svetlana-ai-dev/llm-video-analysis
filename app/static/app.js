const $ = (selector) => document.querySelector(selector);
const STORAGE_KEY = "meeting-analyzer-results-v1";
const form = $("#meeting-form");
const input = $("#video-url");
const submit = $("#submit");
const progress = $("#progress");
const progressText = $("#progress-text");
const errorBox = $("#error");
const resultBox = $("#current-result");

function readHistory() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]"); }
  catch { return []; }
}
function saveHistory(items) { localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, 20))); }
function normalizedUrl(raw) {
  const u = new URL(raw.trim());
  const drive = u.hostname === "drive.google.com" && (u.pathname.match(/\/file\/d\/([^/]+)/)?.[1] || u.searchParams.get("id"));
  if (drive) return `drive:${drive}`;
  u.hash = "";
  ["usp", "resourcekey"].forEach((key) => u.searchParams.delete(key));
  u.searchParams.sort();
  return u.toString();
}
function safeText(tag, text, className) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text ?? "";
  return node;
}
function listSection(title, items, formatter = (x) => x) {
  const section = document.createElement("section");
  section.append(safeText("h3", title));
  if (!items?.length) { section.append(safeText("p", "Не выявлены", "hint")); return section; }
  const ul = document.createElement("ul");
  items.forEach((item) => ul.append(safeText("li", formatter(item))));
  section.append(ul);
  return section;
}
function showResult(record) {
  const r = record.result;
  resultBox.replaceChildren();
  resultBox.append(safeText("p", "РЕЗУЛЬТАТ АНАЛИЗА", "eyebrow"));
  resultBox.append(safeText("h2", r.filename));
  resultBox.append(safeText("p", `Источник: облако · Добавлено: ${new Date(record.createdAt).toLocaleString("ru-RU")}`, "filename"));
  resultBox.append(safeText("h3", "Краткое содержание"));
  resultBox.append(safeText("p", r.summary.summary_sentences.join(" "), "summary-text"));
  resultBox.append(listSection("Принятые решения", r.summary.decisions));
  resultBox.append(listSection("Задачи", r.summary.tasks, (task) => `${task.task}${task.assignee ? ` · Ответственный: ${task.assignee}` : ""}${task.deadline ? ` · Срок: ${task.deadline}` : ""}`));
  resultBox.append(listSection("Открытые вопросы", r.summary.open_questions));
  const details = document.createElement("details");
  details.append(safeText("summary", "Открыть транскрипцию"));
  details.append(safeText("p", r.transcript, "transcript"));
  resultBox.append(details);
  resultBox.hidden = false;
  resultBox.scrollIntoView({ behavior: "smooth", block: "start" });
}
function renderHistory() {
  const host = $("#history");
  const items = readHistory();
  host.replaceChildren();
  if (!items.length) { host.append(safeText("p", "Сохранённых встреч пока нет.", "hint")); return; }
  items.forEach((item) => {
    const row = document.createElement("div"); row.className = "history-row";
    const label = document.createElement("div");
    label.append(safeText("div", item.result.filename, "history-name"));
    label.append(safeText("div", new Date(item.createdAt).toLocaleString("ru-RU"), "history-date"));
    const button = safeText("button", "Открыть"); button.type = "button";
    button.addEventListener("click", () => showResult(item));
    row.append(label, button); host.append(row);
  });
}
function setStage(message) {
  progress.hidden = false;
  progressText.textContent = message;
}

$("#clear-history").addEventListener("click", () => {
  if (!readHistory().length) return;
  if (confirm("Удалить сохранённые результаты из этого браузера?")) {
    localStorage.removeItem(STORAGE_KEY); resultBox.hidden = true; renderHistory();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true; resultBox.hidden = true;
  let key;
  try { key = normalizedUrl(input.value); }
  catch { errorBox.textContent = "Вставьте корректную ссылку на файл."; errorBox.hidden = false; return; }
  const existing = readHistory().find((item) => item.key === key);
  submit.disabled = true;
  setStage("Получение файла из облака…");
  try {
    const response = await fetch("/api/analyze-url", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: input.value.trim(), known_hash: existing?.result?.sha256 || null }),
    });
    if (!response.ok || !response.body) throw new Error(`Сервер не принял запрос (HTTP ${response.status}).`);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", finalResult = null, isDuplicate = false;
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split("\n"); buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const eventData = JSON.parse(line);
        if (eventData.status === "error") throw new Error(eventData.message || "Обработка не удалась.");
        if (eventData.status === "duplicate") isDuplicate = true;
        if (eventData.status === "done") finalResult = eventData.result;
        else if (eventData.status !== "duplicate") setStage(eventData.message || "Обрабатывается");
      }
      if (done) break;
    }
    if (isDuplicate && existing) {
      showResult(existing); setStage("Эта запись уже обработана. Открыт сохранённый результат.");
      return;
    }
    if (!finalResult) throw new Error("Сервер завершил ответ без результата. Попробуйте ещё раз.");
    const record = { key, createdAt: new Date().toISOString(), result: finalResult };
    saveHistory([record, ...readHistory().filter((item) => item.key !== key)]);
    renderHistory(); showResult(record); setStage("Готово. Транскрипция и конспект сохранены в этом браузере.");
  } catch (error) {
    progress.hidden = true;
    errorBox.textContent = `${error.message} Если файл закрыт для скачивания, откройте доступ по ссылке или загрузите публичный MP4/WebM.`;
    errorBox.hidden = false;
  } finally { submit.disabled = false; }
});

renderHistory();
fetch("/health").then((response) => response.json()).then((data) => {
  const badge = $("#service-status");
  if (data.openai_configured) { badge.textContent = "Обработчик готов"; badge.classList.add("ready"); }
  else { badge.textContent = "Нужна настройка AI"; badge.classList.add("bad"); }
}).catch(() => { const badge = $("#service-status"); badge.textContent = "Сервер недоступен"; badge.classList.add("bad"); });
