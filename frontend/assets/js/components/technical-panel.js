function setListMessage(selector, message) {
  const list = document.querySelector(selector);
  const item = document.createElement("li");
  item.className = "empty-detail";
  item.textContent = message;
  list.replaceChildren(item);
}

export function renderTrace(trace) {
  const toolsList = document.querySelector("#tools-detail");
  const filesList = document.querySelector("#files-detail");
  const sourcesList = document.querySelector("#sources-detail");
  toolsList.replaceChildren();
  filesList.replaceChildren();
  sourcesList.replaceChildren();

  const files = new Set();
  const sources = new Map();
  for (const entry of Array.isArray(trace) ? trace : []) {
    const item = document.createElement("li");
    const name = document.createElement("span");
    name.className = "detail-title";
    name.textContent = entry.tool || "Outil";
    const badge = document.createElement("span");
    badge.className = "badge";
    if (entry.status === "ok") {
      badge.classList.add("badge-ok");
      badge.textContent = "OK";
    } else if (entry.status === "no_match") {
      badge.classList.add("badge-warning");
      badge.textContent = "Aucun résultat";
    } else if (entry.status === "skipped") {
      badge.classList.add("badge-warning");
      badge.textContent = "Non exécutée";
    } else {
      badge.classList.add("badge-error");
      badge.textContent = entry.status || "Erreur";
    }
    item.append(name, badge);
    toolsList.append(item);

    for (const file of Array.isArray(entry.files) ? entry.files : []) files.add(file);
    for (const source of Array.isArray(entry.sources) ? entry.sources : []) {
      if (source.citation) sources.set(source.citation, source);
    }
  }

  if (!toolsList.childElementCount) setListMessage("#tools-detail", "Aucun outil utilisé.");
  for (const file of [...files].sort()) {
    const item = document.createElement("li");
    item.textContent = file;
    filesList.append(item);
  }
  if (!filesList.childElementCount) {
    setListMessage("#files-detail", "Aucun fichier associé à cette réponse.");
  }
  for (const source of sources.values()) {
    const item = document.createElement("li");
    const score = Number(source.score);
    item.textContent = `${source.citation} · pertinence ${
      Number.isFinite(score) ? score.toFixed(4) : "indisponible"
    }`;
    sourcesList.append(item);
  }
  if (!sourcesList.childElementCount) {
    setListMessage("#sources-detail", "Aucune source documentaire retournée.");
  }
}

export function resetTechnicalPanel() {
  document.querySelector("#http-state").textContent = "En attente";
  document.querySelector("#duration-state").textContent = "—";
  setListMessage("#tools-detail", "Aucun appel pour le moment.");
  setListMessage("#files-detail", "Les fichiers apparaîtront après une réponse.");
  setListMessage("#sources-detail", "Aucune source pour le moment.");
}

export async function loadSystemStatus() {
  try {
    const response = await fetch("/dashboard/status");
    const status = await response.json();
    if (!response.ok) throw new Error(status.detail || "Statut indisponible");

    document.querySelector("#api-state").textContent =
      status.api?.status === "ok" ? "Opérationnelle" : "Indisponible";
    document.querySelector("#rag-state").textContent = status.rag?.available
      ? `${status.rag.chunks} passages · ${status.rag.sources} sources`
      : "Index absent";
    document.querySelector("#model-state").textContent = status.llm?.model || "Non configuré";
    document.querySelector("#llm-state").textContent = status.llm?.configured
      ? "Clé configurée"
      : "Clé manquante";

    const connection = document.querySelector("#connection-state");
    connection.textContent = "API connectée";
    connection.classList.add("online");
    connection.classList.remove("offline");
  } catch (error) {
    document.querySelector("#api-state").textContent = error.message || "Indisponible";
    document.querySelector("#connection-state").textContent = "API inaccessible";
    document.querySelector("#connection-state").classList.add("offline");
    document.querySelector("#connection-state").classList.remove("online");
  }
}
