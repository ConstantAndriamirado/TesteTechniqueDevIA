function appendInlineText(container, text) {
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let offset = 0;
  for (const match of text.matchAll(pattern)) {
    container.append(document.createTextNode(text.slice(offset, match.index)));
    const element = document.createElement(match[0].startsWith("**") ? "strong" : "code");
    element.textContent = match[0].startsWith("**") ? match[0].slice(2, -2) : match[0].slice(1, -1);
    container.append(element);
    offset = match.index + match[0].length;
  }
  container.append(document.createTextNode(text.slice(offset)));
}

function renderFormattedText(container, text) {
  let list = null;
  for (const line of String(text).split(/\r?\n/)) {
    const heading = line.match(/^#{1,3}\s+(.+)$/);
    const bullet = line.match(/^\s*(?:[-*]|\d+\.)\s+(.+)$/);
    if (!line.trim()) {
      list = null;
    } else if (heading) {
      const element = document.createElement("h3");
      appendInlineText(element, heading[1]);
      container.append(element);
      list = null;
    } else if (bullet) {
      if (!list) {
        list = document.createElement("ul");
        container.append(list);
      }
      const item = document.createElement("li");
      appendInlineText(item, bullet[1]);
      list.append(item);
    } else {
      const paragraph = document.createElement("p");
      appendInlineText(paragraph, line);
      container.append(paragraph);
      list = null;
    }
  }
}

function scrollToLatest(messagesElement) {
  messagesElement.scrollTop = messagesElement.scrollHeight;
}

export function createMessage(messagesElement, role, content, options = {}) {
  const row = document.createElement("article");
  row.className = `message ${role}${options.error ? " error-message" : ""}`;

  const meta = document.createElement("p");
  meta.className = "message-meta";
  meta.textContent = role === "user" ? "Vous" : "Assistant";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const body = document.createElement("div");
  body.className = "message-content";
  if (options.thinking) {
    const thinking = document.createElement("span");
    thinking.className = "thinking";
    thinking.append(document.createTextNode("Traitement en cours"));
    const dots = document.createElement("span");
    dots.className = "dots";
    dots.setAttribute("aria-hidden", "true");
    for (let index = 0; index < 3; index += 1) {
      dots.append(document.createElement("span"));
    }
    thinking.append(dots);
    body.append(thinking);
    row.classList.add("thinking-message");
  } else if (role === "assistant") {
    renderFormattedText(body, content);
  } else {
    const paragraph = document.createElement("p");
    paragraph.textContent = content;
    body.append(paragraph);
  }
  bubble.append(body);
  row.append(meta, bubble);
  messagesElement.append(row);
  scrollToLatest(messagesElement);
  return row;
}

export function setMessageStatus(row, message) {
  row.querySelector(".message-meta").textContent = `Assistant · ${message}`;
}

export function appendMessageDelta(messagesElement, row, text) {
  const body = row.querySelector(".message-content");
  if (row.classList.contains("thinking-message")) {
    body.replaceChildren();
    row.classList.remove("thinking-message");
    row.querySelector(".message-meta").textContent = "Assistant";
  }
  body.append(document.createTextNode(text));
  scrollToLatest(messagesElement);
}

export function finalizeMessage(messagesElement, row, content, error = false) {
  row.classList.remove("thinking-message");
  if (error) row.classList.add("error-message");
  row.querySelector(".message-meta").textContent = error ? "Assistant · erreur" : "Assistant";
  const body = row.querySelector(".message-content");
  body.replaceChildren();
  renderFormattedText(body, content);
  scrollToLatest(messagesElement);
}
