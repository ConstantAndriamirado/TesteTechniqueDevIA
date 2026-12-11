export class ChatRequestError extends Error {
  constructor(message, statusCode, errorCode = null) {
    super(message);
    this.name = "ChatRequestError";
    this.statusCode = statusCode;
    this.errorCode = errorCode;
  }
}

export async function streamChat(question, token, onEvent) {
  const response = await fetch("/chat/stream", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ question }),
  });

  if (!response.ok) {
    const result = await response.json();
    const validationErrors = Array.isArray(result.errors)
      ? result.errors.map((error) => `${error.field}: ${error.message}`).join("\n")
      : "";
    throw new ChatRequestError(
      [
        typeof result.detail === "string" ? result.detail : "La requête a échoué.",
        validationErrors,
      ].filter(Boolean).join("\n\n"),
      response.status,
      response.headers.get("X-Error-Code"),
    );
  }
  if (!response.body) {
    throw new Error("Le navigateur ne permet pas de lire la réponse progressive.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completed = false;

  async function handleFrame(frame) {
    const data = frame
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) return;

    const event = JSON.parse(data);
    if (event.type === "error") {
      throw new ChatRequestError(event.message, event.status_code, event.error_code);
    }
    await onEvent(event);
    if (event.type === "done") completed = true;
  }

  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      let frameEnd = buffer.indexOf("\n\n");
      while (frameEnd !== -1) {
        const frame = buffer.slice(0, frameEnd);
        buffer = buffer.slice(frameEnd + 2);
        await handleFrame(frame);
        frameEnd = buffer.indexOf("\n\n");
      }
      if (done) break;
    }
    if (buffer.trim()) await handleFrame(buffer);
  } finally {
    reader.releaseLock();
  }

  if (!completed) throw new Error("La connexion s'est terminée avant la réponse finale.");
}
