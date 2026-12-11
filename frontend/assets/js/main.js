import { ChatRequestError, streamChat } from "./api.js";
import {
  appendMessageDelta,
  createMessage,
  finalizeMessage,
  setMessageStatus,
} from "./components/messages.js";
import { loadSystemStatus, renderTrace, resetTechnicalPanel } from "./components/technical-panel.js";

const messagesElement = document.querySelector("#messages");
const questionElement = document.querySelector("#question");
const sendButton = document.querySelector("#send-button");
const newConversationButton = document.querySelector("#new-conversation");
const tokenElement = document.querySelector("#agent-token");
let activeToken = "";

function resetConversation() {
  messagesElement.replaceChildren();
  createMessage(
    messagesElement,
    "assistant",
    "Bonjour ! Posez une question sur les informations disponibles. Les outils et les sources apparaîtront dans le panneau technique.",
  );
  resetTechnicalPanel();
  questionElement.focus();
}

document.querySelector("#save-token").addEventListener("click", () => {
  activeToken = tokenElement.value.trim();
  tokenElement.value = "";
  tokenElement.placeholder = activeToken
    ? "Jeton chargé pour cette page"
    : "Valeur de AGENT_API_KEY";
  tokenElement.closest("details").open = false;
  questionElement.focus();
});

newConversationButton.addEventListener("click", resetConversation);

document.querySelector("#chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionElement.value.trim();
  if (!question || sendButton.disabled) return;
  if (!activeToken) {
    document.querySelector(".token-settings").open = true;
    tokenElement.focus();
    return;
  }

  createMessage(messagesElement, "user", question);
  questionElement.value = "";
  sendButton.disabled = true;
  newConversationButton.disabled = true;
  sendButton.textContent = "Envoi…";
  document.querySelector("#http-state").textContent = "Requête en cours";
  document.querySelector("#duration-state").textContent = "—";
  resetTechnicalPanel();
  const responseMessage = createMessage(messagesElement, "assistant", "", { thinking: true });
  const startedAt = performance.now();
  let answer = "";

  try {
    await streamChat(question, activeToken, async (event) => {
      if (event.type === "progress") {
        setMessageStatus(responseMessage, event.message);
      } else if (event.type === "delta") {
        answer += event.text;
        appendMessageDelta(messagesElement, responseMessage, event.text);
      } else if (event.type === "done") {
        answer = typeof event.answer === "string" ? event.answer : answer;
        finalizeMessage(messagesElement, responseMessage, answer);
        renderTrace(event.trace);
        document.querySelector("#http-state").textContent = "200 OK";
      }
    });
  } catch (error) {
    const statusCode = error instanceof ChatRequestError ? error.statusCode : null;
    const errorCode = error instanceof ChatRequestError ? error.errorCode : null;
    document.querySelector("#http-state").textContent = statusCode
      ? `${statusCode} Erreur`
      : "Échec réseau";
    const errorTitle = statusCode ? `**Échec HTTP ${statusCode}**\n\n` : "";
    const errorDetails = errorCode ? `\n\nCode technique : ${errorCode}` : "";
    finalizeMessage(
      messagesElement,
      responseMessage,
      errorTitle + error.message + errorDetails,
      true,
    );
    renderTrace([]);
  } finally {
    document.querySelector("#duration-state").textContent =
      `${((performance.now() - startedAt) / 1000).toFixed(2)} s`;
    sendButton.disabled = false;
    newConversationButton.disabled = false;
    sendButton.textContent = "Envoyer";
    questionElement.focus();
  }
});

questionElement.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    document.querySelector("#chat-form").requestSubmit();
  }
});

resetConversation();
loadSystemStatus();
