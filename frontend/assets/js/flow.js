const components = {
  interface: {
    index: "01",
    title: "Interface web",
    description:
      "Le navigateur affiche le chat et les détails techniques. Il envoie la question courante à l'API, puis lit les événements SSE pour afficher le texte au fil de sa génération.",
    files: [
      ["frontend/index.html", "Structure de la page du chat."],
      ["frontend/assets/css/dashboard.css", "Styles de l'interface du chat."],
      ["frontend/assets/js/main.js", "Événements utilisateur et orchestration de l'écran."],
      ["frontend/assets/js/api.js", "Appel HTTP et lecture des événements SSE."],
      ["frontend/assets/js/components/messages.js", "Bulles de messages et rendu du texte."],
      ["frontend/assets/js/components/technical-panel.js", "État technique, outils et sources."],
    ],
  },
  api: {
    index: "02",
    title: "API FastAPI",
    description:
      "L'API sert les pages, vérifie le jeton Bearer, valide la question et limite le débit. /chat/stream transmet la réponse progressive et la trace finale.",
    files: [
      ["app/api.py", "Routes HTTP, authentification, limites et flux SSE."],
      ["app/settings.py", "Chargement local des paramètres du projet."],
      ["tests/test_api.py", "Tests des routes et de la validation."],
    ],
  },
  agent: {
    index: "03",
    title: "Agent IA",
    description:
      "L'agent prépare l'invite sans ancien historique, demande au modèle de choisir les outils, exécute les appels autorisés et transmet la réponse finale au flux.",
    files: [
      ["app/agent.py", "Orchestration du modèle, du RAG et de MCP."],
      ["app/settings.py", "Fournisseur, modèle et chemins locaux."],
      ["tests/test_agent.py", "Tests des outils, des traces et du streaming."],
    ],
  },
  llm: {
    index: "04",
    title: "Modèle de langage",
    description:
      "Le fournisseur compatible OpenAI reçoit la question et les résultats d'outils nécessaires. Il choisit éventuellement un outil, puis rédige la réponse. Les secrets ne sont pas affichés sur cette page.",
    files: [
      [".env", "Configuration locale ignorée par Git : OPENAI_API_KEY, OPENAI_BASE_URL et OPENAI_MODEL."],
      ["app/settings.py", "Lecture et valeurs par défaut de la configuration."],
      ["app/agent.py", "Client du fournisseur et appels de complétion."],
    ],
  },
  rag: {
    index: "05",
    title: "Recherche RAG",
    description:
      "L'agent demande des passages pertinents. Le texte de la question est converti en vecteur localement, comparé aux vecteurs SQLite et retourné avec une citation et un score.",
    files: [
      ["app/rag.py", "Embeddings, similarité, recherche et citations."],
      ["app/agent.py", "Appel de search_internal_docs et trace des sources."],
      ["data/rag.sqlite3", "Index généré : textes découpés et vecteurs."],
    ],
  },
  mcp: {
    index: "06",
    title: "Serveur MCP",
    description:
      "Un processus Python séparé communique avec l'agent sur stdin/stdout (stdio). Il expose une calculatrice limitée et une recherche dans le catalogue.",
    files: [
      ["app/agent.py", "Lancement du client MCP et appel des outils."],
      ["app/mcp_server.py", "Outils calculate et search_services."],
      ["app/settings.py", "Chemin local du catalogue MCP."],
    ],
  },
  catalog: {
    index: "07",
    title: "Catalogue SQLite",
    description:
      "Cette base contient le catalogue fictif de services. MCP la consulte en lecture seule ; elle ne correspond pas à l'index documentaire RAG.",
    files: [
      ["data/services.sqlite3", "Base SQLite créée au démarrage du serveur MCP."],
      ["app/mcp_server.py", "Création du schéma, données de démonstration et recherche."],
      ["app/settings.py", "Chemin configuré dans MCP_DB_PATH."],
    ],
  },
  corpus: {
    index: "08",
    title: "Documents sources",
    description:
      "Les fichiers Markdown et texte sont les sources éditables des réponses documentaires. On les modifie ici, jamais directement dans la base SQLite.",
    files: [
      ["data/corpus/01_presentation.md", "Présentation de l'entreprise fictive."],
      ["data/corpus/02_support.md", "Horaires et règles de support."],
      ["data/corpus/03_securite.md", "Procédures et consignes de sécurité."],
    ],
  },
  ingestion: {
    index: "09",
    title: "Indexation RAG",
    description:
      "La commande d'indexation parcourt tout le corpus, découpe les textes, calcule les embeddings locaux et remplace les passages de l'index.",
    files: [
      ["app/ingest.py", "Point d'entrée de python -m app.ingest."],
      ["app/rag.py", "Découpage, génération des vecteurs et écriture SQLite."],
      ["data/corpus/", "Répertoire contenant les fichiers sources .md et .txt."],
    ],
  },
  "rag-index": {
    index: "10",
    title: "Index vectoriel",
    description:
      "La base générée conserve le texte des passages et les embeddings JSON. Pendant une recherche, l'application l'ouvre en lecture seule.",
    files: [
      ["data/rag.sqlite3", "Base générée par l'indexation du corpus."],
      ["app/rag.py", "Schéma chunks et lecture de l'index."],
      [".env.example", "Paramètre RAG_DB_PATH."],
    ],
  },
  embeddings: {
    index: "11",
    title: "Embeddings",
    description:
      "FastEmbed calcule les vecteurs sur la machine. Le modèle d'embeddings est téléchargé dans son cache local à la première utilisation ; le texte du corpus n'est pas envoyé à ce service.",
    files: [
      ["app/rag.py", "Chargement du modèle et création des vecteurs."],
      ["app/settings.py", "Paramètre RAG_EMBEDDING_MODEL."],
      ["pyproject.toml", "Dépendance FastEmbed."],
    ],
  },
};

const diagram = document.querySelector("#system-diagram");
const title = document.querySelector("#component-title");
const description = document.querySelector("#component-description");
const fileList = document.querySelector("#component-files");
const selectedIndex = document.querySelector("#selected-index");

function selectComponent(node) {
  const component = components[node.dataset.node];
  if (!component) return;

  for (const item of diagram.querySelectorAll(".node")) {
    const selected = item === node;
    item.classList.toggle("is-selected", selected);
    item.setAttribute("aria-pressed", String(selected));
  }

  selectedIndex.textContent = component.index;
  title.textContent = component.title;
  description.textContent = component.description;
  fileList.replaceChildren();

  for (const [path, role] of component.files) {
    const item = document.createElement("li");
    const location = document.createElement("code");
    const explanation = document.createElement("span");
    location.textContent = path;
    explanation.textContent = role;
    item.append(location, explanation);
    fileList.append(item);
  }
}

for (const node of diagram.querySelectorAll(".node")) {
  node.addEventListener("click", () => selectComponent(node));
  node.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      selectComponent(node);
    }
  });
}

selectComponent(diagram.querySelector('[data-node="interface"]'));
