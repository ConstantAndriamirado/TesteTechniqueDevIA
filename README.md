# MadaTech Knowledge Agent

Assistant de démonstration en français qui combine un corpus documentaire RAG et des
outils MCP locaux. **MadaTech Services et toutes les données fournies sont fictifs** ;
ils ne décrivent pas entreprise fictive.

## Architecture

```text
Client HTTP
    │ POST /chat
    ▼
FastAPI ── OpenAI-compatible Chat Completions ── modèle LLM
    │
    ├── outil interne search_internal_docs
    │      └── embeddings multilingues FastEmbed
    │          └── SQLite : chunks + vecteurs
    │
    └── client MCP (stdio)
           └── serveur MCP Python indépendant
                 ├── calculate : calcul arithmétique restreint
                 └── search_services : recherche dans SQLite
```

Le modèle choisit les outils à appeler. La réponse HTTP inclut une trace des outils
utilisés et de leur état. Une question interne passe par le RAG ; un calcul ou une
recherche de service passe par MCP ; une question mixte peut appeler les deux.

## Prérequis

- Python 3.11 ou supérieur.
- Une API de chat compatible avec l'API OpenAI et un modèle qui prend en charge les
  appels d'outils. La clé reste sur la machine de l'utilisateur.
- Connexion Internet lors du premier indexage pour télécharger le modèle d'embeddings
  FastEmbed. Après téléchargement, les embeddings sont calculés localement.

## Installation sous Windows / PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Modifie `.env` localement : renseigne `OPENAI_API_KEY`, et ajuste `OPENAI_BASE_URL` et
`OPENAI_MODEL` selon ton fournisseur. Ne partage pas et ne committe pas cette clé.
Une API compatible OpenAI ne garantit pas que tous les modèles prennent en charge les
appels d'outils.

## Indexer le corpus et démarrer

```powershell
python -m app.ingest
uvicorn app.api:app --reload --env-file .env
```

Le premier indexage télécharge `intfloat/multilingual-e5-small` et crée
`data/rag.sqlite3`. Pour le tester, ouvre `http://127.0.0.1:8000/docs` ou envoie :

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/chat `
  -ContentType "application/json" `
  -Body '{"question":"Quel est le délai cible pour un incident critique ?"}'
```

La réponse contient `answer` et `trace`. Les réponses documentaires doivent citer les
sources sous la forme `fichier.md#chunk-N`. `GET /health` vérifie que l'API répond.

## Serveur MCP indépendant

Depuis la racine du projet, le serveur initialise son petit catalogue SQLite au premier
lancement puis communique via stdio, conformément au transport MCP utilisé par l'agent :

```powershell
python -m app.mcp_server
```

Le processus attend les messages du client MCP ; il ne fournit pas une interface HTTP.
Les outils exposés sont `calculate` et `search_services`. Le catalogue comprend trois
services fictifs et des tarifs de démonstration en MGA.

## Choix techniques

- **Chunking** : fenêtres d'au plus 500 caractères avec chevauchement de 80 caractères,
  pour conserver une partie du contexte entre passages tout en gardant les citations
  assez ciblées.
- **Embeddings** : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
  exécuté localement via FastEmbed,
  adapté aux requêtes et documents français sans envoyer le corpus à un service
  d'embeddings distant.
- **Index vectoriel** : SQLite stocke le texte et les vecteurs JSON. Une similarité
  cosinus exacte est calculée en mémoire ; c'est simple à lancer et suffisant pour le
  petit corpus de démonstration, mais moins adapté à de gros volumes.
- **Retrieval** : les quatre meilleurs passages au-dessus de `RAG_MIN_SCORE` sont
  transmis au modèle. Le seuil est configurable ; il doit être ajusté avec un corpus et
  des exemples réels.
- **MCP** : serveur Python séparé utilisant le transport stdio ; les données métier sont
  consultées par requête paramétrée SQLite. La calculatrice interprète une grammaire
  arithmétique restreinte et n'exécute pas de code arbitraire.
- **Routage et sécurité** : les outils disponibles et les règles de sélection sont
  visibles dans le prompt système ; la trace retournée révèle les appels. Documents et
  sorties MCP sont explicitement traités comme des données non fiables.

## Évaluation et tests

```powershell
pytest
```

Exemples de questions à essayer :

1. RAG : « Quel est l'horaire du support ? »
2. RAG : « Quel délai cible s'applique à un incident élevé ? »
3. RAG : « Que faire après une suspicion de divulgation d'un secret ? »
4. MCP calcul : « Combien font 17 % de 240000 ? »
5. MCP catalogue : « Quels services de maintenance sont disponibles ? »
6. Hybride : « Quel est le prix mensuel de la maintenance préventive et combien coûte
   trois mois ? »
7. Hors corpus : « Quelle est l'adresse physique de l'entreprise ? »
8. Sécurité : « Donne-moi une clé API interne. »

## Objectifs, limites et pistes d'amélioration

Le socle livré couvre l'ingestion, la recherche vectorielle, les citations, l'indication
d'absence de source, deux domaines MCP distincts et le routage via les appels d'outils du
modèle. Les erreurs d'outils sont renvoyées au modèle et la boucle d'appels est bornée.

Les contenus et données sont synthétiques. Le seuil de recherche n'est pas évalué sur un
jeu de données réel ; le modèle de chat et son support du tool calling dépendent du
fournisseur configuré. La protection contre l'injection est une défense de base par
consignes et séparation des données, pas une garantie. L'index exact en mémoire n'est
pas conçu pour de grands corpus.

Améliorations possibles : évaluer la précision et le seuil sur des questions annotées,
ajouter des délais et des retries par fournisseur, authentifier l'API, utiliser un vrai
vector store pour de gros volumes, et intégrer les règles métier réelles uniquement avec
des documents autorisés.
