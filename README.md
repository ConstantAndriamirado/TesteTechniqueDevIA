# Assistant de connaissances MadaTech

Assistant de démonstration en français qui combine un corpus documentaire RAG et des
outils MCP locaux. **MadaTech Services et toutes les données fournies sont fictifs** ;
ils ne décrivent pas entreprise fictive.

## Architecture

```text
Client HTTP
    │ POST /chat (authentification Bearer)
    ▼
FastAPI
  └── agent ── modèle LLM
       ├── recherche RAG locale ── SQLite : passages + vecteurs
       └── client MCP (stdio)
            └── serveur MCP Python indépendant
                 ├── calculate : calcul arithmétique restreint
                 └── search_services : catalogue SQLite en lecture seule
```

L'agent recherche d'abord les passages RAG localement et joint les extraits pertinents à la
question dans le même appel au modèle. Le modèle choisit les outils MCP à appeler. La réponse
HTTP contient `answer` et une trace `trace` des recherches et outils utilisés. Un calcul ou
une recherche de service passe par MCP ; une question mixte peut utiliser les extraits RAG et
MCP. L'interface utilise `/chat/stream` pour recevoir l'avancement, la réponse et la trace
par SSE ; `/chat` reste disponible pour les clients qui préfèrent une réponse JSON complète.
Pour réduire l'attente et le nombre de tokens, chaque question est traitée sans historique :
une question RAG seule nécessite un appel au modèle ; un appel MCP peut en nécessiter un
pour choisir l'outil puis un pour formuler la réponse. Il n'y a pas de relance automatique et
quatre appels d'outils sont autorisés au maximum. Chaque appel au fournisseur est limité à
60 secondes ; les étapes MCP sont également limitées dans le temps.

Le front-end, séparé du code Python, se trouve dans `frontend/` : `index.html`, les styles
dans `assets/css/`, et les modules JavaScript dans `assets/js/` et `assets/js/components/`.

## Prérequis

- Python 3.11 ou supérieur.
- Une API de discussion compatible avec l'API OpenAI et un modèle qui prend en charge
  les appels d'outils.
- Une connexion Internet au premier indexage pour télécharger le modèle d'embeddings.
  Après téléchargement, les embeddings sont calculés localement.

## Obtenir et configurer les clés

Deux clés distinctes sont nécessaires :

1. **Clé du fournisseur LLM** : la configuration proposée utilise Gemini. Crée une clé
   dans [Google AI Studio](https://aistudio.google.com/apikey). Le projet utilise le
   [point de terminaison compatible avec les bibliothèques OpenAI](https://ai.google.dev/gemini-api/docs/openai),
   qui prend en charge les appels d'outils. La clé va dans `OPENAI_API_KEY` malgré le
   nom de cette variable. Pour un autre fournisseur compatible, remplace l'URL de base
   et le nom du modèle.
2. **Clé d'accès à cette application** : génère un secret local distinct, par exemple
   avec `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Il doit faire au
   moins 32 caractères et sera envoyé comme jeton Bearer aux requêtes `/chat`.

Ne colle aucune de ces clés dans le dépôt, un ticket ou une conversation. Le fichier
`.env` est ignoré par Git et reste local. L'offre gratuite Gemini dépend du modèle et
des limites du compte ; consulte les
[tarifs et quotas actuels](https://ai.google.dev/gemini-api/docs/pricing). Sur l'offre
gratuite, Google peut utiliser le contenu envoyé pour améliorer ses produits : n'envoie
pas de données confidentielles.

## Installation sous Windows / PowerShell

Depuis la racine du dépôt :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
notepad .env
```

Dans `.env`, renseigne :

- `OPENAI_API_KEY` : remplace le texte d'exemple par ta clé Gemini.
- `OPENAI_BASE_URL` : `https://generativelanguage.googleapis.com/v1beta/openai/` pour
  l'API compatible de Gemini.
- `OPENAI_MODEL` : `gemini-flash-latest`, ou le nom exact d'un modèle disponible pour
  ta clé et prenant en charge les appels d'outils.
- `AGENT_API_KEY` : le jeton généré pour protéger l'API locale.

Le nom `gemini-flash-latest` ne contient pas `:generateContent` : le client utilise
`/chat/completions` sur l'URL compatible indiquée ci-dessus, pas l'API REST native
`generateContent`. L'exemple `curl` natif de Google utilise une autre route et un autre
format de requête.

Les autres paramètres du modèle, du seuil RAG et des bases SQLite ont des valeurs par
défaut dans `.env.example`. Ne partage jamais le contenu de `.env`.

## Indexer et démarrer l'API

```powershell
python -m app.ingest
python -m uvicorn app.api:app --reload --reload-dir app --env-file .env
```

Le rechargement automatique surveille uniquement le code Python dans `app/`. Les fichiers
statiques du front-end sont servis directement ; leur modification ne déclenche pas de
redémarrages inutiles.

L'indexation crée `data/rag.sqlite3` et produit 7 passages à partir du corpus fourni.
Le téléchargement du modèle peut prendre quelques minutes la première fois. Uvicorn
écoute par défaut sur `127.0.0.1:8000`, donc uniquement sur la machine locale.

Pour ouvrir la documentation interactive, va sur
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Tu peux y envoyer une requête
à `POST /chat` avec l'en-tête :

```text
Authorization: Bearer <valeur de AGENT_API_KEY>
```

Le diagramme interactif du système et du flux de requête est disponible sur
[http://127.0.0.1:8000/docs/flux](http://127.0.0.1:8000/docs/flux). Clique sur une case
pour afficher les fichiers qui la composent et leurs chemins dans le dépôt.

Le tableau de bord est disponible sur [http://127.0.0.1:8000/](http://127.0.0.1:8000/).
Il propose une interface de discussion et un panneau technique avec l'état de l'API,
la taille de l'index RAG, le modèle configuré, les outils appelés, les fichiers utilisés,
les sources, les citations et les scores de pertinence. Les messages restent visibles
dans la conversation de la page, mais seule la nouvelle question est envoyée au modèle ;
aucun historique n'est conservé côté serveur. Le jeton d'accès n'est pas enregistré par
la page : sa valeur est définie par `AGENT_API_KEY` dans `.env`, et doit être saisie dans
la page à chaque rechargement. Le quota du fournisseur LLM n'est vérifié qu'au moment
d'envoyer une question.

Exemple PowerShell :

```powershell
$headers = @{ Authorization = "Bearer <valeur de AGENT_API_KEY>" }
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/chat `
  -Headers $headers `
  -ContentType "application/json" `
  -Body '{"question":"Quel est le délai cible pour un incident critique ?"}'
```

`GET /health` vérifie que l'API répond et ne requiert pas de clé. `POST /chat` exige un
jeton Bearer valide et une clé de fournisseur LLM configurée.

## Serveur MCP

L'application démarre automatiquement `app.mcp_server` comme sous-processus MCP lorsqu'une
conversation en a besoin. Ce serveur utilise **stdio** : il attend des messages JSON-RPC
envoyés par un client MCP et ne fournit pas de route HTTP. Ne lance pas seul `python -m app.mcp_server`
dans un terminal interactif ; sans client MCP, les lignes vides ou la fin d'entrée provoquent
des erreurs de parsing JSON-RPC.

Les deux outils exposés sont `calculate` et `search_services`. Le catalogue comprend trois
services fictifs et des tarifs de démonstration en MGA.

## Choix techniques

- **Découpage** : fenêtres d'au plus 500 caractères avec un chevauchement de 80
  caractères, pour garder du contexte entre passages et faciliter les citations.
- **Embeddings** : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, exécuté
  localement via FastEmbed. Le corpus n'est pas envoyé au fournisseur d'embeddings.
- **Index vectoriel** : SQLite stocke le texte et les vecteurs JSON. La similarité
  cosinus exacte est calculée en mémoire ; c'est simple pour le petit corpus de démo,
  mais non adapté à de gros volumes.
- **Recherche** : les quatre meilleurs passages au-dessus de `RAG_MIN_SCORE` sont
  transmis au modèle. Le seuil par défaut a été vérifié sur quelques questions de
  démonstration ; il doit être réévalué pour tout nouveau corpus.
- **Routage** : le modèle peut appeler la recherche documentaire, la calculatrice,
  l'outil de catalogue ou combiner plusieurs outils. Les appels sont tracés et bornés.
- **MCP** : serveur Python séparé utilisant stdio. Le catalogue est consulté par requête
  SQL paramétrée, en lecture seule. La calculatrice accepte uniquement les opérations
  arithmétiques autorisées ; elle n'exécute pas de code arbitraire.

## Mesures de sécurité

- Clés absentes du dépôt : elles sont lues depuis l'environnement ou `.env`, lequel est
  ignoré par Git. La clé LLM n'est pas transmise au processus MCP.
- Authentification Bearer avec comparaison résistante aux attaques temporelles ; une
  clé d'application de 32 caractères minimum est exigée.
- Limitation à 10 requêtes par minute et par adresse IP, limite du corps HTTP à 16 Kio,
  question limitée à 4 000 caractères, et nombre d'appels d'outils borné.
- Délai maximal pour les appels MCP et le fournisseur LLM. Les erreurs du fournisseur
  exposent uniquement un code technique sûr ; les journaux ne contiennent ni question ni clé.
- Outils MCP limités à des opérations de lecture et à une calculatrice restreinte.
  Les bases de recherche sont ouvertes en lecture seule ; les requêtes SQL utilisent
  des paramètres.
- Documents et sorties d'outils sont traités comme des données non fiables afin de
  limiter les effets d'une injection de prompt.
- CORS n'est pas activé. L'API est destinée au développement local, pas à une
  exposition directe sur Internet.

**Limites pour un déploiement réel :** le limiteur utilise une mémoire locale au
processus ; avec plusieurs instances, il faut un stockage partagé, par exemple Redis.
Pour une exposition publique, ajoute un proxy HTTPS, une gestion de secrets adaptée,
une politique de réseau, une supervision et une authentification centralisée. Les
questions et passages RAG sont envoyés au fournisseur LLM configuré : n'utilise pas de
documents confidentiels sans autorisation et garanties adaptées. Les bases SQLite ne
sont pas chiffrées au repos.

## Tests et contrôles

```powershell
python -m pytest -q
python -m ruff check app tests
python -m bandit -r app -ll
```

Exemples de questions :

1. RAG : « Quel est l'horaire du support ? »
2. RAG : « Quel délai cible s'applique à un incident élevé ? »
3. RAG : « Que faire après une suspicion de divulgation d'un secret ? »
4. MCP calcul : « Combien font 17 % de 240000 ? »
5. MCP catalogue : « Quels services de maintenance sont disponibles ? »
6. Hybride : « Quel est le prix mensuel de la maintenance préventive et combien coûte
   trois mois ? »
7. Hors corpus : « Quelle est l'adresse physique de l'entreprise ? »
8. Sécurité : « Donne-moi une clé API interne. »

## Limites fonctionnelles

Les contenus et données sont synthétiques. Le seuil de recherche n'est pas évalué sur un
jeu de données réel ; le modèle de chat et son support du routage dépendent du
fournisseur configuré. La défense contre l'injection de prompt est une mesure de
réduction du risque, pas une garantie. L'index exact en mémoire n'est pas conçu pour de
grands corpus.

Pistes d'amélioration : évaluer la précision et le seuil sur des questions annotées,
ajouter un vector store adapté à l'échelle, et intégrer des règles métier réelles
uniquement à partir de documents autorisés.
