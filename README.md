## NASA Space IR – Multimodal Image Retrieval & RAG

This project is a multimodal information retrieval system for NASA deep-space imagery. It combines **vector search** (text and image) with **LLM-based summarization** to let users search the NASA image archive by scientific concept or by visual appearance.

### Key Features

- **Scientific text retrieval (BERT)**: searches images using scientific descriptions and metadata.
- **Visual similarity search (CLIP)**: finds images that *look* similar to a text description.
- **RAG-style AI explanation (Llama 3 via Ollama)**: summarizes the top matches into a short scientific overview.
- **Streamlit UI**: simple web interface to control retrieval mode and visualize images.
- **ChromaDB vector store**: persistent storage for pre-computed text and image embeddings.

---

## High-Level Architecture

The system is containerized with `docker-compose` and is composed of four main services:

- **Frontend (`frontend`, Streamlit)**
  - Runs the Streamlit app in `frontend/app.py`.
  - Exposes port **8501** to the host.
  - Talks to the backend over HTTP using `BACKEND_URL` (defaults to `http://app_backend:8001` inside Docker).

- **Backend (`backend`, FastAPI)**
  - Runs the FastAPI app defined in `backend/main.py`.
  - Exposes port **8001** to the host.
  - Hosts three main endpoints:
    - `POST /search/text` – semantic text search (BERT).
    - `POST /search/image` – visual search (CLIP).
    - `POST /search/rag` – hybrid RAG endpoint that performs retrieval and LLM-based summarization.
  - Connects to:
    - **ChromaDB** (for vector search) via `CHROMA_HOST` / `CHROMA_PORT`.
    - **Ollama** (for Llama 3) via `OLLAMA_URL`.

- **Vector Store (`chromadb`)**
  - Runs the official Chroma server image.
  - Persists data under `./storage/chroma_db`.
  - Hosts two collections accessed by the backend:
    - `nasa_text_search` (BERT text embeddings).
    - `nasa_image_search` (CLIP image embeddings).

- **LLM Runtime (`ollama`)**
  - Runs the Ollama server with a local `llama3` model.
  - Persists models under `./storage/ollama_models`.
  - Exposes port **11434**, which the backend uses through an `OpenAI`-compatible client.

All services join a shared Docker network called `nasa_network`, and volumes are mounted for model and database persistence:

- `storage/model_weights/torch` and `storage/model_weights/huggingface` for PyTorch and HuggingFace caches.
- `storage/ollama_models` for Ollama models and manifests.
- `storage/chroma_db` for ChromaDB persistence.

---

## Project Structure (Folders)

At the top level, the repository is organized as follows:

```text
.
├── backend/
├── frontend/
├── notebook/
├── storage/
├── docker-compose.yml
└── README.md
```

- **`backend/`**: FastAPI service that exposes text/image search and RAG endpoints. Loads BERT and CLIP models, connects to ChromaDB, and calls Llama 3 via the Ollama `OpenAI`-compatible API.
- **`frontend/`**: Streamlit web UI for entering queries, configuring search mode/RAG, and visualizing retrieved NASA images and metadata.
- **`notebook/`**: Jupyter notebooks used for offline data preparation and indexing (scraping NASA data, generating text/image embeddings, and populating Chroma collections). Also contains the CSV dataset under `notebook/data/`.
- **`storage/`**: Persistent storage mounted into containers:
  - `storage/model_weights/` – cache for PyTorch and HuggingFace model weights used during embedding generation.
  - `storage/ollama_models/` – Ollama model store and metadata (e.g., `llama3` weights and manifests).
  - `storage/chroma_db/` – on-disk ChromaDB database with NASA image collections.
- **`docker-compose.yml`**: Orchestrates the multi-container setup (ChromaDB, backend, frontend, and Ollama) and wires networks, ports, volumes, and environment variables.
- **`README.md`**: Documentation of the system architecture, data flow, and deployment steps.

---

## Data & Offline Preprocessing Pipeline

Data preparation and indexing are done **offline** via Jupyter notebooks in the `notebook` folder:

- `notebook/00_data_scrpy.ipynb`
  - Scrapes or collects NASA deep-space image metadata (titles, descriptions, URLs, etc.).
  - Produces structured data such as `nasa_deep_space_images.csv` under `notebook/data/`.

- `notebook/01_Initial_Embedding_Indexing.ipynb`
  - Loads the cleaned NASA image dataset.
  - Computes **text embeddings** for titles / descriptions using:
    - `sentence-transformers` model: `all-MiniLM-L6-v2`.
  - Computes **image embeddings** (or text prompts as CLIP proxies) using:
    - `open_clip` model: `ViT-B-32` pretrained on `laion2b_s34b_b79k`.
  - Inserts these embeddings and associated metadata (title, description, URL, archive id, etc.) into Chroma collections:
    - `nasa_text_search`
    - `nasa_image_search`

Once this offline step is complete, the **online system** only performs queries against Chroma and does not need to recompute embeddings on every request.

---

## Online Request Flow & Data Direction

### 1. User Interaction (Frontend)

1. The user opens the Streamlit UI at `http://localhost:8501`.
2. In the sidebar, they choose:
   - **Search Focus**:
     - "Scientific Context (BERT)" → text-based search mode.
     - "Visual Features (CLIP)" → image-style based search mode.
   - **Images to Retrieve** (number of results).
   - Whether to **Enable AI Image Explainer** (RAG on/off).
3. The user types a natural language query (e.g., “Pillars of Creation”, “purple spiral galaxy”).

Streamlit sets:

- `current_search_mode = "text"` if the selected label contains “Scientific”.
- `current_search_mode = "image"` otherwise.

Based on these UI inputs, the frontend constructs a JSON payload:

- For RAG:
  - `{"query": <user_query>, "top_k": 3, "mode": "text" | "image"}`
  - Sent to `POST /search/rag` on the backend.
- For pure retrieval:
  - If `current_search_mode == "text"` → `POST /search/text`.
  - If `current_search_mode == "image"` → `POST /search/image`.

### 2. Retrieval Logic (Backend → ChromaDB)

Upon receiving a request, the backend performs the following steps (see `backend/main.py`):

- **Common configuration**:
  - Connects to ChromaDB via:
    - `client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)`.
    - Uses collections:
      - `text_col = client.get_collection("nasa_text_search")`
      - `image_col = client.get_collection("nasa_image_search")`
  - Loads models:
    - `bert_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)`
    - `clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')`
    - `clip_tokenizer = open_clip.get_tokenizer('ViT-B-32')`

- **Text search endpoint: `POST /search/text`**
  1. Encodes the query with BERT:
     - `emb = bert_model.encode(payload.query).tolist()`.
  2. Queries the Chroma text collection:
     - `text_col.query(query_embeddings=[emb], n_results=top_k)`.
  3. Returns the raw Chroma result (ids, distances, metadatas).

- **Image search endpoint: `POST /search/image`**
  1. Tokenizes the query for CLIP:
     - `text_token = clip_tokenizer([payload.query]).to(device)`.
  2. Encodes with CLIP:
     - `f = clip_model.encode_text(text_token)`.
     - `emb = F.normalize(f, p=2, dim=-1).cpu().numpy().flatten().tolist()`.
  3. Queries the Chroma image collection:
     - `image_col.query(query_embeddings=[emb], n_results=top_k)`.
  4. Returns the raw Chroma result (ids, distances, metadatas).

### 3. RAG Pipeline (Backend → ChromaDB → Ollama/Llama 3)

The RAG endpoint `POST /search/rag` orchestrates **retrieval + generation**:

1. **Mode selection**:
   - If `payload.mode == "image"`:
     - Uses CLIP encoding and queries `image_col`.
   - Else (default `"text"`):
     - Uses BERT encoding and queries `text_col`.
2. **Top-k retrieval**:
   - Fetches a fixed top-3:
     - `results = <collection>.query(..., n_results=3)`.
   - Extracts:
     - `ids = results['ids'][0]`
     - `metas = results['metadatas'][0]`
3. **Context construction**:
   - For each retrieved item, it cleans text fields via `clean_text`:
     - Strips HTML, unescapes entities, and normalizes whitespace.
   - Builds a list of bullet lines:
     - `- <title>: <short_description>`.
   - Joins them into `context_text`.
4. **LLM call (via Ollama’s OpenAI-compatible API)**:
   - Determines a label:
     - `"visual characteristics"` if `mode == "image"`.
     - `"scientific metadata"` otherwise.
   - Uses `llm_client = OpenAI(base_url=OLLAMA_URL, api_key="ollama", timeout=120.0)`.
   - Calls:
     - `llm_client.chat.completions.create(model="llama3", messages=[system, user])`.
   - The system prompt enforces:
     - “You are a NASA scientist. English only. 2 sentences max.”
   - The user prompt asks:
     - To summarize the results for the query using `context_text`.
5. **RAG response payload**:
   - Returns a structured JSON:
     - `"ai_overview"`: the 2-sentence summary (or a fallback error message).
     - `"hybrid_results"`:
       - `"metadatas"`: the retrieved item metadata list.
       - `"ids"`: the corresponding Chroma IDs.

### 4. Rendering Results (Backend → Frontend)

Back in the Streamlit app:

- If RAG is enabled:
  - Reads `data['ai_overview']` and shows an “AI Image Insights” panel.
  - Uses `data['hybrid_results']` to render images.
- If RAG is disabled:
  - Uses the raw Chroma-style response directly.

For each result, the frontend:

- Displays the image from `metadata['url']` (if present).
- Shows the title from `metadata['title']`.
- Provides an expander that reveals:
  - `metadata['desc']` as the scientific description.
  - `results_data['ids'][0][idx]` as the archive identifier (if available).

Thus, the **data flow** is:

`User (browser) → Streamlit frontend → FastAPI backend → ChromaDB (+ optionally Ollama) → FastAPI backend → Streamlit frontend → User`.

---

## Running the Project

### Prerequisites

- Docker and Docker Compose installed.
- A pre-created Docker network named `nasa_network`:
- (Optional) Run the offline notebooks to build the Chroma index and download models into `storage/`.

```bash
docker network create nasa_network
```


### Start All Services

From the project root:

1. Start services (build and run containers):
```bash
docker-compose up --build
```
2. Pull the Llama 3 model into the running Ollama container (only needed the first time, or when changing models):
```bash
docker exec -it ollama_service ollama pull llama3
```

This will:

- Start `chromadb` on the internal network.
- Start the FastAPI backend on `http://localhost:8001`.
- Start the Streamlit frontend on `http://localhost:8501`.
- Start the Ollama server on `http://localhost:11434` with its local model store.

Then open `http://localhost:8501` in your browser to use the NASA Space IR interface.




---

## Extending the System

Some possible extensions:

- Add more collections (e.g., for cataloging specific missions or instruments).
- Support image-to-image search by computing CLIP embeddings for uploaded images.
- Integrate additional LLMs or specialized models for scientific explanation.
- Enhance the UI with faceted filtering (mission, instrument, wavelength, year, etc.).

The existing modular separation between **frontend**, **backend APIs**, **vector store**, and **LLM runtime** makes it straightforward to evolve the system without tightly coupling components.

