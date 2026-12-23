# Spatio-Temporal Retrieval

This project indexes the Reuters-21578 collection in Elasticsearch and provides
a Streamlit search interface. The repository includes the 22 raw Reuters
`.sgm` files in `IR-data/`.

## Requirements

- Docker with Docker Compose v2
- Python 3.10 or later
- Internet access for spaCy model download and uncached place geocoding

## Rebuild the Elasticsearch index from the raw data

Run these commands from the repository root.

### 1. Start Elasticsearch

```shell
docker compose up -d
```

The Compose service listens on `http://localhost:9200`. It stores its data in
the `es_data` Docker volume. Elasticsearch is configured with a 2 GB Java heap;
allow Docker enough memory to run it.

### 2. Install Python and notebook dependencies

Create and activate a virtual environment:

```shell
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```shell
source .venv/bin/activate
```

Then install the project and notebook dependencies and download the spaCy
English model used for extracting dates and places:

```shell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt jupyterlab beautifulsoup4 spacy
python -m spacy download en_core_web_lg
```

### 3. Recreate the processed data from `.sgm`

Open the repository in your preferred Jupyter environment (JupyterLab, Jupyter Notebook, or VS Code).

If you want to use JupyterLab, start it from the repository root:

```shell
python -m jupyter lab
```

Open `Spatio_Temporal_Retrieval.ipynb` and run its cells from the beginning
Run the cells from the beginning through the Task 3 cell that writes
`ir_project_output/es_index_mapping.json`. This parses the raw `.sgm` files,
extracts and normalizes temporal expressions, geocodes places, saves the
processed data, and generates the Elasticsearch mapping, including the
`geopoint_source` field required by Task 4. The first run may take a while:
geocoding is rate-limited and requires internet access. Existing geocoding
results are reused from `ir_project_output/geocode_cache.json`.

### 4. Build and verify the index

Open `Spatio_Temporal_Retrieval-part2.ipynb` and run the cells in the **Task 4
- Indexing the Documents into Elasticsearch** section, through its verification
cell. The indexer recreates the index named `reuters_spatio_temporal`, bulk
loads the processed articles, and checks the final count. A successful run
reports **21,578** indexed documents and **0** failures.

> **Warning:** Re-running Task 4 deletes and recreates the existing
> `reuters_spatio_temporal` index.

## Run the search application

With Elasticsearch running and the index built:

```shell
python -m streamlit run app.py
```

Open the app at [http://localhost:8501](http://localhost:8501).
