# Embedding Query

A powerful command-line interface for searching through various embedding collections using ChromaDB and OpenAI's text-embedding-3-large model. This tool enables semantic search across multiple categories including topics, movies, series, places, source works, and user queries.

## Features

- **Semantic Search**: Leverage OpenAI's text-embedding-3-large model for advanced similarity-based searches
- **Multiple Collections**: Search across different entity types:
  - Topics
  - Locations read-model (`t2slocations`, keyed on `ID_LOCATION`, command `t2slocation`)
  - Source works read-model (`t2ssourceworks`, keyed on `ID_SOURCE_WORK`, command `t2ssourcework`): the works movies and series are based on
  - Movies
  - TV Series
  - Persons (retired 2026-10-09, collection deleted: the `person` command points to `rapidfuzz_query`)
  - Characters
  - Groups
  - Lists
  - Collections
  - Deaths
  - Awards
  - Nominations
  - Movements
  - Anonymized Queries
- **ChromaDB Integration**: Persistent vector storage with HTTP client support
- **Configurable Settings**: Customize search behavior via configuration file or runtime commands
- **Performance Monitoring**: Track search times and memory usage
- **Compact Results Display**: Search results are displayed as a single aligned table (one row per result)
- **Docker Support**: Easy deployment with containerization
- **Interactive CLI**: User-friendly command-line interface with collection switching

## Prerequisites

- Python 3.12 or higher
- ChromaDB server
- OpenAI API key

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/vaugouin/embedding-query.git
cd embedding-query
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

When running locally, you can use a `.env` file for convenience (do not commit it):

```bash
# Copy the example file
cp .env.example .env
```

Then edit `.env` with your configuration:

```bash
# OpenAI API Key for embeddings creation
OPENAI_API_KEY=your_openai_api_key_here

# ChromaDB server configuration
CHROMADB_HOST=localhost
CHROMADB_PORT=8100
```

### 4. Configure Settings

Copy the example configuration file:

```bash
cp config.example.ini config.ini
```

Edit `config.ini` to customize your settings:

```ini
[search]
# Number of results to return (default: 1)
n_results = 1

# Similarity threshold for filtering (default: -1, disabled)
# Range: -1 (disabled) or 0.0 to 2.0
# Lower values = stricter matching
similarity_threshold = -1

[ls]
# Number of documents to display when listing (default: 50)
document_limit = 50
```

## Usage

### Starting the Application

```bash
python embedding-query.py
```

### Search Commands

The prompt names the current collection (`topic` at startup). `help` prints the list of commands; `quit`, `exit` or `q` leaves.

The application supports context-aware searches. You can switch between collections and perform searches:

#### Switch Collection and Search

```bash
# Search topics
Enter your topic search query: topic artificial intelligence

# Search movies
Enter your topic search query: movie inception

# Search series
Enter your topic search query: serie breaking bad

# Persons: retired 2026-10-09 (collection deleted), use rapidfuzz_query (person / aka)

# Companies and networks: retired 2026-11-07 (collections deleted), fastapi-text2sql resolves them with its in-memory lexicon

# Locations: the legacy QID-keyed collection was deleted on 2026-10-09, use t2slocation below

# Search the locations read-model (keyed on ID_LOCATION, document "<name>: <type>, <description>")
Enter your topic search query: t2slocation paris

# Search the source-works read-model (keyed on ID_SOURCE_WORK)
Enter your topic search query: t2ssourcework heart of darkness

# Search characters
Enter your topic search query: character walter white

# Search groups
Enter your topic search query: group the avengers

# Search lists
Enter your topic search query: list best sci fi

# Search collections
Enter your topic search query: collection imdb_top_250

# Search deaths
Enter your topic search query: death ned stark

# Search awards
Enter your topic search query: award academy awards

# Search nominations
Enter your topic search query: nomination best picture

# Search movements
Enter your topic search query: movement french new wave

# Search anonymized queries
Enter your topic search query: query what is the best movie
```

### Search Results Output

Search results are displayed in a compact table:

- A **header row** is printed with aligned columns
- Each result is printed as a **single row**
- The text that follows the first `:` is truncated to 60 characters, not dropped

Columns:

- `#` (result index)
- `ID`
- `Title`
- `Distance` (ChromaDB distance)
- `Levenshtein` (Levenshtein distance between your query and the extracted title)
- `Detail` (what follows the first `:` in the document, truncated to 60 characters). The column is
  printed only when at least one result has such a detail, so collections whose document is the bare
  label keep the five-column table they had. On `t2slocations` this column is the point of the
  exercise: Paris in France and Paris in Texas share a title, and only the detail tells them apart.

### The two locations collections

Two collections hold places, and they are not interchangeable:

- **`locations`** (command `location`) was the legacy one, keyed on the Wikidata QID
  (`locationid_<QID>_<lang>`), read by API 1.1.18 only. **Deleted on 2026-10-09**
  (EMBEDDING-UPDATE-010), Blue and 1.1.18 being retired; the command now says so.
- **`t2slocations`** (command `t2slocation`) is the read-model one, keyed on `ID_LOCATION`
  (`t2slocationid_<ID_LOCATION>_<lang>`), its document being `<name>: <type word>, <Wikidata
  description>`. API 1.1.19 reads it.
- **`t2ssourceworks`** (command `t2ssourcework`) holds the works movies and series are based on
  (Wikidata P144, `T_WC_T2S_SOURCE_WORK`), keyed on `ID_SOURCE_WORK`
  (`t2ssourceworkid_<ID_SOURCE_WORK>_<lang>`), its document being `<name>: <form or type word>,
  <year>, <Wikidata description>`. Built by process 217 of `embedding-update`, same rules as
  `t2slocations` below.

`t2slocations` (and `t2ssourceworks`) is opened with `get_collection`, **never** `get_or_create_collection`: its HNSW
configuration (`space = l2`, `ef_search = 100`) is set at creation by process 216 of
`embedding-update` and cannot be changed afterwards, so whichever program creates the collection
first decides it for ever. Until that process has run, the CLI says so at startup and the
`t2slocation` command stays disabled rather than creating the collection with the server defaults.

#### Continue Searching in Current Collection

Once you've set a collection, subsequent searches will use that collection:

Use `ls` to list documents in the current collection:

```bash
Enter your topic search query: ls
```

Modify runtime settings without restarting:

```bash
setting search n_result 5
setting search threshold 0.8
setting ls limit 100
setting collections
setting embedding provider gemini
setting display
```

### OpenAI or Gemini embeddings

Since 2026-12-14 (PROVIDER-INDEP-004) the searches can use either embeddings model, like the API does per request:

- `openai` (default): `text-embedding-3-large`, the collections themselves. Needs `OPENAI_API_KEY`.
- `gemini`: `gemini-embedding-2` at 768 dimensions, searched in the `<name>_gemini768` copies that embedding-update's `embedding-mirror-gemini.py` writes. The query is embedded with the prefix `task: search result | query: ` and scaled to norm 1, as the API does it. A copy whose metadata names another model or dimension is not searched. Needs `GOOGLE_API_KEY`; `OPENAI_API_KEY` is then optional.

Set it in `config.ini` (`[embedding] provider = gemini`, see `config.example.ini`) or at runtime with `setting embedding provider <openai|gemini>`; `setting display` shows the current one. `t2scharacters` has no Gemini copy.

### Collections Listing Output

The `setting collections` command prints a compact table (one row per collection) with aligned columns:

- `Name`
- `Count` (documents in the collection)
- `Index` (`hnsw`, `spann`, or `unknown`)
- `Space` (the distance function: `l2`, `cosine`, `ip`)
- `ef_search` (how many candidates a query explores; too low a value can miss an exact match)
- `ef_constr` (`ef_construction`, the build-time counterpart)
- `M` (`max_neighbors`, the graph's connectivity)
- `Embedder` (the embedding function recorded in the collection's configuration)

These values are read from `configuration_json` on a ChromaDB 1.x server, and from the legacy
`hnsw:*` metadata keys on a collection created by an older client, so collections built either way
appear in the same table. **They are set when the collection is created and cannot be changed
afterwards**, which is why this listing matters: a collection whose `space` is not the one its
builder intended has to be dropped and rebuilt, and nothing else in the stack will say so. There is
no error at query time, only worse ranking. `t2slocations` is expected to read `hnsw`, `l2`, `100`,
`100`, `16`; the CLI prints that reminder under the table.

**Read the numbers as effective, not as recorded.** The `chromadb` client fills whatever a collection
did not store with its own defaults (`l2`, `ef_search` 100, `ef_construction` 100, `max_neighbors`
16, see `collection_configuration.py`), so a column reading the same value for every collection can
mean "nothing was stored" as much as "set to this". Collections created by a 0.4.x client stored
nothing and ran with `search_ef` 10 at the time, yet will display 100 here. What the table does prove
is the effective configuration a query runs under now, which is what you want when checking that a
collection is not misconfigured. `Embedder` reads `legacy` for every collection built by this stack,
because the OpenAI embedding function is a client-side class that Chroma records under that marker
rather than by name.

## Docker Deployment

Never bake secrets into the Docker image. Do not copy `.env` into the image.

The repository includes a `.dockerignore` that excludes `.env` files from the Docker build context.

At runtime, pass secrets from a host-managed env file using Docker's `--env-file` option. The env file should live outside the app source tree, for example:

`/home/debian/docker/embedding-query/.env`

```bash
docker build -t embedding-query .
docker run -it --rm --network="host" \
  --env-file /home/debian/docker/embedding-query/.env \
  -v $(pwd)/config.ini:/app/config.ini \
  embedding-query
```

On the VPS, `start.sh` builds the image as `embedding-query-python-app` and runs it the same way, with the `config.ini` baked into the image (no bind mount).

## Configuration Reference

Search settings:

| Setting | Description | Default |
|---------|-------------|---------|
| `n_results` | Number of search results to return | 1 |
| `similarity_threshold` | Maximum distance for filtering results (`-1` disables) | -1 |

List settings:

| Setting | Description | Default |
|---------|-------------|---------|
| `document_limit` | Number of documents to display when listing | 50 |

## Architecture

- **OpenAI Embedding Function**: Integrates OpenAI embeddings into ChromaDB-compatible interface.
- **ChromaDB Client**: HTTP client connecting to a ChromaDB server.
- **Collections & Search**: Pre-defined collections and a configurable search pipeline.

## Troubleshooting

Check ChromaDB connectivity:

```bash
curl http://${CHROMADB_HOST}:${CHROMADB_PORT}/api/v2/heartbeat
```

Check that `OPENAI_API_KEY` is present in your environment.

## Requirements

See [requirements.txt](requirements.txt) for dependencies.

## Contributing

Contributions welcome — open a Pull Request.

## Support

For issues, visit the [GitHub repository](https://github.com/vaugouin/embedding-query).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

Copyright (c) 2025 Philippe Vaugouin
