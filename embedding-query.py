import pandas as pd
import numpy as np
import openai
import os
from dotenv import load_dotenv
import chromadb
#from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
#pip install psutil
import psutil
from datetime import datetime, timedelta
import time
import configparser
from rapidfuzz.distance import Levenshtein

def levenshtein_distance(a: str, b: str) -> int:
    return int(Levenshtein.distance(a or "", b or ""))
    
# Load environment variables from .env file
load_dotenv()

# Load configuration from config.ini
config = configparser.ConfigParser()
config.read('config.ini')

# Read search settings
SEARCH_N_RESULTS = config.getint('search', 'n_results', fallback=1)
SEARCH_SIMILARITY_THRESHOLD = config.getfloat('search', 'similarity_threshold', fallback=-1)

# Read ls settings
LIST_DOCUMENT_LIMIT = config.getint('ls', 'document_limit', fallback=50)

# PROVIDER-INDEP-004 (2026-12-14). Which embeddings the searches use: openai (text-embedding-3-large,
# the collections themselves) or gemini (gemini-embedding-2 at 768 dimensions, the <name>_gemini768
# copies written by embedding-update's embedding-mirror-gemini.py). config.ini [embedding] provider,
# changed at runtime with "setting embedding provider <openai|gemini>". Each provider needs its own
# key only when it is used: OPENAI_API_KEY or GOOGLE_API_KEY in .env.
EMBEDDING_PROVIDER = config.get('embedding', 'provider', fallback='openai').strip().lower()
GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"
GEMINI_EMBEDDING_DIM = 768
# The query side of the instruction the documents were embedded with ("title: none | text: ...");
# gemini-embedding-2 ignores task_type, the instruction goes in the text.
GEMINI_QUERY_PREFIX = "task: search result | query: "

openai.api_key = os.getenv("OPENAI_API_KEY")
if EMBEDDING_PROVIDER == "openai" and not openai.api_key:
    raise ValueError("OPENAI_API_KEY not found in environment variables. Please check your .env file, "
                     "or set [embedding] provider = gemini in config.ini.")


def gemini_query_vector(strquery):
    """One unit-norm 768-dimension vector, embedded like the API does it (gemini_embeddings.py)."""
    from google import genai
    from google.genai import types as genai_types
    strkey = os.getenv("GOOGLE_API_KEY")
    if not strkey:
        raise ValueError("GOOGLE_API_KEY not found in environment variables (needed by provider gemini).")
    response = genai.Client(api_key=strkey).models.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        contents=[genai_types.Content(parts=[genai_types.Part(text=GEMINI_QUERY_PREFIX + strquery)])],
        config=genai_types.EmbedContentConfig(output_dimensionality=GEMINI_EMBEDDING_DIM))
    vec = np.array(response.embeddings[0].values, dtype=np.float32)
    norm = np.linalg.norm(vec)
    return (vec / norm if norm else vec).tolist()


def gemini_copy(collection):
    """The <name>_gemini768 copy of a collection, checked to hold gemini-embedding-2@768; None if absent."""
    strname = f"{collection.name}_gemini{GEMINI_EMBEDDING_DIM}"
    try:
        copy = chroma_client.get_collection(name=strname, embedding_function=None)
    except Exception as e:
        print(f"No Gemini copy {strname} ({e}).")
        return None
    meta = copy.metadata or {}
    if meta.get("embedding_model") != GEMINI_EMBEDDING_MODEL or int(meta.get("embedding_dim") or 0) != GEMINI_EMBEDDING_DIM:
        print(f"{strname}: metadata {meta} does not name {GEMINI_EMBEDDING_MODEL}@{GEMINI_EMBEDDING_DIM}; not searched.")
        return None
    return copy

class OpenAIEmbeddingFunction:
    def __init__(self, model="text-embedding-3-large"):
        self.model = model

    def __call__(self, input):
        """Generate embeddings for a list of texts using OpenAI's embedding model."""
        response = openai.embeddings.create(
            input=input, # Ensure parameter name matches ChromaDB's expectations
            model=self.model
        )
        # Convert to numpy arrays for ChromaDB compatibility
        embeddings = [item.embedding for item in response.data]
        return [np.array(embedding) for embedding in embeddings]
    
    def embed_query(self, input):
        """Generate embedding for a single query text - required by ChromaDB."""
        # Handle both single string and list inputs
        if isinstance(input, str):
            query_input = [input]
        else:
            query_input = input
            
        response = openai.embeddings.create(
            input=query_input,
            model=self.model
        )
        # Return as a list of numpy arrays (same format as __call__ method)
        embeddings = [item.embedding for item in response.data]
        return [np.array(embedding) for embedding in embeddings]
    
    def name(self):
        """Return the name of the embedding function for ChromaDB compatibility."""
        return f"openai_{self.model.replace('-', '_')}"

# Initialize ChromaDB with persistent storage
chroma_client = chromadb.HttpClient(
    host=os.getenv("CHROMADB_HOST", "localhost"), 
    port=int(os.getenv("CHROMADB_PORT", "8100"))
)

# Initialize ChromaDB with OpenAI's embedding function
embedding_function = OpenAIEmbeddingFunction(model="text-embedding-3-large")

print("ChromaDB initialized with a text-embedding-3-large model.")

# Get the virtual memory details
memory_info = psutil.virtual_memory()
# Print the available memory
print("Démarrage de l'API")
print(f"Total Memory: {memory_info.total / (1024 ** 3):.2f} GB")
print(f"Available Memory: {memory_info.available / (1024 ** 3):.2f} GB")
print(f"Used Memory: {memory_info.used / (1024 ** 3):.2f} GB")
print(f"Free Memory: {memory_info.free / (1024 ** 3):.2f} GB")
print(f"Memory Usage: {memory_info.percent}%")

# Create or load entity collections with the custom embedding function
CHROMADB_COLLECTIONS_BY_NAME = {
    name: chroma_client.get_or_create_collection(name=name, embedding_function=embedding_function)
    # "locations" (keyed on the QID) was deleted on 2026-10-09 with API 1.1.18 (EMBEDDING-UPDATE-010):
    # places are searched in t2slocations, command t2slocation.
    # "companies" and "networks" were deleted on 2026-11-07 (FASTAPI-TEXT2SQL-360): the API resolves
    # company and network names with its in-memory lexicon on T_WC_T2S_COMPANY / T_WC_T2S_NETWORK.
    # "persons" was deleted on 2026-10-09: person names are resolved with rapidfuzz on
    # T_WC_T2S_PERSON / T_WC_T2S_PERSON_ALSO_KNOWN_AS (see the rapidfuzz_query tool).
    for name in [
        "movies",
        "series",
        "topics",
        "groups",
        "characters",
        "lists",
        "collections",
        "deaths",
        "awards",
        "nominations",
        "movements",
    ]
}

topics = CHROMADB_COLLECTIONS_BY_NAME["topics"]
movies = CHROMADB_COLLECTIONS_BY_NAME["movies"]
series = CHROMADB_COLLECTIONS_BY_NAME["series"]
characters = CHROMADB_COLLECTIONS_BY_NAME["characters"]
groups = CHROMADB_COLLECTIONS_BY_NAME["groups"]
lists = CHROMADB_COLLECTIONS_BY_NAME["lists"]
collections = CHROMADB_COLLECTIONS_BY_NAME["collections"]
deaths = CHROMADB_COLLECTIONS_BY_NAME["deaths"]
awards = CHROMADB_COLLECTIONS_BY_NAME["awards"]
nominations = CHROMADB_COLLECTIONS_BY_NAME["nominations"]
movements = CHROMADB_COLLECTIONS_BY_NAME["movements"]

# EMBEDDING-UPDATE-005 : la collection des lieux du read-model T2S s'ouvre avec
# get_collection, jamais avec get_or_create_collection. Sa configuration HNSW
# (space l2, ef_search 100) est posee a la creation par le processus 216 d'
# embedding-update et ne se change plus ensuite : le premier programme qui cree
# la collection fixe sa configuration pour toujours, et un get_or_create ici la
# recreerait en silence avec les defauts du serveur le jour ou elle manque.
# Tant que 216 n'a pas tourne, la commande t2slocation reste desactivee plutot
# que la collection creee a la legere. L'ancienne collection "locations", keyee
# sur le QID, reste servie a cote pour l'API 1.1.18 jusqu'a EMBEDDING-UPDATE-010.
try:
    t2slocations = chroma_client.get_collection(
        name="t2slocations",
        embedding_function=embedding_function,
    )
    CHROMADB_COLLECTIONS_BY_NAME["t2slocations"] = t2slocations
    print("Collection 't2slocations' opened (locations read-model, documents keyed on ID_LOCATION).")
except Exception as e:
    t2slocations = None
    print(f"Collection 't2slocations' unavailable: {e}")
    print("The 't2slocation' command stays disabled until process 216 of embedding-update has created it.")

# t2ssourceworks : the works movies and series are based on (T_WC_T2S_SOURCE_WORK, process 217 of
# embedding-update, EMBEDDING-UPDATE-011). Read with get_collection for the same reason as
# t2slocations: the builder alone sets its configuration.
try:
    t2ssourceworks = chroma_client.get_collection(
        name="t2ssourceworks",
        embedding_function=embedding_function,
    )
    CHROMADB_COLLECTIONS_BY_NAME["t2ssourceworks"] = t2ssourceworks
    print("Collection 't2ssourceworks' opened (source works read-model, documents keyed on ID_SOURCE_WORK).")
except Exception as e:
    t2ssourceworks = None
    print(f"Collection 't2ssourceworks' unavailable: {e}")
    print("The 't2ssourcework' command stays disabled until process 217 of embedding-update has created it.")

#Anonymized queries collection
strentitycollection = "anonymizedqueries"
anonymizedqueries = chroma_client.get_or_create_collection(
    name=strentitycollection,
    embedding_function=embedding_function  # Custom embedding model
)

def f_searchembeddings(collection, strquery):
    # Start timing the search operation
    start_time = time.time()

    if EMBEDDING_PROVIDER == "gemini":
        copy = gemini_copy(collection)
        if copy is None:
            return
        print(f"Searching {copy.name} with {GEMINI_EMBEDDING_MODEL}@{GEMINI_EMBEDDING_DIM}")
        collection = copy
        results = collection.query(query_embeddings=[gemini_query_vector(strquery)], n_results=SEARCH_N_RESULTS)
    else:
        # Query ChromaDB using a text-based search
        results = collection.query(
            query_texts=[strquery],  # Query is converted into a vector
            n_results=SEARCH_N_RESULTS
        )

    # End timing and calculate duration
    end_time = time.time()
    search_duration = end_time - start_time

    # Apply similarity threshold filtering if enabled
    filtered_results = {"ids": [[]], "documents": [[]], "distances": [[]]}
    if results["documents"][0]:
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            # Filter by threshold if enabled (threshold >= 0)
            if SEARCH_SIMILARITY_THRESHOLD < 0 or distance <= SEARCH_SIMILARITY_THRESHOLD:
                filtered_results["ids"][0].append(results["ids"][0][i])
                filtered_results["documents"][0].append(results["documents"][0][i])
                filtered_results["distances"][0].append(distance)

    # Display detailed information about the results
    if filtered_results["documents"][0]:
        print(f"Query on {collection}: {strquery}")
        print(f"Search time: {search_duration:.4f} seconds")
        if SEARCH_SIMILARITY_THRESHOLD >= 0:
            print(f"Similarity threshold: {SEARCH_SIMILARITY_THRESHOLD:.4f}")
        print(f"Results found: {len(filtered_results['ids'][0])}")
        print("=" * 50)

        def extract_title(doc: str) -> str:
            if not doc:
                return ""
            title_part = doc.split(":", 1)[0]
            return title_part.strip()

        # Ce qui suit le premier ":" du document, la ou il y en a un. Sur
        # t2slocations c'est la seule chose qui separe Paris (France) de Paris
        # (Texas) : les deux portent le meme titre, et une table qui n'afficherait
        # que le titre rendrait deux lignes identiques a distance differente,
        # soit l'ambiguite meme que cette collection a ete refaite pour lever.
        def extract_detail(doc: str) -> str:
            if not doc or ":" not in doc:
                return ""
            return doc.split(":", 1)[1].strip()

        rows = []
        for i in range(len(filtered_results["ids"][0])):
            doc_id = filtered_results["ids"][0][i]
            document = filtered_results["documents"][0][i]
            title = extract_title(document)
            lev = levenshtein_distance(strquery, title)
            distance = filtered_results["distances"][0][i]
            rows.append(
                {
                    "#": str(i + 1),
                    "ID": str(doc_id),
                    "Title": title,
                    "Distance": f"{distance:.4f}",
                    "Levenshtein": str(lev),
                    "Detail": extract_detail(document),
                }
            )

        headers = ["#", "ID", "Title", "Distance", "Levenshtein"]
        # La colonne ne parait que si au moins un document porte un detail, pour
        # que les collections au document reduit au libelle gardent leur table.
        if any(r["Detail"] for r in rows):
            headers.append("Detail")
        alignments = {
            "#": ">",
            "ID": "<",
            "Title": "<",
            "Distance": ">",
            "Levenshtein": ">",
            "Detail": "<",
        }
        max_lengths = {"Title": 60, "Detail": 60}
        widths = {h: len(h) for h in headers}
        for r in rows:
            for h in headers:
                value = r[h]
                max_length = max_lengths.get(h)
                if max_length and len(value) > max_length:
                    value = value[: max_length - 1] + "…"
                    r[h] = value
                widths[h] = max(widths[h], len(value))

        header_line = "  ".join(f"{h:{alignments[h]}{widths[h]}}" for h in headers)
        print(header_line)
        print("-" * len(header_line))

        for r in rows:
            print("  ".join(f"{r[h]:{alignments[h]}{widths[h]}}" for h in headers))
        print("\n")
    else:
        print(f"No results found for {collection}: {strquery}")
        if SEARCH_SIMILARITY_THRESHOLD >= 0:
            print(f"(Similarity threshold: {SEARCH_SIMILARITY_THRESHOLD:.4f})")
        print("\n")

def f_listembeddings(collection):
    # Start timing the search operation
    start_time = time.time()

    # List the first N documents in the collection and display id and document
    results = collection.get(limit=LIST_DOCUMENT_LIMIT)

    # End timing and calculate duration
    end_time = time.time()
    search_duration = end_time - start_time

    # Display the documents with their IDs
    if results["documents"]:
        print(f"Listing first {LIST_DOCUMENT_LIMIT} documents from {collection}")
        print(f"Retrieval time: {search_duration:.4f} seconds")
        print(f"Total documents retrieved: {len(results['documents'])}")
        print("=" * 50)
        
        for i, (doc_id, document) in enumerate(zip(results['ids'], results['documents'])):
            print(f"ID: {doc_id}")
            print(f"Document: {document}")
            
            # Display metadata if available
            if 'metadatas' in results and results['metadatas'] and i < len(results['metadatas']):
                metadata = results['metadatas'][i]
                if metadata:
                    print(f"Metadata: {metadata}")
            
            print("-" * 30)
        print("\n")
    else:
        print(f"No documents found in {collection}")

"""
for i in range(1, 12):
    strdocid = "companyid_" + str(i) + "_en"
    result = companies.get(ids=[strdocid])
    if result:
        if "documents" in result:
            if result["documents"][0]:
                print(strdocid + " : " + result["documents"][0])
            else:
                print(strdocid + " : Not found")
        else:
            print(strdocid + " : Not found")
    else:
        print(strdocid + " : Not found")
for i in range(136, 140):
    strdocid = "companyid_" + str(i) + "_en"
    result = companies.get(ids=[strdocid])
    if result:
        if "documents" in result:
            if result["documents"][0]:
                print(strdocid + " : " + result["documents"][0])
            else:
                print(strdocid + " : Not found")
        else:
            print(strdocid + " : Not found")
    else:
        print(strdocid + " : Not found")
"""

current_search_type = "topic"  # Default to query search
current_collection = topics

def print_available_commands():
    print("\nAvailable commands:")
    print("  topic <search terms>   - search in topics collection")
    print("  movie <search terms>   - search in movies collection")
    print("  serie <search terms>   - search in series collection")
    print("  person <search terms>  - retired 2026-10-09, use rapidfuzz_query (person / aka)")
    print("  company <search terms> - retired 2026-11-07, names are resolved by the API lexicon")
    print("  network <search terms> - retired 2026-11-07, names are resolved by the API lexicon")
    print("  location <search terms> - retired 2026-10-09, use t2slocation")
    print("  t2slocation <search terms> - search in t2slocations collection (locations read-model)")
    print("  t2ssourcework <search terms> - search in t2ssourceworks collection (works movies and series are based on)")
    print("  character <search terms> - search in characters collection")
    print("  group <search terms>   - search in groups collection")
    print("  list <search terms>    - search in lists collection")
    print("  collection <search terms> - search in collections collection")
    print("  death <search terms>   - search in deaths collection")
    print("  award <search terms>   - search in awards collection")
    print("  nomination <search terms> - search in nominations collection")
    print("  movement <search terms> - search in movements collection")
    print("  query <search terms>   - search in anonymized queries collection")
    print("  ls                     - list documents for current collection")
    print("  setting collections    - list available collections")
    print("  setting ls limit <value>")
    print("  setting search n_result <value>")
    print("  setting search threshold <value>")
    print("  setting embedding provider <openai|gemini> - which embeddings the searches use")
    print("  setting display        - show current settings")
    print("  quit / exit / q        - exit the program")
    print("  help                   - show this help message")

def print_current_settings():
    print("\nCurrent settings:")
    print(f"  LIST_DOCUMENT_LIMIT        = {LIST_DOCUMENT_LIMIT}")
    print(f"  SEARCH_N_RESULTS           = {SEARCH_N_RESULTS}")
    print(f"  SEARCH_SIMILARITY_THRESHOLD = {SEARCH_SIMILARITY_THRESHOLD}")
    print(f"  EMBEDDING_PROVIDER         = {EMBEDDING_PROVIDER}"
          + (f" ({GEMINI_EMBEDDING_MODEL}@{GEMINI_EMBEDDING_DIM}, <name>_gemini768 copies)" if EMBEDDING_PROVIDER == "gemini"
             else " (text-embedding-3-large)"))

COLLECTION_TABLE_HEADERS = [
    "Name",
    "Count",
    "Index",
    "Space",
    "ef_search",
    "ef_constr",
    "M",
    "Embedder",
]

def print_available_collections():
    def _safe_str(value):
        try:
            return str(value)
        except Exception:
            return repr(value)

    def _safe_get_collection(name):
        try:
            return chroma_client.get_collection(name=name, embedding_function=embedding_function)
        except Exception:
            try:
                return chroma_client.get_collection(name=name)
            except Exception:
                return None

    def _extract_metadata(collection_obj):
        metadata = None
        for attr in ("metadata", "metadatas"):
            if hasattr(collection_obj, attr):
                try:
                    metadata = getattr(collection_obj, attr)
                    break
                except Exception:
                    pass
        if callable(metadata):
            try:
                metadata = metadata()
            except Exception:
                metadata = None
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            try:
                metadata = dict(metadata)
            except Exception:
                metadata = {"raw": _safe_str(metadata)}
        return metadata

    def _extract_other_info(collection_obj):
        info = {}
        for attr in ("id", "name", "tenant", "database"):
            if hasattr(collection_obj, attr):
                try:
                    info[attr] = getattr(collection_obj, attr)
                except Exception:
                    pass
        try:
            d = getattr(collection_obj, "__dict__", {})
            for k, v in d.items():
                if k in ("_embedding_function", "embedding_function"):
                    continue
                if k in info:
                    continue
                if isinstance(v, (str, int, float, bool)) or v is None:
                    info[k] = v
        except Exception:
            pass
        return info

    # La configuration de l'index vit dans `configuration_json` sur un serveur Chroma 1.x,
    # et dans les cles `hnsw:*` de `metadata` sur une collection creee par un client
    # anterieur. Lire les deux est ce qui permet a une seule table de decrire les
    # collections creees d'une facon comme de l'autre. Elle se lit ici et nulle part
    # ailleurs, parce qu'une configuration ne se change plus apres la creation : c'est le
    # seul endroit ou l'on peut constater ce qui a ete fige, notamment `space`.
    def _extract_configuration(collection_obj):
        configuration = getattr(collection_obj, "configuration_json", None)
        if callable(configuration):
            try:
                configuration = configuration()
            except Exception:
                configuration = None
        if not isinstance(configuration, dict):
            configuration = {}
        return configuration

    def _extract_index_settings(configuration, metadata):
        for index_name in ("hnsw", "spann"):
            candidate = configuration.get(index_name)
            if isinstance(candidate, dict):
                return index_name, candidate
        if any(k.startswith("hnsw:") for k in metadata.keys()):
            return "hnsw", {
                "space": metadata.get("hnsw:space"),
                "ef_search": metadata.get("hnsw:search_ef"),
                "ef_construction": metadata.get("hnsw:construction_ef"),
                "max_neighbors": metadata.get("hnsw:M"),
            }
        return "unknown", {}

    def _extract_embedder(configuration):
        embedder = configuration.get("embedding_function")
        if isinstance(embedder, dict):
            embedder = embedder.get("name") or embedder.get("type")
        return embedder

    def _value(raw):
        return "unknown" if raw is None else _safe_str(raw)

    try:
        collections = chroma_client.list_collections()
    except Exception as e:
        print(f"Error listing collections: {_safe_str(e)}")
        return

    if not collections:
        print("No collections found in ChromaDB.")
        return

    print("\nAvailable ChromaDB collections:")

    rows = []
    for entry in collections:
        if isinstance(entry, str):
            name = entry
            collection_obj = _safe_get_collection(name)
        else:
            name = getattr(entry, "name", None) or _safe_str(entry)
            collection_obj = entry

        if collection_obj is None:
            rows.append({h: "unknown" for h in COLLECTION_TABLE_HEADERS} | {"Name": name})
            continue

        metadata = _extract_metadata(collection_obj)
        configuration = _extract_configuration(collection_obj)
        index_used, index_settings = _extract_index_settings(configuration, metadata)

        try:
            count = collection_obj.count()
        except Exception:
            count = None

        rows.append(
            {
                "Name": name,
                "Count": _value(count),
                "Index": _value(index_used),
                "Space": _value(index_settings.get("space")),
                "ef_search": _value(index_settings.get("ef_search")),
                "ef_constr": _value(index_settings.get("ef_construction")),
                "M": _value(index_settings.get("max_neighbors")),
                "Embedder": _value(_extract_embedder(configuration)),
            }
        )

    alignments = {
        "Name": "<",
        "Count": ">",
        "Index": "<",
        "Space": "<",
        "ef_search": ">",
        "ef_constr": ">",
        "M": ">",
        "Embedder": "<",
    }
    max_lengths = {"Name": 30, "Index": 10, "Space": 12, "Embedder": 28}
    headers = list(COLLECTION_TABLE_HEADERS)
    widths = {h: len(h) for h in headers}

    for r in rows:
        for h in headers:
            value = r.get(h, "unknown")
            max_length = max_lengths.get(h)
            if max_length and len(value) > max_length:
                value = value[: max_length - 1] + "…"
            r[h] = value
            widths[h] = max(widths[h], len(value))

    header_line = "  ".join(f"{h:{alignments[h]}{widths[h]}}" for h in headers)
    print(header_line)
    print("-" * len(header_line))

    for r in rows:
        print("  ".join(f"{r[h]:{alignments[h]}{widths[h]}}" for h in headers))

    print("\nSpace, ef_search, ef_constr and M are set when the collection is created and cannot be")
    print("changed afterwards; a collection whose space is not the one its builder intended has to")
    print("be dropped and rebuilt. t2slocations and t2ssourceworks are expected to read: hnsw, l2, 100, 100, 16.")
    print("Read these values as effective, not as recorded: the chromadb client fills whatever a")
    print("collection did not store with its own defaults (l2, 100, 100, 16), so identical rows")
    print("across collections can mean 'nothing was stored' as much as 'set to this'.")

print_available_commands()

while True:
    strquery = input("\nEnter your " + current_search_type + " search query (or 'quit' to exit): ").strip()

    if strquery.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break

    if strquery:
        # Check if the first word is "topic" or "movie"
        words = strquery.split()
        if words and words[0].lower() == "setting":
            # Handle runtime settings changes
            if len(words) >= 2 and words[1].lower() == "display":
                print_current_settings()
            elif len(words) >= 2 and words[1].lower() == "collections":
                print_available_collections()
            elif len(words) >= 4:
                setting_category = words[1].lower()
                setting_name = words[2].lower()

                if setting_category == "ls" and setting_name == "limit":
                    try:
                        new_value = int(words[3])
                        if new_value > 0:
                            LIST_DOCUMENT_LIMIT = new_value
                            print(f"LIST_DOCUMENT_LIMIT updated to {LIST_DOCUMENT_LIMIT}")
                        else:
                            print("Error: limit value must be positive")
                    except ValueError:
                        print("Error: invalid limit value, must be an integer")
                elif setting_category == "search" and setting_name == "n_result":
                    try:
                        new_value = int(words[3])
                        if new_value > 0:
                            SEARCH_N_RESULTS = new_value
                            print(f"SEARCH_N_RESULTS updated to {SEARCH_N_RESULTS}")
                        else:
                            print("Error: n_result value must be positive")
                    except ValueError:
                        print("Error: invalid n_result value, must be an integer")
                elif setting_category == "embedding" and setting_name == "provider":
                    if words[3].lower() in ("openai", "gemini"):
                        EMBEDDING_PROVIDER = words[3].lower()
                        print(f"EMBEDDING_PROVIDER updated to {EMBEDDING_PROVIDER}")
                        if EMBEDDING_PROVIDER == "openai" and not openai.api_key:
                            print("Warning: OPENAI_API_KEY is not set; searches will fail until it is.")
                    else:
                        print("Error: provider must be openai or gemini")
                elif setting_category == "search" and setting_name == "threshold":
                    try:
                        new_value = float(words[3])
                        SEARCH_SIMILARITY_THRESHOLD = new_value
                        print(f"SEARCH_SIMILARITY_THRESHOLD updated to {SEARCH_SIMILARITY_THRESHOLD}")
                    except ValueError:
                        print("Error: invalid threshold value, must be a number")
                else:
                    print(f"Error: unknown setting '{setting_category} {setting_name}'")
                    print("Valid settings:")
                    print("  - setting collections")
                    print("  - setting ls limit <value>")
                    print("  - setting search n_result <value>")
                    print("  - setting search threshold <value>")
            else:
                print("Error: invalid setting command format")
                print("Usage:")
                print("  - setting collections")
                print("  - setting ls limit <value>")
                print("  - setting search n_result <value>")
                print("  - setting search threshold <value>")
            continue
        elif words and words[0].lower() == "help":
            print_available_commands()
            continue
        elif words and words[0].lower() == "topic":
            current_search_type = "topic"
            current_collection = topics
            # Remove "topic" from the query and call topic search
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "movie":
            current_search_type = "movie"
            current_collection = movies
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "serie":
            current_search_type = "serie"
            current_collection = series
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "person":
            # The persons collection was deleted on 2026-10-09 (never queried by the API).
            print("The persons collection no longer exists: person names are resolved with rapidfuzz, "
                  "try the rapidfuzz_query tool (commands person / aka).")
            continue
        elif words and words[0].lower() in ("company", "network"):
            # The companies and networks collections were deleted on 2026-11-07 (FASTAPI-TEXT2SQL-360).
            print("The companies and networks collections no longer exist: fastapi-text2sql resolves these "
                  "names with its in-memory lexicon (title_lexicon.py) on T_WC_T2S_COMPANY / T_WC_T2S_NETWORK.")
            continue
        elif words and words[0].lower() == "location":
            # The QID-keyed "locations" collection was deleted on 2026-10-09 (EMBEDDING-UPDATE-010).
            print("The locations collection no longer exists: use the t2slocation command.")
            continue
        elif words and words[0].lower() == "t2slocation":
            if t2slocations is None:
                print("Collection 't2slocations' is unavailable: run process 216 of embedding-update first.")
                continue
            current_search_type = "t2slocation"
            current_collection = t2slocations
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "t2ssourcework":
            if t2ssourceworks is None:
                print("Collection 't2ssourceworks' is unavailable: run process 217 of embedding-update first.")
                continue
            current_search_type = "t2ssourcework"
            current_collection = t2ssourceworks
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "character":
            current_search_type = "character"
            current_collection = characters
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "group":
            current_search_type = "group"
            current_collection = groups
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "list":
            current_search_type = "list"
            current_collection = lists
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "collection":
            current_search_type = "collection"
            current_collection = collections
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "death":
            current_search_type = "death"
            current_collection = deaths
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "award":
            current_search_type = "award"
            current_collection = awards
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "nomination":
            current_search_type = "nomination"
            current_collection = nominations
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "movement":
            current_search_type = "movement"
            current_collection = movements
            strquery = " ".join(words[1:]).strip()
        elif words and words[0].lower() == "query":
            current_search_type = "query"
            current_collection = anonymizedqueries
            strquery = " ".join(words[1:]).strip()
        if strquery:
            if strquery.lower() == "ls":
                f_listembeddings(current_collection)
            else:
                f_searchembeddings(current_collection, strquery)
        else:
            print("Please provide a search term after the collection name.")
    else:
        print("Please enter a valid search query.")
