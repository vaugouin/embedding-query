# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "openai",
#   "google-genai",
#   "sentence-transformers",
#   "transformers",
#   "torch",
#   "pillow",       # EmbeddingGemma 2 loads its image and video processors even for text only:
#   "torchvision",  # without these two, SentenceTransformer refuses to load the model (2026-12-13)
#   "python-dotenv",
# ]
# ///
"""Embedding model bench: OpenAI text-embedding-3-large against Gemini Embedding 2 and
EmbeddingGemma 2, on our own titles (PROVIDER-INDEP-004).

Quality: recall@1, recall@10 and MRR of the right entity in the top 10, the shortlist that the
API's RapidFuzz gate then reranks (entity.py asks ChromaDB for n_results=10). The search runs in
memory with numpy on unit vectors, which ranks exactly as ChromaDB's l2 space does.

Performance (--perf): EmbeddingGemma 2 on the local CPU, bulk throughput and single-query
latency, at a given thread count.

Corpus: bench-sample-YYYYMMDD.txt, the gate result of bench-sample.sql (20,000 films drawn with a
fixed seed, every served topic). Documents are built with embedding-update's rules: one document
per language (en, fr, original), the French one skipped when equal to the English one, the original
one only for a language other than en and fr and skipped when equal to the English title; a topic
document is "name: overview" when an overview exists.

The movie search runs without the year filter the API applies (year +-1), so it is harder than
production: the figures compare models, they do not predict the served recall.

Usage (from the repo root):
  uv run bench/embedding-model-bench.py --models openai,gemini,gemma
  uv run bench/embedding-model-bench.py --perf --threads 4
Embeddings are cached in bench/cache/ (git-ignored): a rerun pays nothing.
"""

import argparse
import json
import os
import random
import re
import statistics
import time
import unicodedata
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

STRBENCHDIR = Path(__file__).resolve().parent
STRCACHEDIR = STRBENCHDIR / "cache"
LNGSEED = 42
LNGTOPK = 10

# Task prefixes. Gemini Embedding 2 ignores task_type and expects the instruction in the text;
# EmbeddingGemma 2 documents the same two formats (prompt names SearchQuery and Document).
STRQUERYPREFIX = "task: search result | query: "
STRDOCPREFIX = "title: none | text: "


def f_load_corpus(strpath):
    arrmovies, arrtopics = [], []
    with open(strpath, encoding="utf-8") as fh:
        for strline in fh:
            if not strline.startswith("| {"):
                continue
            row = json.loads(strline[2:].rstrip().rstrip("|").rstrip())
            (arrmovies if row["t"] == "m" else arrtopics).append(row)
    dedup = {}
    for row in arrmovies:
        dedup.setdefault(row["id"], row)
    return list(dedup.values()), arrtopics


def f_movie_documents(row):
    arrdocs = []
    stren = (row.get("en") or "").strip()
    strfr = (row.get("fr") or "").strip()
    strol = (row.get("ol") or "").strip()
    strot = (row.get("ot") or "").strip()
    if stren:
        arrdocs.append(("en", stren))
    if strfr and strfr != stren:
        arrdocs.append(("fr", strfr))
    if strol and strol not in ("en", "fr") and strot and strot != stren:
        arrdocs.append((strol, strot))
    return arrdocs


def f_topic_documents(row):
    arrdocs = []
    strov = (row.get("ov") or "").strip()
    stren = (row.get("en") or "").strip()
    strfr = (row.get("fr") or "").strip()
    strfirst = None
    for strlang, strname in (("en", stren), ("fr", strfr)):
        if not strname:
            continue
        strdoc = strname + (": " + strov if strov else "")
        if strfirst is None:
            strfirst = strdoc
        elif strdoc == strfirst:
            continue
        arrdocs.append((strlang, strdoc))
    return arrdocs


def f_strip_accents(strtext):
    return "".join(c for c in unicodedata.normalize("NFD", strtext) if unicodedata.category(c) != "Mn")


def f_plain(strtext):
    # What a user or an LLM extraction often gives: lower case, no accents, no punctuation.
    strtext = f_strip_accents(strtext).lower()
    strtext = re.sub(r"[^\w\s]", " ", strtext)
    return re.sub(r"\s+", " ", strtext).strip()


def f_typo(strtext, rng):
    arrchars = list(strtext)
    arridx = [i for i, c in enumerate(arrchars) if c.isalpha()]
    if len(arridx) < 5:
        return None
    i = rng.choice(arridx[1:-1])
    strkind = rng.choice(["delete", "swap", "substitute", "double"])
    if strkind == "delete":
        del arrchars[i]
    elif strkind == "swap" and i + 1 < len(arrchars):
        arrchars[i], arrchars[i + 1] = arrchars[i + 1], arrchars[i]
    elif strkind == "double":
        arrchars.insert(i, arrchars[i])
    else:
        arrchars[i] = rng.choice("aeiourstnl")
    strout = "".join(arrchars)
    return strout if strout != strtext else None


RE_ARTICLE = re.compile(r"^(the|a|an|le|la|les|l'|un|une|des)\s*", re.IGNORECASE)


def f_variant(strtext):
    # A shortened form: the part before a subtitle, or the title without its leading article.
    for strsep in (": ", " - ", " – "):
        if strsep in strtext:
            strhead = strtext.split(strsep, 1)[0].strip()
            if len(strhead) >= 4:
                return strhead
    strout = RE_ARTICLE.sub("", strtext, count=1).strip()
    return strout if strout and strout != strtext else None


def f_build(arrmovies, arrtopics, lngtestmovies, lngtesttopics):
    rng = random.Random(LNGSEED)
    dictsets = {}
    for strcoll, arrrows, ffdocs, lngtest in (("movies", arrmovies, f_movie_documents, lngtestmovies),
                                              ("topics", arrtopics, f_topic_documents, lngtesttopics)):
        arrdocids, arrdoctexts, arrdocentity = [], [], []
        for row in arrrows:
            for strlang, strtext in ffdocs(row):
                arrdocids.append(f"{row['id']}_{strlang}")
                arrdoctexts.append(strtext)
                arrdocentity.append(row["id"])
        # Test entities: half drawn at random, half among the most popular films (the ones users
        # ask about); topics have no popularity, all random.
        arreligible = [r for r in arrrows if (r.get("en") or "").strip()]
        if strcoll == "movies":
            arrpopular = sorted(arreligible, key=lambda r: -(r.get("p") or 0))[: lngtest * 2]
            arrtest = rng.sample(arrpopular, lngtest // 2)
            setseen = {r["id"] for r in arrtest}
            arrtest += rng.sample([r for r in arreligible if r["id"] not in setseen], lngtest - len(arrtest))
        else:
            arrtest = rng.sample(arreligible, min(lngtest, len(arreligible)))
        arrqueries = []
        for row in arrtest:
            stren = row["en"].strip()
            arrqueries.append(("plain", f_plain(stren), row["id"]))
            strtypo = f_typo(stren, rng)
            if strtypo:
                arrqueries.append(("typo", strtypo, row["id"]))
            strvar = f_variant(stren)
            if strvar:
                arrqueries.append(("variant", strvar, row["id"]))
            strfr = (row.get("fr") or "").strip()
            if strfr and strfr != stren:
                arrqueries.append(("fr-plain", f_plain(strfr), row["id"]))
        dictsets[strcoll] = {"docids": arrdocids, "doctexts": arrdoctexts, "docentity": np.array(arrdocentity),
                             "queries": arrqueries}
    return dictsets


# ---------------------------------------------------------------- embedders

class OpenAIEmbedder:
    strname = "openai-3-large"

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.lngtokens = 0

    def f_embed(self, arrtexts, intquery):
        arrout = []
        for i in range(0, len(arrtexts), 512):
            for lngtry in range(6):
                try:
                    resp = self.client.embeddings.create(model="text-embedding-3-large", input=arrtexts[i:i + 512])
                    break
                except Exception as exc:  # rate limit or transient error: back off and retry
                    if lngtry == 5:
                        raise
                    print(f"  openai retry {lngtry + 1}: {exc}")
                    time.sleep(2 ** lngtry)
            self.lngtokens += resp.usage.total_tokens
            arrout.append(np.array([d.embedding for d in resp.data], dtype=np.float32))
        return np.vstack(arrout)


class GeminiEmbedder:
    strname = "gemini-embedding-2"

    def __init__(self):
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY") or os.environ["GEMINI_API_KEY"])
        self.lngchars = 0

    def f_embed(self, arrtexts, intquery):
        strprefix = STRQUERYPREFIX if intquery else STRDOCPREFIX
        arrout = []
        lngbatch = 100
        for i in range(0, len(arrtexts), lngbatch):
            arrchunk = [strprefix + t for t in arrtexts[i:i + lngbatch]]
            self.lngchars += sum(len(t) for t in arrchunk)
            # One Content per text: for gemini-embedding-2 the SDK merges a plain list of strings
            # into ONE Content, hence one embedding for the whole list.
            arrcontents = [self.types.Content(parts=[self.types.Part(text=t)]) for t in arrchunk]
            for lngtry in range(8):
                try:
                    resp = self.client.models.embed_content(
                        model="gemini-embedding-2", contents=arrcontents,
                        config=self.types.EmbedContentConfig(output_dimensionality=3072))
                    break
                except Exception as exc:
                    if lngtry == 7:
                        raise
                    print(f"  gemini retry {lngtry + 1}: {str(exc)[:200]}")
                    time.sleep(min(60, 2 ** lngtry))
            if len(resp.embeddings) != len(arrchunk):
                raise RuntimeError(f"gemini returned {len(resp.embeddings)} embeddings for {len(arrchunk)} texts")
            arrout.append(np.array([e.values for e in resp.embeddings], dtype=np.float32))
        return np.vstack(arrout)


class GemmaEmbedder:
    strname = "embeddinggemma-2"

    def __init__(self, lngthreads=None):
        import torch
        from sentence_transformers import SentenceTransformer
        if lngthreads:
            torch.set_num_threads(lngthreads)
        # float32 on CPU: the model card forbids float16 (NaN or degraded vectors).
        self.model = SentenceTransformer("google/embeddinggemma-2", device="cpu",
                                         model_kwargs={"torch_dtype": torch.float32})
        self.lngtokens = 0

    def f_embed(self, arrtexts, intquery, lngbatch=64):
        strprefix = STRQUERYPREFIX if intquery else STRDOCPREFIX
        arrtexts = [strprefix + t for t in arrtexts]
        self.lngtokens += sum(len(x) for x in self.model.tokenizer(arrtexts)["input_ids"])
        return self.model.encode(arrtexts, batch_size=lngbatch, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=len(arrtexts) > 2000).astype(np.float32)


def f_normalize(arr):
    return arr / np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-12)


def f_cached(strkey, ffcompute):
    STRCACHEDIR.mkdir(exist_ok=True)
    strfile = STRCACHEDIR / f"{strkey}.npy"
    if strfile.exists():
        return np.load(strfile)
    arr = ffcompute()
    np.save(strfile, arr)
    return arr


def f_evaluate(arrdocvec, arrqueryvec, dictset):
    arrdocentity = dictset["docentity"]
    arrqueries = dictset["queries"]
    dictres = {}
    # Scores by blocks of 256 queries, so the matrix never holds all queries x all documents.
    for qstart in range(0, len(arrqueries), 256):
        arrblock = arrqueryvec[qstart:qstart + 256] @ arrdocvec.T
        for qoff in range(arrblock.shape[0]):
            strkind, _strq, lngid = arrqueries[qstart + qoff]
            arrrow = arrblock[qoff]
            arrtop = np.argpartition(-arrrow, 60)[:60]
            arrtop = arrtop[np.argsort(-arrrow[arrtop])]
            # Rank of the first document of the right entity among the first 10 documents.
            lngrank = None
            for r, di in enumerate(arrtop[:LNGTOPK]):
                if arrdocentity[di] == lngid:
                    lngrank = r + 1
                    break
            dictres.setdefault(strkind, []).append(lngrank)
    return dictres


def f_report(dictall, dictsets):
    arrlines = []
    for strcoll in dictsets:
        arrlines.append(f"\n## {strcoll} ({len(dictsets[strcoll]['doctexts'])} documents)\n")
        arrlines.append("| query kind | n | model | recall@1 | recall@10 | MRR@10 |")
        arrlines.append("|---|---|---|---|---|---|")
        arrkinds = sorted({k for (c, _m), d in dictall.items() if c == strcoll for k in d})
        for strkind in arrkinds + ["ALL"]:
            for (c, strmodel), dictres in dictall.items():
                if c != strcoll:
                    continue
                arrranks = sum(dictres.values(), []) if strkind == "ALL" else dictres.get(strkind, [])
                n = len(arrranks)
                if not n:
                    continue
                r1 = sum(1 for r in arrranks if r == 1) / n
                r10 = sum(1 for r in arrranks if r) / n
                mrr = sum(1 / r for r in arrranks if r) / n
                arrlines.append(f"| {strkind} | {n} | {strmodel} | {r1:.3f} | {r10:.3f} | {mrr:.3f} |")
    return "\n".join(arrlines)


def f_quality(args):
    arrmovies, arrtopics = f_load_corpus(args.corpus)
    dictsets = f_build(arrmovies, arrtopics, args.test_movies, args.test_topics)
    for strcoll, d in dictsets.items():
        print(f"{strcoll}: {len(d['doctexts'])} documents, {len(d['queries'])} queries")
    dictall = {}
    dictusage = {}
    for strmodel in args.models.split(","):
        emb = {"openai": OpenAIEmbedder, "gemini": GeminiEmbedder, "gemma": GemmaEmbedder}[strmodel]()
        t0 = time.time()
        for strcoll, d in dictsets.items():
            strtag = f"{emb.strname}-{strcoll}-{Path(args.corpus).stem}"
            arrdoc = f_cached(strtag + "-docs", lambda: emb.f_embed(d["doctexts"], False))
            arrq = f_cached(strtag + f"-queries-{len(d['queries'])}", lambda: emb.f_embed([q[1] for q in d["queries"]], True))
            arrdims = [arrdoc.shape[1]] + ([1536, 768] if arrdoc.shape[1] == 3072 and strmodel == "gemini" else [])
            for lngdim in arrdims:
                strlabel = f"{emb.strname}@{lngdim}"
                dictall[(strcoll, strlabel)] = f_evaluate(f_normalize(arrdoc[:, :lngdim]), f_normalize(arrq[:, :lngdim]), d)
        dictusage[emb.strname] = {"seconds": round(time.time() - t0, 1),
                                  "tokens": getattr(emb, "lngtokens", None), "chars": getattr(emb, "lngchars", None)}
    strreport = f_report(dictall, dictsets)
    print(strreport)
    print("\nUsage this run (0 or None when served from cache):", json.dumps(dictusage, indent=1))
    strout = STRBENCHDIR / f"embedding-model-bench-{time.strftime('%Y%m%d')}.md"
    strout.write_text(f"# Embedding model bench, {time.strftime('%Y-%m-%d')}\n\nCorpus: {Path(args.corpus).name}. "
                      f"Top {LNGTOPK}, no year filter. Usage: {json.dumps(dictusage)}\n" + strreport + "\n", encoding="utf-8")
    print(f"\nWritten: {strout}")


def f_perf(args):
    arrmovies, arrtopics = f_load_corpus(args.corpus)
    arrtitles = [t for r in arrmovies for _l, t in f_movie_documents(r)][:args.perf_docs]
    emb = GemmaEmbedder(args.threads)
    emb.f_embed(arrtitles[:64], False)  # warm-up
    t0 = time.time()
    emb.f_embed(arrtitles, False, lngbatch=64)
    dblbulk = time.time() - t0
    arrlat = []
    for strq in [f_plain(t) for t in arrtitles[:300]]:
        t1 = time.perf_counter()
        emb.f_embed([strq], True, lngbatch=1)
        arrlat.append((time.perf_counter() - t1) * 1000)
    arrlat.sort()
    print(json.dumps({"threads": args.threads, "docs": len(arrtitles), "bulk_seconds": round(dblbulk, 1),
                      "docs_per_second": round(len(arrtitles) / dblbulk, 1),
                      "query_ms_p50": round(statistics.median(arrlat), 1),
                      "query_ms_p95": round(arrlat[int(len(arrlat) * 0.95)], 1)}, indent=1))


if __name__ == "__main__":
    load_dotenv(STRBENCHDIR.parent / ".env")
    # The Google key lives with the API (GOOGLE_API_KEY in fastapi-text2sql/.env); read it from
    # there when the environment does not carry it. Existing variables are never overridden.
    load_dotenv(STRBENCHDIR.parent.parent / "fastapi-text2sql" / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default=str(sorted(STRBENCHDIR.glob("bench-sample-2*.txt"))[-1]))
    parser.add_argument("--models", default="openai,gemini,gemma")
    parser.add_argument("--test-movies", type=int, default=1500)
    parser.add_argument("--test-topics", type=int, default=1500)
    parser.add_argument("--perf", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--perf-docs", type=int, default=5000)
    args = parser.parse_args()
    f_perf(args) if args.perf else f_quality(args)
