# Embedding model bench, 2026-12-13

Corpus: bench-sample-20261212.txt. Top 10, no year filter. Usage: {"openai-3-large": {"seconds": 8.9, "tokens": 0, "chars": null}, "gemini-embedding-2": {"seconds": 16.4, "tokens": null, "chars": 0}, "embeddinggemma-2": {"seconds": 2555.9, "tokens": 721184, "chars": null}}

## movies (35907 documents)

| query kind | n | model | recall@1 | recall@10 | MRR@10 |
|---|---|---|---|---|---|
| fr-plain | 772 | openai-3-large@3072 | 0.956 | 0.982 | 0.965 |
| fr-plain | 772 | gemini-embedding-2@3072 | 0.966 | 0.991 | 0.975 |
| fr-plain | 772 | gemini-embedding-2@1536 | 0.964 | 0.991 | 0.973 |
| fr-plain | 772 | gemini-embedding-2@768 | 0.960 | 0.991 | 0.971 |
| fr-plain | 772 | embeddinggemma-2@768 | 0.951 | 0.979 | 0.960 |
| plain | 1500 | openai-3-large@3072 | 0.965 | 1.000 | 0.981 |
| plain | 1500 | gemini-embedding-2@3072 | 0.969 | 1.000 | 0.984 |
| plain | 1500 | gemini-embedding-2@1536 | 0.969 | 1.000 | 0.983 |
| plain | 1500 | gemini-embedding-2@768 | 0.965 | 1.000 | 0.981 |
| plain | 1500 | embeddinggemma-2@768 | 0.957 | 1.000 | 0.976 |
| typo | 1431 | openai-3-large@3072 | 0.867 | 0.969 | 0.904 |
| typo | 1431 | gemini-embedding-2@3072 | 0.862 | 0.970 | 0.902 |
| typo | 1431 | gemini-embedding-2@1536 | 0.858 | 0.969 | 0.899 |
| typo | 1431 | gemini-embedding-2@768 | 0.858 | 0.966 | 0.899 |
| typo | 1431 | embeddinggemma-2@768 | 0.809 | 0.943 | 0.855 |
| variant | 523 | openai-3-large@3072 | 0.855 | 0.987 | 0.905 |
| variant | 523 | gemini-embedding-2@3072 | 0.830 | 0.987 | 0.889 |
| variant | 523 | gemini-embedding-2@1536 | 0.828 | 0.987 | 0.889 |
| variant | 523 | gemini-embedding-2@768 | 0.826 | 0.987 | 0.887 |
| variant | 523 | embeddinggemma-2@768 | 0.815 | 0.981 | 0.875 |
| ALL | 4226 | openai-3-large@3072 | 0.916 | 0.984 | 0.943 |
| ALL | 4226 | gemini-embedding-2@3072 | 0.915 | 0.987 | 0.943 |
| ALL | 4226 | gemini-embedding-2@1536 | 0.913 | 0.986 | 0.941 |
| ALL | 4226 | gemini-embedding-2@768 | 0.911 | 0.985 | 0.940 |
| ALL | 4226 | embeddinggemma-2@768 | 0.888 | 0.975 | 0.920 |

## topics (16248 documents)

| query kind | n | model | recall@1 | recall@10 | MRR@10 |
|---|---|---|---|---|---|
| fr-plain | 171 | openai-3-large@3072 | 0.924 | 1.000 | 0.957 |
| fr-plain | 171 | gemini-embedding-2@3072 | 0.924 | 1.000 | 0.958 |
| fr-plain | 171 | gemini-embedding-2@1536 | 0.947 | 1.000 | 0.972 |
| fr-plain | 171 | gemini-embedding-2@768 | 0.918 | 1.000 | 0.956 |
| fr-plain | 171 | embeddinggemma-2@768 | 0.924 | 1.000 | 0.957 |
| plain | 1500 | openai-3-large@3072 | 0.996 | 1.000 | 0.998 |
| plain | 1500 | gemini-embedding-2@3072 | 0.997 | 1.000 | 0.999 |
| plain | 1500 | gemini-embedding-2@1536 | 0.995 | 1.000 | 0.997 |
| plain | 1500 | gemini-embedding-2@768 | 0.997 | 1.000 | 0.999 |
| plain | 1500 | embeddinggemma-2@768 | 0.997 | 1.000 | 0.998 |
| typo | 1415 | openai-3-large@3072 | 0.869 | 0.972 | 0.907 |
| typo | 1415 | gemini-embedding-2@3072 | 0.855 | 0.980 | 0.900 |
| typo | 1415 | gemini-embedding-2@1536 | 0.857 | 0.979 | 0.901 |
| typo | 1415 | gemini-embedding-2@768 | 0.854 | 0.977 | 0.899 |
| typo | 1415 | embeddinggemma-2@768 | 0.621 | 0.928 | 0.736 |
| variant | 109 | openai-3-large@3072 | 0.734 | 0.862 | 0.771 |
| variant | 109 | gemini-embedding-2@3072 | 0.688 | 0.899 | 0.749 |
| variant | 109 | gemini-embedding-2@1536 | 0.706 | 0.881 | 0.754 |
| variant | 109 | gemini-embedding-2@768 | 0.670 | 0.881 | 0.736 |
| variant | 109 | embeddinggemma-2@768 | 0.477 | 0.789 | 0.571 |
| ALL | 3195 | openai-3-large@3072 | 0.927 | 0.983 | 0.948 |
| ALL | 3195 | gemini-embedding-2@3072 | 0.920 | 0.988 | 0.944 |
| ALL | 3195 | gemini-embedding-2@1536 | 0.922 | 0.987 | 0.945 |
| ALL | 3195 | gemini-embedding-2@768 | 0.918 | 0.986 | 0.943 |
| ALL | 3195 | embeddinggemma-2@768 | 0.809 | 0.961 | 0.865 |

## EmbeddingGemma 2 on the CPU (PC, Intel Core Ultra 7 165H, float32, low process priority)

| run | threads | documents | documents per second | query p50 | query p95 |
|---|---|---|---|---|---|
| `--perf` | 4 | 5,000 | 25.3 | 79 ms | 111 ms |
| quality arm (bulk, documents and queries) | 2 | about 60,000 | about 23 | | |

At 25 documents per second, the 618,000 documents of movies, series and topics take about 7 hours. The quality arm ran at 2 threads with almost the same throughput as 4, so on this hybrid CPU (performance and efficiency cores, low priority) more threads bought little.
