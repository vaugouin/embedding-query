-- Corpus for the embedding model bench (PROVIDER-INDEP-004, 2026-12-12).
-- Read-only. Runs through the agent gate: ssh vps-agent run embedding-query/bench/bench-sample.sql
--
-- Section 1 counts what a full re-embed of movies, series and topics would cover, with the same
-- rules as embedding-update: a movie or series is embedded only when it has an ID_WIKIDATA and a
-- French row in its LANG table; the French document is skipped when equal to the English one;
-- the original-language document is skipped when equal to the English one (same comparison as
-- f_process_en_fr_original_title_embeddings_from_lang_table). Topics follow
-- f_process_bilingual_t2s_entity_embeddings: pruned when MOVIE_COUNT + SERIE_COUNT <= 1.
--
-- Sections 2 and 3 give the bench corpus, one JSON object per row so that titles holding a "|"
-- cannot break the parsing of the table output. Overviews are cut at 1000 characters to keep the
-- result file small; the bench documents are therefore slightly shorter than the served ones.
-- The movie sample is fixed by the RAND seed, so a rerun returns the same films while the data
-- does not change.

SELECT '1. Volumes a full re-embed would cover' AS SECTION;

SELECT 'movies' AS COLLECTION,
       COUNT(DISTINCT M.ID_MOVIE) AS ENTITIES,
       COUNT(DISTINCT M.ID_MOVIE)
         + COUNT(DISTINCT CASE WHEN L.TITLE IS NOT NULL AND L.TITLE <> '' AND L.TITLE <> M.MOVIE_TITLE THEN M.ID_MOVIE END)
         + COUNT(DISTINCT CASE WHEN M.ORIGINAL_LANGUAGE NOT IN ('en', 'fr') AND M.ORIGINAL_TITLE IS NOT NULL
                                AND M.ORIGINAL_TITLE <> '' AND M.ORIGINAL_TITLE <> M.MOVIE_TITLE THEN M.ID_MOVIE END) AS DOCUMENTS_ESTIMATE,
       ROUND(AVG(CHAR_LENGTH(M.MOVIE_TITLE)), 1) AS AVG_TITLE_CHARS
FROM T_WC_T2S_MOVIE M
JOIN T_WC_TMDB_MOVIE_LANG L ON L.ID_MOVIE = M.ID_MOVIE AND L.LANG = 'fr'
WHERE M.ID_WIKIDATA IS NOT NULL AND M.ID_WIKIDATA <> '' AND (M.DELETED IS NULL OR M.DELETED = 0);

SELECT 'series' AS COLLECTION,
       COUNT(DISTINCT S.ID_SERIE) AS ENTITIES,
       COUNT(DISTINCT S.ID_SERIE)
         + COUNT(DISTINCT CASE WHEN L.TITLE IS NOT NULL AND L.TITLE <> '' AND L.TITLE <> S.SERIE_TITLE THEN S.ID_SERIE END)
         + COUNT(DISTINCT CASE WHEN S.ORIGINAL_LANGUAGE NOT IN ('en', 'fr') AND S.ORIGINAL_TITLE IS NOT NULL
                                AND S.ORIGINAL_TITLE <> '' AND S.ORIGINAL_TITLE <> S.SERIE_TITLE THEN S.ID_SERIE END) AS DOCUMENTS_ESTIMATE,
       ROUND(AVG(CHAR_LENGTH(S.SERIE_TITLE)), 1) AS AVG_TITLE_CHARS
FROM T_WC_T2S_SERIE S
JOIN T_WC_TMDB_SERIE_LANG L ON L.ID_SERIE = S.ID_SERIE AND L.LANG = 'fr'
WHERE S.ID_WIKIDATA IS NOT NULL AND S.ID_WIKIDATA <> '' AND (S.DELETED IS NULL OR S.DELETED = 0);

SELECT 'topics' AS COLLECTION,
       COUNT(*) AS ENTITIES,
       COUNT(*) + SUM(CASE WHEN TOPIC_NAME_FR IS NOT NULL AND TOPIC_NAME_FR <> '' AND TOPIC_NAME_FR <> TOPIC_NAME THEN 1 ELSE 0 END) AS DOCUMENTS_ESTIMATE,
       ROUND(AVG(CHAR_LENGTH(TOPIC_NAME) + 2 + COALESCE(CHAR_LENGTH(OVERVIEW), 0)), 1) AS AVG_DOCUMENT_CHARS
FROM T_WC_T2S_TOPIC
WHERE (DELETED IS NULL OR DELETED = 0)
  AND COALESCE(MOVIE_COUNT, 0) + COALESCE(SERIE_COUNT, 0) > 1;

SELECT '2. Movie sample (20000 films, fixed seed)' AS SECTION;

SELECT JSON_OBJECT('t', 'm', 'id', M.ID_MOVIE, 'y', M.RELEASE_YEAR, 'p', ROUND(COALESCE(M.POPULARITY, 0), 2),
                   'en', M.MOVIE_TITLE, 'fr', L.TITLE, 'ol', M.ORIGINAL_LANGUAGE, 'ot', M.ORIGINAL_TITLE) AS J
FROM T_WC_T2S_MOVIE M
JOIN T_WC_TMDB_MOVIE_LANG L ON L.ID_MOVIE = M.ID_MOVIE AND L.LANG = 'fr'
WHERE M.ID_WIKIDATA IS NOT NULL AND M.ID_WIKIDATA <> '' AND (M.DELETED IS NULL OR M.DELETED = 0)
ORDER BY RAND(20261212)
LIMIT 20000;

SELECT '3. Topics (all served topics)' AS SECTION;

SELECT JSON_OBJECT('t', 't', 'id', ID_TOPIC, 'en', TOPIC_NAME, 'fr', TOPIC_NAME_FR,
                   'ov', LEFT(REPLACE(REPLACE(COALESCE(OVERVIEW, ''), CHAR(13), ' '), CHAR(10), ' '), 1000)) AS J
FROM T_WC_T2S_TOPIC
WHERE (DELETED IS NULL OR DELETED = 0)
  AND COALESCE(MOVIE_COUNT, 0) + COALESCE(SERIE_COUNT, 0) > 1
ORDER BY ID_TOPIC;
