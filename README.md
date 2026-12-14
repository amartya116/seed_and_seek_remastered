# Seed & Seek (remastered)

Data augmentation from a seed file. You give it a small **seed CSV**; it finds other tables that
describe the same entities, picks the combinations of tables that can supply every seed column, and
adds the entities those tables have and the seed does not (new rows) — as many as the user chooses.

## Pipeline

```
seed CSV ─ profiler.py ─► stats ─ querygroq.py / query.py ─► one NL query + relations per seed column
                                              │
                                              ├─► equationextractorforembedding.py ─► seed equation
                                              │                                      (belongs_to / subset_of)
                                              ▼
            match_groq_queries.py (ChromaDB) ─► score matrix  (seed columns x source tables, 0-100)
                                              │
                                              ▼
            verify_matrix.py (DuckDB, read-only) ─► verified matrix (join keys from the data, value checks)
                                              │
                                              ▼
            select_tables.py + table_equations.py ─► max-heap of minimal table sets
                                              │
                                              ▼
            join_heap_nodes.py (DuckDB, read-only) ─► join report per heap node
                                              │
                                              ▼
            augment.py find ─► new rows found  ──(user picks N)──► augment.py apply ─► augmented seed CSV
```

Run from the project root; paths are relative to it. Put API keys in a `.env` file next to the
scripts (it is git-ignored).

### 1. Profile the seed

```
python profiler.py data/List_of_countries_by_life_expectancy__t4.csv   # -> output/profiler_output.json
```

Per-column stats: numeric min/max/avg, TF-IDF terms for text, boolean counts, sample rows.

### 2. Queries and relations

```
python querygroq.py     # -> output/column_queries_groq.json and ..._non_derived.json   (needs GROQ_API_KEY)
python query.py         # same, with Gemini                                              (needs GEMINI_API_KEY)
```

An LLM describes each column, writes one natural-language query for it, and records which entity
owns it (`belongs_to`), whether it is a narrower scope of another column (`subset_of`), and whether it
is computed from other columns (`is_derived`, `derived_from`). The `_non_derived` file keeps only the
columns that cannot be computed from the others.

The source tables were run through the same step; their query files are in
`data/queries/queries/groq/` (one JSON per table) and `data/queries/queries/gemini/`.

### 3. Seed equation

```
python equationextractorforembedding.py   # -> output/column_relationship_equations.json
```

Turns the relations into one equation, e.g.
`Table(columns=[...]) AND belongs_to("... - M", "Countries") AND subset_of("... - M", "... - All")`.

### 4. Matching and score matrix

```
python match_groq_queries.py
```

Reads `output/column_queries_groq_non_derived.json` (derived seed columns are computed later from
their inputs) and every file in `data/queries/queries/groq/`. Each source file becomes a column `T1`,
`T2`, ... (filename order); each seed column becomes a row `q1`, `q2`, .... On the source side every
column is a candidate, derived or not.

What is embedded (`--embed full`, default) is `<column name>. <description>. <query>`, because the
query alone shares a template ("... for this country?") with every other query. Embeddings live in
`data/chroma_groq_queries` (cosine, `all-MiniLM-L6-v2`).

Each cell is the best score among that table's columns; the JSON also keeps the score of **every**
source column (`column_scores`). Outputs: `output/groq_query_score_matrix.json` / `.csv` / `.txt` and
`output/groq_query_distance_matrix.csv`.

### 4b. Check the matrix against the data

```
python verify_matrix.py --seed data/List_of_countries_by_life_expectancy__t4.csv
# -> output/verified_score_matrix.json   (input of steps 5 and 6)
```

The embeddings only see names and descriptions, so this step looks at the rows in DuckDB (read-only):

- **Join keys from the data.** Each source table's key is the text column holding the most seed entities.
  Tables under 30% (`--min-key-overlap`) cannot be joined and are left out (e.g. regional GDP groupings).
- **Key columns are not values.** A table's join key may only stand for the seed's key, never for another
  seed column (a life-expectancy table's "Countries" is not a "Capital").
- **The seed key is not scored**, nor is a key alias (a column whose normalised values equal the key's,
  such as `Countries__norm`): every joinable table has it, so it only inflated the averages.
- **Values.** Each seed column is joined to each source column on the key and compared. Messy cells
  are parsed first (`5,372,400[1]`, `268,838 km²`, `$1.2`, `n/a`, `—`). A numeric value score is the best of:
  closeness `exp(-median relative error / 1%)` (rounding and noise still score high), a unit conversion
  (0.9 × closeness after scaling by the median ratio: billions vs millions), and 0.3 × rank correlation
  (same quantity, another year or source). Text must be equal after normalising. The blended score is
  `0.5 * embedding + 0.5 * 100 * value` (`--value-weight`). For a column name the embeddings barely relate
  (below `--min-embed` 40, e.g. "All") only a near-exact match counts.
- **Qualify vs rank.** A table qualifies for a seed column when `max(embedding, blended)` reaches the
  threshold (`gate`), and table sets are ranked by the blended score (`similarities`). So the right kind
  of column with noisy or older values is ranked lower, not dropped, and well-matching values can qualify
  a column whose name the embeddings missed. "Life expectancy 2023" ranks the UN 2023 table above WHO
  2019; "Water area" picks the inland water column, not total area.

Entity names are normalised the same way everywhere: case, accents, punctuation, footnotes,
parenthetical notes and word order ("Korea, South" = "South Korea"). There is no alias list, so
"Türkiye" vs "Turkey" still does not match.

### 5. Heap of table sets (candidates)

```
python select_tables.py --threshold 60
# -> output/ranked_groq_table_matrices.json, output/groq_table_set_max_heap.txt
```

Enumerates all **minimal** table sets in which every seed column has a table scoring >= `--threshold`
(dropping any table would leave a seed column uncovered), and ranks them in a max-heap by the average
of each seed column's best score. These are the candidates that step 6 joins. When some seed column has
no table at the threshold, the heap file says `NO MATCHING TABLE SET` and lists the best score per
column (the script still succeeds).

`--mode equation` instead keeps only sets that satisfy the seed equation (rules in `table_equations.py`:
`subset_of` groups inside one table, `belongs_to` the table's key, key matches the seed entity,
one-to-one columns).

### 6. Join every heap node

```
python join_heap_nodes.py --seed data/List_of_countries_by_life_expectancy__t4.csv
# -> output/join_report.txt, output/join_report.json
```

Reads each node's tables from `data/seedandseek.duckdb` **read-only** (the database is never
modified), and joins them in memory on their entity key with inner, left, right and outer joins.
Keys are normalised (case, accents, punctuation, footnotes, parenthetical notes). Each seed column is
represented by the best-scoring column among the node's tables. Per node and join type the report gives
rows, distinct keys, % of seed entities matched, duplicate keys, NULL %, whether `belongs_to` holds (one
value per entity), and agreement with the seed's own values. It also flags a source column that stands
for several seed columns, and lists seed keys a table does not contain.

### 7. Augment the seed with new rows

```
python augment.py find  --seed data/List_of_countries_by_life_expectancy__t4.csv
# -> output/augmentation_candidates.json      ("we found N new rows")
python augment.py apply --seed data/List_of_countries_by_life_expectancy__t4.csv --n 20 [--node 3]
# -> output/augmented_seed.csv, output/augmentation_report.json
```

`find` outer-joins the tables of the first joinable heap nodes (`--max-nodes`, default 5; DuckDB
read-only) on the entity key and keeps every key that is **not** in the seed. Each candidate gets
exactly the seed's columns through the node's column binding from step 6:

- the entity column keeps the source's spelling; keys are normalised as everywhere else, so
  "Korea, South" is recognised as the seed's "South Korea" and is not offered again;
- numeric columns are parsed from messy cells, and rescaled when the overlapping entities show the
  source in another unit by a power of ten (GDP in billions vs a seed in millions);
- derived seed columns are computed from their `derivation_formula` when it is plain arithmetic
  (`[A] - [B]`, `[A] * 1000000 / [B]`), rounded like the seed; a key alias (`Countries__norm`) is
  rebuilt from the key;
- one row per entity (first non-missing value; conflicts are counted).

Rows are ranked by completeness (share of seed columns filled), then by how many tables supplied
them. Rows below `--min-complete` (default 0.5) are not offered. `apply` reads the candidates file,
so exactly the rows the user saw are added: the first `--n` of the chosen node. The CSV has the
seed's columns plus `_origin` (seed / added), `_source_tables` and `_completeness`
(`--no-provenance` to leave them out); the report has the source `table.column` of every added cell.

In the web UI this is the last panel: "We found N new rows … How many do you want to add?" with a
live preview of the rows in order, then a download of the augmented CSV.

### Source tables in DuckDB

```
python store_duckdb.py --input "C:/Users/amart/Final Data/imputed"   # -> data/seedandseek.duckdb
```

Loads the cleaned/imputed source tables (`<table_id>.csv` + `imputed_metadata.json`) into DuckDB:
one table `t_<table_id>` per source table, plus `table_registry` and `column_registry`.
`store_duckdb.load_table(table_id)` reads one back as a DataFrame. The database file is git-ignored.

### 7. Augmentation (next)

Join each heap node's tables on the entity key (inner / left / right / outer) and append the bound
columns to the seed. This needs the source tables' rows, which are not in this repo.

## Web app (one click)

```
python app.py      # then open http://127.0.0.1:8000
```

Upload a seed CSV, set the match threshold, and click **Run pipeline**. It runs steps 1-6 (with 4b) in order
(each script with the same Python interpreter, from the project root), shows each step's status and
log, and displays the heap (`output/groq_table_set_max_heap.txt`) and the join report
(`output/join_report.txt`); both can be downloaded. Uploads are saved
to `data/uploads/` (git-ignored). It needs `GROQ_API_KEY` in `.env`, uses only the standard library,
and listens on 127.0.0.1 only. One run at a time.

## Stress tests

```
python stress_test.py            # 8 seeds; checks that the expected table set is #1 in the heap
python stress_test.py --only 3   # one case
```

13 seeds in `data/`, built from the DuckDB tables (read-only), each with its expected top table set:

- `stress_1`–`stress_6`: clean values. Economy + capitals, area with a derived density, life expectancy
  2023, messy entity names, an unrelated product catalogue (should match nothing), a city-keyed seed.
- `noisy_1`–`noisy_5`: one kind of real-world noise each. Other units (US$ billions, population in
  millions), measurement drift (rounded, ±0.3 years, blanks), formatting (`1,234`, `km²` in cells, `n/a`,
  footnotes), dirty entity names (typos, aliases, fictional rows, duplicates), and a column no table has
  (`Hospital beds…` is **synthetic**; under "every column must be covered" it should match nothing).
- the t4 seed and `test_country_profile.csv`.

The Groq queries of each seed are saved in `data/stress_queries/`, so reruns make no API calls
(`--fresh-queries` to call Groq again; on Groq's per-minute limit it waits 65 s and retries once).

Known limit: entity names with typos or aliases do not match (`noisy_4` joins only 5 of 12 names:
"Columbia", "Deutschland", "The Netherlands" are lost). The join report's `agree%` counts exact matches
(within 0.2%), so it is low for other units or noisy values even when the right table is chosen.

## Setup

```
pip install -r requirements.txt
```

## Layout

```
data/List_of_countries_by_life_expectancy__t4.csv   seed table used for testing
data/queries/queries/{groq,gemini}/                 query + relation files of the source tables
data/chroma_groq_queries/                           Chroma index (generated, git-ignored)
output/                                             generated JSON/CSV/TXT (git-ignored)
profiler.py  querygroq.py  query.py                 seed -> stats -> queries + relations
equationextractorforembedding.py                    relations -> seed equation
match_groq_queries.py                               queries -> score matrix
verify_matrix.py                                    score matrix + DuckDB -> verified matrix (keys, values)
select_tables.py  table_equations.py                score matrix (+ equations) -> heap
join_heap_nodes.py                                  heap nodes -> joins from DuckDB (read-only) -> report
store_duckdb.py                                     source tables -> data/seedandseek.duckdb
app.py  web/index.html                               web UI: upload CSV, run everything, show the heap
stress_test.py  data/stress_*.csv  data/stress_queries/   regression run over the stress-test seeds
```

## AI assistance

Parts of this project were developed with help from Claude (Anthropic), used as a coding assistant:

- Claude reviewed the matching and table-selection steps and implemented the agreed changes:
  embedding column name and description with the query, per-column scores, and equation-aware
  table selection (`table_equations.py`: `subset_of` groups, entity-key checks, one-to-one binding).
- An explainer PDF for the team was generated with Claude.

The project direction, the choice of approach, and the review of all results are the team's own.
Commits that Claude contributed to carry a `Co-Authored-By: Claude` trailer.
