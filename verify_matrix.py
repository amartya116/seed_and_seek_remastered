"""Check the embedding score matrix against the source data in DuckDB (opened read-only).

    python verify_matrix.py --seed data/List_of_countries_by_life_expectancy__t4.csv
    # reads  output/groq_query_score_matrix.json
    # writes output/verified_score_matrix.json   (same layout; used by select_tables.py and join_heap_nodes.py)

The embeddings only see column names and descriptions. This step looks at the rows:

1. Join keys from the data. For every source table, the text column holding the most seed entities
   (normalised names, see join_heap_nodes.normalize_key) is its join key. A table whose best column holds
   less than --min-key-overlap of the seed's entities cannot be joined to the seed and is left out.
2. Key columns are not values. A source table's join key may only stand for the seed's own key column,
   never for another seed column (e.g. a life-expectancy table's "Countries" is not a "Capital").
3. The seed key is not scored. Every joinable table has it by construction, so its row is marked as
   `key_rows` and select_tables.py leaves it out of coverage and of the average. The same holds for a key
   alias: a seed column whose normalised values equal the key's in >= 90% of rows (e.g. "Countries__norm").
4. Values. For each other seed column and source column, the seed rows are joined to the table on the key
   and the values compared. Messy numbers are parsed first ('5,372,400[1]', '268,838 km2', '$1.2', 'n/a').
   Numeric value = the best of
     - closeness:        exp(-median relative error / 1%)   (rounding and small noise still score high),
     - unit conversion:  0.9 * closeness after scaling by the median ratio (billions vs millions, mi2 vs km2),
     - 0.3 * rank correlation (the same quantity from another year or source).
   Text value = share of equal normalised values. With at least --min-rows comparable rows the score
   becomes (1 - w) * embedding + w * 100 * value, with w = --value-weight. Below --min-embed (a column
   name the embeddings barely relate, e.g. "All") only a near-exact direct match counts (closeness or
   text agreement >= 0.9); weaker evidence there could be coincidence and is ignored.

Two matrices come out, both 0-100:
  similarities  blended scores: used to RANK table sets and to pick the source column for a seed column.
  gate          max(embedding, blended): decides whether a table QUALIFIES for a seed column. A table with
                the right kind of column but noisy, rounded or older values is ranked lower, not dropped;
                values that match well can also qualify a column whose name the embeddings missed.
The JSON also records, per cell, the embedding score, the value evidence and the blended score
(`value_checks`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import duckdb
import pandas as pd

from join_heap_nodes import (as_numbers, detect_key, is_missing, normalize_key, numbers_close, numeric_share,
                             table_key)

CLOSE_SCALE = 0.01      # a median relative error of 1% gives closeness exp(-1) = 0.37
UNIT_DISCOUNT = 0.9     # a match after rescaling counts a little less than a direct match
CORR_WEIGHT = 0.3       # same ranking of entities only (another year or source)


def median_rel_error(x: pd.Series, y: pd.Series) -> float:
    denom = x.abs() + 0.1 * float(x.abs().median())  # keeps near-zero values from exploding
    denom = denom.where(denom > 0, 1.0)
    return float(((x - y).abs() / denom).median())


def value_evidence(seed_vals: pd.Series, src_vals: pd.Series, min_rows: int):
    """Compare aligned seed and source values. Returns (value in 0-1, details) or (None, details)."""
    both = ~seed_vals.map(is_missing) & ~src_vals.map(is_missing)
    x, y = seed_vals[both], src_vals[both]
    if len(x) < min_rows:
        return None, {'rows': int(len(x))}
    x_num, y_num = numeric_share(x) >= 0.9, numeric_share(y) >= 0.9
    if x_num and y_num:
        xn, yn = as_numbers(x), as_numbers(y)
        ok = xn.notna() & yn.notna()
        xn, yn = xn[ok], yn[ok]
        if len(xn) < min_rows:
            return None, {'rows': int(len(xn))}
        agree = float(numbers_close(xn, yn).mean())
        close = math.exp(-median_rel_error(xn, yn) / CLOSE_SCALE)
        nonzero = (xn != 0) & (yn != 0)
        scale, scaled = 1.0, 0.0
        if nonzero.sum() >= min_rows:
            scale = float((yn[nonzero] / xn[nonzero]).median())
            if scale > 0 and abs(scale - 1) > 0.002:
                scaled = UNIT_DISCOUNT * math.exp(-median_rel_error(xn * scale, yn) / CLOSE_SCALE)
        corr = 0.0
        if xn.nunique() > 1 and yn.nunique() > 1:
            c = xn.rank().corr(yn.rank())
            corr = 0.0 if pd.isna(c) else max(float(c), 0.0)
        value = max(close, scaled, CORR_WEIGHT * corr)
        return value, {'rows': int(len(xn)), 'kind': 'numeric', 'agree': round(agree, 3),
                       'closeness': round(close, 3), 'unit_scale': round(scale, 6) if scaled else 1.0,
                       'scaled_closeness': round(scaled, 3), 'rank_corr': round(corr, 3)}
    if x_num != y_num:  # a number against text
        return 0.0, {'rows': int(len(x)), 'kind': 'mixed'}
    agree = float((x.map(normalize_key) == y.map(normalize_key)).mean())
    return agree, {'rows': int(len(x)), 'kind': 'text', 'agree': round(agree, 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', default='data/List_of_countries_by_life_expectancy__t4.csv')
    p.add_argument('--seed-queries', default='output/column_queries_groq.json')
    p.add_argument('--matrix', default='output/groq_query_score_matrix.json', help='embedding matrix')
    p.add_argument('--db', default='data/seedandseek.duckdb')
    p.add_argument('--output', default='output/verified_score_matrix.json')
    p.add_argument('--min-key-overlap', type=float, default=0.3,
                   help='a table is joinable only if its key column holds this share of seed entities')
    p.add_argument('--value-weight', type=float, default=0.5, help='weight of the value check (0 = embeddings only)')
    p.add_argument('--min-rows', type=int, default=5, help='comparable rows needed before values count')
    p.add_argument('--min-embed', type=float, default=40.0,
                   help='below this embedding score only a near-exact value match counts')
    args = p.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if not 0 <= args.value_weight <= 1:
        p.error('--value-weight must be between 0 and 1')

    matrix = json.loads(Path(args.matrix).read_text(encoding='utf-8'))
    if 'column_scores' not in matrix:
        raise SystemExit(f'{args.matrix} has no column_scores; re-run match_groq_queries.py')
    records = [r for r in json.loads(Path(args.seed_queries).read_text(encoding='utf-8')) if not r.get('is_derived')]
    seed_key = table_key(records)
    rows = [q['seed_column'] for q in matrix['queries']]
    if seed_key not in rows:
        raise SystemExit(f'Seed key {seed_key!r} (column without belongs_to) is not a matrix row')

    seed_df = pd.read_csv(args.seed)
    missing = [c for c in rows if c not in seed_df]
    if missing:
        raise SystemExit(f'Seed CSV {args.seed} lacks matrix column(s): {missing}')
    seed_df['_key'] = seed_df[seed_key].map(normalize_key)
    seed_df = seed_df.dropna(subset=['_key']).drop_duplicates('_key')
    seed_keys = set(seed_df['_key'])
    aliases = [c for c in rows if c != seed_key and seed_df[c].map(normalize_key).eq(seed_df['_key']).mean() >= 0.9]

    keys, dropped, frames = {}, {}, {}
    with duckdb.connect(args.db, read_only=True) as con:
        registry = dict(con.execute('SELECT table_id, db_table FROM table_registry').fetchall())
        for t in matrix['tables']:
            tid, table_id = t['id'], Path(t['source_file']).stem
            if table_id not in registry:
                raise SystemExit(f'{table_id} is not in {args.db}; run store_duckdb.py')
            df = con.execute(f'SELECT * FROM "{registry[table_id]}"').df()
            key, share, shares = detect_key(df, seed_keys)
            info = {'key': key, 'seed_entities_found_pct': round(100 * share, 1)}
            if key is None or share < args.min_key_overlap:
                dropped[tid] = {**info, 'candidates': dict(list(shares.items())[:3])}
                continue
            keys[tid] = info
            df['_key'] = df[key].map(normalize_key)
            frames[tid] = df.dropna(subset=['_key']).drop_duplicates('_key')

    kept = [t for t in matrix['tables'] if t['id'] in keys]
    key_rows = [rows.index(c) for c in [seed_key, *aliases]]
    similarities, gate, column_scores, checks = [], [], [], []
    for q, seed_col in enumerate(rows):
        sim_row, gate_row, col_row = [], [], {}
        for t in kept:
            tid = t['id']
            embed = matrix['column_scores'][q][tid]
            key = keys[tid]['key']
            if q in key_rows:
                scored = {key: embed.get(key, 0.0)}
                qualify = dict(scored)
            else:
                joined = seed_df[['_key', seed_col]].merge(frames[tid], on='_key', how='inner',
                                                           suffixes=('__seed', ''))
                seed_vals = joined[f'{seed_col}__seed' if f'{seed_col}__seed' in joined else seed_col]
                scored, qualify = {}, {}
                for src_col, e in embed.items():
                    if src_col == key or src_col not in frames[tid]:
                        continue  # the join key only stands for the seed key
                    value, details = (None, {})
                    if args.value_weight > 0:
                        value, details = value_evidence(seed_vals, joined[src_col], args.min_rows)
                        direct = details.get('closeness', details.get('agree', 0.0))
                        if value is not None and e < args.min_embed and direct < 0.9:
                            value = None  # weak name and no near-exact match: no evidence either way
                    final = e if value is None else (1 - args.value_weight) * e + args.value_weight * 100 * value
                    scored[src_col] = round(final, 4)
                    qualify[src_col] = max(e, final)
                    if value is not None:
                        checks.append({'seed_column': seed_col, 'table': tid, 'source_column': src_col,
                                       'embedding': round(e, 2), 'value': round(value, 3), **details,
                                       'score': round(final, 2)})
            col_row[tid] = dict(sorted(scored.items(), key=lambda kv: -kv[1]))
            sim_row.append(max(scored.values(), default=0.0))
            gate_row.append(round(max(qualify.values(), default=0.0), 4))
        similarities.append(sim_row)
        gate.append(gate_row)
        column_scores.append(col_row)

    out = {k: v for k, v in matrix.items() if k not in ('similarities', 'distances', 'best_matches',
                                                        'column_scores', 'tables')}
    out.update({
        'verified_from': args.matrix, 'seed': args.seed, 'seed_key': seed_key, 'key_rows': key_rows, 'key_aliases': aliases,
        'value_weight': args.value_weight, 'min_key_overlap_pct': round(100 * args.min_key_overlap, 1),
        'tables': kept, 'join_keys': keys, 'dropped_tables': dropped,
        'similarities': similarities, 'gate': gate, 'column_scores': column_scores, 'value_checks': checks,
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print(f"Seed key: {seed_key!r} ({len(seed_keys)} entities)" + (f"; key aliases: {aliases}" if aliases else ''))
    for t in matrix['tables']:
        tid = t['id']
        info = keys.get(tid) or dropped[tid]
        state = 'joinable' if tid in keys else 'NOT joinable, left out'
        print(f"  {tid:<4} key {str(info['key'])!r:<30} {info['seed_entities_found_pct']:>5}% of seed entities  {state}")
    ids = [t['id'] for t in kept]
    print('\nVerified matrix (embedding blended with value checks; seed key row not scored):')
    print(f"{'':>4} {'seed_column':<40}" + ''.join(f'{i:>8}' for i in ids))
    for q, (col, row) in enumerate(zip(rows, similarities)):
        tag = ' (key)' if q in key_rows else ''
        print(f"{'q' + str(q + 1):>4} {(col + tag)[:40]:<40}" + ''.join(f'{s:>8.2f}' for s in row))
    print(f'\nWritten {args.output}')


if __name__ == '__main__':
    main()
