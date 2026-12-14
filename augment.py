"""Augment the seed with new rows (entities the seed does not have yet) from the joined heap nodes.

    python augment.py find  --seed data/List_of_countries_by_life_expectancy__t4.csv
        # -> output/augmentation_candidates.json   ("we found N new rows")
    python augment.py apply --seed data/List_of_countries_by_life_expectancy__t4.csv --n 20 [--node 3]
        # -> output/augmented_seed.csv and output/augmentation_report.json

find (runs after join_heap_nodes.py)
    For the first --max-nodes joinable heap nodes of output/join_report.json, the node's tables are read
    from DuckDB (read-only, same as join_heap_nodes.py) and outer-joined on their normalised entity key.
    Every key that is NOT already in the seed is a candidate row. Its values come from the node's
    column binding (seed column -> table.column, from join_heap_nodes.py), so a candidate has exactly
    the seed's columns:
      - the entity column gets the source table's own spelling of the key;
      - numeric seed columns are parsed from messy cells ('5,372,400[1]', '268,838 km2', 'n/a');
        if the overlapping entities show the source in another unit by a power of ten
        (billions vs millions), the values are rescaled to the seed's unit;
      - derived seed columns are computed with their derivation_formula when it is plain arithmetic
        ([A] - [B], ([A] + [B]) / 2, ...);
      - a key alias column (e.g. Countries__norm) is filled the way the seed fills it.
    One row per entity: when a table has several rows for one key, the first non-missing value wins
    and the conflict is counted. Candidates are ranked by completeness (share of seed columns filled),
    then by how many tables supplied them, then by name. Rows below --min-complete are not offered.
    Before filling, every bound column is checked against the seed's own values on the entities both
    have: a column off by more than --max-error (median relative error, default 10%) is left empty, so a
    table without HALE columns cannot fill HALE with life expectancy, and one source column fills at
    most one seed column (the one it matches best). New names that contain a seed name or are contained
    in one ('Federated States of Micronesia' / 'Micronesia') are held back as possible duplicates.

apply
    Reads the candidates file (so exactly the rows the user saw are added), takes the first --n rows of
    the chosen node (default: the node find recommended) and writes the seed followed by them.
    Provenance columns: _origin (seed / added), _source_tables, _completeness. Per-cell provenance
    (which table.column each added value came from) goes to output/augmentation_report.json.
    --no-provenance writes the seed's columns only.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
import sys
from pathlib import Path

import pandas as pd

from join_heap_nodes import is_missing, load_json, normalize_key, table_key, to_number

ORIGIN, SOURCES, COMPLETENESS = '_origin', '_source_tables', '_completeness'


# --------------------------------------------------------------------------- derived columns

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def compile_formula(formula: str | None, columns: list[str]):
    """'[A] - [B]' -> function(frame) -> Series, or None when the formula is not plain arithmetic.

    Only + - * /, unary minus, numbers and bracketed column names are accepted (no eval of LLM text)."""
    if not formula:
        return None
    names = {}

    def placeholder(m):
        name = m.group(1)
        if name not in columns:
            raise KeyError(name)
        return names.setdefault(name, f'v{len(names)}')

    try:
        expr = re.sub(r'\[([^\]]+)\]', placeholder, formula)
        tree = ast.parse(expr, mode='eval').body
    except (KeyError, SyntaxError):
        return None
    lookup = {v: k for k, v in names.items()}

    def check(node):
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return check(node.left) and check(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return check(node.operand)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return True
        return isinstance(node, ast.Name) and node.id in lookup

    if not names or not check(tree):
        return None

    def run(node, frame):
        if isinstance(node, ast.BinOp):
            return _OPS[type(node.op)](run(node.left, frame), run(node.right, frame))
        if isinstance(node, ast.UnaryOp):
            value = run(node.operand, frame)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Constant):
            return float(node.value)
        return pd.to_numeric(frame[lookup[node.id]], errors='coerce')

    return lambda frame: run(tree, frame)


# --------------------------------------------------------------------------- helpers

def numeric_columns(seed_df: pd.DataFrame, records: dict) -> set:
    out = set()
    for col in seed_df.columns:
        rec = records.get(col, {})
        if rec.get('is_numeric') or (pd.api.types.is_numeric_dtype(seed_df[col])
                                     and not pd.api.types.is_bool_dtype(seed_df[col])):
            out.add(col)
    return out


def alias_rule(seed_df: pd.DataFrame, col: str, key: str):
    """If the seed column is just the key rewritten (normalised or lower-cased), return that rewrite."""
    if col == key or pd.api.types.is_numeric_dtype(seed_df[col]):
        return None
    both = seed_df[[key, col]].dropna()
    if both.empty:
        return None
    for rule in (normalize_key, lambda v: str(v).strip().lower()):
        if (both[key].map(rule) == both[col].astype(str)).all():
            return rule
    return None


def unit_factor(seed_values: pd.Series, source_values: pd.Series):
    """Power-of-ten factor that brings source values to the seed's unit, from the overlapping entities."""
    both = pd.DataFrame({'s': seed_values, 'x': source_values}).dropna()
    both = both[(both['s'] != 0) & (both['x'] != 0)]
    if len(both) < 3:
        return 1.0
    ratio = (both['s'] / both['x']).median()
    if ratio <= 0:
        return 1.0
    power = round(math.log10(ratio))
    if power == 0 or abs(math.log10(ratio) - power) > 0.05:  # within ~12% of an exact power of ten
        return 1.0
    return float(10 ** power)


def column_error(seed_values: pd.Series, source_values: pd.Series, numeric: bool):
    """How far a source column is from the seed's own values on the entities both have.

    Numeric: median relative error (the denominator is floored at 5% of the column's typical size, so
    values near zero do not explode). Text: share of entities whose normalised values differ.
    Returns (error, number of entities compared)."""
    if numeric:
        s = seed_values.map(to_number).astype(float)
        x = pd.to_numeric(source_values, errors='coerce').astype(float)
        both = s.notna() & x.notna()
        if not both.any():
            return float('nan'), 0
        s, x = s[both], x[both]
        floor = max(0.05 * float(s.abs().median()), 1e-9)
        return float(((x - s).abs() / s.abs().clip(lower=floor)).median()), int(both.sum())
    s, x = seed_values.map(normalize_key), source_values.map(normalize_key)
    both = s.notna() & x.notna()
    if not both.any():
        return float('nan'), 0
    return float((s[both] != x[both]).mean()), int(both.sum())


# Words that only say what kind of state an entity is. Two names that differ only by these are
# probably the same entity ('Federated States of Micronesia' / 'Micronesia', 'Congo' / 'Congo DR');
# names that differ by any other word are different entities ('American Samoa' / 'Samoa',
# 'South Sudan' / 'Sudan', 'United States Virgin Islands' / 'United States').
STATE_FORM_WORDS = {
    'republic', 'rep', 'of', 'the', 'federated', 'federal', 'federation', 'state', 'states', 'kingdom',
    'democratic', 'dr', 'people', 'peoples', 's', 'islamic', 'socialist', 'arab', 'plurinational',
    'bolivarian', 'cooperative', 'commonwealth', 'principality', 'grand', 'duchy', 'sultanate', 'union',
    'and',
}


def possible_duplicates(new_keys: pd.Series, seed_df: pd.DataFrame, seed_key: str) -> dict:
    """New key -> seed names it may be the same entity as: one name's words contain the other's, and
    the extra words only describe the form of state ('Federated States of Micronesia' vs
    'Micronesia', 'Congo' vs 'Congo Republic'). 'American Samoa' vs 'Samoa' is not held back."""
    seed_names = {}
    for k, name in zip(seed_df['_key'], seed_df[seed_key]):
        if k:
            seed_names.setdefault(k, str(name))
    seed_words = {k: set(k.split()) for k in seed_names}
    out = {}
    for key in new_keys.dropna().unique():
        words = set(key.split())
        like = [seed_names[k] for k, w in seed_words.items()
                if (w < words or words < w) and (w ^ words) <= STATE_FORM_WORDS]
        if like:
            out[key] = sorted(like)
    return out


def clean_text(value, strip_notes: bool = False):
    """Footnotes [1] always go; parenthetical notes such as 'Aruba (Netherlands)' or
    'Cotonou (de facto)' go when strip_notes (the seed column never uses parentheses)."""
    if is_missing(value):
        return None
    text = re.sub(r'\s*\[[^\]]*\]', '', str(value))
    if strip_notes:
        text = re.sub(r'\s*\([^)]*\)', '', text)
    return text.strip() or None


def jsonable(value):
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    if hasattr(value, 'item'):  # numpy scalar
        return value.item()
    return value


# --------------------------------------------------------------------------- find

def read_tables(db: str, files: dict, ids: list[str]) -> dict:
    import duckdb  # only `find` needs DuckDB

    frames = {}
    with duckdb.connect(db, read_only=True) as con:
        registry = dict(con.execute('SELECT table_id, db_table FROM table_registry').fetchall())
        for tid in ids:
            table_id = Path(files[tid]).stem
            if table_id not in registry:
                raise SystemExit(f'{table_id} is not in {db}; run store_duckdb.py')
            frames[tid] = con.execute(f'SELECT * FROM "{registry[table_id]}"').df()
    return frames


def candidates_for_node(node, frames, files, seed_df, seed_key, records, min_complete,
                        max_error=0.10, min_overlap=3, keep_possible_duplicates=False):
    ids, keys, binding = node['tables'], node['keys'], node['binding']
    seed_keys = set(seed_df['_key'].dropna())
    numeric = numeric_columns(seed_df, records)
    columns = [c for c in seed_df.columns if c != '_key']
    value_cols = [c for c in columns if c != seed_key]
    # a key alias (e.g. Countries__norm) is rebuilt from the key, never looked up in a source column
    aliases = {c: r for c in value_cols if (r := alias_rule(seed_df, c, seed_key)) is not None}
    binding = {c: b for c, b in binding.items() if c not in aliases}

    # text columns whose seed values never use parentheses get the source's notes stripped
    plain = {c for c in columns if c not in numeric
             and not seed_df[c].dropna().astype(str).str.contains('(', regex=False).any()}

    # one frame per table: _key + the seed columns this table supplies, one row per key
    conflicts, per_table = {}, []
    for tid in ids:
        df = frames[tid].copy()
        df['_key'] = df[keys[tid]].map(normalize_key)
        df = df.dropna(subset=['_key'])
        part = pd.DataFrame({'_key': df['_key']})
        part[seed_key] = df[keys[tid]].map(lambda v: clean_text(v, seed_key in plain))  # table's own spelling
        for col, b in binding.items():
            if col == seed_key:
                continue
            if b['table'] != tid or b['source_column'] not in df:
                continue
            raw = df[b['source_column']]
            part[col] = raw.map(to_number) if (col in numeric and col != seed_key) \
                else raw.map(lambda v, strip=col in plain: clean_text(v, strip))
        part = part.rename(columns={c: f'{c}\x00{tid}' for c in part.columns if c != '_key'})
        part[f'_from\x00{tid}'] = True
        dup = part['_key'].duplicated(keep=False)
        if dup.any():
            for c in part.columns:
                if c == '_key' or c.startswith('_from'):
                    continue
                n = part[dup].groupby('_key')[c].nunique()
                if (n > 1).any():
                    conflicts[c.split('\x00')[0]] = conflicts.get(c.split('\x00')[0], 0) + int((n > 1).sum())
            part = part.groupby('_key', as_index=False, sort=False).first()  # first non-missing value
        per_table.append(part)

    joined = per_table[0]
    for part in per_table[1:]:
        joined = joined.merge(part, on='_key', how='outer')

    # rescale numeric columns to the seed's unit using the entities both sides have
    scaled = {}
    for col, b in binding.items():
        name = f"{col}\x00{b['table']}"
        if col in numeric and col != seed_key and name in joined:
            src = joined.set_index('_key')[name]
            seed_vals = seed_df.set_index('_key')[col].map(to_number)
            common = src.index.intersection(seed_vals.index)
            factor = unit_factor(seed_vals.loc[common], src.loc[common]) if len(common) else 1.0
            if factor != 1.0:
                joined[name] = joined[name] * factor
                scaled[col] = factor

    # Check every bound column against the seed's own values on the entities both have. The binding
    # only says a column is the best one available in the node, not that it is the same quantity:
    # a table without HALE columns still "binds" HALE to its life expectancy column.
    rejected, fit = {}, {}
    seed_by_key = seed_df.drop_duplicates('_key').set_index('_key')
    by_key = joined.set_index('_key')
    common = by_key.index.intersection(seed_by_key.index)
    for col, b in binding.items():
        name = f"{col}\x00{b['table']}"
        if col == seed_key or name not in by_key:
            continue
        err, n = column_error(seed_by_key.loc[common, col], by_key.loc[common, name], col in numeric)
        fit[col] = (err, n)
        if n >= min_overlap and err > max_error:
            rejected[col] = (f"{b['table']}.{b['source_column']} differs from your values by {err:.0%} "
                             f"(median over {n} shared entities)")

    def fit_error(col):
        err = fit.get(col, (1.0, 0))[0]
        return 1.0 if math.isnan(err) else err

    # one source column fills one seed column: the one it matches best
    users = {}
    for col, b in binding.items():
        if col != seed_key and col not in rejected:
            users.setdefault((b['table'], b['source_column']), []).append(col)
    for (t, c), cols in users.items():
        if len(cols) > 1:
            keep = min(cols, key=lambda x: (fit_error(x), -binding[x].get('similarity', 0)))
            for x in cols:
                if x != keep:
                    rejected[x] = f"{t}.{c} already fills {keep!r}"
    binding = {c: b for c, b in binding.items() if c not in rejected}

    new = joined[~joined['_key'].isin(seed_keys)].reset_index(drop=True)
    out = pd.DataFrame(index=new.index)
    source = {}
    for col in columns:
        b = binding.get(col)
        if col == seed_key:
            spellings = [new[f'{seed_key}\x00{t}'] for t in ids if f'{seed_key}\x00{t}' in new]
            ent = pd.Series([None] * len(new), dtype=object)
            for s in spellings:
                ent = ent.where(ent.notna(), s)
            out[col] = ent.where(ent.notna(), new['_key'])
            source[col] = f"{binding[seed_key]['table']}.{binding[seed_key]['source_column']}" \
                if seed_key in binding else 'key'
        elif b and f"{col}\x00{b['table']}" in new:
            out[col] = new[f"{col}\x00{b['table']}"]
            source[col] = f"{b['table']}.{b['source_column']}"
        else:
            out[col] = None

    # derived columns and key aliases: computed, not looked up
    computed = {}
    for col in value_cols:
        if source.get(col):
            continue
        rec = records.get(col, {})
        fn = compile_formula(rec.get('derivation_formula'), columns) if rec.get('is_derived') else None
        if fn is not None:
            values = fn(out)
            shown = seed_df[col].dropna().astype(str)
            decimals = int(shown.str.extract(r'\.(\d+)$')[0].str.len().max()) if shown.str.contains(r'\.').any() else 0
            out[col] = values.round(decimals)
            computed[col] = f"formula: {rec['derivation_formula']}"
            continue
        rule = aliases.get(col)
        if rule is not None:
            out[col] = out[seed_key].map(lambda v: rule(v) if v is not None else None)
            computed[col] = f'alias of {seed_key}'

    filled = out[value_cols].notna() if value_cols else pd.DataFrame(index=out.index)
    out['_completeness'] = filled.mean(axis=1).round(3) if value_cols else 1.0
    from_cols = [f'_from\x00{t}' for t in ids]
    out['_tables'] = [[t for t, c in zip(ids, from_cols) if c in new and pd.notna(new.at[i, c]) and bool(new.at[i, c])]
                      for i in new.index]
    out['_n_tables'] = out['_tables'].map(len)
    out = out[out[seed_key].notna()]
    dups = {} if keep_possible_duplicates else possible_duplicates(new['_key'], seed_df, seed_key)
    is_dup = new.loc[out.index, '_key'].isin(dups)
    held_back = [{'key': out.at[i, seed_key], 'like': dups[new.at[i, '_key']]} for i in out.index[is_dup.to_numpy()]]
    out = out[~is_dup.to_numpy()]
    total = len(out)
    out = out[out['_completeness'] >= min_complete]
    out = out.sort_values(['_completeness', '_n_tables', seed_key], ascending=[False, False, True],
                          key=lambda s: s.astype(str).str.lower() if s.name == seed_key else s)

    rows = []
    for _, r in out.iterrows():
        values = {c: jsonable(r[c]) for c in columns}
        cell_source = {c: (source.get(c) or computed.get(c)) for c in columns if values[c] is not None}
        rows.append({'key': values[seed_key], 'values': values, 'completeness': float(r['_completeness']),
                     'tables': r['_tables'], 'cell_source': cell_source})
    return {
        'rank': node['rank'], 'heap_average_score': node.get('heap_average_score'),
        'tables': [{'id': t, 'file': Path(files[t]).stem, 'key': keys[t]} for t in ids],
        'found': len(rows), 'below_min_complete': total - len(rows),
        'column_sources': {c: source.get(c) or computed.get(c) for c in columns},
        'unit_rescaled': scaled, 'key_conflicts': conflicts, 'rejected_columns': rejected,
        'possible_duplicates': held_back, 'rows': rows,
    }


def cmd_find(args):
    report = load_json(args.join_report)
    matrix = load_json(args.matrix)
    files = {t['id']: t['source_file'] for t in matrix['tables']}
    records_list = load_json(args.seed_queries)
    records = {r['column']: r for r in records_list}
    seed_key = report.get('seed_key') or table_key([r for r in records_list if not r.get('is_derived')])

    seed_df = pd.read_csv(args.seed)
    if seed_key not in seed_df:
        raise SystemExit(f'Seed entity column {seed_key!r} not found in {args.seed}')
    seed_df['_key'] = seed_df[seed_key].map(normalize_key)

    nodes = [n for n in report['nodes'] if n.get('joinable')][:args.max_nodes]
    result = {'seed': args.seed, 'seed_rows': int(len(seed_df)), 'seed_key': seed_key,
              'columns': [c for c in seed_df.columns if c != '_key'], 'min_complete': args.min_complete,
              'nodes': [], 'recommended_node': None, 'found': 0}
    if nodes:
        frames = read_tables(args.db, files, sorted({t for n in nodes for t in n['tables']}))
        for node in nodes:
            result['nodes'].append(candidates_for_node(node, frames, files, seed_df, seed_key, records,
                                                       args.min_complete, args.max_error, args.min_overlap,
                                                       args.keep_possible_duplicates))
        # recommend the best-ranked node, unless a later node finds clearly more complete rows
        best = max(result['nodes'], key=lambda n: (sum(r['completeness'] for r in n['rows']), -n['rank']))
        first = result['nodes'][0]
        pick = first if sum(r['completeness'] for r in first['rows']) >= 0.8 * sum(
            r['completeness'] for r in best['rows']) else best
        result['recommended_node'], result['found'] = pick['rank'], pick['found']

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(render_find(result))
    print(f'Written {args.output}')


def render_find(result):
    out = [f"AUGMENTATION CANDIDATES  (seed: {result['seed']}, {result['seed_rows']} rows, "
           f"key {result['seed_key']!r}, min completeness {result['min_complete']:.0%})"]
    if not result['nodes']:
        out.append('No joinable heap node, so no new rows can be offered.')
        return '\n'.join(out)
    for n in result['nodes']:
        mark = '  <- recommended' if n['rank'] == result['recommended_node'] else ''
        tables = ' + '.join(f"{t['id']} ({t['file']})" for t in n['tables'])
        out.append(f"[#{n['rank']}] {tables}: {n['found']} new rows"
                   f" ({n['below_min_complete']} more below min completeness){mark}")
        for col, f in n['unit_rescaled'].items():
            out.append(f'    {col}: source values x{f:g} to match the seed unit')
        for col, why in n['rejected_columns'].items():
            out.append(f'    left empty: {col} ({why})')
        for d in n['possible_duplicates']:
            out.append(f"    held back: {d['key']} (may be the seed's {', '.join(d['like'])})")
        for r in n['rows'][:5]:
            out.append(f"    {str(r['key'])[:40]:<40} {r['completeness']:.0%} filled from {', '.join(r['tables'])}")
    return '\n'.join(out)


# --------------------------------------------------------------------------- apply

def cmd_apply(args):
    cand = load_json(args.candidates)
    if not cand['nodes']:
        raise SystemExit('No candidate rows (no joinable heap node); run `augment.py find` first')
    rank = args.node if args.node is not None else cand['recommended_node']
    node = next((n for n in cand['nodes'] if n['rank'] == rank), None)
    if node is None:
        raise SystemExit(f"Heap node #{rank} has no candidates; choose one of "
                         f"{', '.join('#' + str(n['rank']) for n in cand['nodes'])}")
    if args.n < 0:
        raise SystemExit('--n must be 0 or more')
    n = min(args.n, node['found'])
    picked = node['rows'][:n]

    seed_df = pd.read_csv(args.seed)
    columns = cand['columns']
    if list(seed_df.columns) != columns:
        raise SystemExit(f'{args.seed} does not have the columns the candidates were found for; '
                         f'run `augment.py find` again')
    added = pd.DataFrame([r['values'] for r in picked], columns=columns)
    for col in columns:  # keep the seed's dtypes where the values allow it
        if pd.api.types.is_numeric_dtype(seed_df[col]) and not pd.api.types.is_bool_dtype(seed_df[col]):
            added[col] = pd.to_numeric(added[col], errors='coerce')
            # whole-number seed columns stay whole numbers (750325, not 750325.0)
            values = added[col].dropna()
            if pd.api.types.is_integer_dtype(seed_df[col]) and (values == values.round()).all():
                seed_df[col] = seed_df[col].astype('Int64')
                added[col] = added[col].round().astype('Int64')
    file_of = {t['id']: t['file'] for t in node['tables']}
    if not args.no_provenance:
        seed_df[ORIGIN], seed_df[SOURCES], seed_df[COMPLETENESS] = 'seed', 'seed', None
        added[ORIGIN] = 'added'
        added[SOURCES] = ['; '.join(file_of[t] for t in r['tables']) for r in picked]
        added[COMPLETENESS] = [r['completeness'] for r in picked]
    result = pd.concat([seed_df, added], ignore_index=True) if len(added) else seed_df

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding='utf-8')
    filled_before = seed_df[columns].notna().to_numpy().sum()
    filled_after = result[columns].notna().to_numpy().sum()
    report = {
        'seed': args.seed, 'node': rank, 'tables': node['tables'],
        'seed_rows': int(len(seed_df)), 'offered': node['found'], 'requested': args.n, 'added': n,
        'rows_after': int(len(result)),
        'filled_cells_before': int(filled_before), 'filled_cells_after': int(filled_after),
        'avg_completeness_added': round(sum(r['completeness'] for r in picked) / n, 3) if n else None,
        'column_sources': node['column_sources'], 'unit_rescaled': node['unit_rescaled'],
        'key_conflicts': node['key_conflicts'],
        'added_rows': [{'key': r['key'], 'tables': r['tables'], 'completeness': r['completeness'],
                        'cell_source': r['cell_source']} for r in picked],
        'output': args.output,
    }
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"Added {n} of {node['found']} new rows from heap node #{rank} "
          f"({' + '.join(t['id'] for t in node['tables'])}): {len(seed_df)} -> {len(result)} rows")
    if n < args.n:
        print(f'(asked for {args.n}, only {node["found"]} were found)')
    print(f'Written {args.output} and {args.report}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('find', help='list new rows the heap nodes can add')
    f.add_argument('--seed', default='data/List_of_countries_by_life_expectancy__t4.csv')
    f.add_argument('--seed-queries', default='output/column_queries_groq.json')
    f.add_argument('--matrix', default='output/verified_score_matrix.json')
    f.add_argument('--join-report', default='output/join_report.json', help='from join_heap_nodes.py')
    f.add_argument('--db', default='data/seedandseek.duckdb')
    f.add_argument('--max-nodes', type=int, default=5, help='joinable heap nodes to collect rows from')
    f.add_argument('--min-complete', type=float, default=0.5,
                   help='offer a row only if this share of the seed columns (besides the key) is filled')
    f.add_argument('--max-error', type=float, default=0.10,
                   help='leave a column empty if its source values differ from the seed values by more '
                        'than this (median relative error on the shared entities)')
    f.add_argument('--min-overlap', type=int, default=3,
                   help='shared entities needed to check a column against the seed')
    f.add_argument('--keep-possible-duplicates', action='store_true',
                   help="offer rows whose name contains a seed name (or the reverse) as well")
    f.add_argument('--output', default='output/augmentation_candidates.json')
    a = sub.add_parser('apply', help='add the first N candidate rows to the seed')
    a.add_argument('--seed', default='data/List_of_countries_by_life_expectancy__t4.csv')
    a.add_argument('--candidates', default='output/augmentation_candidates.json')
    a.add_argument('--n', type=int, required=True, help='number of new rows to add')
    a.add_argument('--node', type=int, default=None, help='heap node rank (default: the recommended one)')
    a.add_argument('--no-provenance', action='store_true', help='write the seed columns only')
    a.add_argument('--output', default='output/augmented_seed.csv')
    a.add_argument('--report', default='output/augmentation_report.json')
    args = p.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    (cmd_find if args.cmd == 'find' else cmd_apply)(args)


if __name__ == '__main__':
    main()
