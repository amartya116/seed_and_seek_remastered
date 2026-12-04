"""Run the pipeline on the stress-test seeds and check which table set comes out on top.

    python stress_test.py                    # every case; reuses data/stress_queries/<seed>.json if present
    python stress_test.py --only 3           # cases whose file name contains "3"
    python stress_test.py --fresh-queries    # call Groq for every case (and save the new queries)

Same steps as the web app (app.pipeline_steps), run with this Python from the project root. The Groq
step is skipped when saved queries exist for the seed, so a run is repeatable and costs no API calls.
DuckDB is only read.

For each case it prints the expected top node, the top node found, the rank of the expected set in the
heap, and the join report's agreement with the seed's values for the top node (inner join).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from app import pipeline_steps

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / 'data' / 'stress_queries'
OUT = ROOT / 'output'

# seed CSV -> expected top table set, a list of equally right sets, or None (no table set should match)
CASES = [
    ('data/stress_1_economy_capitals.csv', {'T2', 'T3', 'T10'}),
    ('data/stress_2_area_density_derived.csv', {'T1', 'T2'}),
    ('data/stress_3_life_expectancy_2023.csv', {'T6'}),
    ('data/stress_4_messy_names.csv', {'T2', 'T3'}),
    ('data/stress_5_unrelated_products.csv', None),
    ('data/stress_6_city_keyed.csv', {'T10'}),
    ('data/List_of_countries_by_life_expectancy__t4.csv', {'T8'}),
    ('data/test_country_profile.csv', {'T1', 'T2', 'T3', 'T9', 'T10'}),
    # noisy seeds: one kind of real-world noise each
    ('data/noisy_1_units_rounding.csv', {'T2', 'T3', 'T10'}),      # US$ billions, population in millions
    ('data/noisy_2_measurement_drift.csv', [{'T5'}, {'T6'}]),     # rounded, +-0.3 years, blanks
    #   (T5 and T6 hold identical UN 2023 values at birth, so either is right)
    ('data/noisy_3_formatting.csv', {'T1', 'T2'}),                # "1,234", "km2" in cells, n/a, footnotes
    ('data/noisy_4_dirty_entities.csv', {'T2', 'T3'}),            # typos, aliases, fictional rows, duplicates
    ('data/noisy_5_extra_column.csv', None),                      # a column no table has: all must be covered
]
GROQ_RETRY_SECONDS = 65


def use_saved_queries(saved: Path):
    columns = json.loads(saved.read_text(encoding='utf-8'))
    (OUT / 'column_queries_groq.json').write_text(json.dumps(columns, indent=2, ensure_ascii=False) + '\n',
                                                  encoding='utf-8')
    non_derived = [{k: c[k] for k in ('column', 'description', 'query')} for c in columns if c['is_derived'] is False]
    (OUT / 'column_queries_groq_non_derived.json').write_text(
        json.dumps(non_derived, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def run_case(csv, threshold, fresh):
    saved = SAVED / (Path(csv).stem + '.json')
    reuse = saved.exists() and not fresh
    env_python = sys.executable
    for name, args in pipeline_steps(Path(csv), threshold):
        if args[0] == 'querygroq.py' and reuse:
            use_saved_queries(saved)
            continue
        for attempt in (1, 2):
            proc = subprocess.run([env_python, *args], cwd=ROOT, capture_output=True, text=True,
                                  encoding='utf-8', errors='replace',
                                  env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'})
            limited = 'rate_limit_exceeded' in proc.stdout + proc.stderr
            if proc.returncode == 0 or not limited or attempt == 2:
                break
            print(f'    (Groq per-minute limit; retrying in {GROQ_RETRY_SECONDS}s)', flush=True)
            time.sleep(GROQ_RETRY_SECONDS)
        if proc.returncode != 0:
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-1:] or ['no output']
            return {'error': f'{name}: {tail[0]}'}
        if args[0] == 'querygroq.py':
            SAVED.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(OUT / 'column_queries_groq.json', saved)
    heap = json.loads((OUT / 'ranked_groq_table_matrices.json').read_text(encoding='utf-8'))
    report = json.loads((OUT / 'join_report.json').read_text(encoding='utf-8'))
    nodes = [{t['id'] for t in n['tables']} for n in heap['ranked']]
    agree = None
    if report['nodes'] and report['nodes'][0].get('joinable'):
        cols = report['nodes'][0]['joins']['inner']['columns'].values()
        vals = [c['agrees_with_seed_pct'] for c in cols if c['agrees_with_seed_pct'] is not None]
        agree = round(sum(vals) / len(vals), 1) if vals else None
    return {'nodes': nodes, 'no_match': bool(heap.get('no_match')), 'agree': agree,
            'top_score': heap['ranked'][0]['average_score'] if heap['ranked'] else None}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--threshold', type=float, default=60)
    p.add_argument('--only', default=None, help='run only cases whose file name contains this text')
    p.add_argument('--fresh-queries', action='store_true', help='call Groq even if saved queries exist')
    args = p.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

    def fmt(sets):
        if not sets:
            return 'no match'
        sets = sets if isinstance(sets, list) else [sets]
        return ' or '.join('+'.join(sorted(s, key=lambda t: int(t[1:]))) for s in sets)

    passed = total = 0
    print(f"{'case':<46} {'expected':<18} {'top node':<18} {'rank':>4} {'score':>6} {'agree%':>7}  result  time")
    for csv, expected in CASES:
        if args.only and args.only not in Path(csv).name:
            continue
        total += 1
        start = time.time()
        r = run_case(csv, args.threshold, args.fresh_queries)
        secs = f'{time.time() - start:.0f}s'
        name = Path(csv).stem[:46]
        if 'error' in r:
            print(f"{name:<46} {fmt(expected):<18} ERROR: {r['error']}")
            continue
        if expected is None:
            ok = r['no_match']
            top, rank = ('no match' if r['no_match'] else fmt(r['nodes'][0])), '-'
        else:
            top = 'no match' if r['no_match'] else fmt(r['nodes'][0])
            right = expected if isinstance(expected, list) else [expected]
            rank = next((i for i, n in enumerate(r['nodes'], 1) if n in right), None)
            ok = rank == 1
            rank = rank or 'none'
        passed += ok
        score = f"{r['top_score']:.1f}" if r['top_score'] is not None else '-'
        agree = r['agree'] if r['agree'] is not None else '-'
        print(f"{name:<46} {fmt(expected):<18} {top:<18} {rank:>4} {score:>6} "
              f"{agree:>7}  {'PASS' if ok else 'FAIL':<6}  {secs}")
    print(f'\n{passed}/{total} cases put the expected table set first')
    sys.exit(0 if passed == total else 1)


if __name__ == '__main__':
    main()
