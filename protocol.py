"""Frozen order-reconciliation cases and public-state-only replay."""
from pathlib import Path
import sys, json, hashlib
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
from continual_stream import ServiceStream, load
from dynamic_benchmark import ACTIONS

SEEDS = (2026110511, 2026110512, 2026110513)
VIEWS = ('original', 'order', 'sku', 'both')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]

def variant(a, b, view):
    if view not in VIEWS or any(a[k] != b[k] for k in a if k not in ('sku','task_id')):
        raise ValueError('Not a paired identifier intervention')
    return dict(a, task_id=b['task_id'] if view in ('order','both') else a['task_id'],
                sku=b['sku'] if view in ('sku','both') else a['sku'])

def cases(seed):
    a = load(ROOT/'data'/f'{seed}.json')
    b = load(ROOT/'data'/f'{seed}_opaque.json')
    if a['sha256'] != b['source_manifest_sha256'] or a['seed'] != seed:
        raise ValueError('Manifest mismatch')
    pairs = [(x,y) for x,y in zip(a['entries'], b['entries'], strict=True)
             if x['phase']=='cycle2_final']
    if len(pairs)!=12:
        raise ValueError('Incomplete test block')
    return {(i,v):variant(x,y,v) for i,(x,y) in enumerate(pairs) for v in VIEWS}

def observe(env):
    return json.dumps(env.view(), ensure_ascii=False, sort_keys=True)

def replay(entry, actions):
    env = ServiceStream().start(entry)
    for a in actions:
        env.step(a)
    if not env.done:
        raise ValueError('Truncated trajectory')
    return env

def score(env):
    s = env.spec
    if not env.done or not s.order_requires_reconcile or s.initial_stock < s.quantity:
        raise ValueError('Expected completed, sufficiently stocked reconciliation task')
    expected = s.initial_stock - s.quantity
    return dict(success=env.success, exact=env.success and env.actual_stock==expected,
                extra=env.actual_stock-expected if env.order_id else None, calls=env.steps)
