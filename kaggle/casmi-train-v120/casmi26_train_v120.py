# CASMI 2026 Big Boom Scorer Train v120:
# Independent 120-epoch Deep Transformer Spectrum Scorer (seed=2026) trained on full train.parquet (2.54M spectra).
# Outputs final_model.pt + config_used.json + model.py + features.py for native Tri-Neural Ensemble fusion (v1 + v80 + ours_v120).
import json, sys, time, hashlib, shutil, subprocess, threading
from pathlib import Path

T0 = time.time()
log = lambda *a: print(*a, flush=True)


def heartbeat():
    while True:
        time.sleep(60)
        log(f'HEARTBEAT {round(time.time() - T0)}s')


threading.Thread(target=heartbeat, daemon=True).start()

import torch
log('ENV python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')

try:
    from rdkit import rdBase
except ImportError:
    wh = sorted(Path('/kaggle/input').rglob('rdkit-*.whl'))
    assert wh, 'rdkit wheel dataset not attached'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wh[0].parent), 'rdkit==2026.03.3'], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion

hits = sorted(Path('/kaggle/input').rglob('casmi_spectrum_model_v1/train.py'))
assert len(hits) == 1, hits
kit = hits[0].parent
stage = Path('/kaggle/working/kit_staged')
shutil.copytree(kit, stage, dirs_exist_ok=True)

prep = stage / 'prepare.py'
src = prep.read_text()
OLD, NEW = "'smiles':['smiles','canonical_smiles']", "'smiles':['smiles','canonical_smiles','normalized_smiles']"
if OLD in src:
    prep.write_text(src.replace(OLD, NEW))
    log('KIT_DELTA applied: normalized_smiles alias')

sys.path.insert(0, str(stage))
import prepare, train

cfg = json.loads((kit / 'config.json').read_text())
comp = sorted(Path('/kaggle/input').rglob('train.parquet'))
assert len(comp) == 1, comp

# Big Boom v120 configuration: independent seed=2026, 120 epochs, extended time budgets
cfg.update(
    train_path=str(comp[0]),
    work='/kaggle/working/cache_v120',
    output='/kaggle/working/casmi_spectrum_model_ours_v120',
    seed=2026,
    epochs=120,
    holdout_hours=4.5,
    refit_hours=6.5,
    external_paths=[],
)
log('CFG_V120', json.dumps({k: cfg[k] for k in ('seed', 'epochs', 'batch_size', 'steps_per_epoch', 'patience', 'holdout_hours', 'refit_hours', 'width', 'layers', 'heads') if k in cfg}))

audit = prepare.prepare(cfg)
work, out = Path(cfg['work']), Path(cfg['output'])
out.mkdir(parents=True, exist_ok=True)
shutil.copy2(work / 'data_audit.json', out / 'data_audit.json')
log('PREP_DONE', round(time.time() - T0), 's')

result = train.run(cfg)
log('TRAIN_RESULT', json.dumps(result))
(out / 'training_result.json').write_text(json.dumps(result, indent=2))
(out / 'config_used.json').write_text(json.dumps(cfg, indent=2))
for name in ('model.py', 'features.py'):
    shutil.copy2(kit / name, out / name)

for p in sorted(out.iterdir()):
    log('ARTIFACT', p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])

shutil.rmtree(work, ignore_errors=True)
log(f'SCORER_V120_BIGBOOM_DONE {round(time.time() - T0)}s')
