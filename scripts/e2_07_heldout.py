"""Held-out E2-07 on the frozen phase-one test predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import multiprocessing as mp
import resource

from scripts.e2_heldout import open_locked, read_cache, verify_receipt, verify_files
from scripts.evaluate_sp_e2_plane_moments import processor
from scripts.evaluate_sp_e2_members import score_prediction
from scripts.sp_e0_data import save_json
from scripts.sp_e2_data import object_record
from scripts.sp_e2_validation import Trial, load_json, table
from scripts.sweep_sp_e2 import paired
from scripts.sweep_sp_e2 import report_setting
from scripts.sweep_sp_e2_rms import load_records, INSTANCE_KEYS
from scripts.sweep_sp_e2_members import check_run_rows, check_rows, ids_digest
from experiments.e1_07.data import Records
from utils.sp_feature_cache import arrays_sha, file_sha

PHASE = Path('results/e2/held_out/phase1-20261218')
_worker = None


def init_worker(bundle, ids, receipt, inventory, trial, policy):
    global _worker
    _worker = Records(bundle.parent_protocol, 'test', ids), receipt, inventory, trial, policy


def one(index):
    records, receipt, inventory, trial, policy = _worker
    start = perf_counter()
    inputs, members, identity, sample = object_record(records, index, receipt['producer'])
    row = inventory[index]
    path = Path(row['path'])
    if identity['object_id'] != row['object_id'] or file_sha(path) != row['sha256']:
        raise ValueError('Test prediction inventory changed')
    arrays = read_cache(path, identity)
    if arrays_sha(arrays) != row['payload_sha256']:
        raise ValueError('Test payload changed')
    production = {k: arrays[k] for k in ('embedding', 'pred_type_raw', 'param_pred')}
    production['sp_centroid'] = inputs['sp_centroid']
    io_s = perf_counter() - start
    start = perf_counter()
    proc, _, _ = processor(production, members['points'], sample['point2sp'], sample['sp_size'], trial, policy, "moments")
    result = score_prediction(proc.predict(trial), production, sample, start)
    result[0]['io_s'] = io_s
    return result, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def evaluate(handoff, output, workers):
    validation = verify_receipt(handoff)
    lock, bundle, ids = open_locked(PHASE)
    prior = verify_receipt(PHASE/'E2_HELDOUT_HANDOFF.json')
    binding = validation['binding']
    if (validation['experiment'] != 'E2-07' or binding['handoff'] != file_sha(bundle.receipt)
            or binding['artifacts'] != bundle.artifacts):
        raise ValueError('Invalid E2-07 validation handoff')
    verify_files(binding['sources'])
    from importlib.metadata import version
    for package, expected in binding['dependencies'].items():
        if version(package) != expected:
            raise ValueError('Changed validation dependency')
    evaluation = verify_receipt(Path(validation['evaluation']['path']))
    settings = validation['summary']['settings']
    if (validation['summary']['objects'] != len(bundle.val_ids)
            or validation['summary']['equivalence']['identical_partition_hashes'] != len(bundle.val_ids)
            or binding['validation_ids_sha256'] != ids_digest(bundle.val_ids)
            or settings != lock['settings']['E2-03']):
        raise ValueError('Invalid E2-07 validation parity or settings')
    trial = Trial(**settings)
    receipt = load_json(PHASE/'cache_receipt.json')
    manifest = PHASE/'test_prediction_manifest.csv'
    inventory = table(manifest)
    if (receipt['status'] != 'PASS' or receipt['lock_sha256'] != file_sha(PHASE/'test_lock.json')
            or receipt['manifest_sha256'] != file_sha(manifest) or [r['object_id'] for r in inventory] != ids
            or any(r['split'] != 'test' for r in inventory)):
        raise ValueError('Invalid frozen test cache')
    output.mkdir(parents=True, exist_ok=False)
    save_json(output/'test_lock.json', dict(status='FROZEN', split='test', objects=len(ids), settings=settings,
              validation_handoff=dict(path=str(handoff),sha256=file_sha(handoff)),
              phase_one_handoff_sha256=file_sha(PHASE/'E2_HELDOUT_HANDOFF.json'),
              cache_manifest_sha256=file_sha(manifest), cache_receipt_sha256=file_sha(PHASE/'cache_receipt.json'),
              source_sha256=file_sha(__file__)))
    start = perf_counter()
    data, peak = [], 0
    args = bundle, ids, receipt, inventory, trial, lock['policy']
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork'), initializer=init_worker, initargs=args) as executor:
        for i, (result, rss) in enumerate(executor.map(one, range(len(ids)), chunksize=4), 1):
            data.append(result)
            peak = max(peak, rss)
            if i % 500 == 0:
                print(f'held-out E2-07: {i}/{len(ids)}', flush=True)
    if [r[0]['object_id'] for r in data] != ids:
        raise ValueError('Incomplete test coverage')
    metrics = report_setting(output/'E2-07', trial, data)
    comparisons = {}
    for name in ('parent', 'E2-03'):
        reference = load_records(PHASE/'evaluation'/name, ids, masks=name != 'parent')
        if name == 'E2-03' and any(a[2]['valid_mask'] != b[2]['valid_mask'] for a,b in zip(data,reference)):
            raise ValueError('Candidate eligibility differs')
        if name == 'E2-03':
            check_run_rows([r[0] for r in data], [r[0] for r in reference])
            check_rows([i for r in data for i in r[1]], [i for r in reference for i in r[1]], INSTANCE_KEYS)
            if any(a[2] != b[2] for a,b in zip(data,reference)):
                raise ValueError('E2-07 held-out masks differ from E2-03')
        _, comparisons[name] = paired(output, data, reference, f'vs_{name}')
    save_json(output/'E2_07_HELDOUT_HANDOFF.json', dict(status='PASS',split='test',objects=len(ids),
              settings=settings,miou=metrics['miou'],type_accuracy=metrics['type_accuracy'],
              comparisons=comparisons, wall_s=perf_counter()-start, max_worker_rss_kib=peak,
              test_lock_sha256=file_sha(output/'test_lock.json'),
              artifacts={str(p.relative_to(output)):file_sha(p) for p in sorted(output.rglob('*')) if p.is_file()}))
    print(f'E2-07 held-out mIoU {metrics["miou"]:.8f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    evaluate(args.handoff, args.output, args.workers)
