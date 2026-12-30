"""One float64 CUDA randomized PCA and the fixed 17-prefix distance sweep."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import subprocess
from time import perf_counter

import numpy as np

from ai_arr.core.residue_token_cache import file_sha256
from ai_arr import config
from .distance_inputs import flatten_inputs, load_inputs
from .matched_readouts import summarize
from .pca_inputs import APPROVED_PCS, write_contacts
from .raw_inputs import system_input


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def cached_ca_inputs(shards, path):
    """Map cached full B/V layouts to the established ordered B7–418 owner."""
    frames = sum(len(shard.coordinates) for shard in shards)
    output = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(frames, 412, 3))
    offset = 0
    for shard in shards:
        selected = np.flatnonzero((shard.chains == 'B') & (shard.resids >= 7) & (shard.resids <= 418))
        if (len(selected) != 412 or not np.array_equal(shard.resids[selected], np.arange(7, 419))
                or shard.coordinates.dtype != np.float32):
            raise ValueError('Cached coordinates do not contain ordered float32 chain B residues 7–418')
        for first in range(0, len(shard.coordinates), 256):
            block = shard.coordinates[first:first + 256][:, selected]
            if not np.isfinite(block).all():
                raise ValueError('Cached C-alpha coordinates contain nonfinite values')
            output[offset + first:offset + first + len(block)] = block
        offset += len(shard.coordinates)
    output.flush()
    del output


def _fit_prefix(task):
    from .matched_fits import fit_one
    state, pc, work, fits, tae_run, cohort_reference = task
    return fit_one(state, pc, work, fits, tae_run, cohort_reference=cohort_reference)


def _readout(task):
    state, pc, work, fits, structural, frames_reference = task
    started = perf_counter()
    output = Path(fits) / f'clusters_p{pc}.tsv'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    table = summarize(state, pc, work, Path(fits) / f'selected_p{pc}.npz', structure=structural,
                      frames=frames_reference)
    with output.open('x') as handle:
        table.to_csv(handle, sep='\t', index=False, float_format='%.17g')
    return dict(pc=pc, seconds=perf_counter() - started,
                clusters=len(table), analyzed_clusters=int(table.analyzed.sum()),
                artifact_sha256=file_sha256(output))


def _pool(function, tasks, workers):
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(function, task): task[1] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'{function.__name__} completed PC={futures[future]}: ' + json.dumps(result), flush=True)
    return results


def structural_pc(records):
    if len(records) != len(APPROVED_PCS) or {record['pc'] for record in records} != set(APPROVED_PCS):
        raise ValueError('Structural selection requires every requested PC count exactly once')
    if any(record.get('dbcv') is None or not np.isfinite(record['dbcv']) for record in records):
        raise ValueError('Structural selection requires finite recorded DBCV for the complete grid')
    return min(records, key=lambda record: (-record['dbcv'], record['pc']))['pc']


def run_state(state, output, *, tae_run, model_config, cache_dir, workers=4,
              require_clean=False, cohort_reference=None, frames_reference=None):
    """Publish PCA first, then independent prefix fits and exact structural readouts."""
    if not isinstance(workers, int) or not 1 <= workers <= 4:
        raise ValueError('Use one to four single-threaded CPU workers per state allocation')
    spec = system_input(state, tae_run)
    output = Path(output).absolute()
    state_root = output / 'states' / state
    state_root.mkdir(parents=True, exist_ok=False)
    work, fits, models = output / 'work' / state, output / 'fits' / state, output / 'pca' / state
    for directory in (work, fits, models):
        directory.mkdir(parents=True, exist_ok=False)
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if require_clean and subprocess.run(["git", "diff", "HEAD", "--quiet", "--"]).returncode:
        raise RuntimeError("Refusing scientific execution from a dirty tracked checkout")
    from .randomized_gpu_pca import fit_randomized_gpu_pca, validate_randomized_gpu_pca_backend
    started = perf_counter()
    backend_validation = validate_randomized_gpu_pca_backend()
    print('All three randomized CUDA reference checks passed; loading production cache', flush=True)
    before = perf_counter()
    rows, shards, provenance = load_inputs(spec, cache_dir, model_config, reference=cohort_reference)
    cached_ca_inputs(shards, work / f'{spec.target}_ca.npy')
    if state == "active" and frames_reference is None:
        coordinates = np.load(work / f"{spec.target}_ca.npy", mmap_mode="r", allow_pickle=False)
        write_contacts(spec, work / "frames.npz", coordinates, rows)
        del coordinates
    matrix = flatten_inputs(shards, dtype=np.float64, order='F')
    chains, resids = shards[0].chains.copy(), shards[0].resids.copy()
    del shards
    input_seconds = perf_counter() - before
    before = perf_counter()
    scores, arrays, pca = fit_randomized_gpu_pca(matrix, n_components=30, seed=42)
    del matrix
    pca_seconds = perf_counter() - before
    manifest = dict(schema_version=1, variance_contract='truncated-total-input-variance',
                    state=state, source_commit=source, pca=pca, provenance=provenance,
                    backend_validation=backend_validation, pca_fits=1, pcs=list(APPROVED_PCS),
                    input_preparation_seconds=input_seconds, pca_total_seconds=pca_seconds,
                    analysis_source_sha256={name: file_sha256(Path(__file__).with_name(name)) for name in
                        ('distance_sweep.py', 'randomized_gpu_pca.py', 'matched_fits.py', 'matched_readouts.py')})
    np.savez_compressed(models / 'pca30.npz', rows=rows, scores=scores, chains=chains, resids=resids, **arrays)
    manifest['artifact_sha256'] = {'pca30.npz': file_sha256(models / 'pca30.npz')}
    write_json(models / 'pca.json', manifest)
    for suffix, values in (('rows', rows), ('pc', scores), ('var', arrays['explained_variance_ratio'])):
        np.save(work / f'{spec.target}_{suffix}.npy', values, allow_pickle=False)
    write_json(work / f'{spec.target}_pca.json', manifest)
    del scores, arrays
    print(f'{state}: single production GPU PCA saved; starting {len(APPROVED_PCS)} fixed prefix fits', flush=True)
    before = perf_counter()
    records = _pool(_fit_prefix, [(state, pc, work, fits, tae_run, cohort_reference) for pc in APPROVED_PCS], workers)
    fits_seconds = perf_counter() - before
    chosen = structural_pc(records) if state == 'active' else None
    if chosen is not None:
        write_json(output / 'structural-selection.json', dict(state=state, pc=chosen,
            rule='highest active DBCV across the complete requested grid; smallest PC count breaks exact ties',
            source_commit=source, pcs=list(APPROVED_PCS)))
    before = perf_counter()
    readouts = _pool(_readout, [(state, pc, work, fits, pc == chosen, frames_reference) for pc in APPROVED_PCS], workers)
    readout_seconds = perf_counter() - before
    completion = dict(schema_version=1, state=state, source_commit=source, workers=workers,
        pca_fits=1, pcs=list(APPROVED_PCS), structural_pc=chosen, frames=len(rows),
        stage_seconds=dict(input_preparation=input_seconds, pca=pca_seconds, fits=fits_seconds,
                           structural_readouts=readout_seconds),
        elapsed_seconds=perf_counter() - started, process_cpu_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime,
        fit_records=sorted(records, key=lambda record: record['pc']), readouts=sorted(readouts, key=lambda row: row['pc']),
        artifact_sha256={path.name: file_sha256(path) for path in sorted(fits.iterdir())})
    write_json(state_root / 'completion.json', completion)
    print(f'{state}: all distance PCA numerical products complete', flush=True)
    return completion


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', choices=('basal', 'active'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument("--tae-run", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=config.residue_cache_dir)
    args = parser.parse_args(argv)
    return run_state(args.state, args.output, tae_run=args.tae_run, model_config=args.model_config,
                     cache_dir=args.cache_dir, workers=args.workers)


if __name__ == "__main__":
    main()
