"""Load the complete normalized Cα-distance cohort from the preprocessing cache."""
from __future__ import annotations

import json

import numpy as np

from ai_arr import config
from ai_arr.core.residue_token_cache import file_sha256, source_file_manifest
from ai_arr.core.trajectory_dataset import ResidueTokenDataset, token_start_index
from .raw_inputs import expected_rows, preflight, require_local

class _CacheRequest(ResidueTokenDataset):
    """Only the owner's immutable cache request fields; never load a trajectory."""

    def __init__(self, spec, model, replica, cache_dir):
        self.load_v = model['input_dim'] == config.total_residues_bv
        self.exclusion = spec.burnin
        self.requested_num_residues_subset = model['num_tokens']
        self.subset_for_tokens = config.num_residues < model['input_dim']
        self.cache_dir = cache_dir
        self.dcd_path = str(spec.traj_dir / f'{spec.target}_rep{replica}_wrapped.dcd')


def load_inputs(spec, cache_dir, model_path, *, reference=None):
    """Validate the manuscript cohort and every cached feature shard."""
    issues = preflight(spec, check_dependencies=False)
    if issues:
        raise ValueError('\n'.join(issues))
    rows = expected_rows(spec)
    if reference is not None:
        with np.load(require_local(reference), allow_pickle=False) as retained:
            if not np.array_equal(rows, retained["rows"]):
                raise ValueError("Ordered distance cohort differs from the retained manuscript cohort")
    model = json.loads(require_local(model_path).read_text())
    if (model['train_replicas'] != list(spec.replicas) or model['num_tokens'] != 62
            or model['input_dim'] != (418 if spec.state == 'basal' else 447)):
        raise ValueError(f'{model_path}: unexpected final-model input layout or cohort')
    shards, provenance = [], []
    layout = None
    for rep in spec.replicas:
        request = _CacheRequest(spec, model, rep, cache_dir)
        cache = request._processed_cache(spec.target, rep)
        configuration = request._cache_configuration()
        sources = source_file_manifest((spec.topology, request.dcd_path))
        shard = cache.load(configuration=configuration, source_files=sources)
        if shard is None:
            raise ValueError(f'{spec.state} replica {rep}: compatible TAE cache required at '
                             f'{cache.replica_dir}; no trajectory preprocessing was attempted')
        expected_shape = (spec.frames_per_replica - spec.burnin, model['num_tokens'], model['input_dim'])
        if shard.normalized_contacts.shape != expected_shape:
            raise ValueError(f'{spec.state} replica {rep}: cached features must have shape {expected_shape}')
        start = token_start_index(shard.chains, model['num_tokens'])
        if (not np.all(shard.chains[start:start + 62] == 'B')
                or not np.array_equal(shard.resids[start:start + 62], np.arange(357, 419))
                or np.count_nonzero(shard.chains == 'V') != (0 if spec.state == 'basal' else 29)):
            raise ValueError(f'{spec.state} replica {rep}: unexpected tail rows or chain V layout')
        this_layout = (shard.chains, shard.resids)
        if layout is not None and any(not np.array_equal(a, b) for a, b in zip(layout, this_layout)):
            raise ValueError(f'{spec.state} replica {rep}: residue column order differs between replicas')
        layout = this_layout
        shards.append(shard)
        provenance.append(dict(replica=rep, cache_directory=str(cache.replica_dir),
                               fingerprint=shard.cache_fingerprint, created_at=shard.created_at,
                               configuration=configuration, source_files=sources,
                               shape=list(expected_shape)))
        print(f'Validated {spec.state} replica {rep}: {expected_shape}', flush=True)
    source = dict(model_config=str(model_path), model_config_sha256=file_sha256(model_path))
    if reference is not None:
        source.update(cohort_reference=str(reference), cohort_reference_sha256=file_sha256(reference))
    source["cache_shards"] = provenance
    return rows, shards, source


def flatten_inputs(shards, *, dtype=np.float32, order='C'):
    """Copy exact cached values in replica/token/column order without an extra full copy."""
    if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)) or order not in ('C', 'F'):
        raise ValueError('Flattened input requires float32/float64 and C/F storage order')
    if not shards:
        raise ValueError('At least one cache shard is required')
    shape = shards[0].normalized_contacts.shape[1:]
    if len(shape) != 2:
        raise ValueError('Cached features must have frame, token, and residue axes')
    frames = sum(len(shard.normalized_contacts) for shard in shards)
    matrix = np.empty((frames, int(np.prod(shape))), dtype=dtype, order=order)
    offset = 0
    for shard in shards:
        values = shard.normalized_contacts
        if values.dtype != np.float32 or values.shape[1:] != shape:
            raise ValueError('Cache feature dtype or residue layout differs between replicas')
        for first in range(0, len(values), 256):
            block = values[first:first + 256].reshape(-1, matrix.shape[1])
            if not np.isfinite(block).all():
                raise ValueError('Cached features contain nonfinite values')
            matrix[offset + first:offset + first + len(block)] = block
        offset += len(values)
    return matrix
