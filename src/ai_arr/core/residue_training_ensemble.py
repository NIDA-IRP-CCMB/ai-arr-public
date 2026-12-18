import itertools
import random
from dataclasses import dataclass
from typing import Iterable


DEFAULT_RESIDUE_REPLICAS = tuple(range(35, 47))
DEFAULT_TRAIN_FRACTION = 0.8


@dataclass(frozen=True)
class ResidueEnsembleMember:
    index: int
    model_seed: int
    train_replicas: tuple[int, ...]
    validation_replicas: tuple[int, ...]


def build_residue_ensemble_members(
        num_models: int,
        *,
        all_replicas: Iterable[int] = DEFAULT_RESIDUE_REPLICAS,
        train_fraction: float = DEFAULT_TRAIN_FRACTION,
        split_seed: int,
        model_seed_base: int,
) -> tuple[ResidueEnsembleMember, ...]:
    """Build the stable index-to-split-and-seed mapping for an ensemble."""
    replicas = tuple(int(replica) for replica in all_replicas)
    if num_models <= 0:
        raise ValueError("num_models must be positive")
    if len(replicas) < 2 or len(set(replicas)) != len(replicas):
        raise ValueError("all_replicas must contain at least two unique replicas")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")

    n_train = max(1, int(round(len(replicas) * train_fraction)))
    n_validation = len(replicas) - n_train
    if n_validation <= 0:
        raise ValueError("train_fraction must leave at least one validation replica")

    validation_sets = list(itertools.combinations(replicas, n_validation))
    if num_models > len(validation_sets):
        raise ValueError(
            f"Requested {num_models} models, but only {len(validation_sets)} "
            f"unique (train, validation) splits exist for {len(replicas)} replicas "
            f"with n_train={n_train}."
        )

    rng = random.Random(split_seed)
    rng.shuffle(validation_sets)
    members = []
    for index, validation_replicas in enumerate(validation_sets[:num_models]):
        validation_set = set(validation_replicas)
        members.append(
            ResidueEnsembleMember(
                index=index,
                model_seed=model_seed_base + index,
                train_replicas=tuple(
                    replica for replica in replicas if replica not in validation_set
                ),
                validation_replicas=validation_replicas,
            )
        )
    return tuple(members)


def select_residue_ensemble_members(
        members: tuple[ResidueEnsembleMember, ...],
        model_index: int | None,
) -> tuple[ResidueEnsembleMember, ...]:
    if model_index is None:
        return members
    if model_index < 0 or model_index >= len(members):
        raise ValueError(
            f"model_index must be between 0 and {len(members) - 1}, got {model_index}"
        )
    return (members[model_index],)
