import itertools
import unittest

from ai_arr.core.residue_training_ensemble import (
    DEFAULT_RESIDUE_REPLICAS,
    build_residue_ensemble_members,
    select_residue_ensemble_members,
)


class TestResidueTrainingEnsemble(unittest.TestCase):
    def test_full_ensemble_covers_every_validation_pair_once(self):
        members = build_residue_ensemble_members(
            66,
            split_seed=42,
            model_seed_base=42,
        )

        self.assertEqual([member.index for member in members], list(range(66)))
        self.assertEqual([member.model_seed for member in members], list(range(42, 108)))
        self.assertEqual(
            set(member.validation_replicas for member in members),
            set(itertools.combinations(DEFAULT_RESIDUE_REPLICAS, 2)),
        )
        for member in members:
            self.assertEqual(len(member.train_replicas), 10)
            self.assertEqual(len(member.validation_replicas), 2)
            self.assertFalse(set(member.train_replicas) & set(member.validation_replicas))
            self.assertEqual(
                set(member.train_replicas) | set(member.validation_replicas),
                set(DEFAULT_RESIDUE_REPLICAS),
            )

    def test_mapping_is_deterministic_and_index_selection_is_stable(self):
        first = build_residue_ensemble_members(
            66,
            split_seed=42,
            model_seed_base=1000,
        )
        repeated = build_residue_ensemble_members(
            66,
            split_seed=42,
            model_seed_base=1000,
        )

        self.assertEqual(first, repeated)
        self.assertEqual(select_residue_ensemble_members(first, 17), (first[17],))
        self.assertIs(select_residue_ensemble_members(first, None), first)

    def test_default_mapping_preserves_the_existing_shuffled_split_order(self):
        members = build_residue_ensemble_members(
            66,
            split_seed=42,
            model_seed_base=42,
        )

        expected = {
            0: ((43, 46), 42),
            1: ((40, 44), 43),
            17: ((40, 41), 59),
            32: ((37, 38), 74),
            65: ((36, 40), 107),
        }
        for index, (validation_replicas, model_seed) in expected.items():
            with self.subTest(index=index):
                self.assertEqual(members[index].validation_replicas, validation_replicas)
                self.assertEqual(members[index].model_seed, model_seed)

    def test_invalid_ensemble_requests_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "num_models"):
            build_residue_ensemble_members(0, split_seed=42, model_seed_base=42)
        with self.assertRaisesRegex(ValueError, "only 66"):
            build_residue_ensemble_members(67, split_seed=42, model_seed_base=42)

        members = build_residue_ensemble_members(2, split_seed=42, model_seed_base=42)
        for invalid_index in (-1, 2):
            with self.subTest(model_index=invalid_index):
                with self.assertRaisesRegex(ValueError, "model_index"):
                    select_residue_ensemble_members(members, invalid_index)


if __name__ == "__main__":
    unittest.main()
