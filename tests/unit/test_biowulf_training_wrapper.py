import os
import subprocess
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WRAPPER = PROJECT_ROOT / "scripts/training/residue_v2rpp_sorted_lr5_512_mask_array.sh"


class TestBiowulfTrainingWrapper(unittest.TestCase):
    def _mask_probability_probe(self, probability):
        return subprocess.run(
            ["bash", str(WRAPPER), "__mask_probability_probe__", probability],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def _submission_context_probe(self, hostname, slurm_job_id=None):
        with tempfile.TemporaryDirectory() as tmpdir:
            hostname_path = Path(tmpdir) / "hostname"
            hostname_path.write_text(
                f"#!/usr/bin/env bash\nprintf '%s\\n' {hostname!r}\n",
                encoding="utf-8",
            )
            hostname_path.chmod(0o755)
            environment = os.environ.copy()
            environment["PATH"] = f"{tmpdir}:{environment['PATH']}"
            if slurm_job_id is None:
                environment.pop("SLURM_JOB_ID", None)
            else:
                environment["SLURM_JOB_ID"] = slurm_job_id
            return subprocess.run(
                ["bash", str(WRAPPER), "__submission_context_probe__"],
                cwd=PROJECT_ROOT,
                env=environment,
                check=False,
                capture_output=True,
                text=True,
            )

    def _max_epochs_probe(self, max_epochs):
        return subprocess.run(
            ["bash", str(WRAPPER), "__max_epochs_probe__", max_epochs],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def _training_mode_probe(self, probability):
        return subprocess.run(
            ["bash", str(WRAPPER), "__training_mode_probe__", probability],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_mask_probability_accepts_supported_range(self):
        for probability in ("0", "0.0", "0.1", "0.8", "1", "1.0"):
            with self.subTest(probability=probability):
                result = self._mask_probability_probe(probability)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), probability)

    def test_mask_probability_rejects_invalid_values(self):
        for probability in ("1.1", "-0.1", "nan", ""):
            with self.subTest(probability=probability):
                result = self._mask_probability_probe(probability)
                self.assertEqual(result.returncode, 2)
                self.assertIn("MASK_PROBABILITY", result.stderr)

    def test_max_epochs_accepts_positive_integers(self):
        for max_epochs in ("1", "200", "250"):
            with self.subTest(max_epochs=max_epochs):
                result = self._max_epochs_probe(max_epochs)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), max_epochs)

    def test_max_epochs_rejects_invalid_values(self):
        for max_epochs in ("0", "-1", "200.0", "nan", ""):
            with self.subTest(max_epochs=max_epochs):
                result = self._max_epochs_probe(max_epochs)
                self.assertEqual(result.returncode, 2)
                self.assertIn("MAX_EPOCHS", result.stderr)

    def _state_profile_probe(self, state):
        return subprocess.run(
            ["bash", str(WRAPPER), "__state_profile_probe__", state],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_active_profile_keeps_deposited_active_settings(self):
        result = self._state_profile_probe("active")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["--target", "v2rpp_arr2dp_hmr", "--exclusion", "1000", "--r", "5",
             "--batch_size", "512", "--lr", "5e-4", "--num_residues", "62"],
        )

    def test_basal_profile_uses_deposited_basal_settings(self):
        result = self._state_profile_probe("basal")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["--target", "basal_arr2_hmr", "--exclusion", "400", "--r", "3",
             "--batch_size", "256", "--lr", "4e-4", "--num_residues", "62"],
        )

    def test_basal_comparison_profiles_change_only_model_settings(self):
        expected = {
            "basal_batch512": ["--target", "basal_arr2_hmr", "--exclusion", "400", "--r", "3",
                               "--batch_size", "512", "--lr", "4e-4", "--num_residues", "62"],
            "basal_active_model": ["--target", "basal_arr2_hmr", "--exclusion", "400", "--r", "5",
                                   "--batch_size", "512", "--lr", "5e-4", "--num_residues", "62"],
            "basal_arr3": ["--target", "basal_arr3_hmr", "--exclusion", "400", "--r", "3",
                           "--batch_size", "256", "--lr", "4e-4", "--num_residues", "60"],
        }
        for state, arguments in expected.items():
            with self.subTest(state=state):
                result = self._state_profile_probe(state)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines(), arguments)

    def test_unknown_state_profile_is_rejected(self):
        for state in ("Active", "", "inactive"):
            with self.subTest(state=state):
                result = self._state_profile_probe(state)
                self.assertEqual(result.returncode, 2)
                self.assertIn("RESIDUE_STATE", result.stderr)

    def test_zero_mask_uses_unmasked_training_defaults(self):
        result = self._training_mode_probe("0.0")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_positive_mask_uses_masked_only_training(self):
        result = self._training_mode_probe("0.3")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                "--decoder_input_mode",
                "masked_input",
                "--decoder_mask_prob",
                "0.3",
                "--decoder_mask_granularity",
                "feature",
                "--reconstruction_loss",
                "masked_only",
                "--masked_loss_factor",
                "1.0",
            ],
        )

    def test_submission_requires_slurm_allocation(self):
        result = self._submission_context_probe("cn1234")

        self.assertEqual(result.returncode, 2)
        self.assertIn("allocated Biowulf compute node", result.stderr)

    def test_submission_requires_compute_node_hostname(self):
        result = self._submission_context_probe("biowulf", slurm_job_id="123")

        self.assertEqual(result.returncode, 2)
        self.assertIn("Expected a Biowulf compute node", result.stderr)

    def test_submission_accepts_compute_node_allocation(self):
        result = self._submission_context_probe("cn1234", slurm_job_id="123")

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
