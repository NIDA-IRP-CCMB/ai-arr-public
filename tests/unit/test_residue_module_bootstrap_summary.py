import json
import tempfile
import unittest
from pathlib import Path

from ai_arr.residue_modules.bootstrap_summary import (
    PROTOCOL,
    candidate,
    consensus_boundaries,
    read_bootstrap_summary,
)


def _candidate(n_modules, consensus):
    return {"n_modules": n_modules,
            "boundary_support": [{"after_residue": 360 + i, "support": 0.5, "in_consensus": i in consensus}
                                 for i in range(5)]}


MODE = {"selected_n_modules": 6, "candidates": [_candidate(5, {1}), _candidate(6, {1, 3})]}


class TestBootstrapSummary(unittest.TestCase):
    def test_read_checks_protocol_and_member_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "x_ensemble_module_bootstrap.json"
            with self.assertRaises(FileNotFoundError):
                read_bootstrap_summary(path, expected_members=66)
            path.write_text(json.dumps({**PROTOCOL, "member_count": 66, "modes": {}}))
            self.assertEqual(read_bootstrap_summary(path, expected_members=66)["member_count"], 66)
            with self.assertRaisesRegex(ValueError, "66 members, expected 1"):
                read_bootstrap_summary(path, expected_members=1)
            path.write_text(json.dumps({**PROTOCOL, "attention_cap": 0.1, "member_count": 66}))
            with self.assertRaisesRegex(ValueError, "attention_cap is 0.1"):
                read_bootstrap_summary(path, expected_members=66)

    def test_candidate_and_consensus_boundaries(self):
        self.assertEqual(consensus_boundaries(candidate(MODE)), [361, 363])
        self.assertEqual(consensus_boundaries(candidate(MODE, 5)), [361])
        with self.assertRaisesRegex(ValueError, "7 modules: expected one candidate, found 0"):
            candidate(MODE, 7)


if __name__ == "__main__":
    unittest.main()
