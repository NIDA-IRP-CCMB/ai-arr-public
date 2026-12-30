import os
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WRAPPER = PROJECT_ROOT / "scripts/residue_token/frame_embedding_clustering_biowulf.sh"


class TestBiowulfClusteringWrapper(unittest.TestCase):
    @staticmethod
    def _environment(**overrides):
        environment = os.environ.copy()
        for name in (
            "CLUSTER_ARRAY_CPUS",
            "CLUSTER_ARRAY_MEM",
            "CLUSTER_ARRAY_WORKERS",
            "CLUSTER_EXTEND_GRID",
            "CLUSTER_NO_EXCHANGE_HISTORY",
            "CLUSTER_OVERWRITE_FRAME_EMBEDDINGS",
            "CLUSTER_POLICY",
            "CLUSTER_RECOVER_MISSING_CANDIDATE",
            "CLUSTER_RESCAN",
            "CLUSTER_MAX_RUNNING",
            "CLUSTER_STABILITY",
            "CLUSTER_STABILITY_FINAL_CPUS",
            "CLUSTER_STABILITY_FINAL_MEM",
            "CLUSTER_STABILITY_FINAL_TIME",
            "CLUSTER_STABILITY_FINAL_WORKERS",
            "CLUSTER_STABILITY_SHARD_CPUS",
            "CLUSTER_STABILITY_SHARD_MEM",
            "CLUSTER_STABILITY_SHARD_TIME",
            "CLUSTER_STABILITY_SHARD_WORKERS",
        ):
            environment.pop(name, None)
        environment.update(overrides)
        return environment

    def _resource_plan(self, combinations, **overrides):
        return subprocess.run(
            ["bash", str(WRAPPER), "__resource_plan__", str(combinations)],
            cwd=PROJECT_ROOT,
            env=self._environment(**overrides),
            check=False,
            capture_output=True,
            text=True,
        )

    def _stability_resource_plan(self, shard_configurations=3, **overrides):
        return subprocess.run(
            [
                "bash",
                str(WRAPPER),
                "__stability_resource_plan__",
                str(shard_configurations),
            ],
            cwd=PROJECT_ROOT,
            env=self._environment(**overrides),
            check=False,
            capture_output=True,
            text=True,
        )

    def _stability_submission_probe(self, plan, **overrides):
        """Run the stability submission with a recording fake ``sbatch``."""
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = Path(tmpdir)
            calls_path = bin_dir / "sbatch_calls"
            sbatch_path = bin_dir / "sbatch"
            sbatch_path.write_text(
                "#!/usr/bin/env bash\n"
                f"printf '%s\\n' \"$*\" >> {str(calls_path)!r}\n"
                f"n=$(wc -l < {str(calls_path)!r})\n"
                "echo $((1000 + n))\n",
                encoding="utf-8",
            )
            sbatch_path.chmod(0o755)
            result = subprocess.run(
                ["bash", str(WRAPPER), "__stability_submission_probe__", plan, "/probe/run"],
                cwd=PROJECT_ROOT,
                env=self._environment(
                    PATH=f"{bin_dir}:{os.environ['PATH']}",
                    **overrides,
                ),
                check=False,
                capture_output=True,
                text=True,
            )
            calls = (
                calls_path.read_text(encoding="utf-8").splitlines()
                if calls_path.exists()
                else []
            )
        return result, calls

    def _submission_context_probe(self, hostname, slurm_job_id=None):
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = Path(tmpdir)
            hostname_path = bin_dir / "hostname"
            hostname_path.write_text(
                f"#!/usr/bin/env bash\nprintf '%s\\n' {hostname!r}\n",
                encoding="utf-8",
            )
            hostname_path.chmod(0o755)
            environment = self._environment(
                PATH=f"{bin_dir}:{os.environ['PATH']}",
            )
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

    def _submission(self, **overrides):
        """Run a top-level submission on a fake compute node with a fake sbatch."""
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = Path(tmpdir)
            conda_sh = bin_dir / "conda.sh"
            conda_sh.write_text(
                'conda() { [[ $* == "activate aiarrenv" ]]; }\n',
                encoding="utf-8",
            )
            for name, body in (
                    ("hostname", "printf 'cn1234\\n'"),
                    ("sbatch", "echo unexpected-sbatch >&2; exit 1"),
            ):
                path = bin_dir / name
                path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
                path.chmod(0o755)
            return subprocess.run(
                [
                    "bash", str(WRAPPER),
                    "protein_tae_20250101_000000", "probe_target", "0", "37", "46", "1000",
                ],
                cwd=PROJECT_ROOT,
                env=self._environment(
                    PATH=f"{bin_dir}:{os.environ['PATH']}",
                    SLURM_JOB_ID="123",
                    AIARR_CONDA_SH=str(conda_sh),
                    **overrides,
                ),
                check=False,
                capture_output=True,
                text=True,
            )

    def _conda_python_probe(self, conda_prefix=None):
        environment = self._environment()
        if conda_prefix is None:
            environment.pop("CONDA_PREFIX", None)
        else:
            environment["CONDA_PREFIX"] = str(conda_prefix)
        return subprocess.run(
            ["bash", str(WRAPPER), "__conda_python_probe__"],
            cwd=PROJECT_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )

    def _target_forwarding_execution(self, stage=None, *, stability=False, **overrides):
        """Require an explicit basal target in every real wrapper invocation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "student checkout"
            wrapper = root / "scripts/residue_token" / WRAPPER.name
            wrapper.parent.mkdir(parents=True)
            shutil.copy2(WRAPPER, wrapper)
            helper = root / "scripts/lib/biowulf_env.sh"
            helper.parent.mkdir()
            shutil.copy2(PROJECT_ROOT / "scripts/lib/biowulf_env.sh", helper)
            bin_dir = root / "fake bin"
            bin_dir.mkdir()
            calls = root / "python-calls.jsonl"
            prefix = "protein_tae_20250101_000000"
            target = "basal_arr3_hmr"
            run_dir = root / "analysis/temp_models/basal_arr3_hmr" / prefix
            fake_script = '''import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--target", required=True)
parser.add_argument("--model_prefix", required=True)
parser.add_argument("--clustering-array-stage", default="embedding")
parser.add_argument("--no-exchange-history", action="store_true")
args, remaining = parser.parse_known_args()
assert args.target == "basal_arr3_hmr", args.target
with open(os.environ["CALLS_FILE"], "a") as out:
    out.write(json.dumps({"target": args.target, "stage": args.clustering_array_stage,
                          "no_history": args.no_exchange_history}) + "\\n")
if args.clustering_array_stage == "plan":
    print("1\\t" + os.environ["RUN_DIRECTORY"] + "\\t1")
elif args.clustering_array_stage == "boundary-plan":
    print("needed")
elif args.clustering_array_stage == "stability-prepare":
    print("complete")
elif args.clustering_array_stage == "expand":
    print("complete\\t0\\t0\\t0\\t")
'''
            for name in ("cluster_frame_embedding.py", "generate_frame_embedding.py"):
                (wrapper.parent / name).write_text(fake_script, encoding="utf-8")
            commands = {
                "hostname": "#!/usr/bin/env bash\necho cn1234\n",
                "sbatch": "#!/usr/bin/env bash\necho 456\n",
                "sstat": "#!/usr/bin/env bash\necho '123.batch|00:00:01|1K|1K|1K|'\n",
                "date": "#!/usr/bin/env bash\necho '2026-01-01T00:00:00+0000'\n",
                # The wrapper is Linux-targeted; provide that platform's
                # lexical realpath and bounded monitor sleeps in the fixture.
                "realpath": f"#!{sys.executable}\nimport os,sys\nprint(os.path.realpath(sys.argv[-1]))\n",
                "sleep": "#!/usr/bin/env bash\n/bin/sleep 0.01\n",
            }
            for name, body in commands.items():
                command = bin_dir / name
                command.write_text(body, encoding="utf-8")
                command.chmod(0o755)
            conda_prefix = root / "active environment"
            python = conda_prefix / "bin/python"
            python.parent.mkdir(parents=True)
            python.write_text(
                "#!/usr/bin/env bash\nexec " + shlex.quote(sys.executable) + ' "$@"\n',
                encoding="utf-8",
            )
            python.chmod(0o755)
            conda_sh = root / "conda.sh"
            conda_sh.write_text(
                'conda() { [[ $* == "activate aiarrenv" ]] || return 9; '
                'export CONDA_PREFIX="$FIXTURE_ROOT/active environment"; }\n',
                encoding="utf-8",
            )
            if stage is None:
                arguments = [wrapper, prefix, target, "35", "37", "46", "400"]
            else:
                arguments = [wrapper, "__worker__", stage, root, prefix, target,
                             "35", "37", "46", "400", "1", "0", "0", "0", "0"]
            result = subprocess.run(
                ["bash", *map(str, arguments)], cwd=root.parent,
                env=self._environment(
                    PATH=f"{bin_dir}:{os.environ['PATH']}",
                    AIARR_CONDA_SH=str(conda_sh), FIXTURE_ROOT=str(root),
                    CALLS_FILE=str(calls), RUN_DIRECTORY=str(run_dir),
                    SLURM_JOB_ID="123", SLURM_CPUS_PER_TASK="1",
                    SLURM_ARRAY_JOB_ID="123", SLURM_ARRAY_TASK_ID="0",
                    CLUSTER_STABILITY="1" if stability else "0",
                    **overrides,
                ),
                check=False, capture_output=True, text=True, timeout=15,
            )
            records = [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
        return result, records

    def test_every_clustering_stage_forwards_the_requested_condition(self):
        for stage, stability, expected in (
            (None, False, {"plan", "boundary-plan"}),
            (None, True, {"plan", "stability-prepare", "archive"}),
            ("prepare", False, {"plan", "embedding", "prepare"}),
            ("scan", False, {"plan", "scan"}),
            ("expand", False, {"plan", "expand", "archive"}),
            ("finalize", False, {"plan", "finalize", "archive"}),
            ("stability-shard", False, {"plan", "stability-shard"}),
            ("stability-finalize", False, {"plan", "stability-finalize", "archive"}),
        ):
            with self.subTest(stage=stage, stability=stability):
                result, records = self._target_forwarding_execution(stage, stability=stability)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual({record["stage"] for record in records}, expected)
                self.assertEqual({record["target"] for record in records}, {"basal_arr3_hmr"})
                self.assertFalse(any(record["no_history"] for record in records))

    def test_no_history_option_reaches_both_assignment_exports_and_resume_checks(self):
        for stage, stability, expected in (
            (None, False, "boundary-plan"), (None, True, "stability-prepare"),
            ("prepare", False, "prepare"), ("finalize", False, "finalize"),
            ("stability-finalize", False, "stability-finalize"),
        ):
            with self.subTest(stage=expected):
                result, records = self._target_forwarding_execution(
                    stage, stability=stability, CLUSTER_NO_EXCHANGE_HISTORY="1",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual([r["stage"] for r in records if r["no_history"]], [expected])

        result = self._submission(CLUSTER_NO_EXCHANGE_HISTORY="yes")
        self.assertEqual(result.returncode, 2)
        self.assertIn("CLUSTER_NO_EXCHANGE_HISTORY must be 0 or 1", result.stderr)
        self.assertNotIn("unexpected-sbatch", result.stderr)

    def test_resource_plan_scales_workers_cpus_and_memory(self):
        self.assertEqual(self._resource_plan(2).stdout.strip(), "2\t2\t8G")
        self.assertEqual(self._resource_plan(8).stdout.strip(), "8\t8\t24G")
        self.assertEqual(self._resource_plan(24).stdout.strip(), "16\t16\t48G")

    def test_resource_plan_preserves_explicit_overrides(self):
        result = self._resource_plan(
            8,
            CLUSTER_ARRAY_WORKERS="4",
            CLUSTER_ARRAY_CPUS="6",
            CLUSTER_ARRAY_MEM="40G",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "4\t6\t40G")

    def test_resource_plan_enforces_worker_limit(self):
        result = self._resource_plan(24, CLUSTER_ARRAY_WORKERS="17")

        self.assertEqual(result.returncode, 2)
        self.assertIn("safety limit of 16", result.stderr)

    def test_stability_resource_plan_sizes_shard_tasks_like_scan_tasks(self):
        result = self._stability_resource_plan(3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "3\t3\t9G\t16\t16\t32G\t08:00:00")

        result = self._stability_resource_plan(1)
        self.assertEqual(result.stdout.strip(), "1\t1\t8G\t16\t16\t32G\t08:00:00")

        result = self._stability_resource_plan(
            3,
            CLUSTER_STABILITY_SHARD_WORKERS="2",
            CLUSTER_STABILITY_SHARD_CPUS="4",
            CLUSTER_STABILITY_SHARD_MEM="12G",
            CLUSTER_STABILITY_FINAL_CPUS="16",
            CLUSTER_STABILITY_FINAL_WORKERS="12",
            CLUSTER_STABILITY_FINAL_MEM="48G",
            CLUSTER_STABILITY_FINAL_TIME="1-00:00:00",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(),
            "2\t4\t12G\t12\t16\t48G\t1-00:00:00",
        )

    def test_stability_resource_plan_enforces_limits(self):
        result = self._stability_resource_plan(3, CLUSTER_STABILITY_SHARD_WORKERS="4")
        self.assertEqual(result.returncode, 2)
        self.assertIn(
            "CLUSTER_STABILITY_SHARD_WORKERS exceeds the HDBSCAN configurations "
            "per stability shard",
            result.stderr,
        )

        result = self._stability_resource_plan(
            3,
            CLUSTER_STABILITY_SHARD_WORKERS="3",
            CLUSTER_STABILITY_SHARD_CPUS="2",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("exceeds CLUSTER_STABILITY_SHARD_CPUS", result.stderr)

        result = self._stability_resource_plan(3, CLUSTER_STABILITY_FINAL_CPUS="17")
        self.assertEqual(result.returncode, 2)
        self.assertIn("safety limit of 16", result.stderr)

        result = self._stability_resource_plan(
            3,
            CLUSTER_STABILITY_FINAL_CPUS="8",
            CLUSTER_STABILITY_FINAL_WORKERS="9",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("exceeds CLUSTER_STABILITY_FINAL_CPUS", result.stderr)

    def test_stability_submission_arrays_pending_shards_before_selection(self):
        result, calls = self._stability_submission_probe(
            "50\t3\t0,1,2,49",
            CLUSTER_MAX_RUNNING="20",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 2)
        array_call, final_call = calls
        self.assertIn("--array=0,1,2,49%20", array_call)
        self.assertIn("--cpus-per-task=3 ", array_call)
        self.assertIn("--mem=9G --time=04:00:00", array_call)
        self.assertIn("--constraint=e9454", array_call)
        self.assertIn("--output=/probe/run/slurm/stability_shard_%A_%a.out", array_call)
        self.assertIn(
            "__worker__ stability-shard /probe/project protein_tae_20250101_000000 "
            "probe_target 35 37 46 1000 3 0 0 0 0",
            array_call,
        )
        self.assertIn("--dependency=afterok:1001 --kill-on-invalid-dep=yes", final_call)
        self.assertIn("--cpus-per-task=16 ", final_call)
        self.assertIn("--mem=32G --time=08:00:00", final_call)
        self.assertIn(
            "__worker__ stability-finalize /probe/project protein_tae_20250101_000000 "
            "probe_target 35 37 46 1000 16 0 0 0 0",
            final_call,
        )
        self.assertIn("Stability shard array: 1001", result.stdout)
        self.assertIn("3 CPUs, 3 HDBSCAN workers", result.stdout)
        self.assertIn("Dependent robust selection/KMeans job: 1002", result.stdout)
        self.assertIn("archives the robust-selection stage", result.stdout)

    def test_stability_submission_sizes_thin_shards_from_the_plan(self):
        result, calls = self._stability_submission_probe("40\t2\t5,6")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--cpus-per-task=2 ", calls[0])
        self.assertIn("--mem=8G ", calls[0])
        self.assertIn("probe_target 35 37 46 1000 2 0 0 0 0", calls[0])

    def test_stability_submission_finalizes_directly_when_shards_are_complete(self):
        result, calls = self._stability_submission_probe("30\t3\t")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("--array", calls[0])
        self.assertNotIn("--dependency", calls[0])
        self.assertIn("stability-finalize", calls[0])
        self.assertIn("All 30 stability shards are complete.", result.stdout)

    def test_stability_submission_queues_nothing_for_complete_selection(self):
        result, calls = self._stability_submission_probe("complete")

        self.assertEqual(result.returncode, 0, result.stderr)
        # Completed selection is archived on the interactive node, not queued.
        self.assertEqual(calls, [])
        self.assertIn("already complete", result.stdout)

    def test_archiving_runs_on_the_current_node_after_each_final_stage(self):
        text = WRAPPER.read_text(encoding="utf-8")
        self.assertNotIn("__worker__ archive", text)
        self.assertNotIn("cluster_archive_", text)
        for stage in ("finalize", "stability-finalize"):
            block = text.split(f'elif [[ $stage == "{stage}" ]]; then', 1)[1].split("elif", 1)[0]
            self.assertIn(f"--clustering-array-stage {stage}", block)
            self.assertIn("archive_completed_stages", block)

    def test_search_without_eligible_configuration_archives_without_jobs(self):
        text = WRAPPER.read_text(encoding="utf-8")
        worker = text.split(
            'elif [[ $expansion_kind == "no_eligible" ]]; then', 1
        )[1].split("elif", 1)[0]
        self.assertIn("archive_completed_stages", worker)
        self.assertNotIn("sbatch", worker)
        top_level = text.split(
            'if [[ $boundary_state == "no_eligible" ]]; then', 1
        )[1].split("\nfi\n", 1)[0]
        self.assertIn("archive_completed_stages", top_level)
        self.assertIn("exit 0", top_level)
        self.assertIn("no candidate to recover", top_level)
        self.assertNotIn("sbatch", top_level)

    def test_stability_submission_rejects_malformed_plans(self):
        for plan in ("0\t3\t", "50\t3\t0,,1", "50\t0\t1", "not a plan"):
            with self.subTest(plan=plan):
                result, calls = self._stability_submission_probe(plan)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(calls, [])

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

    def test_grid_extension_excludes_other_scan_modes(self):
        for overrides, message in (
                ({"CLUSTER_EXTEND_GRID": "yes"}, "CLUSTER_EXTEND_GRID must be 0 or 1"),
                ({"CLUSTER_EXTEND_GRID": "1", "CLUSTER_RESCAN": "1"}, "cannot be combined"),
                (
                    {"CLUSTER_EXTEND_GRID": "1", "CLUSTER_RECOVER_MISSING_CANDIDATE": "1"},
                    "cannot be combined",
                ),
                ({"CLUSTER_EXTEND_GRID": "1", "CLUSTER_STABILITY": "1"}, "grid extension"),
        ):
            with self.subTest(overrides=overrides):
                result = self._submission(**overrides)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertNotIn("unexpected-sbatch", result.stderr)

    def test_selection_policy_is_validated_and_passed_to_every_stage(self):
        result = self._submission(CLUSTER_POLICY="capped")
        self.assertEqual(result.returncode, 2)
        self.assertIn("CLUSTER_POLICY must be floors or cluster-cap", result.stderr)
        self.assertNotIn("unexpected-sbatch", result.stderr)

        text = WRAPPER.read_text(encoding="utf-8")
        self.assertIn("clustering_policy=${CLUSTER_POLICY:-floors}", text)
        # Archive, worker plan, worker stages (common arguments), top-level
        # plan, stability preparation, and boundary planning.
        self.assertEqual(text.count('--clustering-policy "$clustering_policy"'), 6)
        # Calls of archive_completed_stages pass these names as arguments.
        invocations = text.count('"$python_executable" "$cluster_script"') - text.count(
            'archive_completed_stages "$python_executable" "$cluster_script"'
        )
        argument_arrays = sum(
            text.count(f'"$python_executable" "$cluster_script" "${{{name}[@]}}"')
            for name in ("common_args", "worker_plan_args", "plan_args", "prepare_args")
        )
        explicit = text.count('"$python_executable" "$cluster_script" \\\n')
        self.assertEqual(invocations, argument_arrays + explicit)

    def test_worker_rejects_unknown_scan_mode(self):
        result = subprocess.run(
            [
                "bash", str(WRAPPER), "__worker__", "prepare", "/probe/project",
                "protein_tae_20250101_000000", "probe_target", "0", "37", "46", "1000",
                "1", "3", "0", "0", "0",
            ],
            cwd=PROJECT_ROOT,
            env=self._environment(),
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid clustering scan mode", result.stderr)

    def test_scan_mode_selects_the_grid_flag_for_plan_and_prepare(self):
        text = WRAPPER.read_text(encoding="utf-8")
        # Top-level plan, worker plan, and worker prepare.
        self.assertEqual(text.count("+=(--extend-clustering-grid)"), 3)
        self.assertIn('1 "$scan_mode" \\\n    "$overwrite_embeddings" 0 0)', text)
        self.assertIn('"$array_workers" "$scan_mode" "$overwrite_embeddings" 0 0)', text)

    def test_conda_python_requires_active_environment(self):
        result = self._conda_python_probe()

        self.assertEqual(result.returncode, 2)
        self.assertIn("CONDA_PREFIX is not set", result.stderr)

    def test_conda_python_uses_environment_executable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = Path(tmpdir)
            python_path = prefix / "bin" / "python"
            python_path.parent.mkdir()
            python_path.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            python_path.chmod(0o755)

            result = self._conda_python_probe(prefix)

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), str(python_path))

    def test_resource_monitor_targets_batch_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            args_path = tmp_path / "sstat_args.txt"
            sstat_path = bin_dir / "sstat"
            sstat_path.write_text(
                "#!/usr/bin/env bash\n"
                "printf '%s\\n' \"$*\" > \"$SSTAT_ARGS_FILE\"\n"
                "printf '123.batch|00:00:10|100K|200K|300K|\\n'\n",
                encoding="utf-8",
            )
            sstat_path.chmod(0o755)
            output_path = tmp_path / "resources.tsv"
            environment = self._environment(
                PATH=f"{bin_dir}:{os.environ['PATH']}",
                SSTAT_ARGS_FILE=str(args_path),
            )

            result = subprocess.run(
                [
                    "bash",
                    str(WRAPPER),
                    "__resource_monitor_probe__",
                    str(output_path),
                    "123",
                ],
                cwd=PROJECT_ROOT,
                env=environment,
                check=False,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            arguments = args_path.read_text(encoding="utf-8")
            self.assertIn("--jobs=123.batch", arguments)
            self.assertNotIn("--allsteps", arguments)
            self.assertNotIn("AllocCPUS", arguments)
            output = output_path.read_text(encoding="utf-8")
            self.assertIn("123.batch\t00:00:10\t100K\t200K\t300K", output)
            self.assertIn("# monitor_summary samples=1", output)

    def test_resource_monitor_reports_sstat_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            sstat_path = bin_dir / "sstat"
            sstat_path.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'accounting unavailable' >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            sstat_path.chmod(0o755)
            output_path = tmp_path / "resources.tsv"

            result = subprocess.run(
                [
                    "bash",
                    str(WRAPPER),
                    "__resource_monitor_probe__",
                    str(output_path),
                    "456",
                ],
                cwd=PROJECT_ROOT,
                env=self._environment(PATH=f"{bin_dir}:{os.environ['PATH']}"),
                check=False,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 1)
            self.assertIn("sstat failed for 456.batch", result.stderr)
            output = output_path.read_text(encoding="utf-8")
            self.assertIn("# monitor_warning sstat failed for 456.batch", output)
            self.assertIn("# monitor_summary samples=0", output)


if __name__ == "__main__":
    unittest.main()
