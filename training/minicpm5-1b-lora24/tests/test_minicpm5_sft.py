"""Fast, dependency-light tests for the MiniCPM5-1B LoRA r=24 SFT setup.

These tests do not load the tokenizer, torch or any model weights. They cover
the config invariants, the agentic-sft-v1 contract (including the next_action
exception), lock enforcement helpers, plan arithmetic and the no-em-dash rule.

Run from the worktree root:
  python -m unittest discover -s training/minicpm5-1b-lora24/tests -v
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
WT = EXP.parents[1]
sys.path.insert(0, str(EXP))
import data_contract as dc  # noqa: E402
import train_sft  # noqa: E402

CONFIG = json.loads((EXP / "config.json").read_text(encoding="utf-8"))
TRAIN, TRAIN_PARSE = dc.read_jsonl(EXP / "samples" / "train.jsonl")
VAL, VAL_PARSE = dc.read_jsonl(EXP / "samples" / "val.jsonl")


def next_action_row() -> dict:
    row = copy.deepcopy(TRAIN[0])
    row["id"] = "test-next-action"
    row["messages"] = row["messages"][:3]  # system, user, assistant tool_calls; no tool response
    row["meta"] = dict(row["meta"], kind="next_action", task_type="next_action", n_steps=1)
    return row


class ConfigTest(unittest.TestCase):
    def test_required_values(self):
        train_sft.validate_config(CONFIG)
        self.assertEqual(CONFIG["lora"]["r"], 24)
        self.assertEqual(CONFIG["lora"]["lora_alpha"], 48)
        self.assertEqual(set(CONFIG["lora"]["target_modules"]), train_sft.REQUIRED_TARGET_MODULES)
        self.assertTrue(CONFIG["train"]["bf16"])
        self.assertEqual(CONFIG["max_seq_length"], 4096)
        self.assertGreater(CONFIG["train"]["learning_rate"], 0)
        self.assertEqual(CONFIG["train"]["seed"], 42)
        self.assertGreaterEqual(CONFIG["train"]["num_train_epochs"], 1)
        self.assertGreaterEqual(CONFIG["train"]["per_device_train_batch_size"], 1)
        self.assertGreaterEqual(CONFIG["train"]["gradient_accumulation_steps"], 1)

    def test_rank_and_alpha_cannot_drift(self):
        for mutation in (
            lambda c: c["lora"].__setitem__("r", 16),
            lambda c: c["lora"].__setitem__("lora_alpha", 32),
            lambda c: c["lora"].__setitem__("target_modules", ["q_proj", "v_proj"]),
            lambda c: c["train"].__setitem__("bf16", False),
            lambda c: c.__setitem__("max_seq_length", 0),
        ):
            broken = copy.deepcopy(CONFIG)
            mutation(broken)
            with self.assertRaises(train_sft.ConfigError):
                train_sft.validate_config(broken)

    def test_output_dir_must_not_overlap_model_dir(self):
        model_dir = Path(r"C:\models\minicpm5")
        train_sft.assert_output_safe(Path(r"C:\runs\smoke"), model_dir)
        for bad in (model_dir, model_dir / "adapter", model_dir.parent):
            with self.assertRaises(train_sft.ConfigError):
                train_sft.assert_output_safe(bad, model_dir)


class ContractTest(unittest.TestCase):
    def test_fixtures_parse_and_validate(self):
        self.assertFalse(TRAIN_PARSE)
        self.assertFalse(VAL_PARSE)
        self.assertEqual(len(TRAIN), 4)
        self.assertEqual(len(VAL), 2)
        findings = dc.validate_dataset(TRAIN, VAL)
        self.assertEqual(findings["errors"], 0, findings["row_errors"])
        self.assertEqual(findings["leakage"], {"id_overlap": [], "content_overlap": [], "task_id_overlap": [], "trajectory_id_overlap": []})

    def test_next_action_final_tool_call_is_allowed(self):
        row = next_action_row()
        errors, warnings = dc.validate_row(row, expected_split="train")
        self.assertEqual(errors, [], errors)
        self.assertFalse(any("final assistant" in warning for warning in warnings))

    def test_unanswered_tool_call_without_next_action_is_rejected(self):
        row = next_action_row()
        row["meta"].pop("kind")
        errors, _ = dc.validate_row(row, expected_split="train")
        self.assertTrue(any("tool_calls" in error for error in errors), errors)

    def test_trajectory_cannot_end_on_tool_message(self):
        row = copy.deepcopy(TRAIN[0])
        row["messages"] = row["messages"][:-1]  # ends on the final tool response
        errors, _ = dc.validate_row(row, expected_split="train")
        self.assertTrue(any("trajectory must end" in error for error in errors), errors)

    def test_missing_or_mismatched_tool_response_is_rejected(self):
        row = copy.deepcopy(TRAIN[0])
        row["messages"] = row["messages"][:4] + row["messages"][5:]  # drop the second tool response
        errors, _ = dc.validate_row(row, expected_split="train")
        self.assertTrue(errors, "expected missing tool response error")

        row = copy.deepcopy(TRAIN[0])
        row["messages"][3]["name"] = "wrong_tool"
        errors, _ = dc.validate_row(row, expected_split="train")
        self.assertTrue(any("does not match tool call" in error for error in errors), errors)

    def test_string_arguments_are_rejected(self):
        row = copy.deepcopy(TRAIN[0])
        row["messages"][2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"url": "https://example.test"})
        errors, _ = dc.validate_row(row, expected_split="train")
        self.assertTrue(any("JSON object" in error for error in errors), errors)

    def test_inline_xml_and_reserved_tokens_are_rejected(self):
        row = copy.deepcopy(TRAIN[0])
        row["messages"][2]["content"] = '<function name="navigate"><param name="url">x</param></function>'
        errors, _ = dc.validate_row(row, expected_split="train")
        self.assertTrue(any("inline" in error for error in errors), errors)

        row = copy.deepcopy(TRAIN[0])
        row["messages"][1]["content"] += " <|im_end|>"
        errors, _ = dc.validate_row(row, expected_split="train")
        self.assertTrue(any("reserved template token" in error for error in errors), errors)

    def test_reasoning_must_not_use_think_tags(self):
        row = copy.deepcopy(TRAIN[0])
        row["messages"][2]["content"] = "<think>bad</think> answer"
        errors, _ = dc.validate_row(row, expected_split="train")
        self.assertTrue(any("think" in error for error in errors), errors)

    def test_split_mismatch_and_leakage_are_errors(self):
        train = [copy.deepcopy(TRAIN[0])]
        val = [copy.deepcopy(TRAIN[0])]
        val[0]["meta"]["split"] = "val"
        val[0]["id"] = "leaked-copy"
        findings = dc.validate_dataset(train, val)
        self.assertGreater(findings["errors"], 0)
        self.assertTrue(findings["leakage"]["id_overlap"] or findings["leakage"]["content_overlap"] or findings["leakage"]["task_id_overlap"])

    def test_next_action_rows_do_not_break_dataset_checks(self):
        rows = TRAIN + [next_action_row()]
        findings = dc.validate_dataset(rows, VAL)
        self.assertEqual(findings["errors"], 0, findings["row_errors"])

    def test_tool_xml_parser_and_comparison(self):
        calls, errors = dc.parse_tool_calls('<function name="click_element"><param name="element_id">e12</param></function>')
        self.assertFalse(errors)
        self.assertEqual(calls, [{"name": "click_element", "arguments": {"element_id": "e12"}}])
        gold = TRAIN[0]["messages"][2]
        ok = dc.compare_next_action(gold, '<function name="navigate"><param name="url">https://example.test/notes/settings</param></function>')
        self.assertTrue(ok["exact"], ok)
        wrong = dc.compare_next_action(gold, '<function name="navigate"><param name="url">https://example.test/other</param></function>')
        self.assertFalse(wrong["exact"])
        self.assertTrue(wrong["name_match"])
        self.assertFalse(wrong["args_match"])
        # CDATA values round-trip.
        calls, errors = dc.parse_tool_calls('<function name="type_text"><param name="text"><![CDATA[a < b & c\nd]]></param></function>')
        self.assertFalse(errors)
        self.assertEqual(calls[0]["arguments"]["text"], "a < b & c\nd")

    def test_coverage_counts(self):
        findings = dc.validate_dataset([next_action_row()], [])
        coverage = findings["coverage"]["train"]
        self.assertEqual(coverage["tool_call_names"], {"navigate": 1})
        self.assertEqual(coverage["rows_with_tool_calls"], 1)


class LockAndPlanTest(unittest.TestCase):
    def test_lock_verification_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            val = root / "val.jsonl"
            train.write_text("{}\n", encoding="utf-8")
            val.write_text("{}\n", encoding="utf-8")
            lock = root / "data.lock.json"
            lock.write_text(json.dumps({
                "max_seq_length": 4096,
                "overlong_policy": "drop",
                "train": {"sha256": dc.sha256_file(train)},
                "val": {"sha256": dc.sha256_file(val)},
            }), encoding="utf-8")
            info = train_sft.check_lock(lock, CONFIG, train, val, dc.sha256_file(train), dc.sha256_file(val), ignore_lock=False)
            self.assertEqual(info["status"], "verified")
            self.assertTrue(info["enforced"])
            with self.assertRaises(train_sft.ConfigError):
                train_sft.check_lock(lock, CONFIG, train, val, "0" * 64, dc.sha256_file(val), ignore_lock=False)
            ignored = train_sft.check_lock(lock, CONFIG, train, val, "0" * 64, dc.sha256_file(val), ignore_lock=True)
            self.assertEqual(ignored["status"], "mismatch_ignored")
            missing = train_sft.check_lock(root / "missing.json", CONFIG, train, val, dc.sha256_file(train), dc.sha256_file(val), ignore_lock=False)
            self.assertEqual(missing["status"], "missing")

    def test_plan_arithmetic(self):
        data_info = {
            "train": {"rows_used": 2300, "tokens": {"mean": 2200.0}},
            "val": {"rows_used": 400},
        }
        plan = train_sft.compute_plan(CONFIG, data_info, 0)
        self.assertEqual(plan["effective_batch_size"], 16)
        self.assertEqual(plan["steps_per_epoch"], 144)
        self.assertEqual(plan["total_steps"], 432)
        self.assertEqual(plan["warmup_steps"], 13)
        capped = train_sft.compute_plan(CONFIG, data_info, 10)
        self.assertEqual(capped["total_steps"], 10)
        self.assertLessEqual(capped["warmup_steps"], 9)


class CliAndHygieneTest(unittest.TestCase):
    def test_validator_no_tokenize_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "validation.json"
            result = subprocess.run(
                [sys.executable, str(EXP / "validate_data.py"), "--data-dir", str(EXP / "samples"),
                 "--no-tokenize", "--report", str(report), "--no-markdown"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["status"], "pass")
            self.assertEqual(payload["summary"]["train_rows"], 4)
            self.assertEqual(payload["summary"]["val_rows"], 2)

    def test_no_em_dashes_in_deliverables(self):
        paths = [
            EXP / "config.json", EXP / "README.md", EXP / "runpod_runbook.md",
            EXP / "data_contract.py", EXP / "validate_data.py", EXP / "train_sft.py", EXP / "smoke_test.py",
            EXP / "samples" / "README.md", EXP / "samples" / "build_samples.py",
            EXP / "samples" / "train.jsonl", EXP / "samples" / "val.jsonl",
        ]
        forbidden_name = "living " + "weights"
        for path in paths:
            if path.exists():
                text = path.read_text(encoding="utf-8")
                self.assertNotIn(chr(0x2014), text, f"em dash in {path}")
                self.assertNotIn(forbidden_name, text.lower(), f"forbidden architecture name in {path}")

    def test_no_raw_data_committed_in_experiment(self):
        # Raw datasets stay outside the repo; only the synthetic fixtures live here.
        for path in EXP.rglob("*.jsonl"):
            if ".scratch" in path.parts or "outputs" in path.parts:
                continue
            self.assertIn(path.parent.name, ("samples",), f"unexpected JSONL in repo: {path}")


if __name__ == "__main__":
    unittest.main()
