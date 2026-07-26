from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from infer_task2_qwen3_vllm import (  # noqa: E402
    Question,
    derive_session_id_from_path,
    parse_wav_scp_line,
)
from rewrite_audio_paths import rewrite_file, rewrite_record  # noqa: E402
from score_task2_dev import read_predictions  # noqa: E402
from task2_inference_common import (  # noqa: E402
    build_prediction_record,
    collect_votes,
    extract_choice,
    majority_vote,
)


class InferenceUtilityTests(unittest.TestCase):
    def test_extract_choice_prefers_boxed_answer(self) -> None:
        self.assertEqual(extract_choice("Reasoning... \\boxed{C}"), "C")

    def test_majority_vote_is_deterministic_on_tie(self) -> None:
        votes = [{"pred": "B"}, {"pred": "A"}]
        self.assertEqual(majority_vote(votes), "B")

    def test_session_id_from_regional_path(self) -> None:
        path = "/data/English/British/1244_003_phone.wav"
        self.assertEqual(derive_session_id_from_path(path), "English_British_1244_003_phone")

    def test_wav_scp_parser(self) -> None:
        key, path = parse_wav_scp_line("demo_session /data/demo.wav")
        self.assertEqual(key, "demo_session")
        self.assertEqual(path, Path("/data/demo.wav"))

    def test_vote_retry_and_record_building(self) -> None:
        question = Question("demo_session", "Q001", "Question?", [])
        args = SimpleNamespace(
            num_votes=2,
            vote_temperatures_list=[0.0, 0.1],
            vote_seed_base=1997,
            max_retries=2,
            retry_sleep=0.0,
            send_seed=True,
        )

        class FakeClient:
            calls = 0

            def generate_batch(self, requests):
                self.calls += 1
                if self.calls == 1:
                    return ["unclear", "\\boxed{B}"]
                return ["\\boxed{A}"]

        votes = collect_votes(FakeClient(), [(question, Path("demo.wav"))], args)
        record = build_prediction_record(
            question,
            Path("demo.wav"),
            votes["demo_session::Q001"],
            fallback_answer="D",
            prompt_text="prompt",
            local_vllm_prompt="local prompt",
        )

        self.assertEqual(record["pred"], "A")
        self.assertEqual(record["vote_counts"], {"A": 1, "B": 1, "C": 0, "D": 0})
        self.assertEqual(record["votes"][0]["attempt"], 1)
        self.assertTrue(record["votes"][0]["seed_sent"])


class PathRewriteTests(unittest.TestCase):
    def test_rewrite_record_does_not_mutate_input(self) -> None:
        original = {"path": "old/audio.wav", "questions": []}
        updated, changed = rewrite_record(original, "path", "old/", "/data/")
        self.assertTrue(changed)
        self.assertEqual(updated["path"], "/data/audio.wav")
        self.assertEqual(original["path"], "old/audio.wav")

    def test_rewrite_file_rejects_in_place_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "records.jsonl"
            path.write_text('{"path":"old/audio.wav"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                rewrite_file(path, path, "path", "old/", "/data/")

    def test_rewrite_file_preserves_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.jsonl"
            output = Path(temp_dir) / "output.jsonl"
            source.write_text('{"path":"old/audio.wav"}\n', encoding="utf-8")
            output.write_text("keep me\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                rewrite_file(source, output, "path", "old/", "/data/")
            self.assertEqual(output.read_text(encoding="utf-8"), "keep me\n")


class ScoringInputTests(unittest.TestCase):
    def test_read_submission_zip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            archive = Path(temp_dir) / "submission.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("hyp.txt", "demo_session Q001 A\n")
            self.assertEqual(read_predictions(archive), {("demo_session", "Q001"): "A"})

    def test_read_prediction_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "predictions.jsonl"
            path.write_text(
                json.dumps({"session_id": "demo_session", "question_id": "Q001", "pred": "B"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(read_predictions(path), {("demo_session", "Q001"): "B"})


if __name__ == "__main__":
    unittest.main()
