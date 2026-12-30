"""CPU checks for the interaction teacher. No private recordings or devices required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from train.va.teachers.interaction import KEYS, MOUSE_SCALE, SIZE
from train.va.teachers.interaction import compare, dataset, evaluate, export, train, verify
from train.va.teachers.interaction.model import Policy
from utils import trial_goals

N = len(KEYS)


def episode(i=0, item="spike", **overrides):
    row = dict(
        id=f"clip{i}",
        sid=f"record{i}",
        group=f"group{i}",
        digest=f"source{i}",
        fold=i,
        clip_sha256=f"clip_hash{i}",
        lo=0,
        hi=6,
        change=4,
        boundary=4,
        length=6,
        offset=6 * i,
        grade="A",
        motion=1,
        buttons=1,
        outcome="success",
        stage=1,
        item=item,
        verb="acquire",
        variant="sample",
    )
    row.update(overrides)
    row["goal"] = trial_goals.encode({"task_id": row["verb"], "params": {"item_id": item}})
    return row


def options(*flags):
    return train.parser().parse_args(
        [
            "run",
            "data",
            "--stage",
            "1",
            "--device",
            "cpu",
            "--steps",
            "1",
            "--length",
            "6",
            "--batch",
            "2",
            *flags,
        ]
    )


class TeacherTest(unittest.TestCase):
    def test_group_isolation_and_curriculum(self):
        rows = [episode(), episode(1, "weapon", stage=2), episode(2, "orb", stage=4)]
        self.assertEqual([r["fold"] for r in train.training_rows(rows, 0, 3)], [1])
        self.assertEqual(len(train.training_rows(rows, -1, 4)), 3)
        for field in ("group", "sid", "digest"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Overlap"):
                train.training_rows([rows[0], dict(rows[1], **{field: rows[0][field]})], 0, 2)
        self.assertEqual(train.schedule(rows, 2)[-1]["goal"], episode(item="weapon")["goal"])

    def test_matched_schedule_and_full_data_runs(self):
        from train.va.teachers.interaction.curriculum import arguments

        for phase in range(1, 5):
            def config(joint):
                cmd = arguments(Path("source"), Path("runs"), phase, joint=joint)
                return vars(train.parser().parse_args(cmd))
            staged, joint = config(False), config(True)
            self.assertEqual(staged.pop("stage"), phase)
            self.assertEqual(joint.pop("stage"), 4)
            self.assertTrue(set(staged.pop("banks")).issubset(joint.pop("banks")))
            self.assertEqual(joint, staged)
        with self.assertRaisesRegex(ValueError, "separate runs"):
            train.main(["run", "source", "--stage", "1", "--fold", "-1", "0"])

    def test_pair_loss_uses_training_examples_only(self):
        args = options("--paired", "0.1", "--pair-batch", "2")
        rows = [episode(i) for i in (0, 1)]
        rows.extend(episode(i, verb="release", outcome="already", boundary=0, change=0)
                    for i in (0, 1))
        arrays = (torch.zeros(12, SIZE[1], SIZE[0], 3, dtype=torch.uint8),
                  torch.zeros(12, N+2), torch.zeros(12, dtype=torch.bool), None)
        selected = train.training_rows(rows, 0, 1)
        sampler = train.Sampler(selected, arrays, torch.device("cpu"), args)
        self.assertEqual(sampler.foils["ids"].tolist(), [0])
        self.assertEqual(selected[0]["group"], "group1")
        model = Policy([len(v) for v in trial_goals.FIELDS.values()], N, width=8, hidden=16)
        loss = sampler.pair_loss(model, 0, args)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(model.tokens.weight.grad.abs().sum() > 0)

    def test_sampler_keeps_unknown_controls_masked(self):
        row = episode(motion=0)
        actions = torch.ones(6, N + 2)
        menu = torch.tensor([False, True, False, False, False, False])
        args = options(
            "--length", "8", "--shift", "0", "--delay", "0", "--freeze", "0", "--history-dropout", "0"
        )
        sampler = train.Sampler([row], (None, actions, menu, None), "cpu", args)
        _, _, history, target, mask, labels, status = sampler.sample(0, args)
        self.assertFalse(history[:, 0].any())
        self.assertTrue(history[:, 1, 4:10].all())
        self.assertFalse(history[:, 1, :4].any())
        self.assertFalse(history[:, 2].any())
        self.assertFalse(status[:, 1].any())
        self.assertFalse(mask[:, 1].any())
        self.assertFalse(target[:, 4:].any())
        self.assertTrue(labels[:, 4:].eq(1).all())
        raw = torch.zeros(2, 8, N + 5, requires_grad=True)
        loss, _ = train.objective(raw, target, mask, labels, status, args)
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertFalse(raw.grad[:, 1].any())

    def test_reissue_and_stall_do_not_relabel_terminal_frames(self):
        args = options("--reissue", "1", "--stall", "1", "--freeze", "0")
        arrays = (None, torch.zeros(6, N + 2), torch.zeros(6, dtype=torch.bool), None)
        sampler = train.Sampler([episode()], arrays, "cpu", args)
        index, _, _, _, _, label, valid = sampler.sample(0, args)
        self.assertTrue(valid.any())
        self.assertTrue(label[valid].eq(1).all())
        self.assertTrue(index[valid].ge(4).all())

    def test_prefix_pair_requires_same_source_and_times(self):
        active = episode()
        alt = episode(verb="release", outcome="already", offset=6)
        times = torch.arange(6).repeat(2)
        self.assertEqual(len(list(compare.pairs([active, alt], times))), 1)
        for bad in (dict(alt, clip_sha256="other"), dict(alt, offset=5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(compare.pairs([active, bad], times))

    def test_first_terminal_and_pre_change_actions(self):
        row = episode(verb="release")
        raw = np.zeros((6, N + 5))
        raw[1, KEYS.index("four")] = 1
        raw[4, KEYS.index("G")] = 1
        raw[5, -2] = 1
        truth = np.zeros((6, N + 2))

        def score():
            return evaluate.metrics(row, "normal", np.arange(6), 4, raw, truth, np.arange(6) * 0.05)

        self.assertEqual(score()["ordered_once"], 0)
        raw[3, KEYS.index("G")] = 1
        self.assertEqual(score()["ordered_once"], 1)
        raw[0, -1] = 1
        self.assertEqual(score()["stop"], 0)
        self.assertEqual(score()["key_G"], 0)
        self.assertEqual(score()["rejected_idle"], 1)
        _, index, boundary = next(evaluate.scenarios([row], "stall"))
        self.assertEqual(boundary, len(index))
        self.assertLess(index.max(), row["boundary"])

    def test_sequence_matches_streaming(self):
        torch.manual_seed(51)
        policy = Policy(
            [len(v) for v in trial_goals.FIELDS.values()],
            N,
            width=8,
            hidden=16,
            reference=True,
            recurrent_only=True,
            vision_type="spatial",
        ).eval()
        x = torch.randint(0, 256, (4, SIZE[1], SIZE[0], 3), dtype=torch.uint8)
        ids = torch.tensor([episode()["goal"]])
        prev = torch.randn(1, 4, N + 2)
        state = torch.zeros(1, 1, policy.hidden)
        with torch.no_grad():
            batch, final = policy.sequence(policy.vision(x)[None], ids, prev, state)
            raw = []
            for i in range(len(x)):
                pred, state = policy(x[i : i + 1], ids, prev[:, i], state)
                raw.append(pred)
        torch.testing.assert_close(batch, torch.stack(raw, 1))
        torch.testing.assert_close(final, state)

    def test_synthetic_fit_export_and_parity(self):
        local = Path(__file__).resolve().parents[2] / "others" / "temp"
        local.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=local) as directory:
            root = Path(directory)
            bank = root / "bank"
            bank.mkdir()
            shape = (12, SIZE[1], SIZE[0], 3)
            np.zeros(shape, np.uint8).tofile(bank / "rgb.bin")
            np.savez(
                bank / "actions.npz",
                actions=np.zeros((12, N + 2), np.float32),
                menu=np.zeros(12, bool),
                pts=np.arange(12, dtype=float) * 0.05,
            )
            digests = {k: dataset.digest(bank / k) for k in ("rgb.bin", "actions.npz")}
            meta = dict(
                version=1,
                shape=shape,
                keys=KEYS,
                mouse_scale=MOUSE_SCALE,
                events=[episode(), episode(1)],
                sha256=digests,
            )
            dataset.dump(bank / "manifest.json", meta)
            run = root / "run"
            args = [
                "train",
                str(run),
                str(bank),
                "--device",
                "cpu",
                "--stage",
                "1",
                "--fold",
                "-1",
                "--seed",
                "51",
                "--steps",
                "1",
                "--length",
                "6",
                "--batch",
                "2",
                "--width",
                "8",
                "--hidden",
                "16",
                "--reference",
            ]
            with patch("sys.argv", args):
                train.main()
                train.main()
            source = run / train.file_name(-1, 51)
            directory = root / "example"
            export.export(source, directory, [bank], device_trial=True)
            report = verify.verify(source, directory, [bank], "cpu", benchmark=2)
            self.assertEqual(report["advertised_goals_checked"], 1)
            self.assertFalse(report["shadow_only"])
            self.assertEqual(json.loads((directory / "model.json").read_text())["fold"], -1)
            with self.assertRaisesRegex(ValueError, "new directory"):
                export.export(source, directory, [bank])
            (bank / "rgb.bin").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                dataset.read_banks([bank], check=True)


if __name__ == "__main__":
    unittest.main()
