"""Model-free CPU checks for side-channel diagnostics."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

import importlib.util
spec = importlib.util.spec_from_file_location("uz", Path(__file__).with_name("unizyme_run.py"))
uz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uz)


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class Audit(unittest.TestCase):
    def test_digest_checks_shape_dtype_sign_and_order(self):
        def digest(x):
            return uz._audit_digest([("x", x)])

        zero = torch.tensor(0.)
        for other in (zero.double(), -zero, zero.reshape(1), torch.tensor(1.)):
            self.assertNotEqual(digest(zero), digest(other))
        self.assertNotEqual(digest(["a", "b"]), digest(["b", "a"]))
        x = torch.arange(16).reshape(4, 4).T
        self.assertEqual(digest(x), digest(x.contiguous()))

    def test_incomplete_state_exposes_initial_values(self):
        model = torch.nn.Linear(2, 1)
        model.register_buffer("local", torch.tensor(0), persistent=False)
        mismatch = model.load_state_dict({"weight": torch.zeros(1, 2), "unused": torch.ones(1)}, strict=False)

        def audit():
            with patch.object(uz, "_audit") as emit:
                uz._audit_model(model, mismatch)
                return emit.call_args.kwargs

        first = audit()
        self.assertEqual((first["missing"], first["unexpected"]), (1, 1))
        model.local.add_(1)
        second = audit()
        self.assertNotEqual(first["state"], second["state"])
        self.assertEqual(first["missing_state"], second["missing_state"])
        with torch.no_grad():
            model.bias.add_(1)
        self.assertNotEqual(second["missing_state"], audit()["missing_state"])

    def test_determinism_opt_in(self):
        self.addCleanup(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
        with patch.object(torch, "use_deterministic_algorithms") as control, \
                patch.dict(os.environ, UZ_DETERMINISTIC="0"):
            uz._configure_diagnostic()
            control.assert_not_called()
            os.environ["UZ_DETERMINISTIC"] = "1"
            uz._configure_diagnostic()
            control.assert_called_once_with(True, warn_only=False)

    def test_inference_outputs_unchanged(self):
        data = {"private": dict(seq="X", coord=torch.zeros(1, 3), dssp=torch.tensor([[2.]]))}
        fake = SimpleNamespace(prepare=lambda x: x, parse_pdb_text=lambda *a: a, features=lambda *a: data)
        embed = SimpleNamespace(cache_from_env=lambda *a: None, encoder_input=str,
                                embed_all=lambda *a, **k: {"X": torch.ones(1, 3)})

        def predict(model, keys, features, table, fn, dev, completed):
            if completed is not None:
                completed.append(tuple(keys))
            return {t: torch.tensor([float(i)]) for i, t in enumerate(uz.TASKS)}

        def run(audit):
            output = io.StringIO()
            with contextlib.redirect_stderr(output), patch.dict(os.environ, UZ_AUDIT=audit):
                result = uz.run_unizyme(root, root, root, 1, use_gpu=False)
            self.assertNotIn("private", output.getvalue())
            return result, [json.loads(s.split("audit ")[1]) for s in output.getvalue().splitlines()
                            if s.startswith("unizyme: audit ")]

        with tempfile.TemporaryDirectory() as td, patch.object(uz, "_load_unizyme_model"), \
                patch.object(uz, "_predict_gnn_batch", predict), patch.object(torch, "set_num_threads"), \
                patch.dict(sys.modules, {"uz_gpufeat": fake, "tmbed_run": embed}), patch.dict(os.environ):
            root = Path(td)
            (root / "private.pdb").touch()
            baseline, disabled = run("0")
            self.assertEqual(disabled, [])
            result, events = run("1")
            self.assertEqual(baseline, result)
            self.assertEqual(events[1]["batches"], 1)
            self.assertEqual(len({events[1][k] for k in uz.TASKS}), 4)
            data["private"]["coord"].add_(1)
            _, changed = run("1")
            self.assertNotEqual(events[0]["coord"], changed[0]["coord"])
            self.assertEqual(events[0]["dssp"], changed[0]["dssp"])


if __name__ == "__main__":
    unittest.main()
