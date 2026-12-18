"""Regression tests: ``qai info`` must read real ``.qmodel`` files."""

import subprocess
import sys

import qai


def _run_info(path):
    return subprocess.run(
        [sys.executable, "-m", "qai", "info", str(path)],
        capture_output=True,
        text=True,
    )


def _trained_classifier():
    X, y = qai.load_iris()
    model = qai.build(technique="classifier")
    model.train(X, y)
    return model


def test_qai_info_reads_model_saved_by_model_save(tmp_path):
    model = _trained_classifier()
    path = tmp_path / "model.qmodel"
    model.save(str(path))

    result = _run_info(path)

    assert result.returncode == 0, result.stderr
    assert "technique: classifier" in result.stdout


def test_qai_info_reads_zip_bundle(tmp_path):
    model = _trained_classifier()
    path = tmp_path / "bundle.qmodel"
    qai.save_bundle(model, str(path))

    result = _run_info(path)

    assert result.returncode == 0, result.stderr
    assert "technique: classifier" in result.stdout
