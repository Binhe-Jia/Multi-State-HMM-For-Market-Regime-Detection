from pathlib import Path

from model_selection import _save_with_lock_fallback


def test_save_with_lock_fallback_uses_timestamped_path(tmp_path):
    canonical_path = tmp_path / "model_comparison.csv"

    def writer(path: Path) -> None:
        if path == canonical_path:
            raise PermissionError("File is locked.")
        path.write_text("saved", encoding="utf-8")

    saved_path = _save_with_lock_fallback(canonical_path, writer)

    assert saved_path != canonical_path
    assert saved_path.name.startswith("model_comparison_")
    assert saved_path.read_text(encoding="utf-8") == "saved"
