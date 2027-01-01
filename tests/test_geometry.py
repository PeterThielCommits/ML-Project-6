import pytest

from volume.geometry import reference


def test_corrupt_reference_rejected_before_decoding(tmp_path):
    path = tmp_path / "mask.nii.gz"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        reference(path, "0" * 64)
