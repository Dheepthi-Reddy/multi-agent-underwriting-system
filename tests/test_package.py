import underwriting


def test_package_import_exposes_version():
    assert underwriting.__version__ == "0.1.0"
