import importlib


def test_import_packages():
    for module in ["pde", "dae_hardnet", "qcpinn"]:
        importlib.import_module(module)


def test_placeholder_passes():
    assert True
