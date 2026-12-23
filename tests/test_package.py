import fhmm


def test_version_is_exposed() -> None:
    assert isinstance(fhmm.__version__, str)
    assert fhmm.__version__
