import pytest
import main


def test_main_handles_unexpected_error(monkeypatch):
    def mock_select_best_model():
        raise RuntimeError("Test error")

    monkeypatch.setattr(
        main,
        "select_best_model",
        mock_select_best_model)

    with pytest.raises(SystemExit) as error:
        main.main()

    assert error.value.code == 1