import pytest

from app.mcp_server import evaluate_expression


def test_evaluate_expression_supports_basic_arithmetic():
    assert evaluate_expression("(12 + 8) * 3 / 2") == pytest.approx(30)


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').getcwd()", "2 ** 101", "1 / 0", ""],
)
def test_evaluate_expression_rejects_unsafe_or_invalid_input(expression):
    with pytest.raises((ValueError, SyntaxError, ZeroDivisionError)):
        evaluate_expression(expression)
