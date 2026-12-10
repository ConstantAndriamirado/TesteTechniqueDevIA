import sqlite3
from contextlib import closing

import pytest

from app.mcp_server import _connect_read_only, evaluate_expression, initialize_database


def test_evaluate_expression_supports_basic_arithmetic():
    assert evaluate_expression("(12 + 8) * 3 / 2") == pytest.approx(30)


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').getcwd()", "2 ** 101", "1 / 0", ""],
)
def test_evaluate_expression_rejects_unsafe_or_invalid_input(expression):
    with pytest.raises((ValueError, SyntaxError, ZeroDivisionError)):
        evaluate_expression(expression)


def test_evaluate_expression_rejects_excessive_results():
    with pytest.raises(ValueError):
        evaluate_expression("1e100 * 1e100")


def test_catalog_connection_is_read_only(tmp_path):
    database_path = tmp_path / "services.sqlite3"
    initialize_database(database_path)

    with closing(_connect_read_only(database_path)) as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM services")
