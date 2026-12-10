import ast
import math
import operator
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable

from mcp.server.fastmcp import FastMCP

from app.settings import MCP_DB_PATH

mcp = FastMCP("madatech-demo-tools")

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def evaluate_expression(expression: str) -> float:
    if not expression.strip() or len(expression) > 256:
        raise ValueError("L'expression doit contenir entre 1 et 256 caractères.")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("L'expression est trop complexe.")

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("Boolean values are not supported.")
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("La valeur absolue de l'exposant ne doit pas dépasser 100.")
            return _BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("Seules les opérations arithmétiques simples sont acceptées.")

    result = evaluate(tree)
    if not math.isfinite(result) or abs(result) > 1e100:
        raise ValueError("Le résultat dépasse les limites numériques autorisées.")
    return result


def initialize_database(database_path: Path = MCP_DB_PATH) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS services (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    monthly_price_mga INTEGER NOT NULL
                )
                """
            )
            count = connection.execute("SELECT COUNT(*) FROM services").fetchone()[0]
            if count == 0:
                connection.executemany(
                    """
                    INSERT INTO services (name, category, description, monthly_price_mga)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            "Assistance informatique",
                            "support",
                            "Diagnostic et résolution à distance des incidents de poste de travail.",
                            120000,
                        ),
                        (
                            "Maintenance préventive",
                            "maintenance",
                            "Vérification périodique des postes, mises à jour et sauvegardes.",
                            200000,
                        ),
                        (
                            "Hébergement applicatif",
                            "cloud",
                            "Hébergement d'une application avec supervision de base.",
                            350000,
                        ),
                    ],
                )


@mcp.tool()
def calculate(expression: str) -> dict[str, object]:
    """Évaluer une expression arithmétique simple sans exécuter de code arbitraire."""
    try:
        result = evaluate_expression(expression)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as error:
        return {"error": str(error)}
    return {"expression": expression, "result": result}


def _connect_read_only(database_path: Path) -> sqlite3.Connection:
    if not database_path.is_file():
        raise FileNotFoundError(f"Base de données introuvable : {database_path}")
    uri = f"{database_path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


@mcp.tool()
def search_services(query: str, limit: int = 5) -> dict[str, object]:
    """Rechercher un service fictif par nom, catégorie ou description."""
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        return {"error": "La recherche doit contenir entre 1 et 200 caractères."}
    if type(limit) is not int or not 1 <= limit <= 20:
        return {"error": "La limite doit être comprise entre 1 et 20."}

    pattern = f"%{query.strip()}%"
    with closing(_connect_read_only(MCP_DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT name, category, description, monthly_price_mga
            FROM services
            WHERE name LIKE ? OR category LIKE ? OR description LIKE ?
            ORDER BY name
            LIMIT ?
            """,
            (pattern, pattern, pattern, limit),
        ).fetchall()
    return {"items": [dict(row) for row in rows]}


def main() -> None:
    initialize_database()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
