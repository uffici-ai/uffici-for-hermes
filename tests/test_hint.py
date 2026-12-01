"""The AI-identity disclosure is not editable, and not paraphrasable.

🔴 EU AI Act Article 50(1): a person must know they are talking to an AI from
the first message. The platform owns this text; this plugin carries a verbatim
copy because the fence forbids importing it. A test that only checked "the hint
mentions AI" would pass a paraphrase that weakened it, so the assertion is on
the exact characters.
"""

import ast
import inspect
import sys

import pytest

from uffici_for_hermes.hint import AI_IDENTITY_LINES, PLATFORM_HINT

#: The platform's text, retyped here so a change to `hint.py` has to be made
#: TWICE to pass — once in the source and once in this expectation, which is
#: exactly the friction a disclosure deserves.
PLATFORM_AI_IDENTITY_LINES = (
    "You are an AI agent, and you never present yourself as a human: do not claim or imply",
    "that you are a person, and if anyone asks whether they are talking to a person or a",
    "machine, say plainly that you are an AI.",
)


def test_the_identity_lines_are_the_platforms_verbatim() -> None:
    assert AI_IDENTITY_LINES == PLATFORM_AI_IDENTITY_LINES, (
        "the identity lines have drifted from the platform's AI_IDENTITY_LINES; "
        "they are Article 50(1) material and are quoted, never rewritten"
    )


def test_the_hint_carries_every_identity_line() -> None:
    for line in PLATFORM_AI_IDENTITY_LINES:
        assert line in PLATFORM_HINT, f"the hint dropped the identity line {line!r}"


def _is_constant_expression(node: ast.expr) -> bool:
    """Whether ``node`` is a literal: a constant, a container of literals, or a signed number.

    Nothing else is a value a constants-only module may assign: a call, a name, an
    attribute, a subscript, an f-string or a comprehension can each read the
    environment or another module, which is a configuration path.
    """
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return all(_is_constant_expression(element) for element in node.elts)
    if isinstance(node, ast.Dict):
        return all(key is not None and _is_constant_expression(key) for key in node.keys) and all(
            _is_constant_expression(value) for value in node.values
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        return isinstance(node.operand, ast.Constant) and isinstance(
            node.operand.value, int | float | complex
        )
    return False


def _is_joined_platform_hint(node: ast.expr) -> bool:
    """The one computed value the module may hold: ``"\\n".join((*A, *B))`` over its own constants.

    A string literal's ``join`` over a tuple that only unpacks module names — names
    this checker has already held to literals — reads nothing outside the module.
    """
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, str)
        and not node.keywords
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Tuple)
        and all(
            isinstance(element, ast.Starred) and isinstance(element.value, ast.Name)
            for element in node.args[0].elts
        )
    )


def configuration_paths(source: str) -> list[str]:
    """Every statement of ``source`` that is not a constant, described; empty when there is none.

    🔴 Structural, not a grep over the text. A module may hold its docstring (a
    string, first) and assignments to plain names of literal values — plus the one
    join of its own constants, every name it unpacks assigned earlier in the module.
    Anything else is a path by which the disclosure could be configured: an
    import, a function, ``X = __import__("os").getenv("Y")``, an f-string, a bare
    expression after the docstring.
    """
    tree = ast.parse(source)
    offenders: list[str] = []
    assigned: set[str] = set()
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.Expr):
            is_docstring = (
                index == 0
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            )
            if not is_docstring:
                offenders.append(f"line {node.lineno}: an expression")
            continue
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            offenders.append(f"line {node.lineno}: {type(node).__name__}")
            continue
        if not all(isinstance(target, ast.Name) for target in targets):
            offenders.append(f"line {node.lineno}: an assignment to something other than a name")
            continue
        joined = _is_joined_platform_hint(value) and all(
            element.value.id in assigned  # type: ignore[attr-defined]
            for element in value.args[0].elts  # type: ignore[attr-defined]
        )
        if not (_is_constant_expression(value) or joined):
            offenders.append(f"line {node.lineno}: a value that is not a literal")
            continue
        assigned.update(target.id for target in targets)  # type: ignore[attr-defined]
    return offenders


def test_the_hint_is_one_constant_with_no_configuration_path() -> None:
    """🔴 A module that is only constants has no configuration path *by construction*.

    No later edit can add one: an ``import os``, a ``def hint_for(...)`` or a
    value read through ``__import__`` fails here before it can read an
    environment variable or take an argument.
    """
    hint = sys.modules["uffici_for_hermes.hint"]
    source = inspect.getsource(hint)

    offenders = configuration_paths(source)
    assert not offenders, (
        f"hint.py contains {offenders} — it must be constants only, so the disclosure "
        "has no argument, no environment read and no setter to reach it through"
    )
    # Non-vacuity: the module must actually define the two constants, or the
    # assertion above is satisfied by an empty file.
    assigned = {
        node.target.id
        for node in ast.parse(source).body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert {"AI_IDENTITY_LINES", "PLATFORM_HINT"} <= assigned, (
        f"hint.py assigns {assigned}, so this test looked at the wrong module"
    )


@pytest.mark.parametrize(
    "source",
    [
        pytest.param('X = __import__("os").getenv("Y")\n', id="an __import__ call"),
        pytest.param("import os\nX = 1\n", id="an import"),
        pytest.param("X: str = ENVIRONMENT\n", id="a name reference"),
        pytest.param('X = f"{1}"\n', id="an f-string"),
        pytest.param('"""Doc."""\nX = 1\nprint(X)\n', id="an expression after the docstring"),
        pytest.param('X = ("a", open("f").read())\n', id="a call inside a tuple"),
        pytest.param('X = {"k": len("v")}\n', id="a call inside a dict"),
        pytest.param("def f():\n    return 1\n", id="a function"),
        pytest.param("X: str\n", id="a declaration with no value"),
        pytest.param('X = "\\n".join((*UNDEFINED,))\n', id="a join over an unassigned name"),
        pytest.param('A = ("a",)\nX = "\\n".join(A)\n', id="a join over a bare name"),
        pytest.param("A, B = 1, 2\n", id="a tuple target"),
        pytest.param("X = -Y\n", id="a negated name"),
    ],
)
def test_the_checker_refuses_every_configuration_path(source: str) -> None:
    assert configuration_paths(source), f"the checker accepted {source!r}"


def test_the_checker_accepts_literals_and_the_join_of_its_own_constants() -> None:
    source = (
        '"""Doc."""\n'
        'A: tuple[str, ...] = ("a", "b")\n'
        'B = ["c", {"d": (1, -2.5, None)}, {True}]\n'
        'C: str = "\\n".join((*A, *A))\n'
    )
    assert configuration_paths(source) == []
