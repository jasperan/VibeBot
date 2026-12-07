"""Structural rules that the MagicMock-based cog tests cannot see."""
import ast
import inspect
import re
import textwrap
import tomllib
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COGS = sorted((ROOT / "src" / "cogs").glob("*.py"))


def test_the_vad_dependency_is_webrtcvad_wheels_not_webrtcvad():
    """The plain `webrtcvad` sdist needs pkg_resources and breaks on Python 3.12."""
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    declared = {re.split(r"[\s<>=!~\[;]", dep, maxsplit=1)[0].lower() for dep in declared}
    installed = {d.metadata["Name"].lower() for d in metadata.distributions()}

    assert "webrtcvad-wheels" in declared and "webrtcvad" not in declared
    assert "webrtcvad-wheels" in installed and "webrtcvad" not in installed


# ── cross-module calls ──────────────────────────────────────────────────────
# The cog tests use MagicMock for the other cog and for bot.services, so a rename or a sync/async
# change on one side goes unnoticed. This reads every call site and checks it against the real class.

def _members(cls):
    """Everything an instance has: class attributes plus whatever __init__ assigns to self."""
    names = set(dir(cls))
    init = ast.parse(textwrap.dedent(inspect.getsource(cls.__init__)))
    for node in ast.walk(init):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        names |= {t.attr for t in targets if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)}
    return names


def _uses(tree, owns):
    """Yield (attr, how) for every `<owner>.attr` where `owns(node)` recognises the owner expression.

    how is 'await' for a call that is awaited or deferred in a lambda (pending actions are awaited
    later), 'call' for a plain call, 'read' for anything else.
    """
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and owns(node.value)):
            continue
        call = parents[node]
        if not (isinstance(call, ast.Call) and call.func is node):
            yield node.attr, "read"
        elif isinstance(parents[call], (ast.Await, ast.Lambda)):
            yield node.attr, "await"
        else:
            yield node.attr, "call"


def _is_name(name):
    return lambda expr: isinstance(expr, ast.Name) and expr.id == name


def _is_bot_services(expr):
    return isinstance(expr, ast.Attribute) and expr.attr == "services" and isinstance(expr.value, ast.Attribute) \
        and expr.value.attr == "bot"


def test_cross_cog_and_service_calls_match_the_real_classes():
    from src.cogs.music import MusicCog
    from src.cogs.voice import VoiceCog
    from src.service_manager import ServiceManager

    targets = [(_is_name("music_cog"), MusicCog), (_is_name("voice_cog"), VoiceCog), (_is_bot_services, ServiceManager)]
    problems = []
    for path in COGS:
        tree = ast.parse(path.read_text())
        for owns, cls in targets:
            for attr, how in set(_uses(tree, owns)):
                where = f"{path.name}: {cls.__name__}.{attr}"
                if attr not in _members(cls):
                    problems.append(f"{where} does not exist")
                elif how != "read" and (how == "await") != inspect.iscoroutinefunction(getattr(cls, attr)):
                    problems.append(f"{where} is called as {how} but is {'async' if how != 'await' else 'sync'}")

    assert not problems, "\n".join(problems)
