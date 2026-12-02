"""Tool registry + built-in tools. Tools are plain Python functions."""
from __future__ import annotations

import ast
import datetime as dt
import importlib.util
import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config import ToolsConfig


@dataclass
class Tool:
    name: str
    description: str
    params: dict  # arg name -> short description
    fn: Callable


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, params: dict | None = None):
        """Decorator:  @registry.register("name", "what it does", {"arg": "meaning"})"""

        def deco(fn):
            self._tools[name] = Tool(name, description, params or {}, fn)
            return fn

        return deco

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        lines = []
        for t in self._tools.values():
            args = ", ".join(f'"{k}": <{v}>' for k, v in t.params.items())
            lines.append(f'- {t.name}: {t.description}  args: {{{args}}}')
        return "\n".join(lines)

    def call(self, name: str, args: dict) -> str:
        if name not in self._tools:
            return f"ERROR: unknown tool {name!r}. Available: {', '.join(self.names) or 'none'}"
        if not isinstance(args, dict):
            return "ERROR: args must be a JSON object"
        try:
            return str(self._tools[name].fn(**args))
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except Exception as e:
            return f"ERROR: {name} failed: {e}"


# ---- built-in tools -------------------------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "sin": math.sin,
          "cos": math.cos, "tan": math.tan, "log": math.log, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name) and n.id in _CONSTS:
            return _CONSTS[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(r) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](l, r)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr, mode="eval"))


def _register_builtins(reg: ToolRegistry, workspace: Path) -> None:
    @reg.register("current_time", "Current local date and time (ISO 8601).")
    def current_time():
        return dt.datetime.now().astimezone().isoformat(timespec="seconds")

    @reg.register("calculator", "Evaluate a math expression safely.", {"expression": "e.g. 2*(3+4)"})
    def calculator(expression: str):
        return safe_eval(expression)

    def _inside(rel: str) -> Path:
        p = (workspace / rel).resolve()
        if not p.is_relative_to(workspace.resolve()):
            raise PermissionError("path escapes the workspace")
        return p

    @reg.register("read_file", "Read a text file from the workspace.", {"path": "relative path"})
    def read_file(path: str):
        p = _inside(path)
        text = p.read_text(encoding="utf-8", errors="replace")
        return text[:20000] + ("\n...[truncated]" if len(text) > 20000 else "")

    @reg.register("list_files", "List files in a workspace folder.", {"path": "relative folder, '.' for root"})
    def list_files(path: str = "."):
        p = _inside(path)
        return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())) or "(empty)"


BUILTINS = {"current_time", "calculator", "read_file", "list_files"}


def build_registry(cfg: ToolsConfig, root: Path) -> ToolRegistry:
    full = ToolRegistry()
    workspace = (root / cfg.workspace).resolve() if not Path(cfg.workspace).is_absolute() else Path(cfg.workspace)
    _register_builtins(full, workspace)
    if cfg.custom_module:
        mod_path = Path(cfg.custom_module)
        mod_path = mod_path if mod_path.is_absolute() else root / mod_path
        spec = importlib.util.spec_from_file_location("agentfw_custom_tools", mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load custom tools from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.register(full)
    enabled = set(cfg.enabled_list)
    unknown = enabled - set(full.names)
    if unknown:
        raise ValueError(f"[tools] enabled lists unknown tools: {', '.join(sorted(unknown))}")
    reg = ToolRegistry()
    reg._tools = {n: t for n, t in full._tools.items() if n in enabled}
    return reg
