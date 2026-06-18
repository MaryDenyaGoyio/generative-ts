from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from collections.abc import Mapping


class LegacyModuleAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, aliases: Mapping[str, str]) -> None:
        self.aliases = dict(aliases)

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname not in self.aliases:
            return None
        return importlib.machinery.ModuleSpec(fullname, self, origin=f"legacy-alias:{self.aliases[fullname]}")

    def create_module(self, spec):
        return None

    def exec_module(self, module) -> None:
        target = importlib.import_module(self.aliases[module.__name__])
        sys.modules[module.__name__] = target


def install_legacy_module_aliases(aliases: Mapping[str, str]) -> None:
    aliases = dict(aliases)
    for finder in sys.meta_path:
        if isinstance(finder, LegacyModuleAliasFinder):
            finder.aliases.update(aliases)
            return
    sys.meta_path.insert(0, LegacyModuleAliasFinder(aliases))
