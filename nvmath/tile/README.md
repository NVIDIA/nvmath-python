# `nvmath.tile`: a shared namespace package

This directory is deliberately empty apart from this file, and **must never
contain an `__init__.py`**. This README exists only so git keeps the directory;
it is excluded from wheels and sdists (`MANIFEST.in`, `package-data`). A wheel
of nvmath-python therefore contains no `nvmath/tile/` at all, and with only
nvmath-python installed `import nvmath.tile` fails until some distribution
provides a portion. That is the intended state: there is nothing to import.

## The design in one paragraph

`nvmath.tile` is a [PEP 420 namespace package](https://peps.python.org/pep-0420/):
other distributions install their own modules into it. `nvmath` itself is
**not** a namespace: it is a regular package owned by nvmath-python, with a real
`nvmath/__init__.py`. So the layout is a hybrid: a namespace one level below a
regular package. It works because of two independent facts, covered below: how
Python chooses between a regular package and a namespace when it imports
`nvmath`, and where it looks when it then imports `nvmath.tile`.

| Distribution | Ships | Does **not** ship |
|---|---|---|
| nvmath-python | `nvmath/__init__.py`, `nvmath/device/…` | anything under `nvmath/tile/` |
| any contributor to `nvmath.tile` | `nvmath/tile/<its modules>.py` | `nvmath/__init__.py`, `nvmath/tile/__init__.py` |

## Step 1: importing `nvmath`. Order on `sys.path` does not matter

When Python imports a top-level name it walks `sys.path` in order and, at each
entry:

- finds `nvmath/__init__.py` → **regular package, stop, use it**;
- finds `nvmath/` with no `__init__.py` → remembers it as a *candidate*
  namespace portion and **keeps scanning**.

A namespace is only created if the scan reaches the end without finding a
regular package. So a namespace portion can never shadow a regular one. If a
contributor's bare `nvmath/` comes first, it is merely noted as a candidate; the
scan continues, finds nvmath-python's `nvmath/__init__.py`, and that wins.

## Step 2: importing `nvmath.tile`. Only the parent's `__path__` is searched

`sys.path` is consulted for top-level names only. For a dotted name, Python
searches the **parent's `__path__`** and nothing else. PEP 420 then collects
every `tile/` directory found along that list and merges them into one
namespace package.

For a regular package, the import system sets `__path__` to exactly one entry:
the directory holding its `__init__.py`. That is the whole reason this hybrid
needs one extra line. With `nvmath.__path__ == ['.../nvmath']`, the `tile`
lookup only ever looks inside that one directory. It still builds a correct
PEP 420 namespace there; it is simply one portion wide. A `nvmath/tile/` living
under a *different* `sys.path` root is never visited, because that root's
`nvmath/` was never on the list.

A minimal demonstration (two roots on `sys.path`, `mod.py` only in root B):

```text
1. regular pkg/__init__.py, nothing else
   pkg.__path__    = [rootA/pkg]
   pkg.ns.__path__ = [rootA/pkg/ns]               pkg.ns.mod: NOT FOUND

2. same, plus  __path__ = pkgutil.extend_path(__path__, __name__)
   pkg.__path__    = [rootA/pkg, rootB/pkg]
   pkg.ns.__path__ = [rootA/pkg/ns, rootB/pkg/ns]  pkg.ns.mod: found

3. no pkg/__init__.py at all (pure PEP 420 parent)
   pkg.__path__    = [rootA/pkg, rootB/pkg]        (_NamespacePath)
   pkg.ns.__path__ = [rootA/pkg/ns, rootB/pkg/ns]  pkg.ns.mod: found
```

Case 2 is our `nvmath/__init__.py`. `pkgutil.extend_path` appends every other
`nvmath/` directory found on `sys.path` to the regular package's `__path__`
before any child is imported. `nvmath` stays a regular package (its `__path__`
is still a plain list); only its search space grew. This is the standard-library
mechanism the packaging guide calls [pkgutil-style namespace packages][pkgutil].

## Why wheel installs need none of this

pip unpacks every wheel into the same `site-packages/nvmath/`. The single entry
from step 2 therefore already contains everybody's `tile/` files, and PEP 420
merges them with no help. `extend_path` runs but finds nothing to add. The
one-directory limit only matters when portions live under *different* `sys.path`
roots, which is exactly, and only, the editable-install situation.

This is also why the namespace can live *inside* a regular package even though
the packaging guide's [native namespace][native] examples put namespaces at the
top level: that layout is what you need when
portions are spread across roots. Ours are not, except in development, where
`extend_path` closes the gap.

## Why the packaging guide's `__init__.py` warning does not apply

The guide warns that in a pkgutil-style namespace *every* distribution must ship
an identical `__init__.py` and that "any additional code in `__init__.py` will be
inaccessible". That describes a **symmetric** setup where `mynamespace` itself is
the shared namespace and several distributions each carry a copy of its
`__init__.py`: only the first copy found runs, so none may contain anything that
matters.

Ours is asymmetric. `nvmath` is not shared; it has exactly one owner and exactly
one `__init__.py` anywhere. There is no second copy for order to choose between,
so the code in it (`__version__`, lazy exports, library preload) always runs. The
shared namespace is `nvmath.tile`, and that one follows the native-namespace rule
to the letter: nobody ships `nvmath/tile/__init__.py`.

## Editable installs

Editable installs are the one case where two `nvmath/` directories live under
different `sys.path` roots, so two things have to hold:

1. **`extend_path` in `nvmath/__init__.py`** widens `nvmath.__path__` to the
   other checkout (step 2 above).
2. **nvmath-python must be installed as a path entry, not an import hook.**
   setuptools' default editable mode for this flat layout registers a
   `sys.meta_path` hook that runs *after* the regular `sys.path` scan. If any
   other `nvmath/` portion is on `sys.path` (a contributor's wheel in
   `site-packages`, or its editable checkout), that scan already produces a
   namespace and the hook is never asked, so `nvmath/__init__.py` silently
   never runs. Type checkers cannot see the hook either. `pyproject.toml`
   therefore defaults `editable_wheel` to `compat` mode, which writes the
   project root into a plain `.pth` file. Moving the package to a `src/`
   layout would make a static `.pth` setuptools' own default and remove the
   need for that setting.

Static type checkers do not execute `extend_path`, so with two editable
checkouts they see only one `nvmath/` root. A contributing project can cover
its IDE by pointing the type checker's `stubPath` at its own source tree; wheel
installs are unaffected.

## The invariant to keep

- Exactly one distribution, nvmath-python, ships `nvmath/__init__.py`.
- No distribution ships `nvmath/tile/__init__.py`.
- nvmath-python editable installs are path entries (`compat` mode, the default
  set in `pyproject.toml`).

If a second `nvmath/__init__.py` ever appeared, the guide's warning above would
apply for real, since which copy runs would then depend on `sys.path` order.

[pkgutil]: https://packaging.python.org/en/latest/guides/packaging-namespace-packages/#pkgutil-style-namespace-packages
[native]: https://packaging.python.org/en/latest/guides/packaging-namespace-packages/#native-namespace-packages
