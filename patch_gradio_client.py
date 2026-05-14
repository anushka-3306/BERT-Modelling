"""
patch_gradio_client.py — v6 (final stable)
===========================================
Run ONCE before starting app.py:

    python patch_gradio_client.py

Fixes:
1. gradio_client/utils.py — 3 crash points when schema is a bool
2. gradio/routes.py       — REVERTS any bad prior patch, then checks
                            starlette version and auto-downgrades if needed
"""

import importlib.util
import pathlib
import re
import subprocess
import sys


def site_file(package, rel):
    spec = importlib.util.find_spec(package)
    assert spec and spec.origin, "Package not found: " + package
    return pathlib.Path(spec.origin).parent / rel


# ═══════════════════════════════════════════════════════════════════════
# PATCH 1 — gradio_client/utils.py (3 crash points for bool schema)
# ═══════════════════════════════════════════════════════════════════════

utils_path = site_file("gradio_client", "utils.py")
text = utils_path.read_text(encoding="utf-8")
original = text

MARKER_A = "# BERTOPIC_PATCH_A"
if MARKER_A not in text:
    pat_a = re.compile(r'( +)(if "const" in schema:)')
    def guard_a(m):
        ind = m.group(1)
        return (ind + MARKER_A + "\n" +
                ind + "if not isinstance(schema, dict):\n" +
                ind + "    return \"Any\"\n" +
                m.group(0))
    text, na = pat_a.subn(guard_a, text)
    print("[" + ("OK" if na else "WARN") + "]   Patch A: " + str(na) + " occurrence(s)")
else:
    print("[SKIP] Patch A already applied.")

MARKER_B = "# BERTOPIC_PATCH_B"
OLD_B = "f\"str, {_json_schema_to_python_type(schema['additionalProperties'], defs)}\""
NEW_B  = "f\"str, {_json_schema_to_python_type((schema['additionalProperties'] if isinstance(schema, dict) else {}), defs)}\""
if MARKER_B not in text:
    if OLD_B in text:
        text = text.replace(OLD_B, MARKER_B + "\n            " + NEW_B)
        print("[OK]   Patch B applied.")
    else:
        print("[WARN] Patch B: target line not found.")
else:
    print("[SKIP] Patch B already applied.")

MARKER_C = "# BERTOPIC_PATCH_C"
if MARKER_C not in text:
    pat_c = re.compile(r'( +)(raise APIInfoParseError\(f"Cannot parse schema \{schema\}"\))')
    def guard_c(m):
        ind = m.group(1)
        return (ind + MARKER_C + "\n" +
                ind + "if not isinstance(schema, dict):\n" +
                ind + "    return \"Any\"\n" +
                ind + m.group(2))
    text, nc = pat_c.subn(guard_c, text)
    print("[" + ("OK" if nc else "WARN") + "]   Patch C: " + str(nc) + " occurrence(s)")
else:
    print("[SKIP] Patch C already applied.")

if text != original:
    utils_path.write_text(text, encoding="utf-8")
    print("[OK]   Saved utils.py")
else:
    print("[SKIP] utils.py — no changes needed.")


# ═══════════════════════════════════════════════════════════════════════
# PATCH 2 — gradio/routes.py: REVERT any bad prior patch
# The regex-based patch in v5 broke the call by inserting context= in
# the wrong place. We revert it here by restoring the original pattern.
# ═══════════════════════════════════════════════════════════════════════

routes_path = site_file("gradio", "routes.py")
rtext = routes_path.read_text(encoding="utf-8")

BAD_PATCH_MARKER = "# BERTOPIC_PATCH_routes"
if BAD_PATCH_MARKER in rtext:
    # Remove the marker line
    rtext = rtext.replace(BAD_PATCH_MARKER + "\n", "")
    # Revert: context={ back to just { (undo what v5 did wrongly)
    # The bad patch turned:  "index.html",\n        context={
    # back to:               "index.html",\n        {
    rtext = re.sub(r'(TemplateResponse\([^)]*?,\s*)\bcontext=(\{)', r'\1\2', rtext, flags=re.DOTALL)
    routes_path.write_text(rtext, encoding="utf-8")
    print("[OK]   Reverted bad routes.py patch from v5.")
else:
    print("[SKIP] routes.py — no bad patch to revert.")


# ═══════════════════════════════════════════════════════════════════════
# PATCH 3 — Fix Starlette version
# The real fix for the TemplateResponse / Jinja2 unhashable dict error
# is to use the Starlette version Gradio 4.44.1 was built against.
# ═══════════════════════════════════════════════════════════════════════

import starlette
starlette_version = tuple(int(x) for x in starlette.__version__.split(".")[:2])
print("\nDetected starlette==" + starlette.__version__)

if starlette_version > (0, 27):
    print("[FIX]  Downgrading starlette to 0.27.0 (required by gradio 4.44.1)...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "starlette==0.27.0", "--quiet"
    ])
    print("[OK]   starlette downgraded to 0.27.0")
else:
    print("[SKIP] starlette version is already compatible.")

print("\nAll patches applied. Now run:  python app.py")