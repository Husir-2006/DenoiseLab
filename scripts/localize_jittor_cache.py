"""Optional Jittor compatibility patch for restricted home directories.

Upstream creates ~/.cache/jittor before honoring JITTOR_HOME. Only patch an
isolated virtualenv, so all compilation/config state can stay inside this project.
"""
import importlib.util
import sys
from pathlib import Path

if sys.prefix == sys.base_prefix:
    raise SystemExit('Run with the project virtualenv, never the system Python.')
spec=importlib.util.find_spec('jittor_utils')
if spec is None:raise SystemExit('Install jittor first.')
path=Path(spec.origin)
if Path(sys.prefix).resolve() not in path.resolve().parents:
    raise SystemExit('Refusing to modify a package outside the current virtualenv.')
source=path.read_text(encoding='utf-8')
old='src_path = os.path.join(str(Path.home()),".cache","jittor")'
new='src_path = os.path.join(os.environ.get("JITTOR_HOME", str(Path.home())),".cache","jittor")'
if old in source:
    source=source.replace(old,new,1);print('Patched Jittor config location to honor JITTOR_HOME.')
elif new in source:print('Already patched.')
else:raise SystemExit('Unexpected upstream code; inspect manually, no changes made.')
old_cache='path = os.path.join(path, *dirs)'
new_cache='path = os.environ.get("DENOISELAB_JITTOR_CACHE", os.path.join(path, *dirs))'
if old_cache in source:
    source=source.replace(old_cache,new_cache,1);print('Enabled short project-local compilation cache on Windows.')
elif new_cache not in source:raise SystemExit('Unexpected cache path code; no changes made.')
path.write_text(source,encoding='utf-8')
