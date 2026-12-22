"""LIBERO-PRO helpers: point LIBERO at the swap data, build seeded vectorised envs.

LIBERO reads its paths from $LIBERO_CONFIG_PATH/config.yaml when `libero.libero` is first
imported, so `write_libero_config` must run before any LIBERO import.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

DUMMY_ACTION = [0.0] * 6 + [-1.0]          # wait steps: no motion, gripper open


def write_libero_config(liberopro_data: str | None, config_dir: str) -> str:
    """Write config.yaml (benchmark_root / assets from the installed LIBERO-PRO package; bddl_files /
    init_states from `liberopro_data` if given) and set LIBERO_CONFIG_PATH. Returns the directory."""
    spec = importlib.util.find_spec("libero")
    roots = [Path(p) / "libero" for p in (spec.submodule_search_locations or [])] if spec else []
    roots = [r for r in roots if (r / "__init__.py").exists()]
    if not roots:
        raise ImportError("LIBERO-PRO is not importable: put its checkout on PYTHONPATH")
    root = roots[0]                                                             # .../LIBERO-PRO/libero/libero
    data = Path(liberopro_data).resolve() if liberopro_data else root
    cfg = {"benchmark_root": root, "bddl_files": data / "bddl_files", "init_states": data / "init_files",
           "datasets": root.parent / "datasets", "assets": root / "assets"}
    os.makedirs(config_dir, exist_ok=True)
    with open(os.path.join(config_dir, "config.yaml"), "w") as f:
        f.write("\n".join(f"{k}: {v}" for k, v in cfg.items()) + "\n")
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    return config_dir


def env_factory(bddl_file, resolution: int, seed: int, egl_lock: str):
    """Constructor for one LIBERO env in a spawned worker. EGL context creation is serialised with a
    file lock (concurrent eglInitialize from many workers fails on some drivers); every env is seeded."""
    def make():
        import fcntl
        from libero.libero.envs import OffScreenRenderEnv
        with open(egl_lock, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            env = OffScreenRenderEnv(bddl_file_name=str(bddl_file), camera_heights=resolution, camera_widths=resolution)
        env.seed(seed)
        return env
    return make


def task_init_states(task):
    """LIBERO's get_task_init_states without the torch>=2.6 weights_only failure (the files are pickles)."""
    import torch
    from libero.libero import get_libero_path
    path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    return torch.load(path, weights_only=False)
