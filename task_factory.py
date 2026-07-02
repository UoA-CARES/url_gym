"""Task factory for the url_gym environments.

``make(domain, task, extra_kwargs=None)`` dispatches to the per-domain module
under ``domains/`` and returns a wrapped environment exposing the standalone
interface consumed by the CARES-side ``SARLEnvironment`` wrapper (see
``dmc_environment.DMCEnvironment`` and the ``drone_gym`` convention):
``min_action_value``, ``max_action_value``, ``observation_space``, ``action_num``,
``sample_action``, ``set_seed``, ``reset``, ``step``, ``grab_frame`` and
``get_overlay_info``.

``domain`` and ``task`` are the core arguments; ``extra_kwargs`` is an optional
backup dict forwarded to the domain's task builder. Domains are not assumed to be
dm_control-backed — each domain owns how its environment is built.

Available domains/tasks are declared in ``task_index.TASK_INDEX``.
"""

import importlib

try:  # imported as part of a package (e.g. ``from url_gym import task_factory``)
    from .task_index import TASK_INDEX
except ImportError:  # executed with the repo root on sys.path
    from task_index import TASK_INDEX


def _import_domain(domain):
    """Import the ``domains.<domain>`` module, package-relative when possible."""
    if __package__:
        return importlib.import_module(f".domains.{domain}", __package__)
    return importlib.import_module(f"domains.{domain}")


def make(domain, task, extra_kwargs=None):
    """Builds the requested environment and returns the wrapped env."""
    if domain not in TASK_INDEX:
        raise ValueError(
            f"Unknown domain '{domain}'. Available: {list(TASK_INDEX)}")
    if task not in TASK_INDEX[domain]:
        raise ValueError(
            f"Unknown task '{task}' for domain '{domain}'. "
            f"Available: {TASK_INDEX[domain]}")

    module = _import_domain(domain)
    return module.make(task, extra_kwargs=extra_kwargs)
