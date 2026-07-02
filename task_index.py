"""Registry of which domains expose which tasks.

Single source of truth used by ``task_factory.make`` to validate requests and
to advertise the available domains/tasks. Add a new entry here whenever a new
domain module is added under ``domains/``.
"""

TASK_INDEX = {
    "cheetah": ["run_backward", "flip", "flip_backward"],
}
