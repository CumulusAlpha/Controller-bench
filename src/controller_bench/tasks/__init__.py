"""Task plugin API. Importing this package does not load any benchmark tasks."""

from .base import BaseTask, get_task, list_tasks, register_task

__all__ = ["BaseTask", "get_task", "list_tasks", "register_task"]
