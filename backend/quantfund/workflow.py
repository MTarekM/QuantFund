from .agents import AgentRegistry
from .models import AgentTask, TaskStatus


class ResearchOrchestrator:
    """A deterministic task runner. It records specialist outputs; it does not trade."""

    def __init__(self, store=None):
        self.registry = AgentRegistry()
        self.store = store
        self.tasks: dict[str, AgentTask] = {
            task.id: task for task in store.list_tasks()
        } if store else {}

    def create_task(self, task: AgentTask) -> AgentTask:
        self.registry.get(task.assigned_agent)
        task.audit.append({"event": "task_created", "status": task.status.value})
        self.tasks[task.id] = task
        if self.store:
            self.store.save_task(task)
        return task

    def run_task(self, task_id: str) -> AgentTask:
        task = self.tasks[task_id]
        if task.status not in {TaskStatus.QUEUED, TaskStatus.FAILED}:
            raise ValueError(f"Task cannot run from status {task.status.value}")
        task.status = TaskStatus.RUNNING
        task.audit.append({"event": "task_started"})
        if self.store:
            self.store.save_task(task)
        try:
            agent = self.registry.get(task.assigned_agent)
            task.result = agent.run({"objective": task.objective, "symbols": task.symbols,
                                     "market": task.market.value if task.market else None,
                                     "timeframe": task.timeframe.value if task.timeframe else None})
            task.status = TaskStatus.REVIEW
            task.audit.append({"event": "agent_completed", "status": task.status.value})
        except Exception as exc:
            task.status = TaskStatus.FAILED
            task.result = {"error": str(exc)}
            task.audit.append({"event": "agent_failed"})
        if self.store:
            self.store.save_task(task)
        return task
