from abc import ABC, abstractmethod


class BaseAgent(ABC):
    agent_id: str
    name: str
    mandate: str

    @abstractmethod
    def run(self, context: dict) -> dict:
        """Return a structured result. Agents must not execute orders."""
        raise NotImplementedError

    def envelope(self, result: dict) -> dict:
        return {
            "agent_id": self.agent_id,
            "agent_name": self.name,
            "mandate": self.mandate,
            "result": result,
            "execution_authority": "none",
        }
