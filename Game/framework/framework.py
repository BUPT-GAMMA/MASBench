from .llm import Chat, GeminiChat
from .evaluation.generation import Generation


class ModelConfig:
    model: str
    api_base: str
    api_key: str
    provider: str = "OPENAI"

    generation: Generation | None = None

    def generation_settings(self):
        return self.generation or Generation.resolve(self.model)

    def as_dict(self):
        """Return metadata safe to serialize in experiment logs."""
        return {
            "model": self.model,
            "generation": self.generation_settings().describe(),
            "api_key": "[REDACTED]",
            "provider": getattr(self, "provider", "OPENAI"),
        }


class Framework:

    def __init__(self):
        self.env = None
        self.agents = None
        self.logger = None

    def start(
        self,
        agent_cls,
        env_cls,
        logger_cls,
        env_name,
        num_agents,
        model,
        agent_args=None,
        logger_args=None,
        env_args=None,
    ):
        if agent_args is None:
            agent_args = {}

        if logger_args is None:
            logger_args = {}

        if env_args is None:
            env_args = {}

        if isinstance(model, ModelConfig):
            model = [model for _ in range(num_agents)]
        self.agents = {}
        for i in range(num_agents):
            agent_name = f"Agent_{i}"
            prov = (getattr(model[i], "provider", "OPENAI") or "OPENAI").upper()
            generation = model[i].generation_settings()
            if prov == "GEMINI":
                brain = GeminiChat(model[i].api_key, model=model[i].model, generation=generation)
            else:
                brain = Chat(model[i].api_base, model[i].api_key, model[i].model, generation=generation)
            self.agents[agent_name] = agent_cls(agent_name, brain, **agent_args)

        self.logger = logger_cls(env_name, **logger_args)
        if hasattr(self.logger, "ledger"):
            for name, agent in self.agents.items():
                agent.brain.ledger = self.logger.ledger
                agent.brain.actor = name

        self.env = env_cls(env_name, self.agents, self.logger, **env_args)

        self.env.start()

        return self.env
