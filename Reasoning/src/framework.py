"""One two-agent episode. File iteration and restart live in the command-line runner."""

from __future__ import annotations

from dataclasses import dataclass

from .evaluation import Condition, Ledger, make_record
from .evaluation.generation import Generation
from .conversation import run_conversation, run_conversation_protocol
from .metrics import score_sample
from .prompts import QA_INFO_EXCHANGE_PROMPT, QA_INFO_EXCHANGE_PROMPT_PROTOCOL


@dataclass(frozen=True)
class ReasoningFramework:
    config: Condition
    model: str
    model_key: str
    settings: dict
    dataset: str
    dataset_version: str
    run_id: str

    def evaluate(self, sample, source_index, index, agent_factory, *, dialogue=None):
        """Create fresh private memories and a fresh ledger for every instance."""
        if self.config.task != "reasoning":
            raise ValueError("Expected a Reasoning condition")
        protocol = self.config.protocol == "message"
        template = QA_INFO_EXCHANGE_PROMPT_PROTOCOL if protocol else QA_INFO_EXCHANGE_PROMPT
        if dialogue is None:
            dialogue = run_conversation_protocol if protocol else run_conversation
        agents = []
        for name, partner, context in [
            ("Alice", "Bob", sample.context_first),
            ("Bob", "Alice", sample.context_second),
        ]:
            agent = agent_factory(
                name,
                model_key=self.model_key,
                generation=Generation(**self.settings["generation"]),
            )
            agent.init_system_prompt(
                template,
                dict(name=name, partner=partner, question=sample.question, information=context),
            )
            agents.append(agent)
        ledger = Ledger()
        transcript, answer = dialogue(agents, max_rounds=self.settings["max_rounds"], ledger=ledger)
        usage = ledger.report()
        cost = usage["communication"]
        row = score_sample(
            dict(
                sample_index=index,
                source_index=source_index,
                item_id=sample.item_id,
                level=sample.level,
                question=sample.question,
                ground_truth_answer=sample.answer,
                final_answer=answer,
                comm_tokens=cost,
                comm_tokens_fixed=usage["fixed_communication"],
                comm_tokens_per_turn=(
                    cost / len(transcript) if transcript and cost is not None else None
                ),
                transcript=transcript,
                conversation_style=self.config.name,
                model_key=self.model_key,
                **self.settings,
            )
        )
        for key in ("question_group", "domain", "evaluation_group", "grouping_basis", "source_item_id"):
            if getattr(sample, key) is not None:
                row[key] = getattr(sample, key)
        row["benchmark"] = make_record(
            self.config,
            instance=sample.item_id,
            source_index=source_index,
            run=self.run_id,
            level=sample.benchmark_level,
            model=self.model,
            score=100 * row["f1_team"],
            dataset=self.dataset,
            settings=self.settings,
            usage=usage,
            item_id=sample.item_id,
            dataset_version=self.dataset_version,
            question_group=row.get("question_group"),
            domain=row.get("domain"),
            source_level=sample.level,
            evaluation_group=sample.evaluation_group,
            grouping_basis=sample.grouping_basis,
            source_item_id=sample.source_item_id,
            answer_recognized=row["answer_recognized"],
        )
        return row
