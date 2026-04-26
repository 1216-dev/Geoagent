from __future__ import annotations
import openai
import json
import yaml
from src.retrieval.embedder import load_openai_client

class DecompositionAgent:
    def __init__(self, config: dict):
        self.config = config
        self.client = load_openai_client(config)
        self.model = config.get("chat_model", "gpt-4o")

    def run(self, state: dict) -> dict:
        query = state.get("query", "")
        # Use mock response if API key is stubbed
        if hasattr(self.client, "api_key") and self.client.api_key == "YOUR_KEY_HERE":
            state["sub_questions"] = [f"Sub-question for {query}"]
            return state

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a query decomposition expert. Given a spatial reasoning question,\nbreak it into a numbered list of atomic sub-questions that can each be\nanswered by looking up one fact in a scene graph. Return ONLY the numbered\nlist. No preamble, no explanation."},
                    {"role": "user", "content": query}
                ]
            )
            text = resp.choices[0].message.content
            lines = [l.strip() for l in text.split('\n') if l.strip()]
            sub_qs = [l for l in lines if l]
            state["sub_questions"] = sub_qs
        except Exception:
            state["sub_questions"] = [query]
        return state

if __name__ == "__main__":
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    agent = DecompositionAgent(config)
    state = {"query": "What is left of the object behind the table?"}
    state = agent.run(state)
    print(state["sub_questions"])
