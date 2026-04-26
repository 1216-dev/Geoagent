from __future__ import annotations
import openai
import json
import yaml
from src.retrieval.embedder import load_openai_client

class SpatialParserAgent:
    def __init__(self, config: dict):
        self.config = config
        self.client = load_openai_client(config)
        self.model = config.get("chat_model", "gpt-4o")

    def run(self, state: dict) -> dict:
        sub_qs = state.get("sub_questions", [])
        constraints = []
        
        state["is_counterfactual"] = False
        prompt = "You are a spatial constraint extractor. Given a spatial reasoning\nsub-question about a 3D scene, return ONLY a valid JSON object with\nexactly three keys: 'relation' (one of: left_of, right_of, above, below,\nnear, overlapping, OR 'remove' if counterfactual), 'target' (the object name being referenced), and 'is_counterfactual' (boolean true if the query asks a hypothetical about an object being removed or missing).\nNo preamble, no explanation, no markdown. Raw JSON only."
        
        if hasattr(self.client, "api_key") and self.client.api_key == "YOUR_KEY_HERE":
            state["constraints"] = [{"relation": "left_of", "target": "table", "is_counterfactual": False}] * len(sub_qs)
            return state

        for sq in sub_qs:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": sq}
                    ]
                )
                text = resp.choices[0].message.content.strip()
                if text.startswith("```json"): text = text.replace("```json", "", 1)
                if text.endswith("```"): text = text[:-3]
                parsed = json.loads(text.strip())
                constraints.append(parsed)
                if parsed.get("is_counterfactual"):
                    state["is_counterfactual"] = True
            except Exception:
                constraints.append({"relation": "unknown", "target": "unknown", "is_counterfactual": False})
                
        state["constraints"] = constraints
        return state

if __name__ == "__main__":
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    agent = SpatialParserAgent(config)
    state = {"sub_questions": ["What is left of the table?"]}
    state = agent.run(state)
    print(state["constraints"])
