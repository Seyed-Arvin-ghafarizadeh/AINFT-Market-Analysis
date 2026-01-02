import json
import re
import time
import logging
import requests
import dspy

# =============================
# Insert your DeepSeek API key here
# =============================
DEEPSEEK_API_KEY = "-----------paste your key here----------"  # <-- Replace with your key

# =============================
# Logging configuration
# =============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("AINFT-Agent")

# =============================
# DeepSeek LM Wrapper
# =============================
class DeepSeekLM(dspy.LM):
    def __init__(self, api_key, model="deepseek-chat", api_base="https://api.deepseek.com", max_tokens=800):
        super().__init__(model=model)
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.max_tokens = max_tokens
        self.session = requests.Session()
        self.session.trust_env = False

    def __call__(self, prompt=None, messages=None, **kwargs):
        if prompt and not messages:
            messages = [{"role": "user", "content": prompt}]

        payload = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens)
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        response = self.session.post(
            f"{self.api_base}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 401:
            raise RuntimeError("❌ DeepSeek API Unauthorized – check your API key & permissions")

        response.raise_for_status()
        data = response.json()
        return [data["choices"][0]["message"]["content"]]

# =============================
# Configure DSPy
# =============================
lm = DeepSeekLM(api_key=DEEPSEEK_API_KEY)
dspy.settings.configure(lm=lm)
logger.info("✅ DeepSeek LM configured successfully")

# =============================
# DSPy Signatures
# =============================
class MarketSizeSignature(dspy.Signature):
    context = dspy.InputField()
    bottom_up = dspy.OutputField()
    top_down = dspy.OutputField()
    assumptions = dspy.OutputField()

class ValueDriversSignature(dspy.Signature):
    context = dspy.InputField()
    value_drivers = dspy.OutputField()

class TokenomicsSignature(dspy.Signature):
    context = dspy.InputField()
    tokenomics = dspy.OutputField()

class CommunitySignature(dspy.Signature):
    context = dspy.InputField()
    community_engagement = dspy.OutputField()

class RegulatorySignature(dspy.Signature):
    context = dspy.InputField()
    regulatory_risks = dspy.OutputField()

# =============================
# Market Validation Engine
# =============================
class MarketValidationEngine:
    def validate(self, bottom_up, top_down, assumptions):
        bu = self._to_number(bottom_up)
        td = self._to_number(top_down)

        base = round((bu + td) / 2, 2)
        low = round(min(bu, td) * 0.7, 2)
        high = round(max(bu, td) * 1.3, 2)

        convergence = min(bu, td) / max(bu, td) if max(bu, td) else 0
        assumption_quality = 0.7 if len(assumptions) > 120 else 0.4
        stability = 1 - ((high - low) / max(high, 1))

        confidence = round(
            0.4 * convergence +
            0.3 * assumption_quality +
            0.3 * stability,
            2
        )

        return {
            "market_range_usd_billions": {
                "low": low,
                "base": base,
                "high": high
            },
            "confidence_score": confidence,
            "trust_verdict": self._verdict(confidence)
        }

    def _to_number(self, text):
        nums = re.findall(r"\d+\.?\d*", text.replace(",", ""))
        return float(nums[0]) if nums else 0

    def _verdict(self, score):
        if score >= 0.75:
            return "High confidence – VC-grade & investment defensible"
        elif score >= 0.55:
            return "Medium confidence – suitable for strategy & planning"
        else:
            return "Low confidence – directional insight only"

# =============================
# AI-NFT Evaluation Agent
# =============================
class AINFTEvaluationAgent(dspy.Module):
    def __init__(self):
        super().__init__()
        self.market = dspy.ChainOfThought(MarketSizeSignature)
        self.value = dspy.ChainOfThought(ValueDriversSignature)
        self.tokenomics = dspy.ChainOfThought(TokenomicsSignature)
        self.community = dspy.ChainOfThought(CommunitySignature)
        self.regulatory = dspy.ChainOfThought(RegulatorySignature)
        self.validator = MarketValidationEngine()

    def forward(self, context):
        logger.info("Running AI-NFT Market Evaluation")

        # Step 1: Market sizing
        market_output = self.market(context=context)
        validation = self.validator.validate(
            market_output.bottom_up,
            market_output.top_down,
            market_output.assumptions
        )

        return {
            "market_sizing": {
                "bottom_up": market_output.bottom_up,
                "top_down": market_output.top_down,
                "assumptions": market_output.assumptions
            },
            "market_validation": validation,
            "value_drivers": self.value(context=context).value_drivers,
            "tokenomics": self.tokenomics(context=context).tokenomics,
            "community_engagement": self.community(context=context).community_engagement,
            "regulatory_risks": self.regulatory(context=context).regulatory_risks,
            "evaluation_summary": {
                "methodology": [
                    "Bottom-up user anchored modeling",
                    "Top-down market constraint",
                    "Scenario-based stress testing",
                    "Confidence-weighted reconciliation"
                ],
                "trust_level": validation["trust_verdict"],
                "confidence_score": validation["confidence_score"],
                "recommended_usage": self._usage(validation["confidence_score"])
            },
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }

    def _usage(self, score):
        if score >= 0.75:
            return ["VC investment", "DAO governance", "Token launch"]
        elif score >= 0.55:
            return ["Market strategy", "Product planning"]
        else:
            return ["Exploratory research"]

# =============================
# Main execution
# =============================
if __name__ == "__main__":
    context = (
        "Evaluate AI-NFT token adoption potential in gaming and digital art, "
        "including market size, value drivers, tokenomics, community engagement, and regulatory risks"
    )

    agent = AINFTEvaluationAgent()
    try:
        result = agent(context=context)
        print("\n================ FINAL AI-NFT MARKET EVALUATION ================\n")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        print(json.dumps({
            "error": str(e),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }, indent=2))
