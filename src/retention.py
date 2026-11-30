import pandas as pd

def retention_recommendations(customer_frame: pd.DataFrame, probabilities, threshold: float = 0.5):
    """Transparent rule-based suggestions for human review; not causal explanations."""
    rows = []
    for (_, customer), probability in zip(customer_frame.iterrows(), probabilities):
        p = float(probability)
        active = int(customer.get("is_active", 0) or 0)
        products = int(customer.get("prod_count", 0) or 0)
        tenure = float(customer.get("tenure", 0) or 0)
        balance = float(customer.get("acc_balance", 0) or 0)

        if p < threshold:
            band = "Low"
            action = "Continue regular engagement"
            rationale = "Estimated risk is below the configured alert threshold."
            urgency = "Routine"
        else:
            band = "Elevated"
            suggestions, reasons = [], []
            if active == 0:
                suggestions.append("Offer a personal check-in and ask about service friction")
                reasons.append("customer is marked inactive")
            if products <= 1:
                suggestions.append("Review product fit and explain relevant services without pressure")
                reasons.append("customer uses one or fewer products")
            if tenure <= 2:
                suggestions.append("Offer onboarding support and a service check-in")
                reasons.append("customer tenure is relatively short")
            if balance >= 100000:
                suggestions.append("Consider a relationship-manager conversation")
                reasons.append("account balance is relatively high")
            if not suggestions:
                suggestions.append("Conduct a human-led service review and ask about unmet needs")
                reasons.append("elevated model risk; no specific profile-based rule matched")
            band = "Elevated"
            action = "; ".join(suggestions[:2])
            rationale = "; ".join(reasons)
            urgency = "Prioritize review"

        rows.append({
            "risk_band": band,
            "suggested_retention_action": action,
            "review_context": rationale,
            "review_priority": urgency
        })
    return pd.DataFrame(rows)
