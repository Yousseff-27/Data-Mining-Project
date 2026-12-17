"""Association rule mining using the Apriori algorithm."""

from __future__ import annotations

from typing import Any
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


def run_apriori(
    basket: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.4,
    min_lift: float = 1.0,
    max_len: int | None = 3,
) -> dict[str, Any]:
    """Run Apriori frequent itemset mining and association rule extraction."""
    if not (0 < min_support <= 1):
        raise ValueError("min_support must be in (0, 1].")
    if not (0 < min_confidence <= 1):
        raise ValueError("min_confidence must be in (0, 1].")
    if basket.empty:
        raise ValueError("Basket matrix is empty.")

    bool_basket = basket.astype(bool)
    frequent_itemsets = apriori(
        bool_basket,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )

    if frequent_itemsets.empty:
        empty_rules = pd.DataFrame(
            columns=["antecedents", "consequents", "support", "confidence", "lift"]
        )
        return {
            "frequent_itemsets": frequent_itemsets,
            "rules": empty_rules,
            "n_itemsets": 0,
            "n_rules": 0,
        }

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )
    if not rules.empty:
        rules = rules[rules["lift"] >= min_lift].copy()
        rules["antecedents_str"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(map(str, s))))
        rules["consequents_str"] = rules["consequents"].apply(lambda s: ", ".join(sorted(map(str, s))))
        rules["rule_label"] = rules["antecedents_str"] + " -> " + rules["consequents_str"]
        rules = rules.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)

    return {
        "frequent_itemsets": frequent_itemsets.sort_values("support", ascending=False).reset_index(drop=True),
        "rules": rules,
        "n_itemsets": int(len(frequent_itemsets)),
        "n_rules": int(len(rules)),
    }
