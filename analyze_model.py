"""Utility script to inspect feature importances of the trained RandomForest model.

Assumptions:
  - The training script engineered features in the order:
       [means..., stds..., mins..., maxs...] for each original per-timestamp feature.
  - Number of base (per-timestep) features can be inferred by dividing total feature length by 4.
"""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

MODEL_PATH = Path('outputs/final_optimized_model.joblib')

def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}")
    return joblib.load(path)

def build_engineered_feature_names(total_features: int):
    if total_features % 4 != 0:
        # Fallback generic names
        return [f'f_{i}' for i in range(total_features)]
    base_count = total_features // 4
    stats = ['mean','std','min','max']
    names = []
    for stat in stats:
        for i in range(base_count):
            names.append(f'feat{i}_{stat}')
    return names

def main():
    print("--- Analyzing Final Model ---")
    model = load_model(MODEL_PATH)
    if not hasattr(model, 'feature_importances_'):
        print("Model does not expose feature_importances_ (not a tree-based model).")
        return
    importances = model.feature_importances_
    feature_names = build_engineered_feature_names(len(importances))
    df = pd.DataFrame({'feature': feature_names, 'importance': importances}) \
            .sort_values('importance', ascending=False)
    top_n = 20 if len(df) >= 20 else len(df)
    print(f"\nTop {top_n} Most Important Features:")
    print(df.head(top_n).to_string(index=False))

    # Plot
    plt.figure(figsize=(9, 10))
    plt.title(f'Top {top_n} Feature Importances')
    plt.barh(df.head(top_n)['feature'], df.head(top_n)['importance'])
    plt.gca().invert_yaxis()
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")