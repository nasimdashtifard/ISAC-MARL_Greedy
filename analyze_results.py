#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def load_csv(path):
    if not Path(path).exists():
        print(f"[warn] missing {path}")
        return None
    df = pd.read_csv(path)
    # Normalize column names (strip spaces, consistent case)
    df.columns = [c.strip() for c in df.columns]
    return df

def summarize(tag, df):
    if df is None or df.empty:
        return {"tag": tag, "rows": 0}
    last = df.tail(10)
    out = {
        "tag": tag,
        "rows": int(len(df)),
        "last_rows": int(len(last)),
    }
    # Always present in the new env
    for col in ["sumSE", "meanSE", "maxSE", "servedUEs"]:
        if col in df.columns:
            out[f"{col}_mean"] = float(last[col].mean())
    # Optional in new env: sumSense
    if "sumSense" in df.columns:
        out["sumSense_mean"] = float(last["sumSense"].mean())
    # Backward-compat: if old env had minSE, include it; if not, skip
    if "minSE" in df.columns:
        out["minSE_mean"] = float(last["minSE"].mean())
    return out

def main():
    rl = load_csv("env_metrics_rl.csv")
    gr = load_csv("env_metrics_greedy.csv")

    print(summarize("RL", rl))
    print(summarize("Greedy", gr))

    # Plot sumSE convergence if available
    if rl is not None and "sumSE" in rl.columns:
        plt.figure()
        plt.plot(rl["step"], rl["sumSE"], label="RL sumSE")
        if gr is not None and "sumSE" in gr.columns:
            plt.plot(gr["step"], gr["sumSE"], label="Greedy sumSE")
        plt.xlabel("step")
        plt.ylabel("sumSE")
        plt.title("sumSE convergence")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("sumSE_convergence.png")
        plt.close()

    # Plot sumSense convergence if present (new ISAC env)
    have_rl_sense = (rl is not None and "sumSense" in rl.columns)
    have_gr_sense = (gr is not None and "sumSense" in gr.columns)
    if have_rl_sense or have_gr_sense:
        plt.figure()
        if have_rl_sense:
            plt.plot(rl["step"], rl["sumSense"], label="RL sumSense")
        if have_gr_sense:
            plt.plot(gr["step"], gr["sumSense"], label="Greedy sumSense")
        plt.xlabel("step")
        plt.ylabel("sumSense")
        plt.title("sumSense convergence")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("sumSense_convergence.png")
        plt.close()

if __name__ == "__main__":
    main()

