"""Compara la corrida original (repo) con la de verificación en un Colab nuevo.

Salida en formato largo: una fila por (comparación, modelo, condición de prueba, método, métrica).

Uso:
    python scripts/compare_runs.py outputs <carpeta_outputs_de_la_otra_corrida> \
        outputs/results/reproducibility_check.csv
"""

import sys
from pathlib import Path

import pandas as pd

original, rerun, out_csv = (Path(p) for p in sys.argv[1:4])
rows = []


def add(comparison, train, test, method, metric, a, b):
    rows.append(
        {
            "comparison": comparison,
            "train_condition": train,
            "test_condition": test,
            "method": method,
            "metric": metric,
            "original": a,
            "rerun": b,
            "diff": b - a,
        }
    )


# 1) Tablas principales: cada método en su condición (para el DAE, el modelo de esa condición
#    con ruido simulado; con ruido real, el mejor de los seis en cada nivel).
for name, comparison in [
    ("table_main_synthetic.csv", "tabla_principal_sintetico"),
    ("table_real_noise.csv", "tabla_ruido_real_mejor_dae"),
]:
    a = pd.read_csv(original / "results" / name)
    b = pd.read_csv(rerun / "results" / name)
    m = a.merge(b, on=["condition", "method"], suffixes=("_a", "_b"))
    for _, r in m.iterrows():
        if "train_condition_a" in m:
            train = (
                r["train_condition_a"]
                if r["train_condition_a"] == r["train_condition_b"]
                else f"{r['train_condition_a']} -> {r['train_condition_b']}"
            )
        else:
            train = r["condition"] if r["method"] == "DAE" else "-"
        for metric in ("psnr", "ssim"):
            add(
                comparison,
                train,
                r["condition"],
                r["method"],
                metric,
                r[f"{metric}_mean_a"],
                r[f"{metric}_mean_b"],
            )

# 2) Matrices: cada uno de los seis DAE frente a todas las condiciones de prueba.
for name, comparison, metric in [
    ("matrix_generalization_psnr.csv", "matriz_generalizacion", "psnr"),
    ("matrix_generalization_ssim.csv", "matriz_generalizacion", "ssim"),
    ("matrix_real_psnr.csv", "matriz_ruido_real", "psnr"),
]:
    a = pd.read_csv(original / "results" / name, index_col=0)
    b = pd.read_csv(rerun / "results" / name, index_col=0)
    for train in a.index:
        for test in a.columns:
            add(comparison, train, test, "DAE", metric, a.loc[train, test], b.loc[train, test])

df = pd.DataFrame(rows)
df[["original", "rerun", "diff"]] = df[["original", "rerun", "diff"]].round(4)
df.to_csv(out_csv, index=False, encoding="utf-8")

summary = df.assign(abs_diff=df["diff"].abs(), is_dae=df["method"] == "DAE")
print(summary.groupby(["comparison", "is_dae", "metric"])["abs_diff"].max())
