"""Grupo 2 da carta (repositorio): troca os tempos preliminares usados pela analise B do
analise_abc.py pelos tempos da medicao final (Tabela de latencia do TCC).

Uso (venv ativado, na pasta C:\\tcc):
    python atualizar_latencia_abc.py
    python analise_abc.py

O que faz:
  - le 6_velocidade\\latencia_gpu_rtx4050_v3\\tempos_por_imagem.csv (medicao final, 3 repeticoes);
  - calcula, para cada modelo e precisao, a mediana e o percentil 95 de cada repeticao e
    toma a mediana das tres, como na Secao 3.6.4;
  - guarda o arquivo antigo como avaliacao_test\\latencia_preliminar.csv e grava o novo
    avaliacao_test\\latencia.csv, no formato que o analise_abc.py le.
Valores esperados (FP32): RT-DETR-L 29,7 / 35,4; YOLO26m 10,4 / 15,5; Faster R-CNN v2 59,6 / 61,6.
"""
import argparse
import csv
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tempos", default=r"6_velocidade\latencia_gpu_rtx4050_v3\tempos_por_imagem.csv")
    ap.add_argument("--teste", default="avaliacao_test")
    args = ap.parse_args()
    tempos = Path(args.tempos)
    if not tempos.exists():
        raise SystemExit(f"ERRO: nao encontrei {tempos.resolve()}. Passe o caminho com --tempos.")

    por_rep = defaultdict(list)
    with open(tempos, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            por_rep[(r["modelo"], r["formato"], r["repeticao"])].append(float(r["ms"]))
    stats = defaultdict(lambda: {"med": [], "p95": []})
    for (modelo, prec, _), v in por_rep.items():
        stats[(modelo, prec)]["med"].append(float(np.median(v)))
        stats[(modelo, prec)]["p95"].append(float(np.percentile(v, 95)))

    ordem = ["RT-DETR-L", "YOLO26m", "Faster R-CNN v2"]
    faltando = [f"{m} {p}" for m in ordem for p in ("FP32", "FP16") if len(stats[(m, p)]["med"]) != 3]
    if faltando:
        raise SystemExit("ERRO: este arquivo nao e o da medicao final (precisa ter os 3 modelos em FP32 e FP16, "
                         f"3 repeticoes cada). Faltando: {', '.join(faltando)}. Nada foi gravado.")
    destino = Path(args.teste) / "latencia.csv"
    if destino.exists():
        backup = destino.with_name("latencia_preliminar.csv")
        if not backup.exists():
            shutil.copy2(destino, backup)
            print(f"Arquivo antigo guardado em {backup}")
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["modelo", "precisao", "mediana_ms", "p95_ms"])
        for modelo in ordem:
            for prec in ("FP32", "FP16"):
                s = stats[(modelo, prec)]
                med, p95 = statistics.median(s["med"]), statistics.median(s["p95"])
                w.writerow([modelo, prec, round(med, 3), round(p95, 3)])
                print(f"{modelo:>16} {prec}: mediana {med:.1f} ms | p95 {p95:.1f} ms ({len(s['med'])} repeticoes)")
    print(f"\nGravado {destino.resolve()}. Agora rode: python analise_abc.py")


if __name__ == "__main__":
    main()
