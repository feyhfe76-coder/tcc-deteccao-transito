"""Bootstrap pareado por grupo do AP por TAMANHO (pycocotools), para o controle da resolucao (item 1.1).

Por que: bootstrap_grupos.py da o intervalo do mAP50-95 geral, calculado com a funcao rapida da
Ultralytics. A pergunta da banca e sobre os objetos PEQUENOS, cujo AP vem do pycocotools
(AP@[IoU 0,50:0,95 | area small], o da Tabela 6). Este script da os intervalos de confianca do AP
geral, pequenos, medios e grandes de cada modelo e das diferencas entre eles, com o MESMO tipo de
sorteio de bootstrap_grupos.py: 2.000 sorteios de grupos de prefixo do nome da imagem, com
reposicao, os mesmos sorteios para todos os modelos (pareado).

Como calcula: o pycocotools compara cada imagem uma unica vez (COCOeval.evaluate). Em cada sorteio,
as comparacoes ja feitas sao reaproveitadas, com cada imagem pesando o numero de vezes em que foi
sorteada, e a curva precisao x revocacao e refeita como em COCOeval.accumulate (101 pontos de
revocacao, ate 100 deteccoes por imagem). Com todas as imagens pesando 1, o resultado e igual ao
do pycocotools; o script confere isso antes de sortear.

Uso (venv ativado, na pasta C:\\tcc, com avaliar_teste.py e treinar_frcnn.py na mesma pasta):
    python bootstrap_tamanhos.py
Previsoes usadas (padrao; mude com --modelo NOME=arquivo.pkl, repetindo a opcao):
    RT-DETR-L            avaliacao_test\\previsoes_rtdetr_l.pkl
    YOLO26m              avaliacao_test\\previsoes_yolo26m.pkl
    YOLO26m retreinado   controle_esticado_test\\previsoes_yolo26m_retreinado.pkl
Saida em C:\\tcc\\bootstrap_tamanhos\\ : resumo.txt, intervalos.csv, diferencas.csv
Usa so o processador (varios nucleos); leva de alguns minutos a cerca de meia hora.
"""
import argparse
import contextlib
import csv
import io
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

AREAS = ["geral", "pequenos", "medios", "grandes"]  # mesma ordem de COCOeval.params.areaRng
PADRAO = [("RT-DETR-L", r"avaliacao_test\previsoes_rtdetr_l.pkl"),
          ("YOLO26m", r"avaliacao_test\previsoes_yolo26m.pkl"),
          ("YOLO26m retreinado", r"controle_esticado_test\previsoes_yolo26m_retreinado.pkl")]
_TAB = None


def avaliar_uma_vez(C, ids, preds):
    """Roda COCOeval.evaluate uma vez e guarda, por (classe, area), as deteccoes de todas as imagens
    ordenadas por confianca, com a imagem de origem, os acertos por limiar de IoU e o numero de
    objetos nao ignorados por imagem. Devolve tambem os stats oficiais (para conferencia)."""
    from pycocotools.cocoeval import COCOeval
    res = []
    for nome, (pb, ps, pc) in preds.items():
        for b, s, c in zip(pb, ps, pc):
            res.append({"image_id": ids[nome], "category_id": int(c) + 1, "score": float(s),
                        "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    with contextlib.redirect_stdout(io.StringIO()):
        D = C.loadRes(res)
        E = COCOeval(C, D, "bbox")
        E.evaluate()
        E.accumulate()
        E.summarize()
    p = E.params
    K, A, I = len(p.catIds), len(p.areaRng), len(p.imgIds)
    T, md = len(p.iouThrs), p.maxDets[-1]
    pos = {img: n for n, img in enumerate(p.imgIds)}
    tab = {}
    for k in range(K):
        for a in range(A):
            sc, im, ok, ig, ngt = [], [], [], [], np.zeros(I)
            for i in range(I):
                e = E.evalImgs[k * A * I + a * I + i]
                if e is None:
                    continue
                n = pos[e["image_id"]]
                ngt[n] = int(np.count_nonzero(e["gtIgnore"] == 0))
                s = np.asarray(e["dtScores"][:md])
                if len(s):
                    sc.append(s)
                    im.append(np.full(len(s), n))
                    ok.append(e["dtMatches"][:, :md] != 0)
                    ig.append(e["dtIgnore"][:, :md].astype(bool))
            if sc:
                sc, im = np.concatenate(sc), np.concatenate(im)
                ok, ig = np.concatenate(ok, axis=1), np.concatenate(ig, axis=1)
                o = np.argsort(-sc, kind="mergesort")
                tab[(k, a)] = (im[o], ok[:, o] & ~ig[:, o], ~ok[:, o] & ~ig[:, o], ngt)
            else:
                tab[(k, a)] = (np.zeros(0, int), np.zeros((T, 0), bool), np.zeros((T, 0), bool), ngt)
    return tab, (K, A, T, np.asarray(p.recThrs)), [float(x) for x in E.stats]


def ap_ponderado(tab, forma, w):
    """AP (media sobre classes, limiares de IoU e 101 pontos de revocacao) por area, com cada imagem
    pesando w[i] (numero de vezes em que foi sorteada). Igual a COCOeval.accumulate quando w = 1."""
    K, A, T, R = forma
    out = []
    for a in range(A):
        por_classe = []
        for k in range(K):
            im, tp, fp, ngt = tab[(k, a)]
            npig = float(np.dot(w, ngt))
            if npig == 0:
                continue  # classe sem objetos nessa area: fica de fora da media, como no pycocotools
            peso = w[im]
            tpc = np.cumsum(tp * peso, axis=1)
            fpc = np.cumsum(fp * peso, axis=1)
            q = np.zeros((T, len(R)))
            for t in range(T):
                ok = (tp[t] | fp[t]) & (peso > 0)  # pontos da curva = deteccoes presentes no sorteio
                rc = tpc[t][ok] / npig
                pr = tpc[t][ok] / np.maximum(tpc[t][ok] + fpc[t][ok], np.spacing(1))
                if not len(rc):
                    continue
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                idx = np.searchsorted(rc, R, side="left")
                v = idx < len(pr)
                q[t, v] = pr[idx[v]]
            por_classe.append(q.mean())
        out.append(float(np.mean(por_classe)) if por_classe else float("nan"))
    return out


def _inicia(tabs, forma, n):
    global _TAB
    _TAB = (tabs, forma, n)


def _avalia(amostra):
    tabs, forma, n = _TAB
    w = np.bincount(amostra, minlength=n).astype(float)
    return [ap_ponderado(t, forma, w) for t in tabs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\bdd_tcc\data.yaml")
    ap.add_argument("--modelo", action="append", default=None, help="NOME=arquivo.pkl (repita a opcao)")
    ap.add_argument("--saida", default="bootstrap_tamanhos")
    ap.add_argument("--sorteios", type=int, default=2000)
    ap.add_argument("--nucleos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    import yaml
    import avaliar_teste as A
    modelos = [tuple(m.split("=", 1)) for m in args.modelo] if args.modelo else PADRAO
    raiz = Path(args.data).parent
    nomes = list(yaml.safe_load(Path(args.data).read_text())["names"].values())
    saida = Path(args.saida)
    saida.mkdir(exist_ok=True)

    print("Lendo rotulos...", flush=True)
    gt = A.carregar_gt(raiz, "test")
    C, ids = A.coco_gt(gt, nomes)
    tabs, texto = [], []
    for nome, arq in modelos:
        arq = Path(arq)
        if not arq.exists():
            raise SystemExit(f"ERRO: nao encontrei {arq.resolve()}")
        print(f"Comparando previsoes com o gabarito: {nome}...", flush=True)
        tab, forma, stats = avaliar_uma_vez(C, ids, pickle.loads(arq.read_bytes()))
        proprio = ap_ponderado(tab, forma, np.ones(len(gt)))
        oficial = [stats[0], stats[3], stats[4], stats[5]]
        dif = max(abs(x - y) for x, y in zip(proprio, oficial))
        texto.append(f"Conferencia {nome}: pycocotools {['%.4f' % x for x in oficial]} | "
                     f"este script {['%.4f' % x for x in proprio]} | maior diferenca {dif:.5f}")
        if dif > 5e-4:
            raise SystemExit("ERRO: o calculo deste script nao reproduziu o pycocotools:\n" + texto[-1])
        tabs.append(tab)
    print("\n".join(texto), flush=True)

    nomes_img = list(gt)  # mesma ordem dos ids do COCO (1..N) e de bootstrap_grupos.py
    grupos = {}
    for i, n in enumerate(nomes_img):
        grupos.setdefault(Path(n).stem.split("-")[0], []).append(i)
    idx_grupos = list(grupos.values())
    rng = np.random.default_rng(0)
    sorteios = [np.concatenate([idx_grupos[g] for g in rng.integers(0, len(idx_grupos), len(idx_grupos))])
                for _ in range(args.sorteios)]

    print(f"Sorteando por grupo ({len(idx_grupos)} grupos, {args.sorteios} sorteios, {args.nucleos} nucleos)...",
          flush=True)
    res = []
    with ProcessPoolExecutor(args.nucleos, initializer=_inicia, initargs=(tabs, forma, len(gt))) as ex:
        for k, r in enumerate(ex.map(_avalia, sorteios, chunksize=10), start=1):
            res.append(r)
            if k % 200 == 0:
                print(f"   {k}/{args.sorteios}", flush=True)
    amostras = np.array(res)  # [sorteio, modelo, area]
    base = np.array([ap_ponderado(t, forma, np.ones(len(gt))) for t in tabs])  # [modelo, area]

    ic = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    nm = [m for m, _ in modelos]
    linhas_ic, linhas_d = [], []
    texto += ["", f"BOOTSTRAP PAREADO POR GRUPO | AP do pycocotools por tamanho | {len(gt)} imagens | "
              f"{len(idx_grupos)} grupos | {args.sorteios} sorteios", "",
              "=== AP e intervalo de confianca de 95% ==="]
    texto.append(f"{'modelo':>20}" + "".join(f"{a:>26}" for a in AREAS))
    for j, m in enumerate(nm):
        cel = []
        for a, area in enumerate(AREAS):
            lo, hi = ic(amostras[:, j, a])
            cel.append(f"{base[j, a]:.3f} [{lo:.3f}; {hi:.3f}]")
            linhas_ic.append([m, area, round(base[j, a], 4), round(lo, 4), round(hi, 4)])
        texto.append(f"{m:>20}" + "".join(f"{c:>26}" for c in cel))
    texto += ["", "=== Diferencas (A - B) ===",
              f"{'A - B':>44}{'area':>10}{'diferenca':>11}{'IC95':>22}{'P(A>B)':>9}  conclusao"]
    for i in range(len(nm)):
        for j in range(len(nm)):
            if i == j:
                continue
            for a, area in enumerate(AREAS):
                d = amostras[:, i, a] - amostras[:, j, a]
                lo, hi = ic(d)
                p = float((d > 0).mean())
                if base[i, a] - base[j, a] < 0:
                    continue  # mostra cada par uma vez, na ordem em que a diferenca e positiva
                concl = "diferenca significativa" if lo > 0 or hi < 0 else "IC inclui zero"
                linhas_d.append([nm[i], nm[j], area, round(base[i, a] - base[j, a], 4), round(lo, 4),
                                 round(hi, 4), p, concl])
                texto.append(f"{nm[i] + ' - ' + nm[j]:>44}{area:>10}{base[i, a] - base[j, a]:>+11.3f}"
                             f"   [{lo:+.3f}; {hi:+.3f}]{p:>9.3f}  {concl}")
    texto += ["", f"P(A>B) = fracao dos {args.sorteios} sorteios em que A superou B.",
              "AP 'geral' = AP@[IoU 0,50:0,95 | all] do pycocotools (pode diferir na 3a casa do mAP50-95 da Ultralytics)."]

    (saida / "resumo.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    with open(saida / "intervalos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["modelo", "area", "AP", "ic95_inf", "ic95_sup"])
        w.writerows(linhas_ic)
    with open(saida / "diferencas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["modelo_A", "modelo_B", "area", "diferenca", "ic95_inf", "ic95_sup", "P_A_maior_B", "conclusao"])
        w.writerows(linhas_d)
    print("\n" + "\n".join(texto))
    print(f"\nSalvo em {saida.resolve()}")


if __name__ == "__main__":
    main()
