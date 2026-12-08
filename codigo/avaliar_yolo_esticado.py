"""Teste de controle da resolucao de entrada (observacao 1.1 da banca).

Pergunta: a vantagem do RT-DETR-L nos objetos pequenos vem do modelo ou dos pixels a mais
que ele recebe por esticar a imagem para 640 x 640?

O que faz: avalia o YOLO26m JA TREINADO (sem retreinar) com a imagem preparada exatamente
como o RT-DETR-L a recebe na Ultralytics 8.4.173: redimensionada direto para um quadrado de
640 x 640, sem manter a proporcao (RTDETRDataset, load_image com rect_mode=False). Todo o
resto e igual a avaliar_teste.py: validador oficial do YOLO, mesmo NMS (iou 0,7), conf 0,001,
ate 300 deteccoes, caixas levadas aos pixels da imagem original e metricas COCO pelo
pycocotools (AP por tamanho medido na imagem original de 1280 x 720).

Cuidado na leitura: o YOLO26m foi treinado com a proporcao mantida e nunca viu imagens
esticadas. Se o AP nos pequenos SUBIR mesmo assim, e um indicio forte de que a resolucao
vertical explica parte da vantagem do RT-DETR-L. Se cair, o teste nao e conclusivo (a
deformacao pode estar atrapalhando) e so um retreino com entrada esticada responderia.

Uso (venv ativado, na pasta C:\\tcc, com avaliar_teste.py e treinar_frcnn.py na mesma pasta):
    python avaliar_yolo_esticado.py
Opcoes uteis: --split val (conferencia rapida), --lote 4 (se faltar memoria).

Saida em C:\\tcc\\controle_esticado_<split>\\ : resumo.txt, coco.csv e previsoes_*.pkl.
Para comparar, reaproveita (se existirem) as previsoes salvas por avaliar_teste.py em
avaliacao_<split>\\previsoes_yolo26m.pkl e previsoes_rtdetr_l.pkl; se nao existirem,
gera as do YOLO26m no modo normal tambem.
"""
import argparse
import csv
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import get_split_fraction
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.utils import colorstr

import avaliar_teste as A

ROTULOS = ["AP", "AP50", "AP75", "AP pequenos", "AP medios", "AP grandes"]


def prever_yolo_esticado(caminho, raiz, split, dev, imgsz, lote):
    """Igual a avaliar_teste.prever_ultra para o YOLO, trocando apenas o dataset de validacao
    pelo do RT-DETR (imagem esticada para imgsz x imgsz, sem lotes retangulares)."""
    m = YOLO(str(caminho))
    out = {}

    class CapturaEsticada(m._smart_load("validator")):
        def build_dataset(self, img_path, mode="val", batch=None):
            # mesmos argumentos de RTDETRValidator.build_dataset (Ultralytics 8.4.173)
            return RTDETRDataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=False,
                hyp=self.args,
                rect=False,
                cache=self.args.cache or None,
                single_cls=self.args.single_cls or False,
                prefix=colorstr(f"{mode} (esticado): "),
                classes=self.args.classes,
                data=self.data,
                fraction=1.0 if self.data.get("complete")
                else get_split_fraction(self.args.fraction, self.args.split or "val"),
            )

        def update_metrics(self, preds, batch):
            for si, pred in enumerate(preds):
                pb = self._prepare_batch(si, batch)
                pn = self.scale_preds({k: v.clone() for k, v in pred.items()}, pb)
                out[Path(pb["im_file"]).name] = (pn["bboxes"].float().cpu().numpy(),
                                                 pn["conf"].float().cpu().numpy(),
                                                 pn["cls"].cpu().numpy().astype(np.int64))
            super().update_metrics(preds, batch)

    r = m.val(validator=CapturaEsticada, data=str(raiz / "data.yaml"), split=split, imgsz=imgsz,
              batch=lote, conf=0.001, iou=0.7, max_det=300, plots=False,
              device=str(dev.index or 0) if dev.type == "cuda" else "cpu",
              verbose=False, project="runs_avaliacao", name=f"yolo_esticado_{split}", exist_ok=True)
    print(f"   validador da Ultralytics (entrada esticada): mAP50-95 = {r.box.map:.4f}", flush=True)
    return out


def obter(arq, gerar):
    if arq.exists():
        print(f"   usando previsoes salvas em {arq}")
        return pickle.loads(arq.read_bytes())
    t0 = time.time()
    p = gerar()
    arq.write_bytes(pickle.dumps(p))
    print(f"   {len(p)} imagens em {time.time() - t0:.0f} s")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\bdd_tcc\data.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--yolo", default=r"treinos\yolo26m_640\weights\best.pt")
    ap.add_argument("--yolo-retreinado", default=None,
                    help=r"pesos do YOLO26m treinado com imagem esticada "
                         r"(ex.: treinos\yolo26m_640_esticado\weights\best.pt); avaliado tambem esticado")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    raiz = Path(args.data).parent
    nomes = list(yaml.safe_load(Path(args.data).read_text())["names"].values())
    if not Path(args.yolo).exists():
        raise SystemExit(f"ERRO: pesos do YOLO26m nao encontrados: {Path(args.yolo).resolve()}")
    saida = Path(f"controle_esticado_{args.split}")
    saida.mkdir(exist_ok=True)
    anterior = Path(f"avaliacao_{args.split}")

    print(f"Conjunto: {args.split} | dispositivo: {dev}")
    gt = A.carregar_gt(raiz, args.split)
    C, ids = A.coco_gt(gt, nomes)

    preds = {}
    print("[YOLO26m, entrada normal (proporcao mantida)]", flush=True)
    arq = anterior / "previsoes_yolo26m.pkl"
    preds["YOLO26m (normal)"] = obter(arq if arq.exists() else saida / "previsoes_yolo26m_normal.pkl",
                                      lambda: A.prever_ultra("yolo", Path(args.yolo), raiz, args.split,
                                                             dev, args.imgsz, args.lote))
    print("[YOLO26m, entrada esticada 640 x 640]", flush=True)
    preds["YOLO26m (esticado)"] = obter(saida / "previsoes_yolo26m_esticado.pkl",
                                        lambda: prever_yolo_esticado(Path(args.yolo), raiz, args.split,
                                                                     dev, args.imgsz, args.lote))
    if args.yolo_retreinado:
        if not Path(args.yolo_retreinado).exists():
            raise SystemExit(f"ERRO: pesos nao encontrados: {Path(args.yolo_retreinado).resolve()}")
        print("[YOLO26m treinado esticado, avaliado esticado]", flush=True)
        preds["YOLO26m (retreinado)"] = obter(saida / "previsoes_yolo26m_retreinado.pkl",
                                              lambda: prever_yolo_esticado(Path(args.yolo_retreinado), raiz,
                                                                           args.split, dev, args.imgsz, args.lote))
    arq = anterior / "previsoes_rtdetr_l.pkl"
    if arq.exists():
        print("[RT-DETR-L, referencia]")
        preds["RT-DETR-L"] = pickle.loads(arq.read_bytes())
    else:
        print(f"   (sem {arq}: o RT-DETR-L fica fora da tabela; os valores dele estao na Tabela 6)")

    linhas, texto = [], [f"Controle da resolucao de entrada - conjunto {args.split}", ""]
    texto.append(f"{'modelo':<22}{'mAP50-95 (Ultra)':>17}" + "".join(f"{r:>13}" for r in ROTULOS))
    for nome, p in preds.items():
        met = A.metricas_ultra(A.estatisticas_por_imagem(p, gt), nomes)
        st, _ = A.metricas_coco(C, ids, p)
        vals = [st[0], st[1], st[2], st[3], st[4], st[5]]
        texto.append(f"{nome:<22}{met.box.map:>17.3f}" + "".join(f"{v:>13.3f}" for v in vals))
        linhas.append([nome, round(met.box.map, 4)] + [round(v, 4) for v in vals])

    por_nome = {l[0]: l for l in linhas}

    def comparar(titulo, a, b):
        if a not in por_nome or b not in por_nome:
            return
        texto.extend(["", f"{titulo} ({a} - {b}):"])
        for i, r in enumerate(ROTULOS):
            d = por_nome[a][2 + i] - por_nome[b][2 + i]
            rel = 100 * d / por_nome[b][2 + i] if por_nome[b][2 + i] else float("nan")
            texto.append(f"   {r:<12} {d:+.3f}  ({rel:+.1f}%)")

    comparar("Variacao do YOLO26m ao receber a imagem esticada sem ter treinado assim",
             "YOLO26m (esticado)", "YOLO26m (normal)")
    comparar("Efeito de treinar e avaliar o YOLO26m com a imagem esticada",
             "YOLO26m (retreinado)", "YOLO26m (normal)")
    comparar("Diferenca restante para o RT-DETR-L com a mesma entrada",
             "RT-DETR-L", "YOLO26m (retreinado)")
    texto += ["", "Leitura:",
              " - 'esticado': YOLO26m treinado com a proporcao mantida e avaliado esticado; uma queda aqui",
              "   nao e conclusiva, porque ele nunca viu imagens esticadas no treino.",
              " - 'retreinado': YOLO26m treinado e avaliado esticado, com a mesma entrada do RT-DETR-L.",
              "   Se o AP pequenos dele se aproximar do RT-DETR-L, a resolucao explica parte da vantagem;",
              "   se ficar perto do normal, a vantagem nos pequenos parece vir mais da arquitetura."]

    (saida / "resumo.txt").write_text("\n".join(texto), encoding="utf-8")
    with open(saida / "coco.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["modelo", "mAP50-95_ultralytics"] + ROTULOS)
        w.writerows(linhas)
    print("\n" + "\n".join(texto))
    print(f"\nArquivos em {saida.resolve()}")


if __name__ == "__main__":
    main()
