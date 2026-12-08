"""Item 1.6 da banca: exatidao dos tres modelos em FP16, comparada com a FP32 ja publicada.

Uso (venv ativado, na pasta C:\\tcc, com avaliar_teste.py e treinar_frcnn.py na mesma pasta):
    python medir_map_fp16.py

O que faz:
  - gera as previsoes do teste em FP16, com o MESMO procedimento do avaliar_teste.py
    (validador oficial da Ultralytics com conf 0,001, iou 0,7, max_det 300; no Faster R-CNN,
    o mesmo carregador, com torch.autocast em FP16, igual a medicao de latencia em FP16);
  - le as previsoes FP32 ja salvas em avaliacao_test\\previsoes_*.pkl (as da Tabela de resultados);
  - calcula, para FP32 e FP16, o mAP50-95 e o mAP50 (codigo da Ultralytics) e a AP por tamanho
    (pycocotools), e mostra a diferenca.
Saida: avaliacao_fp16_test\\resumo.txt e previsoes_*_fp16.pkl
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import RTDETR, YOLO

import avaliar_teste as A
import treinar_frcnn as F


def prever_ultra_fp16(tipo, caminho, raiz, split, dev, imgsz, lote):
    m = (RTDETR if tipo == "rtdetr" else YOLO)(str(caminho))
    out = {}

    class Captura(m._smart_load("validator")):
        def update_metrics(self, preds, batch):
            for si, pred in enumerate(preds):
                pb = self._prepare_batch(si, batch)
                pn = self.scale_preds({k: v.clone() for k, v in pred.items()}, pb)
                out[Path(pb["im_file"]).name] = (pn["bboxes"].float().cpu().numpy(),
                                                 pn["conf"].float().cpu().numpy(),
                                                 pn["cls"].cpu().numpy().astype(np.int64))
            super().update_metrics(preds, batch)

    r = m.val(validator=Captura, data=str(raiz / "data.yaml"), split=split, imgsz=imgsz,
              batch=lote, conf=0.001, iou=0.7, max_det=300, plots=False, half=True,
              device=str(dev.index or 0), verbose=False,
              project="runs_avaliacao", name=f"{tipo}_{split}_fp16", exist_ok=True)
    print(f"   validador da Ultralytics em FP16: mAP50-95 = {r.box.map:.4f}", flush=True)
    return out


@torch.no_grad()
def prever_frcnn_fp16(caminho, raiz, split, dev, lote, workers):
    m, ck = A.carregar_frcnn(caminho, dev)
    dl = F.carregador(F.BDDYolo(raiz, split, ck["imgsz"], treino=False), lote, workers, False)
    out = {}
    for imgs, _, metas in dl:
        imgs, _ = F.para_gpu(imgs, None, dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            saidas = m(imgs)
        for o, meta in zip(saidas, metas):
            out[meta["nome"]] = ((o["boxes"].float().cpu() / meta["escala"]).numpy().astype(np.float32),
                                 o["scores"].float().cpu().numpy().astype(np.float32),
                                 (o["labels"].cpu() - 1).numpy().astype(np.int64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\bdd_tcc\data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--rtdetr", default=r"treinos\rtdetr_l_640\weights\best.pt")
    ap.add_argument("--yolo", default=r"treinos\yolo26m_640\weights\best.pt")
    ap.add_argument("--frcnn", default=r"treinos\frcnn_r50v2_640_passos\best.pt")
    ap.add_argument("--fp32", default=None, help="pasta com as previsoes FP32 (padrao avaliacao_<split>)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("ERRO: FP16 so faz sentido na placa de video, e o CUDA nao esta disponivel.")
    dev = torch.device("cuda")
    raiz = Path(args.data).parent
    nomes = list(yaml.safe_load(Path(args.data).read_text())["names"].values())
    pasta32 = Path(args.fp32 or f"avaliacao_{args.split}")
    saida = Path(f"avaliacao_fp16_{args.split}")
    saida.mkdir(exist_ok=True)
    modelos = {"RT-DETR-L": ("rtdetr", Path(args.rtdetr), "rtdetr_l"),
               "YOLO26m": ("yolo", Path(args.yolo), "yolo26m"),
               "Faster R-CNN v2": ("frcnn", Path(args.frcnn), "frcnn_r50v2")}

    gt = A.carregar_gt(raiz, args.split)
    C, ids = A.coco_gt(gt, nomes)
    linhas = [f"EXATIDAO EM FP32 x FP16 | conjunto '{args.split}' | {len(gt)} imagens", "",
              f"{'modelo':>16} {'precisao':>8} {'mAP50-95':>9} {'mAP50':>7} {'AP_peq':>7} {'AP_med':>7} {'AP_gra':>7}"]
    for nome, (tipo, cam, slug) in modelos.items():
        arq32 = pasta32 / f"previsoes_{slug}.pkl"
        if not arq32.exists():
            raise SystemExit(f"ERRO: previsoes FP32 nao encontradas: {arq32.resolve()}")
        p32 = pickle.loads(arq32.read_bytes())
        arq16 = saida / f"previsoes_{slug}_fp16.pkl"
        if arq16.exists():
            print(f"[{nome}] usando previsoes FP16 salvas em {arq16}")
            p16 = pickle.loads(arq16.read_bytes())
        else:
            print(f"[{nome}] gerando previsoes em FP16...", flush=True)
            t0 = time.time()
            p16 = (prever_frcnn_fp16(cam, raiz, args.split, dev, args.lote, args.workers) if tipo == "frcnn"
                   else prever_ultra_fp16(tipo, cam, raiz, args.split, dev, args.imgsz, args.lote))
            arq16.write_bytes(pickle.dumps(p16))
            print(f"   {len(p16)} imagens em {time.time() - t0:.0f} s")
        res = {}
        for prec, p in (("FP32", p32), ("FP16", p16)):
            b = A.metricas_ultra(A.estatisticas_por_imagem(p, gt), nomes).box
            st, _ = A.metricas_coco(C, ids, p)
            res[prec] = (b.map, b.map50, st[3], st[4], st[5])
            linhas.append(f"{nome:>16} {prec:>8} {b.map:>9.4f} {b.map50:>7.4f} {st[3]:>7.4f} {st[4]:>7.4f} {st[5]:>7.4f}")
        d = [res["FP16"][i] - res["FP32"][i] for i in range(5)]
        linhas.append(f"{'':>16} {'FP16-32':>8} {d[0]:>+9.4f} {d[1]:>+7.4f} {d[2]:>+7.4f} {d[3]:>+7.4f} {d[4]:>+7.4f}")
        linhas.append("")
    linhas.append("mAP50-95 e mAP50: codigo da Ultralytics (como na Tabela de resultados). "
                  "AP por tamanho: pycocotools.")
    texto = "\n".join(linhas)
    (saida / "resumo.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto + f"\n\nSalvo em {(saida / 'resumo.txt').resolve()}")


if __name__ == "__main__":
    main()
