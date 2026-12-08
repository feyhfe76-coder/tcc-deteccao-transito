"""Latencia do YOLO26m treinado com a imagem esticada (controle da observacao 1.1 da banca).

Mede, NA MESMA SESSAO e com o MESMO protocolo de medir_latencia.py (lote 1, conf 0,25, ate 300
deteccoes, imagem ja na memoria, aquecimento de 20 imagens, pre-aquecimento da GPU, rodizio da
ordem e pausas entre modelos), tres modelos:
    RT-DETR-L                 (treino original)
    YOLO26m                   (treino original, proporcao mantida)
    YOLO26m esticado          (retreinado com a imagem esticada para 640 x 640)
O Faster R-CNN v2 fica de fora (nao participa desta comparacao) para encurtar a medicao.

Para o YOLO26m esticado, o cronometro inclui o redimensionamento da imagem direto para 640 x 640
(cv2.resize com INTER_LINEAR, o mesmo que a Ultralytics usa para esticar no RT-DETR-L) e a volta
das caixas para o tamanho original; o resto e a mesma chamada predict do YOLO26m. Este arquivo nao
altera medir_latencia.py: ele o importa e so acrescenta o terceiro modelo.

Uso (venv ativado, na pasta C:\\tcc, com medir_latencia.py na mesma pasta; notebook NA TOMADA e no
MESMO modo de energia da medicao original):
    python medir_latencia_esticado.py --imagens C:\\bdd_tcc\\images\\test --device cuda --repeticoes 3 --rotulo gpu_rtx4050_esticado
Estimar o tempo antes:  ... --estimar
Outros pesos:           ... --yolo-esticado caminho\\best.pt
Saida em latencia_<rotulo>\\ (mesmos arquivos de medir_latencia.py).
"""
import argparse
import sys
from pathlib import Path

import cv2
import torch

import medir_latencia as ML

PESOS_PADRAO = Path("treinos/yolo26m_640_esticado/weights/best.pt")


def _valor_opcao(nome, padrao):
    """Retira --yolo-esticado da linha de comando (o parser de medir_latencia.py nao o conhece)."""
    if nome in sys.argv:
        i = sys.argv.index(nome)
        valor = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return Path(valor)
    return padrao


def main():
    pesos = _valor_opcao("--yolo-esticado", PESOS_PADRAO)
    if not pesos.exists():
        raise SystemExit(f"ERRO: pesos do YOLO26m esticado nao encontrados: {pesos.resolve()}")

    ML.MODELOS = [("RT-DETR-L", "rtdetr", "rtdetr_l.pt"), ("YOLO26m", "yolo", "yolo26m.pt"),
                  ("YOLO26m esticado", "yolo_esticado", "yolo26m_esticado.pt")]
    ML.PADRAO["yolo_esticado"] = pesos

    carregar_original = ML.carregar

    def carregar(tipo, caminho, dev, imgsz):
        if tipo != "yolo_esticado":
            return carregar_original(tipo, caminho, dev, imgsz)
        from ultralytics import YOLO
        m = YOLO(str(caminho))

        def prever(im, meia):
            h, w = im.shape[:2]
            quadrada = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            extra = {"half": True} if meia else {}
            r = m.predict(quadrada, imgsz=imgsz, conf=0.25, max_det=300, device=dev, verbose=False, **extra)[0]
            escala = torch.tensor([w / imgsz, h / imgsz, w / imgsz, h / imgsz], device=r.boxes.xyxy.device)
            return r.boxes.xyxy * escala, r.boxes

        def f(im, meia):
            return prever(im, meia)[0].cpu()

        def completa(im, meia):
            xyxy, b = prever(im, meia)
            return (xyxy.float().cpu().numpy(), b.conf.float().cpu().numpy(),
                    b.cls.cpu().numpy().astype(int))
        return f, completa, m

    ML.carregar = carregar

    # medir_latencia.main() procura os pesos de cada modelo em args.<tipo>; acrescenta o novo tipo
    parse_original = argparse.ArgumentParser.parse_args

    def parse_args(self, *a, **k):
        ns = parse_original(self, *a, **k)
        ns.yolo_esticado = str(pesos)
        return ns

    argparse.ArgumentParser.parse_args = parse_args
    print(">>> Latencia: RT-DETR-L, YOLO26m e YOLO26m esticado (mesmo protocolo de medir_latencia.py).")
    ML.main()


if __name__ == "__main__":
    main()
