"""Retreino de controle do YOLO26m com a imagem esticada para 640 x 640 (observacao 1.1 da banca).

Objetivo: separar o efeito da resolucao de entrada do efeito da arquitetura nos objetos
pequenos. O RT-DETR-L recebe a imagem redimensionada direto para um quadrado de 640 x 640,
enquanto o YOLO26m mantem a proporcao (cerca de 640 x 360). Aqui o YOLO26m e treinado
recebendo as imagens EXATAMENTE como o RT-DETR-L as recebe, no treino e na validacao.

O que NAO muda: este arquivo nao altera o treinar_yolo.py; ele o executa sem modificacoes
(mesma receita: MuSGD, taxa 0,01, lote 8, 640 px, 100 epocas, paciencia 20, semente 0,
precisao mista, mesmos registros e mesma retomada automatica), com as mesmas imagens de
treino e validacao do data.yaml. A unica troca e o preparo das imagens: o dataset do YOLO
e substituido pelo do RT-DETR (RTDETRDataset), com os mesmos argumentos que o
RTDETRTrainer.build_dataset da Ultralytics 8.4.173 usa. Nele, cada imagem e redimensionada
direto para 640 x 640 (load_image com rect_mode=False), tambem dentro do mosaico, e a
validacao usa o mesmo preparo, sem lotes retangulares.

Uso (venv ativado, na pasta C:\\tcc, com treinar_yolo.py na mesma pasta):
    python treinar_yolo_esticado.py
Interromper e continuar: igual ao treinar_yolo.py (Ctrl+C; depois o mesmo comando).
Saida: C:\\tcc\\treinos\\yolo26m_640_esticado\\  (o treino original nao e tocado).
Depois do treino, avalie com:
    python avaliar_yolo_esticado.py --yolo-retreinado treinos\\yolo26m_640_esticado\\weights\\best.pt
"""
import sys

from ultralytics.data.utils import get_split_fraction
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import colorstr

import treinar_yolo

NOME_PADRAO = "yolo26m_640_esticado"


def build_dataset_esticado(self, img_path, mode="train", batch=None):
    """Copia de RTDETRTrainer.build_dataset (Ultralytics 8.4.173): imagem esticada para
    imgsz x imgsz, sem lotes retangulares; aumento de dados apenas no treino."""
    return RTDETRDataset(
        img_path=img_path,
        imgsz=self.args.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=self.args,
        rect=False,
        cache=self.args.cache or None,
        single_cls=self.args.single_cls or False,
        prefix=colorstr(f"{mode} (esticado): "),
        classes=self.args.classes,
        data=self.data,
        fraction=1.0 if self.data.get("complete")
        else get_split_fraction(self.args.fraction, "train" if mode == "train" else self.args.split),
    )


if __name__ == "__main__":
    DetectionTrainer.build_dataset = build_dataset_esticado
    if "--nome" not in sys.argv:
        sys.argv += ["--nome", NOME_PADRAO]
    nome = sys.argv[sys.argv.index("--nome") + 1]
    if nome == "yolo26m_640":
        raise SystemExit("ERRO: esse e o nome do treino original; use outro --nome.")
    print(">>> Treino de controle: imagens esticadas para 640 x 640, como no RT-DETR-L.")
    treinar_yolo.main()
