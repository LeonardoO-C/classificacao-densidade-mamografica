# Classificação de Densidade Mamográfica (BI-RADS) com Transfer Learning

Aplicativo desktop em Python que segmenta mamografias automaticamente e classifica a densidade mamária na escala BI-RADS (I a IV), com interpretabilidade via Grad-CAM. Trabalho da disciplina de Processamento e Análise de Imagens, Ciência da Computação, PUC Minas (2026).

**Resultado principal:** o EfficientNetB0 chegou a **84,29% de acurácia e F1 de 0,845** na classificação binária (densidade baixa vs. alta), à frente do InceptionV3 (81,41% e 0,803).

| Imagem original | Após a segmentação |
| --- | --- |
| ![Original](imagens/fig_segmentacao_original.png) | ![Segmentada](imagens/fig_segmentacao_resultado.png) |

## O que o sistema faz

- **Lê imagens PNG e TIFF** de 8 e 16 bits, com zoom e arraste na interface.
- **Segmenta a mama** removendo fundo e anotações de texto: normalização para 8 bits, filtro Gaussiano, limiarização de Otsu, abertura e fechamento morfológicos e seleção do maior componente conexo (OpenCV).
- **Classifica a densidade** em dois modos: binário (I+II vs. III+IV) e 4 classes.
- **Usa Transfer Learning** com EfficientNetB0 e InceptionV3 pré-treinadas no ImageNet: a base convolucional fica congelada e só a cabeça densa é treinada (GAP → Dropout → Dense 128 → Dropout → Softmax).
- **Aumenta os dados** em tempo de treino com rotações de −20° a +20°.
- **Explica a decisão** com mapas de calor Grad-CAM.
- **Registra os experimentos** (hiperparâmetros, curvas e tempos) em JSON e permite compará-los pela interface.

![Grad-CAM do EfficientNet](imagens/fig_gradcam_eff.png)

## Resultados no conjunto de teste

312 imagens de teste, balanceadas entre as 4 classes (78 por classe).

| Tarefa | Modelo | Acurácia | F1 | Sensibilidade | Especificidade |
| --- | --- | --- | --- | --- | --- |
| Binária | EfficientNetB0 | 0,8429 | 0,8454 | 0,8590 | 0,8269 |
| Binária | InceptionV3 | 0,8141 | 0,8027 | 0,7564 | 0,8718 |
| 4 classes | EfficientNetB0 | 0,6763 | — | 0,6763 (média) | 0,8921 (média) |
| 4 classes | InceptionV3 | 0,5962 | — | 0,5962 (média) | 0,8654 (média) |

Treino em uma GTX 1660 (6 GB). Detalhes de metodologia, curvas de convergência e matrizes de confusão estão no [relatório](relatorio/relatorio.pdf).

![Matriz de confusão — EfficientNet, modo binário](imagens/fig_cm_eff_binaria.png)

## Tecnologias

Python 3.11 · TensorFlow/Keras · OpenCV · scikit-learn · NumPy · Pillow · Matplotlib · Tkinter

## Como executar

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Na interface, escolha a pasta com as imagens. A classe de cada imagem vem da primeira letra do nome do arquivo (D = I, E = II, F = III, G = IV), e imagens com número múltiplo de 4 vão para o teste. O dataset foi fornecido pela disciplina e não está neste repositório.

## Estrutura

```
app.py            aplicativo completo (segmentação, treino, avaliação, Grad-CAM e interface)
requirements.txt  dependências
histories/        histórico dos experimentos realizados (JSON)
relatorio/        relatório em PDF e fonte LaTeX com as figuras
imagens/          figuras usadas neste README
```

## Autores

- Gabriel Martins Ferraz Dias Euzito
- Leonardo de Oliveira Carvalho
