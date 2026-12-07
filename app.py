# Autores: Gabriel Martins Ferraz Dias Euzito e Leonardo de Oliveira Carvalho
# Ciência da Computação - PUC Minas
import os, re, sys, json, time, threading, traceback
from collections import Counter

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import cv2

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks as kcb
from tensorflow.keras.applications import EfficientNetB0, InceptionV3
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_pre
from tensorflow.keras.applications.inception_v3 import preprocess_input as inc_pre


class Conf:
    MAPA_CLASSE = {'D': 0, 'E': 1, 'F': 2, 'G': 3}
    NOMES_CLASSE = ['BI-RADS I', 'BI-RADS II', 'BI-RADS III', 'BI-RADS IV']
    LETRAS = ['D', 'E', 'F', 'G']

    TAMANHO = {'EfficientNet': (224, 224), 'Inception': (299, 299)}
    CAMADA_GRADCAM = {'EfficientNet': 'top_conv', 'Inception': 'mixed10'}

    BATCH = 16
    EPOCAS = 15
    LR = 1e-4
    DROPOUT = 0.3
    UNIDADES_DENSE = 128
    PACIENCIA = 5

    ROTACOES = [-20, -10, 0, 10, 20]
    EXTENSOES = ('.png', '.tif', '.tiff', '.PNG', '.TIF', '.TIFF')

    DIR_PESOS = "weights"
    DIR_HIST = "histories"


class Segmentador:

    @staticmethod
    def para_8bits(img):
        if img.dtype == np.uint8:
            return img
        mn, mx = float(img.min()), float(img.max())
        if mx - mn < 1e-6:
            return np.zeros_like(img, dtype=np.uint8)
        return ((img.astype(np.float32) - mn) * (255.0/(mx-mn))).clip(0, 255).astype(np.uint8)

    @staticmethod
    def segmentar(img):
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = Segmentador.para_8bits(img)
        borrada = cv2.GaussianBlur(g, (5, 5), 0)
        _, bin_img = cv2.threshold(borrada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel_abre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        aberta = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel_abre, iterations=2)
        kernel_fecha = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        fechada = cv2.morphologyEx(aberta, cv2.MORPH_CLOSE, kernel_fecha, iterations=2)

        n_comp, rotulos, info, _ = cv2.connectedComponentsWithStats(fechada, 8)
        mascara = np.zeros_like(fechada)
        if n_comp > 1:
            areas = info[1:, cv2.CC_STAT_AREA]
            maior = 1 + int(np.argmax(areas))
            mascara[rotulos == maior] = 255

        resultado = cv2.bitwise_and(g, g, mask=mascara)
        return mascara, resultado


class Aumento:

    @staticmethod
    def girar(img, angulo):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2.0, h/2.0), angulo, 1.0)
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class Dataset:

    REGEX_ARQ = re.compile(r'^([DEFG])[^\d]*(\d+)', re.IGNORECASE)

    def __init__(self):
        self.diretorio = None
        self.arq_treino = []
        self.arq_teste = []

    @staticmethod
    def parse_nome(nome):
        base = os.path.basename(nome)
        m = Dataset.REGEX_ARQ.match(base)
        if not m:
            return None
        letra = m.group(1).upper()
        num = int(m.group(2))
        if letra not in Conf.MAPA_CLASSE:
            return None
        return Conf.MAPA_CLASSE[letra], num

    def varrer_pasta(self, pasta):
        self.diretorio = pasta
        self.arq_treino.clear()
        self.arq_teste.clear()
        for raiz, _, arqs in os.walk(pasta):
            for a in arqs:
                if not a.endswith(Conf.EXTENSOES):
                    continue
                p = Dataset.parse_nome(a)
                if p is None:
                    continue
                cls, num = p
                cam = os.path.join(raiz, a)
                if num % 4 == 0:
                    self.arq_teste.append((cam, cls))
                else:
                    self.arq_treino.append((cam, cls))
        return len(self.arq_treino), len(self.arq_teste)

    def estatisticas(self):
        tr = Counter([c for _, c in self.arq_treino])
        te = Counter([c for _, c in self.arq_teste])
        return tr, te

    @staticmethod
    def ler_imagem_cinza(caminho):
        pil = Image.open(caminho)
        if pil.mode not in ('I', 'I;16', 'L', 'F'):
            pil = pil.convert('L')
        return np.array(pil)

    @staticmethod
    def preprocessar(lote_rgb, nome_modelo):
        if nome_modelo == 'EfficientNet':
            return eff_pre(lote_rgb)
        return inc_pre(lote_rgb)


class Gerador(tf.keras.utils.Sequence):

    def __init__(self, arquivos, nome_modelo, batch_size=Conf.BATCH,
                 aumentar=False, embaralhar=True, segmentar=True):
        self.arquivos = list(arquivos)
        self.nome_modelo = nome_modelo
        self.batch_size = batch_size
        self.aumentar = aumentar
        self.embaralhar = embaralhar
        self.segmentar = segmentar
        self.tam = Conf.TAMANHO[nome_modelo]
        if aumentar:
            self.itens = [(p, c, a) for (p, c) in self.arquivos for a in Conf.ROTACOES]
        else:
            self.itens = [(p, c, 0) for (p, c) in self.arquivos]
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.itens) / self.batch_size))

    def on_epoch_end(self):
        if self.embaralhar:
            np.random.shuffle(self.itens)

    def __getitem__(self, idx):
        lote = self.itens[idx*self.batch_size:(idx+1)*self.batch_size]
        X = np.zeros((len(lote), self.tam[1], self.tam[0], 3), dtype=np.float32)
        y = np.zeros((len(lote),), dtype=np.int32)
        for i, (cam, cls, ang) in enumerate(lote):
            try:
                g = Dataset.ler_imagem_cinza(cam)
                if self.segmentar:
                    _, g = Segmentador.segmentar(g)
                else:
                    g = Segmentador.para_8bits(g)
                if ang != 0:
                    g = Aumento.girar(g, ang)
                rz = cv2.resize(g, self.tam, interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(rz, cv2.COLOR_GRAY2RGB).astype(np.float32)
                X[i] = rgb
                y[i] = cls
            except Exception as erro:
                print(f"[WARN] {cam}: {erro}")
        X = Dataset.preprocessar(X, self.nome_modelo)
        return X, y


class Rede:

    def __init__(self, nome='EfficientNet', n_classes=4, lr=None, dropout=None, dense=None):
        assert nome in ('EfficientNet', 'Inception')
        self.nome = nome
        self.n_classes = n_classes
        self.lr = float(lr) if lr is not None else Conf.LR
        self.dropout = float(dropout) if dropout is not None else Conf.DROPOUT
        self.dense = int(dense) if dense is not None else Conf.UNIDADES_DENSE
        self.modelo = None

    def construir(self):
        tam = Conf.TAMANHO[self.nome]
        shape = (tam[1], tam[0], 3)
        if self.nome == 'EfficientNet':
            base = EfficientNetB0(weights='imagenet', include_top=False, input_shape=shape)
        else:
            base = InceptionV3(weights='imagenet', include_top=False, input_shape=shape)
        base.trainable = False

        entrada = layers.Input(shape=shape)
        x = base(entrada, training=False)
        x = layers.GlobalAveragePooling2D(name='gap')(x)
        x = layers.Dropout(self.dropout, name='dropout1')(x)
        x = layers.Dense(self.dense, activation='relu', name='fc1')(x)
        x = layers.Dropout(self.dropout, name='dropout2')(x)
        saida = layers.Dense(self.n_classes, activation='softmax', name='predictions')(x)

        self.modelo = models.Model(entrada, saida, name=f"{self.nome}_BIRADS")
        self.modelo.compile(optimizer=optimizers.Adam(self.lr),
                            loss='sparse_categorical_crossentropy',
                            metrics=['accuracy'])
        return self.modelo

    def treinar(self, ger_treino, ger_val=None, epocas=Conf.EPOCAS, cb_log=None,
                paciencia_es=Conf.PACIENCIA):
        cbs = []
        if cb_log is not None:
            cbs.append(_Logger(cb_log))
        cbs.append(kcb.ReduceLROnPlateau(monitor='loss', factor=0.5, patience=3,
                                         min_lr=1e-6, verbose=0))
        if paciencia_es and int(paciencia_es) > 0 and ger_val is not None:
            cbs.append(kcb.EarlyStopping(monitor='val_loss',
                                          patience=int(paciencia_es),
                                          restore_best_weights=True, verbose=0))
        return self.modelo.fit(ger_treino, validation_data=ger_val,
                               epochs=epocas, callbacks=cbs, verbose=2)

    def salvar(self, cam):
        os.makedirs(os.path.dirname(cam) or '.', exist_ok=True)
        self.modelo.save_weights(cam)

    def carregar(self, cam):
        if self.modelo is None:
            self.construir()
        self.modelo.load_weights(cam)

    def prever(self, X):
        return self.modelo.predict(X, verbose=0)


class _Logger(kcb.Callback):

    def __init__(self, cb):
        super().__init__()
        self.cb = cb

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        linha = f"Epoca {epoch+1:02d} - loss={logs.get('loss', 0):.4f} acc={logs.get('accuracy', 0):.4f}"
        if 'val_loss' in logs:
            linha += f" val_loss={logs['val_loss']:.4f} val_acc={logs['val_accuracy']:.4f}"
        self.cb(linha)


class Metricas:

    @staticmethod
    def para_binario(rotulos):
        return (np.asarray(rotulos) >= 2).astype(np.int32)

    @staticmethod
    def metricas_binarias(y_real, y_pred):
        yt = Metricas.para_binario(y_real)
        yp = Metricas.para_binario(y_pred)
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        sens = tp/(tp+fn) if (tp+fn) else 0.0
        esp = tn/(tn+fp) if (tn+fp) else 0.0
        prec = precision_score(yt, yp, zero_division=0)
        acc = accuracy_score(yt, yp)
        f1 = f1_score(yt, yp, zero_division=0)
        return {'Sensibilidade': sens, 'Especificidade': esp, 'Precisao': prec,
                'Acuracia': acc, 'F1-Score': f1, 'ConfMatrix': cm}

    @staticmethod
    def metricas_multiclasse(y_real, y_pred):
        cm = confusion_matrix(y_real, y_pred, labels=[0, 1, 2, 3])
        sens_lista = []
        esp_lista = []
        for c in range(4):
            tp = cm[c, c]
            fn = cm[c, :].sum() - tp
            fp = cm[:, c].sum() - tp
            tn = cm.sum() - (tp + fn + fp)
            sens_lista.append(tp/(tp+fn) if (tp+fn) else 0.0)
            esp_lista.append(tn/(tn+fp) if (tn+fp) else 0.0)
        return {
            'SensibilidadeMedia': float(np.mean(sens_lista)),
            'EspecificidadeMedia': float(np.mean(esp_lista)),
            'Acuracia': accuracy_score(y_real, y_pred),
            'ConfMatrix': cm,
            'PorClasse': {'Sensibilidade': sens_lista, 'Especificidade': esp_lista}
        }


class Historico:

    @staticmethod
    def salvar(hist, meta, diretorio=Conf.DIR_HIST):
        os.makedirs(diretorio, exist_ok=True)
        dados = {'metadata': meta,
                 'history': {k: [float(v) for v in vs] for k, vs in hist.history.items()}}
        ts = time.strftime('%Y%m%d_%H%M%S')
        nome = meta.get('name') or meta.get('model', 'exp')
        seguro = re.sub(r'[^\w\-]+', '_', nome).strip('_') or 'exp'
        cam = os.path.join(diretorio, f"{seguro}_{ts}.json")
        with open(cam, 'w', encoding='utf-8') as f:
            json.dump(dados, f, indent=2)
        return cam

    @staticmethod
    def listar(diretorio=Conf.DIR_HIST):
        if not os.path.isdir(diretorio):
            return []
        return sorted(os.path.join(diretorio, f) for f in os.listdir(diretorio) if f.endswith('.json'))

    @staticmethod
    def carregar(cam):
        with open(cam, encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def resumo(meta):
        partes = []
        if 'name' in meta: partes.append(str(meta['name']))
        if 'model' in meta: partes.append(meta['model'])
        if 'lr' in meta: partes.append(f"lr={meta['lr']:g}")
        if 'dropout' in meta: partes.append(f"drop={meta['dropout']:g}")
        if 'dense_units' in meta: partes.append(f"dense={meta['dense_units']}")
        if 'batch_size' in meta: partes.append(f"bs={meta['batch_size']}")
        return ' | '.join(partes)


class GradCAM:

    def __init__(self, modelo, nome_modelo):
        self.modelo = modelo
        self.nome_camada = Conf.CAMADA_GRADCAM[nome_modelo]
        self.alvo = self._achar_camada(modelo)

    def _achar_camada(self, modelo):
        for lyr in modelo.layers:
            if hasattr(lyr, 'layers'):
                for sub in lyr.layers:
                    if sub.name == self.nome_camada:
                        return sub
            if lyr.name == self.nome_camada:
                return lyr
        for lyr in reversed(modelo.layers):
            if isinstance(lyr, layers.Conv2D):
                return lyr
        raise ValueError(f"Camada {self.nome_camada} nao encontrada.")

    def _modelo_grad(self):
        base = None
        for lyr in self.modelo.layers:
            if hasattr(lyr, 'layers'):
                base = lyr
                break
        if base is None:
            raise ValueError("Backbone nao encontrado.")

        modelo_base = tf.keras.Model(base.input,
                                     [base.get_layer(self.nome_camada).output, base.output])
        ent = self.modelo.input
        conv_out, base_out = modelo_base(ent)
        x = base_out
        passou = False
        for lyr in self.modelo.layers:
            if passou:
                x = lyr(x)
            if lyr is base:
                passou = True
        return tf.keras.Model(ent, [conv_out, x])

    def computar(self, X, idx_classe=None):
        mg = self._modelo_grad()
        with tf.GradientTape() as tape:
            conv_out, preds = mg(X, training=False)
            if idx_classe is None:
                idx_classe = int(tf.argmax(preds[0]))
            loss = preds[:, idx_classe]
        grads = tape.gradient(loss, conv_out)
        pesos = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv = conv_out[0]
        heat = tf.reduce_sum(conv * pesos, axis=-1)
        heat = tf.nn.relu(heat)
        m = tf.reduce_max(heat)
        if m > 0:
            heat = heat/m
        return heat.numpy(), idx_classe, preds.numpy()[0]

    @staticmethod
    def sobrepor(heat, cinza, alpha=0.4):
        g = Segmentador.para_8bits(cinza)
        h, w = g.shape[:2]
        hm = cv2.resize(heat, (w, h))
        hm = (hm * 255).astype(np.uint8)
        hm_cor = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
        cinza_rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        sobreposta = cv2.addWeighted(hm_cor, alpha, cinza_rgb, 1-alpha, 0)
        return cv2.cvtColor(sobreposta, cv2.COLOR_BGR2RGB)


class Visualizador(ttk.Frame):

    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, bg='black', highlightthickness=0)
        self.barra_h = ttk.Scrollbar(self, orient='horizontal', command=self.canvas.xview)
        self.barra_v = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=self.barra_h.set, yscrollcommand=self.barra_v.set)

        self.canvas.grid(row=0, column=0, sticky='nsew')
        self.barra_v.grid(row=0, column=1, sticky='ns')
        self.barra_h.grid(row=1, column=0, sticky='ew')
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.imagem = None
        self.escala = 1.0
        self.tk_img = None

        self.canvas.bind('<MouseWheel>', self._roda)
        self.canvas.bind('<Button-4>', lambda e: self._zoom(1.1))
        self.canvas.bind('<Button-5>', lambda e: self._zoom(0.9))
        self.canvas.bind('<ButtonPress-1>', lambda e: self.canvas.scan_mark(e.x, e.y))
        self.canvas.bind('<B1-Motion>', lambda e: self.canvas.scan_dragto(e.x, e.y, gain=1))

    def definir_imagem(self, pil_img):
        self.imagem = pil_img
        self.escala = 1.0
        self._redesenhar()

    def _roda(self, e):
        self._zoom(1.1 if e.delta > 0 else 0.9)

    def _zoom(self, fator):
        if self.imagem is None:
            return
        nova = self.escala * fator
        if 0.1 <= nova <= 10:
            self.escala = nova
            self._redesenhar()

    def aumentar(self): self._zoom(1.25)
    def diminuir(self): self._zoom(0.8)
    def resetar(self):
        self.escala = 1.0
        self._redesenhar()

    def _redesenhar(self):
        if self.imagem is None:
            return
        w, h = self.imagem.size
        nw = max(1, int(w*self.escala))
        nh = max(1, int(h*self.escala))
        im = self.imagem.resize((nw, nh), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(im)
        self.canvas.delete('all')
        self.canvas.create_image(0, 0, anchor='nw', image=self.tk_img)
        self.canvas.configure(scrollregion=(0, 0, nw, nh))


class App:

    def __init__(self, raiz):
        self.raiz = raiz
        self.raiz.title("Mamografia - Segmentacao e Classificacao BI-RADS")
        self.raiz.geometry("1280x820")

        self.ds = Dataset()
        self.redes = {'EfficientNet': Rede('EfficientNet', 4),
                      'Inception': Rede('Inception', 4)}
        self.caminho_atual = None
        self.img_atual = None
        self.img_seg_atual = None
        self.ultimos_resultados = {}

        os.makedirs(Conf.DIR_PESOS, exist_ok=True)
        os.makedirs(Conf.DIR_HIST, exist_ok=True)
        self._montar()

    def _montar(self):
        barra = tk.Menu(self.raiz)
        m1 = tk.Menu(barra, tearoff=0)
        m1.add_command(label="Abrir imagem...", command=self.abrir_imagem)
        m1.add_separator()
        m1.add_command(label="Sair", command=self.raiz.quit)
        barra.add_cascade(label="Arquivo", menu=m1)

        m2 = tk.Menu(barra, tearoff=0)
        m2.add_command(label="Sobre", command=self._sobre)
        barra.add_cascade(label="Ajuda", menu=m2)
        self.raiz.config(menu=barra)

        self.abas = ttk.Notebook(self.raiz)
        self.abas.pack(fill='both', expand=True, padx=5, pady=5)

        self._aba_visualizacao()
        self._aba_dataset()
        self._aba_treino()
        self._aba_avaliacao()
        self._aba_gradcam()
        self._aba_experimentos()

        self.status = tk.StringVar(value="Pronto.")
        ttk.Label(self.raiz, textvariable=self.status,
                  relief='sunken', anchor='w').pack(fill='x', side='bottom')

    def _aba_visualizacao(self):
        aba = ttk.Frame(self.abas)
        self.abas.add(aba, text="1. Visualizacao")

        topo = ttk.Frame(aba)
        topo.pack(fill='x', padx=5, pady=5)
        ttk.Button(topo, text="Abrir imagem...", command=self.abrir_imagem).pack(side='left', padx=2)
        ttk.Button(topo, text="Segmentar mama", command=self.segmentar_atual).pack(side='left', padx=2)
        ttk.Separator(topo, orient='vertical').pack(side='left', fill='y', padx=8)
        ttk.Button(topo, text="Zoom +", command=lambda: self.visu.aumentar()).pack(side='left', padx=2)
        ttk.Button(topo, text="Zoom -", command=lambda: self.visu.diminuir()).pack(side='left', padx=2)
        ttk.Button(topo, text="100%", command=lambda: self.visu.resetar()).pack(side='left', padx=2)

        self.info_visu = tk.StringVar(value="Nenhuma imagem carregada.")
        ttk.Label(topo, textvariable=self.info_visu).pack(side='right', padx=10)

        painel = ttk.PanedWindow(aba, orient='horizontal')
        painel.pack(fill='both', expand=True, padx=5, pady=5)
        esq = ttk.LabelFrame(painel, text="Imagem original")
        dir = ttk.LabelFrame(painel, text="Imagem segmentada")
        painel.add(esq, weight=1)
        painel.add(dir, weight=1)

        self.visu = Visualizador(esq)
        self.visu.pack(fill='both', expand=True)
        self.visu_seg = Visualizador(dir)
        self.visu_seg.pack(fill='both', expand=True)

    def _aba_dataset(self):
        aba = ttk.Frame(self.abas)
        self.abas.add(aba, text="2. Dataset")

        topo = ttk.Frame(aba)
        topo.pack(fill='x', padx=10, pady=10)
        ttk.Label(topo, text="Diretorio do dataset:").grid(row=0, column=0, sticky='w')
        self.var_dir_ds = tk.StringVar()
        ttk.Entry(topo, textvariable=self.var_dir_ds, width=80).grid(row=0, column=1, padx=5)
        ttk.Button(topo, text="Selecionar...", command=self.escolher_dir).grid(row=0, column=2)
        ttk.Button(topo, text="Carregar dataset", command=self.carregar_dataset).grid(row=0, column=3, padx=5)

        info = ttk.LabelFrame(aba, text="Estatisticas do dataset")
        info.pack(fill='both', expand=True, padx=10, pady=10)
        self.txt_ds = scrolledtext.ScrolledText(info, height=20, font=('Consolas', 10))
        self.txt_ds.pack(fill='both', expand=True, padx=5, pady=5)

    def _aba_treino(self):
        aba = ttk.Frame(self.abas)
        self.abas.add(aba, text="3. Treino")

        topo = ttk.LabelFrame(aba, text="Configuracao do experimento")
        topo.pack(fill='x', padx=10, pady=(10, 5))
        ttk.Label(topo, text="Modelo:").grid(row=0, column=0, sticky='w', padx=5, pady=5)
        self.var_modelo_tr = tk.StringVar(value='EfficientNet')
        ttk.Combobox(topo, textvariable=self.var_modelo_tr,
                     values=['EfficientNet', 'Inception'],
                     state='readonly', width=14).grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(topo, text="Nome do experimento:").grid(row=0, column=2, sticky='w', padx=(15, 5))
        self.var_nome_exp = tk.StringVar(value='baseline')
        ttk.Entry(topo, textvariable=self.var_nome_exp, width=22).grid(row=0, column=3, padx=5, pady=5)

        ttk.Button(topo, text="Treinar", command=self.treinar).grid(row=0, column=4, padx=10)
        ttk.Button(topo, text="Salvar pesos", command=self.salvar_pesos).grid(row=0, column=5)
        ttk.Button(topo, text="Carregar pesos", command=self.carregar_pesos).grid(row=0, column=6, padx=5)

        hp = ttk.LabelFrame(aba, text="Hiperparametros")
        hp.pack(fill='x', padx=10, pady=5)

        ttk.Label(hp, text="Learning rate:").grid(row=0, column=0, sticky='w', padx=5, pady=5)
        self.var_lr = tk.StringVar(value=f"{Conf.LR:g}")
        ttk.Combobox(hp, textvariable=self.var_lr,
                     values=['1e-3', '5e-4', '1e-4', '5e-5', '1e-5'],
                     width=8).grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(hp, text="Dropout:").grid(row=0, column=2, sticky='w', padx=(15, 5))
        self.var_drop = tk.DoubleVar(value=Conf.DROPOUT)
        ttk.Spinbox(hp, from_=0.0, to=0.9, increment=0.05,
                    textvariable=self.var_drop, width=6).grid(row=0, column=3, padx=5, pady=5)

        ttk.Label(hp, text="Dense units:").grid(row=0, column=4, sticky='w', padx=(15, 5))
        self.var_dense = tk.StringVar(value=str(Conf.UNIDADES_DENSE))
        ttk.Combobox(hp, textvariable=self.var_dense,
                     values=['64', '128', '256', '512'],
                     width=6).grid(row=0, column=5, padx=5, pady=5)

        ttk.Label(hp, text="Epocas:").grid(row=0, column=6, sticky='w', padx=(15, 5))
        self.var_ep = tk.IntVar(value=Conf.EPOCAS)
        ttk.Spinbox(hp, from_=1, to=200, textvariable=self.var_ep, width=6).grid(row=0, column=7, padx=5, pady=5)

        ttk.Label(hp, text="Batch:").grid(row=0, column=8, sticky='w', padx=(15, 5))
        self.var_bs = tk.IntVar(value=Conf.BATCH)
        ttk.Spinbox(hp, from_=1, to=128, textvariable=self.var_bs, width=6).grid(row=0, column=9, padx=5, pady=5)

        ttk.Label(hp, text="EarlyStop patience:").grid(row=0, column=10, sticky='w', padx=(15, 5))
        self.var_pat = tk.IntVar(value=Conf.PACIENCIA)
        ttk.Spinbox(hp, from_=0, to=50, textvariable=self.var_pat, width=6).grid(row=0, column=11, padx=5, pady=5)

        ttk.Label(hp, text="(patience=0 desativa EarlyStopping)",
                  foreground='#666').grid(row=1, column=0, columnspan=12, sticky='w', padx=5)

        f_log = ttk.LabelFrame(aba, text="Log de treino")
        f_log.pack(fill='both', expand=True, padx=10, pady=10)
        self.txt_tr = scrolledtext.ScrolledText(f_log, height=25, font=('Consolas', 10))
        self.txt_tr.pack(fill='both', expand=True, padx=5, pady=5)

    def _aba_avaliacao(self):
        aba = ttk.Frame(self.abas)
        self.abas.add(aba, text="4. Avaliacao")

        topo = ttk.Frame(aba)
        topo.pack(fill='x', padx=10, pady=10)
        ttk.Label(topo, text="Modelo:").grid(row=0, column=0, sticky='w')
        self.var_modelo_av = tk.StringVar(value='EfficientNet')
        ttk.Combobox(topo, textvariable=self.var_modelo_av,
                     values=['EfficientNet', 'Inception'],
                     state='readonly', width=18).grid(row=0, column=1, padx=5)

        ttk.Button(topo, text="Avaliacao BINARIA (I+II x III+IV)",
                   command=lambda: self.avaliar('binary')).grid(row=0, column=2, padx=10)
        ttk.Button(topo, text="Avaliacao MULTICLASSE (I x II x III x IV)",
                   command=lambda: self.avaliar('multi')).grid(row=0, column=3, padx=5)

        painel = ttk.PanedWindow(aba, orient='horizontal')
        painel.pack(fill='both', expand=True, padx=10, pady=10)
        esq = ttk.LabelFrame(painel, text="Metricas")
        dir = ttk.LabelFrame(painel, text="Matriz de confusao")
        painel.add(esq, weight=1)
        painel.add(dir, weight=1)

        self.txt_av = scrolledtext.ScrolledText(esq, font=('Consolas', 11))
        self.txt_av.pack(fill='both', expand=True, padx=5, pady=5)

        self.fig_cm = Figure(figsize=(5, 5), dpi=100)
        self.ax_cm = self.fig_cm.add_subplot(111)
        self.canvas_cm = FigureCanvasTkAgg(self.fig_cm, master=dir)
        self.canvas_cm.get_tk_widget().pack(fill='both', expand=True)

    def _aba_gradcam(self):
        aba = ttk.Frame(self.abas)
        self.abas.add(aba, text="5. Grad-CAM")

        topo = ttk.Frame(aba)
        topo.pack(fill='x', padx=10, pady=10)
        ttk.Label(topo, text="Modelo:").grid(row=0, column=0, sticky='w')
        self.var_modelo_gc = tk.StringVar(value='EfficientNet')
        ttk.Combobox(topo, textvariable=self.var_modelo_gc,
                     values=['EfficientNet', 'Inception'],
                     state='readonly', width=18).grid(row=0, column=1, padx=5)

        ttk.Button(topo, text="Escolher imagem de teste...",
                   command=self.gradcam_escolher).grid(row=0, column=2, padx=10)
        ttk.Button(topo, text="Classificar imagem ATUAL (aba 1)",
                   command=self.gradcam_atual).grid(row=0, column=3)

        self.var_res_gc = tk.StringVar(value="Resultado da predicao aparecera aqui.")
        ttk.Label(topo, textvariable=self.var_res_gc,
                  font=('Helvetica', 11, 'bold')).grid(row=1, column=0, columnspan=4, pady=8, sticky='w')

        painel = ttk.PanedWindow(aba, orient='horizontal')
        painel.pack(fill='both', expand=True, padx=10, pady=10)
        esq = ttk.LabelFrame(painel, text="Imagem segmentada")
        dir = ttk.LabelFrame(painel, text="Heatmap Grad-CAM")
        painel.add(esq, weight=1)
        painel.add(dir, weight=1)

        self.visu_gc_orig = Visualizador(esq)
        self.visu_gc_orig.pack(fill='both', expand=True)
        self.visu_gc_out = Visualizador(dir)
        self.visu_gc_out.pack(fill='both', expand=True)

    def _aba_experimentos(self):
        aba = ttk.Frame(self.abas)
        self.abas.add(aba, text="6. Experimentos")

        topo = ttk.Frame(aba)
        topo.pack(fill='x', padx=10, pady=10)
        ttk.Button(topo, text="Atualizar lista", command=self._atualizar_lista_exp).pack(side='left', padx=2)
        ttk.Button(topo, text="Comparar selecionados", command=self.comparar_experimentos).pack(side='left', padx=2)
        ttk.Button(topo, text="Apagar selecionado", command=self.apagar_experimento).pack(side='left', padx=2)
        ttk.Button(topo, text="Abrir pasta", command=self.abrir_pasta_hist).pack(side='left', padx=2)
        ttk.Label(topo, text="(Ctrl+click p/ multi-selecao)",
                  foreground='#666').pack(side='left', padx=10)

        painel = ttk.PanedWindow(aba, orient='horizontal')
        painel.pack(fill='both', expand=True, padx=10, pady=10)

        esq = ttk.LabelFrame(painel, text="Historicos disponiveis")
        painel.add(esq, weight=1)
        self.lista_exp = tk.Listbox(esq, selectmode='extended', font=('Consolas', 9))
        self.lista_exp.pack(fill='both', expand=True, padx=5, pady=5)
        self.lista_exp.bind('<<ListboxSelect>>', self._ao_selecionar_exp)

        f_meta = ttk.LabelFrame(esq, text="Metadados")
        f_meta.pack(fill='x', padx=5, pady=5)
        self.txt_meta = scrolledtext.ScrolledText(f_meta, height=10, font=('Consolas', 9))
        self.txt_meta.pack(fill='both', expand=True, padx=5, pady=5)

        dir = ttk.LabelFrame(painel, text="Curvas de convergencia")
        painel.add(dir, weight=2)
        self.fig_exp = Figure(figsize=(8, 6), dpi=100)
        self.ax_loss = self.fig_exp.add_subplot(211)
        self.ax_acc = self.fig_exp.add_subplot(212)
        self.canvas_exp = FigureCanvasTkAgg(self.fig_exp, master=dir)
        self.canvas_exp.get_tk_widget().pack(fill='both', expand=True)

        self._atualizar_lista_exp()

    def _atualizar_lista_exp(self):
        if not hasattr(self, 'lista_exp'):
            return
        self.lista_exp.delete(0, 'end')
        self._caminhos_exp = Historico.listar()
        for p in self._caminhos_exp:
            self.lista_exp.insert('end', os.path.basename(p))

    def _ao_selecionar_exp(self, _evt=None):
        sel = self.lista_exp.curselection()
        if not sel:
            return
        cam = self._caminhos_exp[sel[-1]]
        try:
            d = Historico.carregar(cam)
            meta = d.get('metadata', {})
            hist = d.get('history', {})
            self.txt_meta.delete('1.0', 'end')
            linhas = [f"Arquivo: {os.path.basename(cam)}", "-"*50]
            for k, v in meta.items():
                linhas.append(f"{k:<22}: {v}")
            linhas.append("-"*50)
            for k in ('loss', 'accuracy', 'val_loss', 'val_accuracy'):
                if k in hist and hist[k]:
                    melhor = min(hist[k]) if 'loss' in k else max(hist[k])
                    linhas.append(f"{k:<14} final = {hist[k][-1]:.4f}  (melhor {melhor:.4f})")
            self.txt_meta.insert('end', '\n'.join(linhas))
        except Exception as e:
            self.txt_meta.delete('1.0', 'end')
            self.txt_meta.insert('end', f"Erro ao ler: {e}")

    def comparar_experimentos(self):
        sel = self.lista_exp.curselection()
        if not sel:
            messagebox.showinfo("Aviso", "Selecione 1 ou mais experimentos.")
            return
        self.ax_loss.clear()
        self.ax_acc.clear()
        for idx in sel:
            try:
                d = Historico.carregar(self._caminhos_exp[idx])
                meta = d.get('metadata', {})
                hist = d.get('history', {})
                rotulo = Historico.resumo(meta)
                epocas = range(1, len(hist.get('loss', []))+1)
                if 'loss' in hist:
                    self.ax_loss.plot(epocas, hist['loss'], '--', label=f"{rotulo} [train]", alpha=0.6)
                if 'val_loss' in hist:
                    self.ax_loss.plot(epocas, hist['val_loss'], '-', label=f"{rotulo} [val]", linewidth=2)
                if 'accuracy' in hist:
                    self.ax_acc.plot(epocas, hist['accuracy'], '--', label=f"{rotulo} [train]", alpha=0.6)
                if 'val_accuracy' in hist:
                    self.ax_acc.plot(epocas, hist['val_accuracy'], '-', label=f"{rotulo} [val]", linewidth=2)
            except Exception as e:
                print(f"[WARN] {e}")

        self.ax_loss.set_title("Loss por epoca")
        self.ax_loss.set_xlabel("Epoca")
        self.ax_loss.set_ylabel("Loss")
        self.ax_loss.grid(True, alpha=0.3)
        self.ax_loss.legend(fontsize=7, loc='best')

        self.ax_acc.set_title("Accuracy por epoca")
        self.ax_acc.set_xlabel("Epoca")
        self.ax_acc.set_ylabel("Accuracy")
        self.ax_acc.grid(True, alpha=0.3)
        self.ax_acc.legend(fontsize=7, loc='best')

        self.fig_exp.tight_layout()
        self.canvas_exp.draw()
        self.status.set(f"{len(sel)} experimento(s) comparados.")

    def apagar_experimento(self):
        sel = self.lista_exp.curselection()
        if not sel:
            return
        cams = [self._caminhos_exp[i] for i in sel]
        msg = "Apagar?\n\n" + "\n".join(os.path.basename(p) for p in cams)
        if not messagebox.askyesno("Confirmar", msg):
            return
        for c in cams:
            try:
                os.remove(c)
            except Exception as e:
                print(f"[WARN] {e}")
        self._atualizar_lista_exp()

    def abrir_pasta_hist(self):
        cam = os.path.abspath(Conf.DIR_HIST)
        try:
            if sys.platform == 'win32':
                os.startfile(cam)
            elif sys.platform == 'darwin':
                os.system(f'open "{cam}"')
            else:
                os.system(f'xdg-open "{cam}"')
        except Exception as e:
            messagebox.showinfo("Pasta", f"Historicos em:\n{cam}\n\n({e})")

    def abrir_imagem(self):
        cam = filedialog.askopenfilename(
            title="Selecione uma imagem",
            filetypes=[("Imagens", "*.png *.tif *.tiff"), ("Todos", "*.*")]
        )
        if not cam:
            return
        try:
            g = Dataset.ler_imagem_cinza(cam)
            self.caminho_atual = cam
            self.img_atual = g
            pil = Image.fromarray(Segmentador.para_8bits(g))
            self.visu.definir_imagem(pil)
            self.visu_seg.definir_imagem(Image.new('L', pil.size, 0))
            self.info_visu.set(
                f"{os.path.basename(cam)} | {g.shape[1]}x{g.shape[0]} | dtype={g.dtype}"
            )
            self.status.set(f"Imagem carregada: {os.path.basename(cam)}")
        except Exception as e:
            messagebox.showerror("Erro", f"Falha ao abrir:\n{e}")

    def segmentar_atual(self):
        if self.img_atual is None:
            messagebox.showwarning("Aviso", "Abra uma imagem primeiro.")
            return
        try:
            _, seg = Segmentador.segmentar(self.img_atual)
            self.img_seg_atual = seg
            self.visu_seg.definir_imagem(Image.fromarray(seg))
            self.status.set("Segmentacao concluida.")
        except Exception as e:
            messagebox.showerror("Erro", f"Falha na segmentacao:\n{e}")

    def escolher_dir(self):
        d = filedialog.askdirectory(title="Selecione o diretorio")
        if d:
            self.var_dir_ds.set(d)

    def carregar_dataset(self):
        d = self.var_dir_ds.get().strip()
        if not d or not os.path.isdir(d):
            messagebox.showwarning("Aviso", "Diretorio invalido.")
            return
        try:
            ntr, nte = self.ds.varrer_pasta(d)
            tr, te = self.ds.estatisticas()
            linhas = [f"Diretorio: {d}",
                      f"Total imagens TREINO: {ntr}",
                      f"Total imagens TESTE:  {nte}",
                      "",
                      "Distribuicao por classe:",
                      f"{'Classe':<14} {'Treino':>8} {'Teste':>8}"]
            for i, nome in enumerate(Conf.NOMES_CLASSE):
                linhas.append(f"{nome:<14} {tr.get(i,0):>8} {te.get(i,0):>8}")
            if ntr == 0 and nte == 0:
                linhas.append("\nNenhuma imagem reconhecida. Verifique nomes (D/E/F/G + numero).")
            self.txt_ds.delete('1.0', 'end')
            self.txt_ds.insert('end', '\n'.join(linhas))
            self.status.set(f"Dataset OK - treino={ntr} teste={nte}")
        except Exception as e:
            messagebox.showerror("Erro", f"{e}\n{traceback.format_exc()}")

    def treinar(self):
        if not self.ds.arq_treino:
            messagebox.showwarning("Aviso", "Carregue o dataset antes.")
            return

        nome = self.var_modelo_tr.get()
        exp = self.var_nome_exp.get().strip() or 'exp'
        try:
            lr = float(self.var_lr.get())
            dr = float(self.var_drop.get())
            dn = int(self.var_dense.get())
            ep = int(self.var_ep.get())
            bs = int(self.var_bs.get())
            pat = int(self.var_pat.get())
        except ValueError as e:
            messagebox.showerror("Erro", f"Hiperparametro invalido:\n{e}")
            return
        Conf.BATCH = bs

        self.txt_tr.insert('end',
            f"\n=== [{exp}] {nome} | lr={lr:g} drop={dr:g} dense={dn} ep={ep} bs={bs} ES={pat} ===\n")
        self.txt_tr.see('end')
        self.status.set(f"Treinando {nome} ({exp})...")

        def log(msg):
            self.txt_tr.insert('end', msg + '\n')
            self.txt_tr.see('end')

        def tarefa():
            try:
                r = Rede(nome, n_classes=4, lr=lr, dropout=dr, dense=dn)
                r.construir()
                self.redes[nome] = r
                log(f"Modelo construido. Params treinaveis: {r.modelo.count_params():,}")

                ger_tr = Gerador(self.ds.arq_treino, nome, batch_size=bs, aumentar=True, embaralhar=True)
                ger_va = Gerador(self.ds.arq_teste, nome, batch_size=bs, aumentar=False, embaralhar=False)
                t0 = time.time()
                hist = r.treinar(ger_tr, ger_va, epocas=ep,
                                 cb_log=lambda m: self.raiz.after(0, log, m),
                                 paciencia_es=pat)
                dt = time.time() - t0
                self.raiz.after(0, log, f"Treino concluido em {dt:.1f}s.")

                cam_p = os.path.join(Conf.DIR_PESOS, f"{nome}_{exp}.weights.h5")
                r.salvar(cam_p)
                self.raiz.after(0, log, f"Pesos salvos: {cam_p}")

                meta = {
                    'name': exp,
                    'model': nome,
                    'lr': lr,
                    'dropout': dr,
                    'dense_units': dn,
                    'batch_size': bs,
                    'epochs_requested': ep,
                    'epochs_run': len(hist.history.get('loss', [])),
                    'early_stop_patience': pat,
                    'train_size': len(self.ds.arq_treino),
                    'test_size': len(self.ds.arq_teste),
                    'train_time_sec': round(dt, 2),
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                }
                cam_h = Historico.salvar(hist, meta)
                self.raiz.after(0, log, f"Historico salvo: {cam_h}")
                self.raiz.after(0, self.status.set, f"{nome} treinado ({exp}).")
                self.raiz.after(0, self._atualizar_lista_exp)
            except Exception as e:
                tb = traceback.format_exc()
                self.raiz.after(0, messagebox.showerror, "Erro no treino", f"{e}\n{tb}")

        threading.Thread(target=tarefa, daemon=True).start()

    def salvar_pesos(self):
        nome = self.var_modelo_tr.get()
        r = self.redes[nome]
        if r.modelo is None:
            messagebox.showwarning("Aviso", "Modelo nao construido.")
            return
        cam = filedialog.asksaveasfilename(
            defaultextension=".weights.h5",
            initialdir=Conf.DIR_PESOS,
            initialfile=f"{nome}_birads.weights.h5",
            filetypes=[("Pesos Keras", "*.weights.h5")]
        )
        if cam:
            r.salvar(cam)
            self.status.set(f"Pesos salvos: {cam}")

    def carregar_pesos(self):
        nome = self.var_modelo_tr.get()
        cam = filedialog.askopenfilename(
            initialdir=Conf.DIR_PESOS,
            filetypes=[("Pesos Keras", "*.weights.h5"), ("Todos", "*.*")]
        )
        if not cam:
            return
        try:
            r = self.redes[nome]
            r.carregar(cam)
            self.txt_tr.insert('end', f"Pesos carregados em {nome}: {cam}\n")
            self.status.set(f"{nome} carregado.")
        except Exception as e:
            messagebox.showerror("Erro", f"Falha ao carregar:\n{e}")

    def avaliar(self, modo):
        if not self.ds.arq_teste:
            messagebox.showwarning("Aviso", "Carregue dataset com teste.")
            return
        nome = self.var_modelo_av.get()
        r = self.redes[nome]
        if r.modelo is None:
            messagebox.showwarning("Aviso", f"Modelo {nome} nao construido.")
            return

        self.status.set(f"Avaliando {nome} ({modo})...")
        self.txt_av.delete('1.0', 'end')

        def tarefa():
            try:
                seq = Gerador(self.ds.arq_teste, nome, batch_size=Conf.BATCH,
                              aumentar=False, embaralhar=False)
                t0 = time.time()
                yt, yp = [], []
                for i in range(len(seq)):
                    X, y = seq[i]
                    pr = r.prever(X)
                    yt.extend(y.tolist())
                    yp.extend(np.argmax(pr, axis=1).tolist())
                dt = time.time() - t0

                linhas = [f"Modelo: {nome}",
                          f"Total imagens teste: {len(yt)}",
                          f"Tempo de execucao:  {dt:.2f} s",
                          "-"*50]

                if modo == 'binary':
                    m = Metricas.metricas_binarias(yt, yp)
                    linhas.append("MODO: BINARIO (I+II  vs  III+IV)")
                    linhas.append(f"Sensibilidade : {m['Sensibilidade']:.4f}")
                    linhas.append(f"Especificidade: {m['Especificidade']:.4f}")
                    linhas.append(f"Precisao      : {m['Precisao']:.4f}")
                    linhas.append(f"Acuracia      : {m['Acuracia']:.4f}")
                    linhas.append(f"F1-Score      : {m['F1-Score']:.4f}")
                    cm = m['ConfMatrix']
                    rotulos = ['Baixa (I+II)', 'Alta (III+IV)']
                else:
                    m = Metricas.metricas_multiclasse(yt, yp)
                    linhas.append("MODO: MULTICLASSE (I x II x III x IV)")
                    linhas.append(f"Acuracia            : {m['Acuracia']:.4f}")
                    linhas.append(f"Sensibilidade media : {m['SensibilidadeMedia']:.4f}")
                    linhas.append(f"Especificidade media: {m['EspecificidadeMedia']:.4f}")
                    linhas.append("")
                    linhas.append("Por classe:")
                    for i, cn in enumerate(Conf.NOMES_CLASSE):
                        s = m['PorClasse']['Sensibilidade'][i]
                        e = m['PorClasse']['Especificidade'][i]
                        linhas.append(f"  {cn:<12} sens={s:.4f}  esp={e:.4f}")
                    cm = m['ConfMatrix']
                    rotulos = Conf.NOMES_CLASSE

                self.raiz.after(0, lambda: self.txt_av.insert('end', '\n'.join(linhas)))
                self.raiz.after(0, lambda: self._plotar_cm(cm, rotulos))
                self.ultimos_resultados[(nome, modo)] = m
                self.raiz.after(0, self.status.set, "Avaliacao concluida.")
            except Exception as e:
                tb = traceback.format_exc()
                self.raiz.after(0, messagebox.showerror, "Erro", f"{e}\n{tb}")

        threading.Thread(target=tarefa, daemon=True).start()

    def _plotar_cm(self, cm, rotulos):
        self.ax_cm.clear()
        self.ax_cm.imshow(cm, cmap='Blues')
        self.ax_cm.set_xticks(range(len(rotulos)))
        self.ax_cm.set_yticks(range(len(rotulos)))
        self.ax_cm.set_xticklabels(rotulos, rotation=30, ha='right')
        self.ax_cm.set_yticklabels(rotulos)
        self.ax_cm.set_xlabel("Predito")
        self.ax_cm.set_ylabel("Verdadeiro")
        self.ax_cm.set_title("Matriz de Confusao")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                self.ax_cm.text(j, i, str(cm[i, j]), ha='center', va='center',
                                color='white' if cm[i, j] > cm.max()/2 else 'black')
        self.fig_cm.tight_layout()
        self.canvas_cm.draw()

    def gradcam_escolher(self):
        if not self.ds.arq_teste:
            messagebox.showwarning("Aviso", "Carregue um dataset.")
            return
        cam = filedialog.askopenfilename(
            title="Imagem de teste",
            initialdir=self.ds.diretorio or os.getcwd(),
            filetypes=[("Imagens", "*.png *.tif *.tiff")]
        )
        if not cam:
            return
        self._executar_gradcam(cam)

    def gradcam_atual(self):
        if not self.caminho_atual:
            messagebox.showwarning("Aviso", "Abra uma imagem na aba 1.")
            return
        self._executar_gradcam(self.caminho_atual)

    def _executar_gradcam(self, cam):
        nome = self.var_modelo_gc.get()
        r = self.redes[nome]
        if r.modelo is None:
            messagebox.showwarning("Aviso", f"Modelo {nome} nao construido.")
            return
        try:
            g = Dataset.ler_imagem_cinza(cam)
            _, seg = Segmentador.segmentar(g)
            self.visu_gc_orig.definir_imagem(Image.fromarray(seg))

            tam = Conf.TAMANHO[nome]
            rz = cv2.resize(seg, tam, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(rz, cv2.COLOR_GRAY2RGB).astype(np.float32)
            X = Dataset.preprocessar(rgb[None, ...], nome)

            t0 = time.time()
            pr = r.prever(X)[0]
            dt = time.time() - t0
            idx = int(np.argmax(pr))
            nome_cls = Conf.NOMES_CLASSE[idx]
            txt = " | ".join(f"{Conf.NOMES_CLASSE[i]}: {pr[i]*100:.1f}%" for i in range(4))
            self.var_res_gc.set(
                f"Predicao: {nome_cls}   |   Tempo: {dt*1000:.1f} ms   |   {txt}"
            )

            gc = GradCAM(r.modelo, nome)
            heat, _, _ = gc.computar(X, idx)
            sob = GradCAM.sobrepor(heat, seg, alpha=0.45)
            self.visu_gc_out.definir_imagem(Image.fromarray(sob))
            self.status.set(f"Grad-CAM: {os.path.basename(cam)}")
        except Exception as e:
            tb = traceback.format_exc()
            messagebox.showerror("Erro", f"{e}\n{tb}")

    def _sobre(self):
        messagebox.showinfo(
            "Sobre",
            "Trabalho Pratico - Processamento e Analise de Imagens\n"
            "PUC Minas\n\n"
            "Segmentacao + Classificacao BI-RADS\n"
            "EfficientNetB0 e InceptionV3"
        )


def main():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    try:
        for g in tf.config.list_physical_devices('GPU'):
            tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

    raiz = tk.Tk()
    try:
        ttk.Style(raiz).theme_use('clam')
    except Exception:
        pass
    App(raiz)
    raiz.mainloop()


if __name__ == '__main__':
    main()
