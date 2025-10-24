import tkinter as tk 
from tkinter import filedialog, ttk, messagebox 
import cv2 
import numpy as np 
from PIL import Image, ImageTk # Biblioteca Pillow para converter imagens OpenCV para formato Tkinter
import pygame 
from matplotlib.figure import Figure 
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg 


import implementacoes_manual as pm 
from video_tracking import create_tracker 


# Classe principal que define toda a aplicação
class ImageVideoProcessorApp:
    # Método construtor, chamado quando a classe é criada
    def __init__(self, root):
        self.root = root # Guarda a janela principal do Tkinter
        self.root.title("Processador de Imagens e Vídeos ") 
        
        #Variáveis de Estado da Aplicação 
        self.original_image = None # Armazena a imagem carregada pelo usuário (formato OpenCV)
        self.video_capture = None # Objeto para capturar vídeo da câmera ou de um arquivo
        self.is_video_mode = False #True se estivermos exibindo vídeo (câmera ou arquivo)
        self.is_paused = False #True se o vídeo estiver pausado
        
        # para saber se a fonte do vídeo é a CÂMERA ao vivo (para aplicar o flip)
        self.is_camera_source = False 
        
        #Variáveis para Rastreamento
        self.tracker_type = "CSRT" # Tipo de algoritmo de rastreamento do OpenCV a ser usado
        self.tracker = None # O objeto rastreador em si
        self.is_tracking_mode = False #True se o modo de rastreamento estiver ativo
        self.music_playing_flag = False #True se a música estiver tocando
        self.music_loaded = False # True se o arquivo de música foi carregado com sucesso
        self.tracker_scale = 1.0 # Fator de escala aplicado ao vídeo (se for redimensionado)
        
        # Template (modelo) para re-detecção quando o tracker falha (capturado dinamicamente)
        self.redetection_template = None # Armazena a imagem (em cinza) do objeto selecionado
        self.redetection_template_dims = (0, 0) # Armazena as dimensões (largura, altura) do template

        # Tenta inicializar o mixer do Pygame e carregar o arquivo de música
        try:
            pygame.mixer.init()
            pygame.mixer.music.load("nova_musica.mp3") # Nome do arquivo de música
            self.music_loaded = True # Marca que a música foi carregada
        except Exception as e:
            # Informa se não conseguiu carregar a música
            print(f"AVISO: Música não encontrada ou erro no Pygame: {e}")

        # Configuração da Interface Gráfica 
        # Cria um frame principal para organizar a janela
        self.main_frame = tk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True) # Faz o frame ocupar toda a janela
        
        # Chama os métodos que criam os painéis da interface
        self._configurar_painel_controles() # Painel esquerdo com botões e menus
        self._configurar_painel_exibicao() # Painel direito para mostrar as imagens/vídeos
        
        # Define o que acontece quando o usuário clica no 'X' da janela
        self.root.protocol("WM_DELETE_WINDOW", self.ao_fechar)

    # Método para criar o painel esquerdo da GUI com todos os controles
    def _configurar_painel_controles(self):
        # Cria um frame para agrupar os controles
        controls_frame = tk.Frame(self.main_frame, width=350, bd=2, relief=tk.RIDGE)
        controls_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5) # Posiciona à esquerda
        
        # Seção 1: Aquisição
        acq_frame = ttk.LabelFrame(controls_frame, text="1. Aquisição") 
        acq_frame.pack(fill=tk.X, padx=5, pady=5) # Ocupa a largura
        tk.Button(acq_frame, text="Carregar Imagem", command=self.carregar_imagem).pack(fill=tk.X, padx=5, pady=2)
        tk.Button(acq_frame, text="Acessar Câmera", command=self.iniciar_camera).pack(fill=tk.X, padx=5, pady=2)
        
        # Seção 2: Conversões
        conv_frame = ttk.LabelFrame(controls_frame, text="2. Conversões")
        conv_frame.pack(fill=tk.X, padx=5, pady=5)
        self.conversion_var = tk.StringVar(value="Nenhuma") # Variável para guardar a opção selecionada
        options = ["Nenhuma", "Níveis de Cinza", "Negativo", "Binária (Otsu)"] # Lista de opções
        # Cria o menu dropdown (OptionMenu)
        self.conv_menu = ttk.OptionMenu(conv_frame, self.conversion_var, options[0], *options, command=self._disparar_processamento)
        self.conv_menu.pack(fill=tk.X, padx=5, pady=2)
        
        #Seção 3: Operações
        ops_frame = ttk.LabelFrame(controls_frame, text="3. Operações")
        ops_frame.pack(fill=tk.X, padx=5, pady=5)
        self.operation_var = tk.StringVar(value="Nenhuma")
        ops_options = ["Nenhuma", "Suavização (Média)", "Suavização (Mediana)", "Detector de Bordas (Canny)", "Erosão", "Dilatação", "Abertura", "Fechamento"]
        self.ops_menu = ttk.OptionMenu(ops_frame, self.operation_var, ops_options[0], *ops_options, command=self._disparar_processamento)
        self.ops_menu.pack(fill=tk.X, padx=5, pady=2)
        
        # Frame para colocar os sliders (controles deslizantes) de parâmetros
        self.params_frame = tk.Frame(ops_frame)
        self.params_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.param_widgets = {} #Guardar os widgets dos sliders
        self.param_value_labels = {} #Guardar os labels que mostram o valor do slider
        self.atualizar_sliders_parametros() # Cria os sliders iniciais (se houver)
        
        #Seção 4: Análise de Imagem 
        img_ops_frame = ttk.LabelFrame(controls_frame, text="4. Análise de Imagem")
        img_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        tk.Button(img_ops_frame, text="Histograma", command=self.mostrar_histograma).pack(fill=tk.X, padx=5, pady=2)
        tk.Button(img_ops_frame, text="Análise Binária", command=self.analisar_imagem_binaria).pack(fill=tk.X, padx=5, pady=2)
        tk.Button(img_ops_frame, text="Contagem de Objetos", command=self.contar_objetos).pack(fill=tk.X, padx=5, pady=2)
        
        # Seção 5: Rastreamento
        vid_ops_frame = ttk.LabelFrame(controls_frame, text="5. Rastreamento em Vídeo")
        vid_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        # Botão para iniciar o rastreamento 
        tk.Button(vid_ops_frame, text="Rastrear Objeto em Vídeo", command=self.comecar_rastreamento_objeto).pack(fill=tk.X, padx=5, pady=2)
        
        #Controles de Vídeo
        vid_ctrl_frame = ttk.LabelFrame(controls_frame, text="Controles de Vídeo")
        vid_ctrl_frame.pack(fill=tk.X, padx=5, pady=5)
        # Botão Pausar/Continuar 
        self.pause_button = tk.Button(vid_ctrl_frame, text="Pausar/Continuar", command=self.alternar_pausa, state=tk.DISABLED)
        self.pause_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        # Botão Parar 
        self.stop_button = tk.Button(vid_ctrl_frame, text="Parar", command=self.parar_video, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    # Método para criar o painel direito da GUI onde as imagens são exibidas
    def _configurar_painel_exibicao(self):
        # Cria um frame para a área de exibição
        display_frame = tk.Frame(self.main_frame)
        display_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True) # Posiciona à direita, ocupando espaço
        
        # Label para a imagem original
        self.original_label = ttk.Label(display_frame, text="Original", anchor=tk.CENTER)
        self.original_label.pack(fill=tk.X)
        # Canvas (usando um Label Tkinter) para mostrar a imagem/vídeo original
        self.original_canvas = tk.Label(display_frame, background='gray') # Fundo cinza
        self.original_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5) # Ocupa espaço
        
        # Label para a imagem processada
        self.processed_label = ttk.Label(display_frame, text="Processado", anchor=tk.CENTER)
        self.processed_label.pack(fill=tk.X)
        # Canvas para mostrar a imagem/vídeo processado
        self.processed_canvas = tk.Label(display_frame, background='dark gray') # Fundo cinza escuro
        self.processed_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    # Método chamado quando o usuário fecha a janela
    def ao_fechar(self):
        self.parar_video() # Garante que o vídeo/câmera seja liberado
        cv2.destroyAllWindows()
        self.root.destroy() # Fecha a janela principal do Tkinter

    # Método auxiliar para exibir uma imagem OpenCV em um canvas Tkinter
    def _exibir_imagem(self, canvas, image):
        if image is None: return # Se não há imagem, não faz nada
        try:
            # OpenCV usa BGR, Pillow/Tkinter usam RGB, então convertemos
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # Converte o array Numpy (OpenCV) para um objeto de imagem Pillow
            img_pil = Image.fromarray(img_rgb)
            # Converte a imagem Pillow para um formato que o Tkinter entende
            img_tk = ImageTk.PhotoImage(image=img_pil)
            # Atualiza o widget Label (canvas) para mostrar a nova imagem
            canvas.config(image=img_tk)
            # Guarda uma referência da imagem 
            canvas.image = img_tk 
        except Exception as e:
            # Ignora erros de exibição que podem ocorrer durante o fechamento
            pass

    # Método principal que roda em loop para atualizar os frames do vídeo
    def atualizar_loop_video(self):
        # Só executa se estiver no modo vídeo
        if not self.is_video_mode: return
        if not self.is_paused:
            # Verifica se a captura de vídeo está aberta e pronta
            if self.video_capture and self.video_capture.isOpened():
                # Lê o próximo frame do vídeo/câmera
                ret, frame = self.video_capture.read()
                # Se não conseguiu ler (fim do vídeo ou erro), para tudo
                if not ret:
                    self.parar_video(); return
                
                # Aplica a inversão horizontal (espelho) somente se a fonte for a camera
                if self.is_camera_source:
                    frame = cv2.flip(frame, 1) 
                
                # Redimensiona o frame se for muito grande para a GUI (mantém proporção)
                h, w = frame.shape[:2]
                max_h = 480 # Altura máxima desejada
                scale = 1.0
                if h > max_h:
                    scale = max_h / h
                    new_w, new_h = int(w * scale), int(h * scale)
                    frame = cv2.resize(frame, (new_w, new_h))

                # Exibe o frame original (ou limpa se estiver rastreando)
                if not self.is_tracking_mode:
                    self._exibir_imagem(self.original_canvas, frame)
                else:
                    # No modo rastreamento, limpamos o canvas original para focar no processado
                    self.original_canvas.config(image=None); self.original_canvas.image = None

                # Aplica os filtros/operações selecionadas ao frame atual
                processed_frame = self.aplicar_filtros_ao_frame(frame)
                # Exibe o frame processado
                self._exibir_imagem(self.processed_canvas, processed_frame)
                
        # Agenda a próxima chamada desta função após 33ms (aproximadamente 30 FPS)
        self.root.after(30, self.atualizar_loop_video)

    # Método chamado pelo botão "Carregar Imagem"
    def carregar_imagem(self):
        self.parar_video() # Para qualquer vídeo que esteja rodando
        # Abre a caixa de diálogo para escolher um arquivo de imagem
        file_path = filedialog.askopenfilename()
        if not file_path: return # Se o usuário cancelou, não faz nada
        # Lê a imagem usando OpenCV
        self.original_image = cv2.imread(file_path)
        # Redimensiona se for muito grande
        h, w = self.original_image.shape[:2]
        max_h = 480
        if h > max_h:
            scale = max_h / h
            self.original_image = cv2.resize(self.original_image, (int(w*scale), int(h*scale)))
        # Exibe a imagem original
        self._exibir_imagem(self.original_canvas, self.original_image)
        # Aplica o processamento inicial (baseado nos menus)
        self._disparar_processamento()

    # Método chamado pelo botão "Acessar Câmera"
    def iniciar_camera(self):
        self.parar_video() # Para qualquer vídeo anterior
        self.is_tracking_mode = False # Garante que não está no modo rastreamento
        # Tenta abrir a câmera padrão (índice 0)
        self.video_capture = cv2.VideoCapture(0)
        
        # Informa que a fonte é a câmera(para aplicar o flip)
        self.is_camera_source = True
        
        # Verifica se conseguiu abrir a câmera
        if not self.video_capture.isOpened():
            messagebox.showerror("Erro", "Não foi possível acessar a câmera.")
            return
        # Define os flags de estado
        self.is_video_mode = True
        # Habilita os botões de controle de vídeo
        self.pause_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.NORMAL)
        # Inicia o loop de atualização do vídeo
        self.atualizar_loop_video()

    # Método chamado pelo botão "Parar"
    def parar_video(self):
        # Se estava no modo vídeo
        if self.is_video_mode:
            self.is_video_mode = False # Desativa o modo vídeo
            # Libera o recurso da câmera/arquivo de vídeo
            if self.video_capture:
                self.video_capture.release()
            self.video_capture = None # Limpa a variável
        
        #DESATIVA TODOS OS FLAGS RELACIONADOS A VÍDEO
        self.is_tracking_mode = False # Desativa o modo rastreamento
        self.is_camera_source = False # Desativa o flag da câmera
        self.redetection_template = None # Limpa o template de re-detecção
        
        # Desabilita os botões de controle de vídeo
        self.pause_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.DISABLED)
        # Reabilita os menus de conversão e operação (que são desabilitados durante o rastreamento)
        self.conv_menu.config(state=tk.NORMAL)
        self.ops_menu.config(state=tk.NORMAL)
        # Para a música se estiver tocando
        if self.music_loaded and self.music_playing_flag:
            pygame.mixer.music.stop(); self.music_playing_flag = False

    # Método chamado pelo botão "Pausar/Continuar"
    def alternar_pausa(self):
        # Inverte o valor do flag de pausa
        self.is_paused = not self.is_paused

    # Método auxiliar chamado quando um slider ou menu muda (apenas para imagem estática)
    def _reprocessar_imagem(self):
        # Só faz algo se não estiver no modo vídeo e tiver uma imagem carregada
        if not self.is_video_mode and self.original_image is not None:
            # Aplica os filtros atuais à imagem original
            processed = self.aplicar_filtros_ao_frame(self.original_image.copy())
            # Exibe o resultado
            self._exibir_imagem(self.processed_canvas, processed)

    # Método chamado quando uma opção nos MENUS dropdown é alterada
    def _disparar_processamento(self, *args):
        # 1. Atualiza os sliders 
        self.atualizar_sliders_parametros() 
        # 2. Re-processa a imagem estática (se houver uma)
        self._reprocessar_imagem()

    # Método para tentar re-encontrar o alvo usando template matching
    def _encontrar_alvo_por_modelo(self, frame_bgr):
        # Se não capturamos um template dinâmico, não há o que fazer
        if self.redetection_template is None:
            return None
            
        # Converte o frame atual para escala de cinza
        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        
        # Pega o template (imagem em cinza) e suas dimensões (w, h)
        template = self.redetection_template
        w, h = self.redetection_template_dims

        # Limiar de confiança - quão parecido o template tem que ser com a região encontrada
        # Ajuste este valor se a re-detecção falhar ou der falso positivo
        limiar_confianca = 0.7 
        
        # Executa o template matching 
        res = cv2.matchTemplate(frame_gray, template, cv2.TM_CCOEFF_NORMED)
        # Encontra o valor máximo de similaridade e sua localização
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        
        # Imprime o score máximo encontrado (útil para debugar o limiar)
        print(f"DEBUG (Re-detecção): Confiança máxima = {max_val:.2f}")

        # Se o score máximo for maior que o limiar
        if max_val > limiar_confianca:
            # Encontramos o alvo, retorna a bounding box (x, y, w, h)
            return (max_loc[0], max_loc[1], w, h)
        
        return None

    # Função principal que aplica filtros ou rastreamento ao frame
    def aplicar_filtros_ao_frame(self, frame):
        #Parte 1: Rastreamento
        # Se estamos no modo de rastreamento e o tracker existe
        if self.is_tracking_mode and self.tracker:
            try: 
                # Tenta atualizar a posição do tracker no frame atual
                ok, bbox = self.tracker.update(frame) 
            except Exception: 
                # Se der erro no tracker 
                ok = False; bbox = None
            
            # Se o tracker encontrou o objeto neste frame
            if ok:
                # Desenha um retângulo verde ao redor do objeto
                p1 = (int(bbox[0]), int(bbox[1]))
                p2 = (int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3]))
                cv2.rectangle(frame, p1, p2, (0, 255, 0), 2, 1)
                # Toca a música se ela estiver carregada e não estiver tocando
                if self.music_loaded and not self.music_playing_flag:
                    pygame.mixer.music.play(-1); self.music_playing_flag = True # -1 toca em loop
            # Se o tracker falhou em encontrar o objeto
            else:
                # Para a música se estava tocando
                if self.music_loaded and self.music_playing_flag:
                    pygame.mixer.music.stop(); self.music_playing_flag = False
                
                #LÓGICA DE RE-DETECÇÃO
                # Tenta encontrar o alvo escaneando a tela inteira com o template
                novo_bbox = self._encontrar_alvo_por_modelo(frame)
                
                # Se a re-detecção encontrou o alvo
                if novo_bbox:
                    try:
                        # Cria um NOVO tracker e o inicializa na posição encontrada
                        self.tracker = create_tracker(self.tracker_type) 
                        self.tracker.init(frame, novo_bbox)
                        # Desenha uma caixa amarela para indicar que foi re-detectado
                        p1 = (int(novo_bbox[0]), int(novo_bbox[1]))
                        p2 = (int(novo_bbox[0] + novo_bbox[2]), int(novo_bbox[1] + novo_bbox[3]))
                        cv2.rectangle(frame, p1, p2, (0, 255, 255), 2, 1) # Amarelo = Re-detectado
                        print("Alvo re-encontrado! Reiniciando tracker")
                    except Exception as e:
                        # Informa se houve erro ao reiniciar o tracker
                        print(f"Erro ao re-inicializar o tracker: {e}")
                # Se a re-detecção NÃO encontrou o alvo
                else:
                    # Exibe uma mensagem na tela indicando que está procurando
                    cv2.putText(frame, "Procurando alvo...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    
            # Retorna o frame com o retângulo (verde ou amarelo) ou a mensagem de "Procurando"
            return frame

        # Parte 2: Filtros e Conversões (Executado se nao estiver rastreando)
        # Pega as opções selecionadas nos menus
        conv = self.conversion_var.get()
        op = self.operation_var.get()
        # Pega os valores atuais dos sliders
        params = {}
        if self.param_widgets.get("ksize"): params['ksize'] = self.param_widgets.get("ksize").get()
        if self.param_widgets.get("iters"): params['iters'] = self.param_widgets.get("iters").get()
        if self.param_widgets.get("t1"): params['t1'] = self.param_widgets.get("t1").get()
        if self.param_widgets.get("t2"): params['t2'] = self.param_widgets.get("t2").get()
        
        if self.is_video_mode:
            # Se for CÂMERA ou VÍDEO de arquivo, usa as funções OTIMIZADAS do OpenCV
            return self._aplicar_filtros_opencv(frame, conv, op, params)
        else:
            # Se for uma IMAGEM ESTÁTICA, usa as funções implementadas
            return self._aplicar_filtros_manual(frame, conv, op, params)

    # Método que aplica filtros usando funções do OpenCV 
    def _aplicar_filtros_opencv(self, frame, conv, op, params):
        img_to_process = frame.copy(); processed_op = None; is_gray = False # Inicializa variáveis
        
        # Aplica a CONVERSÃO selecionada 
        if conv == "Níveis de Cinza": img_to_process = cv2.cvtColor(img_to_process, cv2.COLOR_BGR2GRAY); is_gray = True
        elif conv == "Negativo": img_to_process = cv2.bitwise_not(img_to_process)
        elif conv == "Binária (Otsu)": gray_img = cv2.cvtColor(img_to_process, cv2.COLOR_BGR2GRAY); _, img_to_process = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); is_gray = True
        
        # Prepara a imagem para as OPERAÇÕES (algumas esperam BGR, outras Cinza)
        if is_gray and op != "Detector de Bordas (Canny)": img_para_ops = cv2.cvtColor(img_to_process, cv2.COLOR_GRAY2BGR)
        else: img_para_ops = img_to_process
        
        # Aplica a OPERAÇÃO selecionada 
        if op == "Suavização (Média)": k = params.get('ksize', 3); processed_op = cv2.blur(img_para_ops, (k, k))
        elif op == "Suavização (Mediana)": k = params.get('ksize', 3); k = k if k % 2 != 0 else k + 1; processed_op = cv2.medianBlur(img_para_ops, k)
        elif op == "Detector de Bordas (Canny)":
            t1 = params.get('t1', 100); t2 = params.get('t2', 200)
            if not is_gray: gray_img = cv2.cvtColor(img_para_ops, cv2.COLOR_BGR2GRAY) # Canny precisa de cinza
            else: gray_img = img_para_ops 
            processed_op = cv2.Canny(gray_img, t1, t2)
        elif op in ["Erosão", "Dilatação", "Abertura", "Fechamento"]:
            k = params.get('ksize', 3); iters = params.get('iters', 1); kernel = np.ones((k, k), np.uint8)
            op_map = {"Erosão": cv2.MORPH_ERODE, "Dilatação": cv2.MORPH_DILATE, "Abertura": cv2.MORPH_OPEN, "Fechamento": cv2.MORPH_CLOSE}
            processed_op = cv2.morphologyEx(img_para_ops, op_map[op], kernel, iterations=iters)
            
        # Formata a saída para sempre ser BGR (para exibição)
        if processed_op is not None:
            if len(processed_op.shape) < 3: return cv2.cvtColor(processed_op, cv2.COLOR_GRAY2BGR) # Converte cinza->BGR
            return processed_op
        if is_gray: return cv2.cvtColor(img_to_process, cv2.COLOR_GRAY2BGR) # Converte cinza->BGR
        return img_to_process # Já era BGR

    # Método que aplica filtros usando funções implementadas(LENTO)
    def _aplicar_filtros_manual(self, frame, conv, op, params):
        img_to_process = frame.copy(); processed_op = None; is_gray = False
        
        # Aplica a CONVERSÃO selecionada 
        if conv == "Níveis de Cinza": img_to_process = pm.para_cinza(img_to_process); is_gray = True
        elif conv == "Negativo": img_to_process = pm.para_negativo(img_to_process)
        elif conv == "Binária (Otsu)": gray_img = pm.para_cinza(img_to_process); img_to_process = pm.para_binario_otsu(gray_img); is_gray = True
        
        # Prepara a imagem para as OPERAÇÕES (cinza)
        if op != "Nenhuma":
            if not is_gray: img_para_ops = pm.para_cinza(img_to_process)
            else: img_para_ops = img_to_process.copy()
            
            # Aplica a OPERAÇÃO selecionada 
            if op == "Suavização (Média)": k = params.get('ksize', 3); processed_op = pm.filtro_media(img_para_ops, k)
            elif op == "Suavização (Mediana)": k = params.get('ksize', 3); processed_op = pm.filtro_mediana(img_para_ops, k)
            elif op == "Detector de Bordas (Canny)": 
                # Canny é a exceção, usei OpenCV mesmo para imagens estáticas
                t1 = params.get('t1', 100); t2 = params.get('t2', 200); processed_op = cv2.Canny(img_para_ops, t1, t2)
            elif op in ["Erosão", "Dilatação", "Abertura", "Fechamento"]:
                k = params.get('ksize', 3); iters = params.get('iters', 1); kernel = np.ones((k, k), np.uint8)
                img_bin_para_ops = pm.para_binario_otsu(img_para_ops) # Morfologia manual funciona melhor em binário
                op_map = {"Erosão": pm.erosao_manual, "Dilatação": pm.dilatacao_manual, "Abertura": pm.abertura_manual, "Fechamento": pm.fechamento_manual}
                processed_op = img_bin_para_ops
                for _ in range(iters): processed_op = op_map[op](processed_op, kernel) # Aplica N vezes
                
        # Formata a saída para sempre ser BGR
        if processed_op is not None:
            if len(processed_op.shape) < 3: return cv2.cvtColor(processed_op, cv2.COLOR_GRAY2BGR)
            return processed_op
        if is_gray: return cv2.cvtColor(img_to_process, cv2.COLOR_GRAY2BGR)
        return img_to_process

    # Método chamado pelo botão "Rastrear Objeto em Vídeo"
    def comecar_rastreamento_objeto(self):
        self.parar_video() # Para qualquer vídeo anterior
        # Abre diálogo para escolher arquivo de video
        file_path = filedialog.askopenfilename(title="Selecione o vídeo para rastreamento")
        if not file_path: return

        # Abre o arquivo de vídeo com OpenCV
        cap = cv2.VideoCapture(file_path)
        
        # Informa que a fonte não é a câmera ao vivo (para não aplicar o flip)
        self.is_camera_source = False
        
        if not cap.isOpened():
            messagebox.showerror("Erro", "Não foi possível abrir o vídeo."); return

        # Tenta pular para o início do vídeo (posição 0 milissegundos)
        try: 
            cap.set(cv2.CAP_PROP_POS_MSEC, 0)
        except Exception: 
            pass # Ignora se não funcionar

        # Lê o primeiro frame para o usuário selecionar o objeto
        ret, frame_for_selection = cap.read()
        if not ret:
            messagebox.showerror("Erro", "Não foi possível ler o frame do vídeo."); cap.release(); return
        
        # Redimensiona o frame de seleção se necessário
        h, w = frame_for_selection.shape[:2]
        max_h = 480
        scale = 1.0
        if h > max_h:
            scale = max_h / h
            frame_for_selection = cv2.resize(frame_for_selection, (int(w*scale), int(h*scale)))
        self.tracker_scale = scale # Guarda a escala usada (pode ser útil)
        
        # Mostra o frame e permite ao usuário desenhar um retângulo (ROI = Region of Interest)
        # Bloqueia a execução até o usuário pressionar Enter ou Esc
        bbox = cv2.selectROI("Selecione o Objeto e pressione ENTER", frame_for_selection, False)
        cv2.destroyWindow("Selecione o Objeto e pressione ENTER") # Fecha a janela de seleção
        
        # Verifica se o usuário selecionou uma área válida
        if not (bbox and bbox[2] > 0 and bbox[3] > 0):
            cap.release() # Libera o vídeo
            messagebox.showwarning("Aviso", "Nenhum objeto selecionado ou seleção inválida.")
            return

        # Salva o template de re-detecção
        try:
            # Pega as coordenadas e dimensões da caixa selecionada (bbox)
            (x, y, w, h) = [int(v) for v in bbox]
            # Recorta a região selecionada do frame
            crop = frame_for_selection[y:y+h, x:x+w]
            # Converte a região recortada para escala de cinza
            self.redetection_template = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # Guarda as dimensões do template
            self.redetection_template_dims = (w, h)
            print("Template de re-detecção dinâmico foi capturado")
        except Exception as e:
            # Informa se houve erro ao criar o template
            print(f"Falha ao criar template de re-detecção: {e}")

        # Tenta inicializar o tracker com o frame e a caixa selecionada
        try:
            self.is_tracking_mode = True # Ativa o modo rastreamento
            self.tracker = create_tracker(self.tracker_type) # Cria o objeto tracker
            self.tracker.init(frame_for_selection, bbox) # Inicializa o tracker
        except Exception as e:
            # Informa se houve erro na inicialização
            messagebox.showerror("Erro", f"Falha ao inicializar o rastreador: {e}"); cap.release(); return
        
        # Desabilita os menus durante o rastreamento para evitar conflitos
        self.conv_menu.config(state=tk.DISABLED); self.ops_menu.config(state=tk.DISABLED)
        # Guarda a captura de vídeo e ativa os flags e botões
        self.video_capture = cap
        self.is_video_mode = True
        self.pause_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.NORMAL)
        # Inicia o loop de atualização do vídeo
        self.atualizar_loop_video()

    # Método para criar ou recriar os sliders de parâmetros
    def atualizar_sliders_parametros(self, *args):
        # Destrói todos os widgets que estavam dentro do frame de parâmetros
        for widget in self.params_frame.winfo_children(): widget.destroy()
        # Limpa os dicionários que guardavam referências aos sliders
        self.param_widgets.clear(); self.param_value_labels.clear()
        
        # Verifica qual operação está selecionada no menu
        operation = self.operation_var.get()
        # Cria os sliders apropriados para a operação selecionada
        if operation in ["Suavização (Média)", "Suavização (Mediana)"]: 
            self._criar_slider("ksize", "Tamanho do Kernel (ímpar):", 1, 21, 3, resolution=2) # resolution=2 para ímpares
        elif operation == "Detector de Bordas (Canny)": 
            self._criar_slider("t1", "Threshold 1:", 0, 255, 100)
            self._criar_slider("t2", "Threshold 2:", 0, 255, 200)
        elif operation in ["Erosão", "Dilatação", "Abertura", "Fechamento"]: 
            self._criar_slider("ksize", "Tamanho do Kernel (ímpar):", 1, 15, 3, resolution=2)
            self._criar_slider("iters", "Iterações:", 1, 10, 1)

    # Método auxiliar para criar um slider com label e valor
    def _criar_slider(self, name, text, from_, to, default, resolution=1):
        # Cria um frame para agrupar o label, slider e valor
        control_frame = tk.Frame(self.params_frame); control_frame.pack(fill=tk.X, pady=2)
        # Frame interno para o label do parâmetro e o label do valor (na mesma linha)
        label_value_frame = tk.Frame(control_frame); label_value_frame.pack(fill=tk.X)
        tk.Label(label_value_frame, text=text).pack(side=tk.LEFT) # Label do parâmetro (ex: "Threshold 1:")
        value_label = tk.Label(label_value_frame, text=str(default), width=4); value_label.pack(side=tk.RIGHT, padx=4) # Label que mostra o valor atual
        
        # Variável Tkinter para associar ao slider
        var = tk.IntVar(value=default)
        
        # Função chamada quando o valor do slider muda
        def command_func(val, n=name, v=var): 
            value_label.config(text=str(int(float(val)))) # Atualiza o label do valor
            self._ao_mudar_slider(n, val) # Chama a função principal de mudança
            
        # Cria o widget Scale (slider)
        slider = tk.Scale(control_frame, from_=from_, to=to, orient=tk.HORIZONTAL, resolution=resolution, variable=var, command=command_func)
        slider.pack(fill=tk.X) # Faz o slider ocupar a largura
        
        # Guarda referências ao slider e ao label do valor nos dicionários
        self.param_widgets[name] = slider 
        self.param_value_labels[name] = value_label

    # Método chamado quando o valor de qualquer slider é alterado
    def _ao_mudar_slider(self, name, value):
        # Atualiza o label que mostra o valor 
        if name in self.param_value_labels:
            try: self.param_value_labels[name].config(text=str(int(float(value))))
            except Exception: self.param_value_labels[name].config(text=str(value))
        # Re-processa a imagem estática para mostrar o efeito da mudança do parâmetro
        self._reprocessar_imagem()

    # Funções de Análise de Imagem (só rodam em imagens estáticas)

    # Pega a imagem original e aplica binarização de Otsu manual
    def obter_imagem_binaria_para_analise(self):
        if self.original_image is None: messagebox.showerror("Erro", "Carregue uma imagem estática primeiro."); return None
        if self.is_video_mode: messagebox.showwarning("Aviso", "Análise funciona apenas em imagens carregadas."); return None
        gray = pm.para_cinza(self.original_image.copy()); binary = pm.para_binario_otsu(gray); return binary

    # Calcula área, perímetro, diâmetro e desenha bounding box usando funções manuais
    def analisar_imagem_binaria(self):
        binary_image = self.obter_imagem_binaria_para_analise()
        if binary_image is None: return
        
        # Chama a função manual que retorna uma lista com resultados
        resultados = pm.analisar_objetos_binarios_manual(binary_image); 
        
        # Prepara uma imagem de saída para desenhar os contornos e números
        output_img = cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)
        for i, res in enumerate(resultados):
            # Pega as coordenadas do bounding box para desenhar o número
            (x, y, w, h) = res['bbox']
            # Desenha o retângulo (bounding box) e o número do objeto na imagem de saída
            cv2.rectangle(output_img, (x, y), (x + w, y + h), (0, 255, 0), 2); 
            cv2.putText(output_img, str(i+1), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
            
        # Exibe a imagem com os desenhos no canvas principal
        self._exibir_imagem(self.processed_canvas, output_img); 
        
        # 1. Criar uma nova janela (Toplevel)
        result_window = tk.Toplevel(self.root)
        result_window.title("Análise Binária Detalhada")
        result_window.geometry("400x300") # Define um tamanho inicial para a janela

        # 2. Criar um Frame para conter o Text e o Scrollbar (melhor organização)
        text_frame = tk.Frame(result_window)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 3. Criar a Barra de Rolagem (Scrollbar)
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y) # Posiciona à direita

        # 4. Criar o Widget de Texto (Text)
        text_widget = tk.Text(text_frame, wrap=tk.WORD, yscrollcommand=scrollbar.set)
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True) # Ocupa o espaço restante

        # 5. Configurar a Scrollbar para controlar o Text
        scrollbar.config(command=text_widget.yview)

        # 6. Inserir o texto dos resultados no Widget Text
        header = f"Objetos encontrados: {len(resultados)}\n{'-'*30}\n\n"
        text_widget.insert(tk.END, header) # Insere o cabeçalho no final (END)

        for i, res in enumerate(resultados):
            area = res['area']; perimetro = res['perimetro']; diametro = res['diametro']
            # Monta a string para cada objeto
            line = f"Objeto {i+1}:\n"
            line += f"  Área      = {area:.0f} pixels\n"
            line += f"  Perímetro = {perimetro:.1f} pixels\n"
            line += f"  Diâmetro  = {diametro:.1f} pixels\n\n"
            # Insere a string no final do widget Text
            text_widget.insert(tk.END, line)

        # 7. Tornar o Widget Text somente leitura (opcional, mas recomendado)
        text_widget.config(state=tk.DISABLED) 

    # Conta objetos usando crescimento de região manual
    def contar_objetos(self):
        binary_image = self.obter_imagem_binaria_para_analise()
        if binary_image is None: return
        # Chama a função manual que retorna a contagem
        count = pm.contar_objetos_manual(binary_image); 
        # Mostra o resultado em uma caixa de mensagem
        messagebox.showinfo("Contagem de Objetos", f"Objetos encontrados: {count}")

    # Calcula e exibe o histograma usando a função manual
    def mostrar_histograma(self):
        if self.is_video_mode: return messagebox.showwarning("Aviso", "Esta função é apenas para imagens estáticas.")
        if self.original_image is None: return messagebox.showerror("Erro", "Carregue uma imagem.")
        # Pega a imagem processada atual (aplicando os filtros selecionados)
        processed_img_bgr = self.aplicar_filtros_ao_frame(self.original_image.copy())
        
        # Cria uma nova janela Toplevel para o gráfico
        hist_window = tk.Toplevel(self.root); hist_window.title("Histograma")
        # Cria a figura e os eixos do Matplotlib
        fig = Figure(figsize=(5, 4), dpi=100); ax = fig.add_subplot(111)
        
        # Verifica se a imagem processada é cinza ou colorida
        b, g, r = cv2.split(processed_img_bgr); is_gray = np.array_equal(b, g) and np.array_equal(g, r)
        
        if is_gray:
             # Se for cinza, calcula histograma de um canal usando a função manual
             hist = pm.calcular_histograma(b); ax.plot(hist, color='gray'); ax.set_title("Histograma (Níveis de Cinza)")
        else:
            # Se for colorida, calcula para cada canal B, G, R
            color = ('b', 'g', 'r')
            for i, col in enumerate(color): 
                hist = pm.calcular_histograma(processed_img_bgr[:, :, i]); ax.plot(hist, color=col)
            ax.set_title("Histograma (Canais de Cor)")
            
        # Configurações do gráfico
        ax.set_xlabel("Níveis de Intensidade"); ax.set_ylabel("Quantidade de Pixels"); ax.set_xlim([0, 255]); ax.grid(True)
        
        # Cria o canvas do Matplotlib para Tkinter e o exibe na nova janela
        canvas = FigureCanvasTkAgg(fig, master=hist_window); canvas.draw(); canvas.get_tk_widget().pack()