import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import pygame
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class ImageVideoProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Processador de Imagens e Vídeos - Projeto Final (Versão Corrigida)")
        
        # --- Variáveis de Estado ---
        self.original_image = None
        self.video_capture = None
        self.is_video_mode = False
        self.is_paused = False
        
        # --- Para Rastreamento ---
        self.tracker_type = "CSRT"  # CSRT é mais preciso, mas KCF pode ser mais rápido
        self.tracker = None
        self.is_tracking_mode = False
        self.music_playing_flag = False
        self.music_loaded = False
        self.tracker_scale = 1.0  # escala aplicada ao frame usado para seleção do ROI

        try:
            pygame.mixer.init()
            pygame.mixer.music.load("spiderman_theme.mp3")
            self.music_loaded = True
        except Exception:
            print("AVISO: 'spiderman_theme.mp3' não encontrado ou pygame não inicializado.")

        self.main_frame = tk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        self._setup_controls_panel()
        self._setup_display_panel()
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def _setup_controls_panel(self):
        controls_frame = tk.Frame(self.main_frame, width=350, bd=2, relief=tk.RIDGE)
        controls_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        # Removido controls_frame.pack_propagate(False) para permitir que o frame se redimensione com os sliders

        acq_frame = ttk.LabelFrame(controls_frame, text="1. Aquisição")
        acq_frame.pack(fill=tk.X, padx=5, pady=5)
        tk.Button(acq_frame, text="Carregar Imagem", command=self.load_image).pack(fill=tk.X, padx=5, pady=2)
        tk.Button(acq_frame, text="Acessar Câmera", command=self.start_camera).pack(fill=tk.X, padx=5, pady=2)

        conv_frame = ttk.LabelFrame(controls_frame, text="2. Conversões")
        conv_frame.pack(fill=tk.X, padx=5, pady=5)
        self.conversion_var = tk.StringVar(value="Nenhuma")
        options = ["Nenhuma", "Níveis de Cinza", "Negativo", "Binária (Otsu)"]
        self.conv_menu = ttk.OptionMenu(conv_frame, self.conversion_var, options[0], *options, command=self._trigger_processing)
        self.conv_menu.pack(fill=tk.X, padx=5, pady=2)

        ops_frame = ttk.LabelFrame(controls_frame, text="3. Operações")
        ops_frame.pack(fill=tk.X, padx=5, pady=5)
        self.operation_var = tk.StringVar(value="Nenhuma")
        ops_options = ["Nenhuma", "Suavização (Média)", "Suavização (Mediana)", "Detector de Bordas (Canny)", "Erosão", "Dilatação", "Abertura", "Fechamento"]
        self.ops_menu = ttk.OptionMenu(ops_frame, self.operation_var, ops_options[0], *ops_options, command=self._trigger_processing)
        self.ops_menu.pack(fill=tk.X, padx=5, pady=2)
        
        self.params_frame = tk.Frame(ops_frame)
        # Usamos fill=tk.BOTH e expand=True para garantir que o frame se expanda para acomodar o conteúdo
        self.params_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.param_widgets = {}  # guarda o widget Scale
        self.param_value_labels = {}  # guarda o Label que mostra o valor atual do slider
        self.update_param_sliders() # Chama a função para garantir que os sliders sejam criados na inicialização, se necessário

        img_ops_frame = ttk.LabelFrame(controls_frame, text="4. Análise de Imagem")
        img_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        tk.Button(img_ops_frame, text="Histograma", command=self.show_histogram).pack(fill=tk.X, padx=5, pady=2)
        tk.Button(img_ops_frame, text="Análise Binária", command=self.analyze_binary_image).pack(fill=tk.X, padx=5, pady=2)
        tk.Button(img_ops_frame, text="Contagem de Objetos", command=self.count_objects).pack(fill=tk.X, padx=5, pady=2)

        vid_ops_frame = ttk.LabelFrame(controls_frame, text="5. Rastreamento em Vídeo")
        vid_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        tk.Button(vid_ops_frame, text="Rastrear Homem-Aranha", command=self.start_spiderman_tracking).pack(fill=tk.X, padx=5, pady=2)

        vid_ctrl_frame = ttk.LabelFrame(controls_frame, text="Controles de Vídeo")
        vid_ctrl_frame.pack(fill=tk.X, padx=5, pady=5)
        self.pause_button = tk.Button(vid_ctrl_frame, text="Pausar/Continuar", command=self.toggle_pause, state=tk.DISABLED)
        self.pause_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.stop_button = tk.Button(vid_ctrl_frame, text="Parar", command=self.stop_video, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    def _setup_display_panel(self):
        display_frame = tk.Frame(self.main_frame)
        display_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.original_label = ttk.Label(display_frame, text="Original", anchor=tk.CENTER)
        self.original_label.pack(fill=tk.X)
        self.original_canvas = tk.Label(display_frame, background='gray')
        self.original_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.processed_label = ttk.Label(display_frame, text="Processado", anchor=tk.CENTER)
        self.processed_label.pack(fill=tk.X)
        self.processed_canvas = tk.Label(display_frame, background='dark gray')
        self.processed_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def on_closing(self):
        self.stop_video()
        cv2.destroyAllWindows()
        self.root.destroy()

    def _display_image(self, canvas, image):
        if image is None: return
        try:
            img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            img_tk = ImageTk.PhotoImage(image=img_pil)
            canvas.config(image=img_tk)
            canvas.image = img_tk
        except Exception:
            pass

    def update_video_loop(self):
        if not self.is_video_mode: return
        if not self.is_paused:
            if self.video_capture and self.video_capture.isOpened():
                ret, frame = self.video_capture.read()
                if not ret:
                    self.stop_video(); return
                
                # Otimização: Redimensiona o frame UMA VEZ (mesma escala usada na seleção do ROI)
                h, w = frame.shape[:2]
                max_h = 480
                scale = 1.0
                if h > max_h:
                    scale = max_h / h
                    new_w, new_h = int(w * scale), int(h * scale)
                    frame = cv2.resize(frame, (new_w, new_h))

                # Se não estiver rastreando, mostra o original. Se estiver, limpa a tela original.
                if not self.is_tracking_mode:
                    self._display_image(self.original_canvas, frame)
                else:
                    # Se rastreando, o processamento (tracker.update) precisa receber frames com a mesma escala
                    self.original_canvas.config(image=None); self.original_canvas.image = None

                processed_frame = self.apply_filters_to_frame(frame)
                self._display_image(self.processed_canvas, processed_frame)
        # chamada mais lenta para reduzir carga (aprox 30 fps)
        self.root.after(30, self.update_video_loop)

    def load_image(self):
        self.stop_video()
        file_path = filedialog.askopenfilename()
        if not file_path: return
        self.original_image = cv2.imread(file_path)
        # redimensiona se estiver muito grande para a GUI
        h, w = self.original_image.shape[:2]
        max_h = 480
        if h > max_h:
            scale = max_h / h
            self.original_image = cv2.resize(self.original_image, (int(w*scale), int(h*scale)))
        self._display_image(self.original_canvas, self.original_image)
        self._trigger_processing()

    def start_camera(self):
        self.stop_video()
        self.is_tracking_mode = False
        self.video_capture = cv2.VideoCapture(0)
        if not self.video_capture.isOpened():
            messagebox.showerror("Erro", "Não foi possível acessar a câmera.")
            return
        self.is_video_mode = True
        self.pause_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.NORMAL)
        self.update_video_loop()

    def stop_video(self):
        if self.is_video_mode:
            self.is_video_mode = False
            try:
                self.video_capture.release()
            except Exception:
                pass
            self.video_capture = None
        self.is_tracking_mode = False
        self.pause_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.DISABLED)
        self.conv_menu.config(state=tk.NORMAL)
        self.ops_menu.config(state=tk.NORMAL)
        if self.music_loaded and self.music_playing_flag:
            pygame.mixer.music.stop(); self.music_playing_flag = False

    def toggle_pause(self):
        self.is_paused = not self.is_paused

    def _trigger_processing(self, *args):
        # 1. Atualiza os sliders de parâmetros
        self.update_param_sliders()
        
        # 2. Processa a imagem se não estiver no modo vídeo
        if not self.is_video_mode and self.original_image is not None:
            processed = self.apply_filters_to_frame(self.original_image.copy())
            self._display_image(self.processed_canvas, processed)

    def apply_filters_to_frame(self, frame):
        # Bloco de Rastreamento
        if self.is_tracking_mode and self.tracker:
            try:
                ok, bbox = self.tracker.update(frame)
            except Exception:
                # tracker falhou por alguma incompatibilidade
                ok = False; bbox = None

            if ok:
                p1 = (int(bbox[0]), int(bbox[1]))
                p2 = (int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3]))
                cv2.rectangle(frame, p1, p2, (0, 255, 0), 2, 1)
                # Toca a música se o rastreamento for bem-sucedido
                if self.music_loaded and not self.music_playing_flag:
                    pygame.mixer.music.play(-1)
                    self.music_playing_flag = True
            else:
                # Para a música se o rastreamento falhar
                cv2.putText(frame, "Falha no Rastreamento", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                if self.music_loaded and self.music_playing_flag:
                    pygame.mixer.music.stop()
                    self.music_playing_flag = False
            return frame # Retorna o frame com o rastreamento, sem aplicar outros filtros
        
        # Bloco de Filtros e Conversões
        img_to_process = frame.copy()
        conv = self.conversion_var.get()
        op = self.operation_var.get()

        if conv == "Níveis de Cinza": img_to_process = cv2.cvtColor(img_to_process, cv2.COLOR_BGR2GRAY)
        elif conv == "Negativo": img_to_process = cv2.bitwise_not(img_to_process)
        elif conv == "Binária (Otsu)":
            gray = cv2.cvtColor(img_to_process, cv2.COLOR_BGR2GRAY)
            _, img_to_process = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        img_for_ops = cv2.cvtColor(img_to_process, cv2.COLOR_GRAY2BGR) if len(img_to_process.shape) == 2 else img_to_process

# Lógica para aplicar operações baseadas nos sliders (VERSÃO CORRIGIDA)
        if op != "Nenhuma":
            # Acessa os widgets de forma segura
            if op == "Suavização (Média)":
                k_widget = self.param_widgets.get("ksize")
                if k_widget:
                    k = k_widget.get()
                    return cv2.blur(img_for_ops, (k, k))
            
            elif op == "Suavização (Mediana)":
                k_widget = self.param_widgets.get("ksize")
                if k_widget:
                    k = k_widget.get()
                    # Garante que o kernel seja ímpar
                    k = k if k % 2 != 0 else k + 1
                    return cv2.medianBlur(img_for_ops, k)

            elif op == "Detector de Bordas (Canny)":
                t1_widget = self.param_widgets.get("t1")
                t2_widget = self.param_widgets.get("t2")
                if t1_widget and t2_widget:
                    t1 = t1_widget.get()
                    t2 = t2_widget.get()
                    gray = cv2.cvtColor(img_for_ops, cv2.COLOR_BGR2GRAY)
                    canny = cv2.Canny(gray, t1, t2)
                    return cv2.cvtColor(canny, cv2.COLOR_GRAY2BGR)

            elif op in ["Erosão", "Dilatação", "Abertura", "Fechamento"]:
                k_widget = self.param_widgets.get("ksize")
                iters_widget = self.param_widgets.get("iters")
                if k_widget and iters_widget:
                    k = k_widget.get()
                    iters = iters_widget.get()
                    kernel = np.ones((k, k), np.uint8)
                    op_map = {
                        "Erosão": cv2.MORPH_ERODE, 
                        "Dilatação": cv2.MORPH_DILATE, 
                        "Abertura": cv2.MORPH_OPEN, 
                        "Fechamento": cv2.MORPH_CLOSE
                    }
                    return cv2.morphologyEx(img_for_ops, op_map[op], kernel, iterations=iters)

        # Se nenhuma operação foi aplicada, retorna a imagem como está (após a conversão)
        return img_for_ops

    def _create_tracker(self):
        # cria tracker com fallback entre cv2 e cv2.legacy
        if self.tracker_type == "KCF":
            if hasattr(cv2, 'TrackerKCF_create'):
                return cv2.TrackerKCF_create()
            elif hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'):
                return cv2.legacy.TrackerKCF_create()
        else:
            if hasattr(cv2, 'TrackerCSRT_create'):
                return cv2.TrackerCSRT_create()
            elif hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'):
                return cv2.legacy.TrackerCSRT_create()
        raise RuntimeError('Rastreador não disponível na sua versão do OpenCV')

    def start_spiderman_tracking(self):
        self.stop_video()
        file_path = filedialog.askopenfilename(title="Selecione o vídeo do Homem-Aranha")
        if not file_path: return

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            messagebox.showerror("Erro", "Não foi possível abrir o vídeo."); return

        # tenta posicionar em 11s, mas não falha se não funcionar
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, 11000)
        except Exception:
            pass

        ret, frame_for_selection = cap.read()
        if not ret:
            messagebox.showerror("Erro", "Não foi possível ler o frame do vídeo."); cap.release(); return

        # redimensiona o frame de seleção para a mesma escala que usamos no loop de vídeo
        h, w = frame_for_selection.shape[:2]
        max_h = 480
        scale = 1.0
        if h > max_h:
            scale = max_h / h
            frame_for_selection = cv2.resize(frame_for_selection, (int(w*scale), int(h*scale)))
        self.tracker_scale = scale

        # usa uma janela OpenCV para seleção (bloqueante) — ok aqui pois já estamos fora do loop principal
        bbox = cv2.selectROI("Selecione o Homem-Aranha e pressione ENTER", frame_for_selection, False)
        cv2.destroyWindow("Selecione o Homem-Aranha e pressione ENTER")

        # Validação do BBox para garantir que a seleção é válida
        if not (bbox and bbox[2] > 0 and bbox[3] > 0):
            cap.release()
            messagebox.showwarning("Aviso", "Nenhum objeto selecionado ou seleção inválida.")
            return

        if bbox and bbox[2] > 0: # Esta verificação agora é redundante, mas mantida por segurança
            try:
                self.is_tracking_mode = True
                self.tracker = self._create_tracker()
                self.tracker.init(frame_for_selection, bbox)
            except Exception as e:
                messagebox.showerror("Erro", f"Falha ao inicializar o rastreador: {e}"); cap.release(); return
            
            # desabilita controles que alteram processamento durante rastreamento
            self.conv_menu.config(state=tk.DISABLED); self.ops_menu.config(state=tk.DISABLED)
            
            self.video_capture = cap
            self.is_video_mode = True
            self.pause_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.NORMAL)
            self.update_video_loop()
        else:
            cap.release(); messagebox.showwarning("Aviso", "Nenhum objeto selecionado.")

    def update_param_sliders(self, *args):
        for widget in self.params_frame.winfo_children(): widget.destroy()
        self.param_widgets.clear()
        self.param_value_labels.clear()
        
        operation = self.operation_var.get()
        if operation in ["Suavização (Média)", "Suavização (Mediana)"]:
            # Kernel size deve ser ímpar
            self._create_slider("ksize", "Tamanho do Kernel (ímpar):", 1, 21, 3, resolution=2)
        elif operation == "Detector de Bordas (Canny)":
            self._create_slider("t1", "Threshold 1:", 0, 255, 100)
            self._create_slider("t2", "Threshold 2:", 0, 255, 200)
        elif operation in ["Erosão", "Dilatação", "Abertura", "Fechamento"]:
            # Kernel size deve ser ímpar
            self._create_slider("ksize", "Tamanho do Kernel (ímpar):", 1, 15, 3, resolution=2)
            self._create_slider("iters", "Iterações:", 1, 10, 1)

    def _create_slider(self, name, text, from_, to, default, resolution=1):
        # Frame principal para o conjunto de controle (Label + Slider)
        control_frame = tk.Frame(self.params_frame)
        control_frame.pack(fill=tk.X, pady=2)
        
        # Frame para o Label e o valor (na mesma linha)
        label_value_frame = tk.Frame(control_frame)
        label_value_frame.pack(fill=tk.X)
        
        tk.Label(label_value_frame, text=text).pack(side=tk.LEFT)
        value_label = tk.Label(label_value_frame, text=str(default), width=4)
        value_label.pack(side=tk.RIGHT, padx=4)
        
        # Cria a variável para o slider
        var = tk.IntVar(value=default)
        
        # A função de comando agora usa a variável e o nome
        def command_func(val, n=name, v=var):
            # Atualiza o label do valor
            value_label.config(text=str(int(float(val))))
            # Chama a função de mudança principal
            self._on_slider_change(n, val)
            
        # Slider (na linha seguinte, dentro do control_frame)
        slider = tk.Scale(control_frame, from_=from_, to=to, orient=tk.HORIZONTAL, resolution=resolution, variable=var, command=command_func)
        slider.pack(fill=tk.X)
        
        self.param_widgets[name] = slider
        self.param_value_labels[name] = value_label

    def _on_slider_change(self, name, value):
        # atualiza label do valor e reprocessa (para mostrar resultado imediato)
        if name in self.param_value_labels:
            try:
                self.param_value_labels[name].config(text=str(int(float(value))))
            except Exception:
                self.param_value_labels[name].config(text=str(value))
        self._trigger_processing()

    # --- Funções de Análise (Apenas Imagens) ---
    def get_binary_image_for_analysis(self):
        source_img = self.apply_filters_to_frame(self.original_image.copy()) if not self.is_video_mode else None
        if source_img is None: messagebox.showerror("Erro", "Análise funciona apenas em imagens carregadas."); return None
        if len(source_img.shape) == 3: gray = cv2.cvtColor(source_img, cv2.COLOR_BGR2GRAY)
        else: gray = source_img
        _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def analyze_binary_image(self):
        if self.is_video_mode: return messagebox.showwarning("Aviso", "Esta função é apenas para imagens estáticas.")
        binary_image = self.get_binary_image_for_analysis()
        if binary_image is None: return
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result_text = f"Objetos encontrados: {len(contours)}\n\n"
        output_img = cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)
        for i, cnt in enumerate(contours):
            if cv2.contourArea(cnt) < 20: continue
            area = cv2.contourArea(cnt); perimeter = cv2.arcLength(cnt, True)
            x, y, w, h = cv2.boundingRect(cnt); diameter = np.sqrt(w**2 + h**2)
            result_text += f"Obj {i+1}: Área={area:.0f}, Perímetro={perimeter:.1f}\n"
            cv2.drawContours(output_img, [cnt], -1, (0, 255, 0), 2); cv2.putText(output_img, str(i+1), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
        self._display_image(self.processed_canvas, output_img); messagebox.showinfo("Análise Binária", result_text)

    def count_objects(self):
        if self.is_video_mode: return messagebox.showwarning("Aviso", "Esta função é apenas para imagens estáticas.")
        binary_image = self.get_binary_image_for_analysis()
        if binary_image is None: return
        count = 0; img_copy = binary_image.copy()
        h, w = img_copy.shape
        for i in range(h):
            for j in range(w):
                if img_copy[i, j] == 255: count += 1; cv2.floodFill(img_copy, None, (j, i), 64)
        messagebox.showinfo("Contagem de Objetos", f"Objetos encontrados: {count}")

    def show_histogram(self):
        if self.is_video_mode: return messagebox.showwarning("Aviso", "Esta função é apenas para imagens estáticas.")
        if self.original_image is None: return messagebox.showerror("Erro", "Carregue uma imagem.")
        processed_img = self.apply_filters_to_frame(self.original_image.copy())
        hist_window = tk.Toplevel(self.root); hist_window.title("Histograma")
        fig = Figure(figsize=(5, 4), dpi=100); ax = fig.add_subplot(111)
        if len(processed_img.shape) == 2 or (len(processed_img.shape) == 3 and processed_img.shape[2] == 1):
             ax.hist(processed_img.ravel(), 256, [0, 256])
        else:
            color = ('b', 'g', 'r');
            for i, col in enumerate(color):
                hist = cv2.calcHist([processed_img], [i], None, [256], [0, 256]); ax.plot(hist)
        canvas = FigureCanvasTkAgg(fig, master=hist_window); canvas.draw(); canvas.get_tk_widget().pack()

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageVideoProcessorApp(root)
    root.mainloop()
