import numpy as np
import cv2 

#3)Conversões
def para_cinza(img_bgr):
    """
    (3a) Converte uma imagem BGR para níveis de cinza
    """
    if len(img_bgr.shape) < 3:
        return img_bgr # Já é cinza
    
    # img[:,:,0] é B, img[:,:,1] é G, img[:,:,2] é R
    c = img_bgr[:,:,0]//3 + img_bgr[:,:,1]//3 + img_bgr[:,:,2]//3
    # Converte para uint8 para ser uma imagem válida
    return c.astype(np.uint8)

def para_negativo(img):
    """
    (3b) Converte uma imagem para negativo
    """
    c = 255 - img
    return c

def para_binario_otsu(img_cinza):
    """
    (3c) Converte imagem em cinza para binária usando o método de Otsu
    """
    # 1. Calcular o histograma
    hist = calcular_histograma(img_cinza)
    
    # 2. Calcular o total de pixels
    total_pixels = img_cinza.shape[0] * img_cinza.shape[1]
    
    soma_total = 0
    for t in range(256):
        soma_total += t * hist[t]

    soma_B = 0  # Soma dos pixels do background
    w_B = 0     # Peso (contagem) do background
    w_F = 0     # Peso (contagem) do foreground

    max_var = 0  # Variância máxima entre classes
    limiar = 0   # Limiar ótimo

    for t in range(256):
        w_B += hist[t]  # Adiciona contagem de pixels ao background
        if w_B == 0:
            continue

        w_F = total_pixels - w_B  # Pixels restantes são foreground
        if w_F == 0:
            break

        soma_B += t * hist[t]

        # Médias das classes
        m_B = soma_B / w_B
        m_F = (soma_total - soma_B) / w_F

        # Variância entre classes
        var_entre = w_B * w_F * ((m_B - m_F) ** 2)

        if var_entre > max_var:
            max_var = var_entre
            limiar = t

    # 3. Aplicar o limiar encontrado
    img_binaria = img_cinza.copy()
    img_binaria[img_cinza > limiar] = 255
    img_binaria[img_cinza <= limiar] = 0
    
    return img_binaria.astype(np.uint8)


# 4) Operações (Filtros e Morfologia)
def _image_convolution(f, w, debug=False):
    """
    Função de convolução base 
    """
    N,M = f.shape
    n,m = w.shape
    
    a = int((n-1)/2)
    b = int((m-1)/2)

    w_flip = np.flip( np.flip(w, 0) , 1)

    g = np.zeros(f.shape, dtype=np.uint8)

    for x in range(a,N-a):
        for y in range(b,M-b):
            sub_f = f[ x-a : x+a+1 , y-b:y+b+1 ]
            if (debug==True):
                print(str(x)+","+str(y)+" - subimage:\n"+str(sub_f))
            pixel_value = np.sum( np.multiply(sub_f, w_flip))
            # Garante que o valor do pixel esteja no range [0, 255]
            g[x,y] = np.clip(pixel_value, 0, 255)

    return g

def filtro_media(imagem_cinza, tamanho_janela):
    """
    (4a) Aplica um filtro de média com janela variável.
    """
    if tamanho_janela % 2 == 0:
        tamanho_janela += 1
        
    kernel = np.ones((tamanho_janela, tamanho_janela), np.float32) / (tamanho_janela * tamanho_janela)
    
    # Usa a função de convolução manual
    return _image_convolution(imagem_cinza, kernel)

def filtro_mediana(img_cinza, ksize):
    """
    (4a) Aplica um filtro de mediana com janela variável.
    """
    if ksize % 2 == 0:
        ksize += 1
    
    a = ksize // 2
    h, w = img_cinza.shape
    
    # Adiciona padding para tratar as bordas
    img_pad = cv2.copyMakeBorder(img_cinza, a, a, a, a, cv2.BORDER_REPLICATE)
    img_out = np.zeros_like(img_cinza)

    for x in range(h):
        for y in range(w):
            # Extrai a vizinhança (já está no sistema de coords da imagem com padding)
            vizinhanca = img_pad[x : x + ksize, y : y + ksize]
            # Calcula a mediana da vizinhança
            mediana = np.median(vizinhanca)
            img_out[x, y] = mediana
            
    return img_out.astype(np.uint8)

def _operacao_morfologica(img_bin, kernel, operacao):
    """
    (4c) Função base para Erosão e Dilatação manual.
    'operacao' pode ser 'min' (erosão) ou 'max' (dilatação).
    """
    k_h, k_w = kernel.shape
    a, b = k_h // 2, k_w // 2
    h, w = img_bin.shape
    
    # Padding com valor oposto da operação para não interferir
    # Erosão (min): padding com 255
    # Dilatação (max): padding com 0
    pad_value = 255 if operacao == 'min' else 0
    img_pad = cv2.copyMakeBorder(img_bin, a, a, b, b, cv2.BORDER_CONSTANT, value=pad_value)
    
    img_out = np.zeros_like(img_bin)
    
    for x in range(h):
        for y in range(w):
            vizinhanca = img_pad[x : x + k_h, y : y + k_w]
            
            # Aplica o kernel como uma máscara
            # Pega apenas os pixels da vizinhança onde o kernel é 1
            vizinhanca_aplicada = vizinhanca[kernel == 1]
            
            if operacao == 'min':
                img_out[x, y] = np.min(vizinhanca_aplicada)
            else: # 'max'
                img_out[x, y] = np.max(vizinhanca_aplicada)
                
    return img_out.astype(np.uint8)

def erosao_manual(img_bin, kernel):
    """(4c) Erosão"""
    return _operacao_morfologica(img_bin, kernel, 'min')

def dilatacao_manual(img_bin, kernel):
    """(4c) Dilatação"""
    return _operacao_morfologica(img_bin, kernel, 'max')

def abertura_manual(img_bin, kernel):
    """(4c) Abertura(Erosão seguida de Dilatação)"""
    return dilatacao_manual(erosao_manual(img_bin, kernel), kernel)

def fechamento_manual(img_bin, kernel):
    """(4c) Fechamento(Dilatação seguida de Erosão)"""
    return erosao_manual(dilatacao_manual(img_bin, kernel), kernel)


# 5) Operações em Imagens(Análise)

def calcular_histograma(img):
    """
    (5a) Calcula o histograma de uma imagem (cinza ou um canal de cor).
    """
    # ravel() achata a imagem em um array 1D
    # bincount() conta a ocorrência de cada valor
    # minlength=256 garante que o array tenha tamanho 256
    hist = np.bincount(img.ravel(), minlength=256)
    return hist


def _crescimento_regiao(img_bin, h, w, x_start, y_start, visitado):
    """
    (5b/5c) Algoritmo de crescimento de região (Flood Fill) auxiliar.
    Usa uma pilha (stack) para evitar recursão.
    Retorna a lista de pixels do objeto e a matriz de visitados.
    """
    pixels_objeto = []
    pilha = [(x_start, y_start)] # (linha, coluna)
    visitado[x_start, y_start] = True
    
    # 4-vizinhança (Norte, Sul, Leste, Oeste)
    vizinhos = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while pilha:
        x, y = pilha.pop()
        pixels_objeto.append((x, y)) # Adiciona pixel à lista do objeto

        for dx, dy in vizinhos:
            nx, ny = x + dx, y + dy
            
            # Verifica limites da imagem
            if 0 <= nx < h and 0 <= ny < w:
                # Verifica se é pixel de objeto (255) e não foi visitado
                if img_bin[nx, ny] == 255 and not visitado[nx, ny]:
                    visitado[nx, ny] = True
                    pilha.append((nx, ny))
                    
    return pixels_objeto, visitado

def _encontrar_objetos(img_bin):
    """
    Auxiliar para (5b) e (5c). Encontra todos os objetos em uma imagem binária.
    Retorna uma lista de objetos (cada objeto é uma lista de seus pixels).
    """
    if len(img_bin.shape) > 2:
        img_bin = para_cinza(img_bin)
        img_bin = para_binario_otsu(img_bin) # Garante que é binária
        
    h, w = img_bin.shape
    visitado = np.zeros((h, w), dtype=bool)
    objetos_encontrados = []

    for i in range(h):
        for j in range(w):
            # Se é um pixel de objeto (255) e ainda não foi visitado
            if img_bin[i, j] == 255 and not visitado[i, j]:
                # Inicia um novo crescimento de região
                pixels_obj, visitado = _crescimento_regiao(img_bin, h, w, i, j, visitado)
                # Filtra ruídos (objetos muito pequenos)
                if len(pixels_obj) > 20: 
                    objetos_encontrados.append(pixels_obj)
                    
    return objetos_encontrados

def contar_objetos_manual(img_bin):
    """
    (5c) Contagem de objetos em imagens binárias usando crescimento de região.
    """
    objetos = _encontrar_objetos(img_bin)
    return len(objetos)

def analisar_objetos_binarios_manual(img_bin):
    """
    (5b) Cálculo de área, perímetro e diâmetro em imagens binárias.
    """
    objetos = _encontrar_objetos(img_bin)
    resultados = []
    
    vizinhos_perimetro = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for obj_pixels in objetos:
        # 1. Área: é o número de pixels no objeto
        area = len(obj_pixels)
        
        # Converte lista de tuplas para array numpy para min/max
        # obj_pixels é [(x1, y1), (x2, y2), ...]
        coords = np.array(obj_pixels)
        
        # 2. Diâmetro (baseado no Bounding Box)
        # Encontra o min/max de x (linhas) e y (colunas)
        x_min, y_min = coords.min(axis=0)
        x_max, y_max = coords.max(axis=0)
        
        bbox_h = x_max - x_min + 1
        bbox_w = y_max - y_min + 1
        diametro = np.sqrt(bbox_w**2 + bbox_h**2)
        
        # 3. Perímetro (contagem de borda)
        perimetro = 0
        obj_set = set(obj_pixels) # Converte para set para buscas rápidas (O(1))
        
        for (x, y) in obj_pixels:
            # Verifica os 4 vizinhos
            for dx, dy in vizinhos_perimetro:
                nx, ny = x + dx, y + dy
                # Se o vizinho está fora do objeto, é uma borda
                if (nx, ny) not in obj_set:
                    perimetro += 1
                    
        resultados.append({
            'area': area,
            'perimetro': perimetro,
            'diametro': diametro,
            'bbox': (y_min, x_min, bbox_w, bbox_h) # Formato (x, y, w, h) do OpenCV
        })
        
    return resultados