import cv2

def create_tracker(tracker_type="CSRT"):
    """
    Cria uma instância de um rastreador do OpenCV.
    Tenta usar as funções modernas e, se falhar, usa as da 'legacy'.
    """
    if tracker_type == "KCF":
        if hasattr(cv2, 'TrackerKCF_create'):
            return cv2.TrackerKCF_create()
        elif hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'):
            return cv2.legacy.TrackerKCF_create()
    else:
        # CSRT é o padrão
        if hasattr(cv2, 'TrackerCSRT_create'):
            return cv2.TrackerCSRT_create()
        elif hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'):
            return cv2.legacy.TrackerCSRT_create()
            
    # Se nenhum for encontrado, lança um erro.
    raise RuntimeError(f"Rastreador '{tracker_type}' não disponível na sua versão do OpenCV")