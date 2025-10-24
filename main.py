import tkinter as tk
from GUI import ImageVideoProcessorApp

if __name__ == "__main__":
    """
    Ponto de entrada principal da aplicação.
    Cria a janela raiz do Tkinter e instancia a classe principal da GUI.
    """
    root = tk.Tk()
    app = ImageVideoProcessorApp(root)
    root.mainloop()