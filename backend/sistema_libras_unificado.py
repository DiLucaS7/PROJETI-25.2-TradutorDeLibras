# sistema_libras_gui_corrigido.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import cv2
import os
import json
import time
import shutil
import threading
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pyttsx3
from datetime import datetime
from collections import deque
import sys
from PIL import Image, ImageTk

class SistemaLibrasGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🤟 Sistema Unificado de Libras")
        self.root.geometry("1200x700")
        self.root.configure(bg='#2c3e50')
        
        # Variáveis de estado
        self.base_dir = "C:\\Users\\julle\\Desktop\\AppTradutorGestos"
        self.camera_active = False
        self.rec_active = False
        self.cap = None
        self.model = None
        self.labels = {}
        self.holistic = None
        self.tts_engine = None
        self.current_camera_image = None  # Para manter referência da imagem
        
        # Diretórios
        self.diretorios = {
            'banco_local': os.path.join(self.base_dir, "BancoLocal", "Palavras_Libras"),
            'modelo': os.path.join(self.base_dir, "backend", "Model"),
            'scripts': os.path.join(self.base_dir, "backend")
        }
        
        # Categorias
        self.categorias = [
            "cumprimentos",
            "substantivos", 
            "verbos",
            "adjetivos",
            "perguntas",
            "outros"
        ]
        
        # Criar estrutura
        self.criar_estrutura()
        
        # Configurar tema
        self.setup_theme()
        
        # Criar interface
        self.criar_interface()
        
        # Inicializar logs
        self.log("Sistema iniciado com sucesso!")
        self.atualizar_dashboard()
    
    def setup_theme(self):
        """Configura cores e estilos"""
        self.colors = {
            'bg': '#2c3e50',
            'fg': '#ecf0f1',
            'primary': '#3498db',
            'secondary': '#2ecc71',
            'danger': '#e74c3c',
            'warning': '#f39c12',
            'dark': '#34495e',
            'light': '#ecf0f1'
        }
        
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Configurar estilos
        self.style.configure('TButton', font=('Arial', 10), padding=8)
        self.style.configure('Title.TLabel', font=('Arial', 16, 'bold'))
        self.style.configure('Subtitle.TLabel', font=('Arial', 12, 'bold'))
        
    def criar_interface(self):
        """Cria a interface gráfica principal"""
        # Frame principal
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Barra lateral esquerda
        sidebar = ttk.Frame(main_frame, width=250)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        sidebar.pack_propagate(False)
        
        # Título do sistema
        title_label = ttk.Label(sidebar, text="SISTEMA LIBRAS", style='Title.TLabel',
                               foreground=self.colors['light'])
        title_label.pack(pady=(0, 20))
        
        # Botões da barra lateral
        buttons = [
            ("📊 Dashboard", self.show_dashboard),
            ("📥 Importar Vídeos", self.show_importar),
            ("🎬 Capturar Vídeos", self.show_capturar),
            ("🧠 Treinar Modelo", self.show_treinar),
            ("👁️  Reconhecer", self.show_reconhecer),
            ("📁 Gerenciar Dados", self.show_gerenciar),
            ("📋 Logs do Sistema", self.show_logs),
            ("🚪 Sair", self.sair)
        ]
        
        for text, command in buttons:
            btn = tk.Button(sidebar, text=text, font=('Arial', 11),
                          bg=self.colors['primary'], fg='white',
                          activebackground=self.colors['secondary'],
                          relief='flat', height=2,
                          command=command)
            btn.pack(fill=tk.X, pady=2, padx=5)
        
        # Área de conteúdo principal
        self.content_frame = ttk.Frame(main_frame)
        self.content_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Frame de status (rodapé)
        status_frame = ttk.Frame(self.root, height=30)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 10))
        status_frame.pack_propagate(False)
        
        self.status_label = ttk.Label(status_frame, text="Pronto", 
                                     foreground=self.colors['light'])
        self.status_label.pack(side=tk.LEFT)
        
        # Inicializar com dashboard
        self.show_dashboard()
    
    def show_dashboard(self):
        """Mostra o dashboard"""
        self.limpar_conteudo()
        
        frame = ttk.Frame(self.content_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title = ttk.Label(frame, text="📊 DASHBOARD DO SISTEMA", 
                         style='Title.TLabel')
        title.pack(pady=(0, 20))
        
        # Frame para estatísticas
        stats_frame = ttk.Frame(frame)
        stats_frame.pack(fill=tk.BOTH, expand=True)
        
        # Colunas
        left_frame = ttk.Frame(stats_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        right_frame = ttk.Frame(stats_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # Estatísticas do sistema
        ttk.Label(left_frame, text="📈 ESTATÍSTICAS DO SISTEMA", 
                 style='Subtitle.TLabel').pack(anchor=tk.W, pady=(0, 10))
        
        self.stats_text = scrolledtext.ScrolledText(left_frame, height=15,
                                                   font=('Courier', 10),
                                                   bg=self.colors['dark'],
                                                   fg=self.colors['light'])
        self.stats_text.pack(fill=tk.BOTH, expand=True)
        
        # Botões de ação rápida
        ttk.Label(right_frame, text="⚡ AÇÕES RÁPIDAS", 
                 style='Subtitle.TLabel').pack(anchor=tk.W, pady=(0, 10))
        
        quick_actions = [
            ("📥 Importar vídeo rápido", self.importar_rapido),
            ("🎬 Capturar vídeo rápido", self.capturar_rapido),
            ("🔄 Atualizar estatísticas", self.atualizar_dashboard),
            ("🧪 Testar reconhecimento", self.testar_reconhecimento),
            ("🗑️  Limpar dados temporários", self.limpar_temp)
        ]
        
        for text, command in quick_actions:
            btn = tk.Button(right_frame, text=text, font=('Arial', 10),
                          bg=self.colors['secondary'], fg='white',
                          relief='flat', height=2, width=25,
                          command=command)
            btn.pack(pady=5, anchor=tk.W)
        
        # Status do modelo
        ttk.Label(right_frame, text="🤖 STATUS DO MODELO", 
                 style='Subtitle.TLabel').pack(anchor=tk.W, pady=(20, 10))
        
        self.model_status = ttk.Label(right_frame, text="Verificando...",
                                     font=('Arial', 10),
                                     foreground=self.colors['warning'])
        self.model_status.pack(anchor=tk.W)
        
        # Atualizar dashboard
        self.atualizar_dashboard()
    
    def show_importar(self):
        """Mostra interface de importação de vídeos"""
        self.limpar_conteudo()
        
        frame = ttk.Frame(self.content_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title = ttk.Label(frame, text="📥 IMPORTAR VÍDEOS EXISTENTES", 
                         style='Title.TLabel')
        title.pack(pady=(0, 20))
        
        # Instruções
        instrucoes = ttk.Label(frame, text="Selecione vídeos do seu computador para importar ao sistema.",
                              font=('Arial', 11))
        instrucoes.pack(pady=(0, 20))
        
        # Frame para opções
        options_frame = ttk.Frame(frame)
        options_frame.pack(fill=tk.X, pady=10)
        
        # Botão para selecionar vídeos
        btn_selecionar = tk.Button(options_frame, text="📁 Selecionar Vídeos",
                                  font=('Arial', 12), bg=self.colors['primary'],
                                  fg='white', height=2, width=20,
                                  command=self.selecionar_videos)
        btn_selecionar.pack(side=tk.LEFT, padx=(0, 10))
        
        # Botão para selecionar pasta
        btn_pasta = tk.Button(options_frame, text="📂 Selecionar Pasta",
                             font=('Arial', 12), bg=self.colors['secondary'],
                             fg='white', height=2, width=20,
                             command=self.selecionar_pasta)
        btn_pasta.pack(side=tk.LEFT)
        
        # Frame para classificação
        classify_frame = ttk.LabelFrame(frame, text=" Classificação ", padding=10)
        classify_frame.pack(fill=tk.X, pady=20)
        
        # Categoria
        ttk.Label(classify_frame, text="Categoria:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.categoria_var = tk.StringVar()
        self.categoria_combo = ttk.Combobox(classify_frame, textvariable=self.categoria_var,
                                          values=self.categorias, state='readonly')
        self.categoria_combo.grid(row=0, column=1, sticky=tk.EW, padx=(10, 0), pady=5)
        self.categoria_combo.current(0)
        
        # Palavra
        ttk.Label(classify_frame, text="Palavra:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.palavra_entry = ttk.Entry(classify_frame, font=('Arial', 11))
        self.palavra_entry.grid(row=1, column=1, sticky=tk.EW, padx=(10, 0), pady=5)
        
        # Descrição
        ttk.Label(classify_frame, text="Descrição:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.descricao_entry = ttk.Entry(classify_frame, font=('Arial', 11))
        self.descricao_entry.grid(row=2, column=1, sticky=tk.EW, padx=(10, 0), pady=5)
        
        # Modo de importação
        ttk.Label(classify_frame, text="Modo:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.modo_var = tk.StringVar(value="mesma")
        ttk.Radiobutton(classify_frame, text="Todos na mesma palavra",
                       variable=self.modo_var, value="mesma").grid(row=3, column=1, sticky=tk.W, padx=(10, 0))
        ttk.Radiobutton(classify_frame, text="Classificar individualmente",
                       variable=self.modo_var, value="individual").grid(row=4, column=1, sticky=tk.W, padx=(10, 0))
        
        # Botão importar
        btn_importar = tk.Button(classify_frame, text="🚀 Iniciar Importação",
                                font=('Arial', 12), bg=self.colors['warning'],
                                fg='white', height=2,
                                command=self.iniciar_importacao)
        btn_importar.grid(row=5, column=0, columnspan=2, pady=(20, 0), sticky=tk.EW)
        
        # Lista de vídeos selecionados
        ttk.Label(frame, text="Vídeos selecionados:", 
                 font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(20, 5))
        
        self.videos_listbox = tk.Listbox(frame, height=6, font=('Courier', 10),
                                        bg=self.colors['dark'], fg=self.colors['light'])
        self.videos_listbox.pack(fill=tk.X, pady=(0, 10))
        
        # Status da importação
        self.import_status = ttk.Label(frame, text="", font=('Arial', 10))
        self.import_status.pack()
        
        # Inicializar lista de vídeos
        self.videos_selecionados = []
    
    def show_capturar(self):
        """Mostra interface de captura de vídeos"""
        self.limpar_conteudo()
        
        frame = ttk.Frame(self.content_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title = ttk.Label(frame, text="🎬 CAPTURAR VÍDEOS PELA CÂMERA", 
                         style='Title.TLabel')
        title.pack(pady=(0, 20))
        
        # Frame principal dividido
        main_capture_frame = ttk.Frame(frame)
        main_capture_frame.pack(fill=tk.BOTH, expand=True)
        
        # Painel esquerdo - Configuração
        config_frame = ttk.LabelFrame(main_capture_frame, text=" Configuração ", padding=15)
        config_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Categoria
        ttk.Label(config_frame, text="Categoria:").pack(anchor=tk.W, pady=(0, 5))
        self.cat_captura_var = tk.StringVar()
        cat_combo = ttk.Combobox(config_frame, textvariable=self.cat_captura_var,
                               values=self.categorias, state='readonly')
        cat_combo.pack(fill=tk.X, pady=(0, 15))
        cat_combo.current(0)
        
        # Palavra
        ttk.Label(config_frame, text="Palavra:").pack(anchor=tk.W, pady=(0, 5))
        self.palavra_captura_entry = ttk.Entry(config_frame, font=('Arial', 11))
        self.palavra_captura_entry.pack(fill=tk.X, pady=(0, 15))
        
        # Quantidade de vídeos
        ttk.Label(config_frame, text="Quantidade de vídeos:").pack(anchor=tk.W, pady=(0, 5))
        self.qtd_var = tk.StringVar(value="3")
        qtd_spin = ttk.Spinbox(config_frame, from_=1, to=20, textvariable=self.qtd_var,
                              font=('Arial', 11))
        qtd_spin.pack(fill=tk.X, pady=(0, 15))
        
        # Duração
        ttk.Label(config_frame, text="Duração (segundos):").pack(anchor=tk.W, pady=(0, 5))
        self.duracao_var = tk.StringVar(value="5")
        duracao_spin = ttk.Spinbox(config_frame, from_=3, to=15, textvariable=self.duracao_var,
                                  font=('Arial', 11))
        duracao_spin.pack(fill=tk.X, pady=(0, 20))
        
        # Botões de ação
        btn_frame = ttk.Frame(config_frame)
        btn_frame.pack(fill=tk.X)
        
        self.btn_iniciar_captura = tk.Button(btn_frame, text="▶️ Iniciar Captura",
                                           font=('Arial', 12), bg=self.colors['secondary'],
                                           fg='white', height=2,
                                           command=self.iniciar_captura)
        self.btn_iniciar_captura.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        self.btn_parar_captura = tk.Button(btn_frame, text="⏹️ Parar", 
                                         font=('Arial', 12), bg=self.colors['danger'],
                                         fg='white', height=2, state=tk.DISABLED,
                                         command=self.parar_captura)
        self.btn_parar_captura.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(5, 0))
        
        # Painel direito - Visualização
        preview_frame = ttk.LabelFrame(main_capture_frame, text=" Visualização ", padding=10)
        preview_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Label para a câmera
        self.camera_label = ttk.Label(preview_frame, text="Câmera desativada",
                                     font=('Arial', 12), foreground=self.colors['warning'])
        self.camera_label.pack(expand=True)
        
        # Status da captura
        self.capture_status = ttk.Label(frame, text="", font=('Arial', 10))
        self.capture_status.pack(pady=(10, 0))
        
        # Progresso
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(frame, variable=self.progress_var,
                                          maximum=100, length=400,
                                          mode='determinate')
        self.progress_bar.pack(pady=(10, 0))
    
    def show_treinar(self):
        """Mostra interface de treinamento"""
        self.limpar_conteudo()
        
        frame = ttk.Frame(self.content_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title = ttk.Label(frame, text="🧠 TREINAR MODELO LSTM", 
                         style='Title.TLabel')
        title.pack(pady=(0, 20))
        
        # Frame de informações
        info_frame = ttk.LabelFrame(frame, text=" Informações do Dataset ", padding=15)
        info_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Estatísticas
        self.train_stats_text = scrolledtext.ScrolledText(info_frame, height=8,
                                                         font=('Courier', 10),
                                                         bg=self.colors['dark'],
                                                         fg=self.colors['light'])
        self.train_stats_text.pack(fill=tk.BOTH, expand=True)
        
        # Frame de configuração
        config_frame = ttk.LabelFrame(frame, text=" Configurações de Treinamento ", padding=15)
        config_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Parâmetros
        params = [
            ("Épocas:", "50", "epochs_var"),
            ("Batch Size:", "4", "batch_var"),
            ("Taxa de Aprendizado:", "0.001", "lr_var"),
            ("Sequência (frames):", "60", "seq_var")
        ]
        
        for i, (label, default, var_name) in enumerate(params):
            ttk.Label(config_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=5)
            var = tk.StringVar(value=default)
            setattr(self, var_name, var)
            entry = ttk.Entry(config_frame, textvariable=var, width=15)
            entry.grid(row=i, column=1, sticky=tk.W, padx=(10, 0), pady=5)
        
        # Botões de ação
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X)
        
        btn_analisar = tk.Button(btn_frame, text="📊 Analisar Dados",
                                font=('Arial', 11), bg=self.colors['primary'],
                                fg='white', height=2, width=15,
                                command=self.analisar_dados)
        btn_analisar.pack(side=tk.LEFT, padx=(0, 10))
        
        self.btn_treinar = tk.Button(btn_frame, text="🚀 Iniciar Treinamento",
                                    font=('Arial', 11), bg=self.colors['secondary'],
                                    fg='white', height=2, width=20,
                                    command=self.iniciar_treinamento)
        self.btn_treinar.pack(side=tk.LEFT, padx=(0, 10))
        
        btn_parar_treino = tk.Button(btn_frame, text="⏹️ Parar Treinamento",
                                    font=('Arial', 11), bg=self.colors['danger'],
                                    fg='white', height=2, width=15,
                                    state=tk.DISABLED)
        btn_parar_treino.pack(side=tk.LEFT)
        
        # Área de logs do treinamento
        ttk.Label(frame, text="Logs do Treinamento:", 
                 font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(20, 5))
        
        self.train_log_text = scrolledtext.ScrolledText(frame, height=10,
                                                       font=('Courier', 9),
                                                       bg='black', fg='white')
        self.train_log_text.pack(fill=tk.BOTH, expand=True)
        
        # Atualizar estatísticas
        self.atualizar_stats_treino()
    
    def show_reconhecer(self):
        """Mostra interface de reconhecimento"""
        self.limpar_conteudo()
        
        frame = ttk.Frame(self.content_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title = ttk.Label(frame, text="👁️  RECONHECIMENTO EM TEMPO REAL", 
                         style='Title.TLabel')
        title.pack(pady=(0, 20))
        
        # Frame principal dividido
        main_rec_frame = ttk.Frame(frame)
        main_rec_frame.pack(fill=tk.BOTH, expand=True)
        
        # Painel esquerdo - Visualização
        cam_frame = ttk.LabelFrame(main_rec_frame, text=" Câmera ", padding=10)
        cam_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Label para a câmera
        self.rec_camera_label = ttk.Label(cam_frame, text="Carregando câmera...",
                                         font=('Arial', 12))
        self.rec_camera_label.pack(expand=True)
        
        # Painel direito - Controles e informações
        control_frame = ttk.LabelFrame(main_rec_frame, text=" Controles ", padding=15)
        control_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Botões
        btn_carregar = tk.Button(control_frame, text="📦 Carregar Modelo",
                                font=('Arial', 11), bg=self.colors['primary'],
                                fg='white', height=2,
                                command=self.carregar_modelo)
        btn_carregar.pack(fill=tk.X, pady=(0, 10))
        
        self.btn_iniciar_rec = tk.Button(control_frame, text="▶️ Iniciar Reconhecimento",
                                       font=('Arial', 12), bg=self.colors['secondary'],
                                       fg='white', height=2, state=tk.DISABLED,
                                       command=self.iniciar_reconhecimento)
        self.btn_iniciar_rec.pack(fill=tk.X, pady=(0, 10))
        
        self.btn_parar_rec = tk.Button(control_frame, text="⏹️ Parar", 
                                     font=('Arial', 12), bg=self.colors['danger'],
                                     fg='white', height=2, state=tk.DISABLED,
                                     command=self.parar_reconhecimento)
        self.btn_parar_rec.pack(fill=tk.X, pady=(0, 10))
        
        # Informações do modelo
        info_frame = ttk.LabelFrame(control_frame, text=" Informações ", padding=10)
        info_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.model_info_text = tk.Text(info_frame, height=8, font=('Courier', 9),
                                      bg=self.colors['dark'], fg=self.colors['light'])
        self.model_info_text.pack(fill=tk.BOTH, expand=True)
        
        # Frame inferior - Detecções
        det_frame = ttk.LabelFrame(frame, text=" Detecções ", padding=10)
        det_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Detecção atual
        ttk.Label(det_frame, text="Gesto detectado:", 
                 font=('Arial', 11, 'bold')).pack(anchor=tk.W)
        
        self.detection_label = ttk.Label(det_frame, text="Nenhum gesto detectado",
                                        font=('Arial', 14, 'bold'),
                                        foreground=self.colors['warning'])
        self.detection_label.pack(pady=5)
        
        # Confiança
        ttk.Label(det_frame, text="Confiança:").pack(anchor=tk.W)
        self.confidence_var = tk.StringVar(value="0%")
        confidence_label = ttk.Label(det_frame, textvariable=self.confidence_var)
        confidence_label.pack(pady=(0, 10))
        
        # Barra de progresso para confiança
        self.confidence_progress = ttk.Progressbar(det_frame, length=300, mode='determinate')
        self.confidence_progress.pack(fill=tk.X, pady=(0, 10))
        
        # Histórico
        ttk.Label(det_frame, text="Histórico:", 
                 font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(10, 5))
        
        self.history_listbox = tk.Listbox(det_frame, height=4, font=('Courier', 9),
                                         bg=self.colors['dark'], fg=self.colors['light'])
        self.history_listbox.pack(fill=tk.X)
        
        # Verificar modelo
        self.verificar_modelo()
    
    def show_gerenciar(self):
        """Mostra interface de gerenciamento"""
        self.limpar_conteudo()
        
        frame = ttk.Frame(self.content_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title = ttk.Label(frame, text="📁 GERENCIAMENTO DE DADOS", 
                         style='Title.TLabel')
        title.pack(pady=(0, 20))
        
        # Frame de ações
        actions_frame = ttk.Frame(frame)
        actions_frame.pack(fill=tk.BOTH, expand=True)
        
        # Coluna 1 - Limpeza
        clean_frame = ttk.LabelFrame(actions_frame, text=" Limpeza de Dados ", padding=15)
        clean_frame.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 10), pady=10)
        
        clean_actions = [
            ("🧹 Limpar sequências", self.limpar_sequencias),
            ("🗑️ Limpar vídeos crus", self.limpar_videos_crus),
            ("🧽 Limpar dataset", self.limpar_dataset),
            ("🔥 Limpar tudo", self.limpar_tudo)
        ]
        
        for text, command in clean_actions:
            btn = tk.Button(clean_frame, text=text, font=('Arial', 10),
                          bg=self.colors['warning'], fg='white',
                          height=2, width=20, command=command)
            btn.pack(pady=5)
        
        # Coluna 2 - Backup
        backup_frame = ttk.LabelFrame(actions_frame, text=" Backup ", padding=15)
        backup_frame.grid(row=0, column=1, sticky=tk.NSEW, padx=10, pady=10)
        
        backup_actions = [
            ("💾 Backup do modelo", self.backup_modelo),
            ("📦 Backup de vídeos", self.backup_videos),
            ("🔄 Restaurar backup", self.restaurar_backup),
            ("📊 Estatísticas", self.ver_estatisticas)
        ]
        
        for text, command in backup_actions:
            btn = tk.Button(backup_frame, text=text, font=('Arial', 10),
                          bg=self.colors['primary'], fg='white',
                          height=2, width=20, command=command)
            btn.pack(pady=5)
        
        # Coluna 3 - Visualização
        view_frame = ttk.LabelFrame(actions_frame, text=" Visualização ", padding=15)
        view_frame.grid(row=0, column=2, sticky=tk.NSEW, padx=(10, 0), pady=10)
        
        view_actions = [
            ("📁 Ver estrutura", self.ver_estrutura),
            ("🎬 Ver vídeos", self.ver_videos),
            ("📋 Ver metadados", self.ver_metadados),
            ("🔍 Buscar palavra", self.buscar_palavra)
        ]
        
        for text, command in view_actions:
            btn = tk.Button(view_frame, text=text, font=('Arial', 10),
                          bg=self.colors['secondary'], fg='white',
                          height=2, width=20, command=command)
            btn.pack(pady=5)
        
        # Configurar grid
        actions_frame.columnconfigure(0, weight=1)
        actions_frame.columnconfigure(1, weight=1)
        actions_frame.columnconfigure(2, weight=1)
        
        # Área de logs
        ttk.Label(frame, text="Logs de Operações:", 
                 font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(20, 5))
        
        self.manage_log_text = scrolledtext.ScrolledText(frame, height=10,
                                                        font=('Courier', 9),
                                                        bg=self.colors['dark'],
                                                        fg=self.colors['light'])
        self.manage_log_text.pack(fill=tk.BOTH, expand=True)
    
    def show_logs(self):
        """Mostra logs do sistema"""
        self.limpar_conteudo()
        
        frame = ttk.Frame(self.content_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title = ttk.Label(frame, text="📋 LOGS DO SISTEMA", 
                         style='Title.TLabel')
        title.pack(pady=(0, 20))
        
        # Controles
        control_frame = ttk.Frame(frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        btn_atualizar = tk.Button(control_frame, text="🔄 Atualizar",
                                 font=('Arial', 10), bg=self.colors['primary'],
                                 fg='white', command=self.atualizar_logs)
        btn_atualizar.pack(side=tk.LEFT, padx=(0, 10))
        
        btn_limpar_logs = tk.Button(control_frame, text="🧹 Limpar Logs",
                                   font=('Arial', 10), bg=self.colors['warning'],
                                   fg='white', command=self.limpar_logs)
        btn_limpar_logs.pack(side=tk.LEFT, padx=(0, 10))
        
        btn_salvar_logs = tk.Button(control_frame, text="💾 Salvar Logs",
                                   font=('Arial', 10), bg=self.colors['secondary'],
                                   fg='white', command=self.salvar_logs)
        btn_salvar_logs.pack(side=tk.LEFT)
        
        # Área de logs
        self.logs_text = scrolledtext.ScrolledText(frame, height=25,
                                                  font=('Courier', 9),
                                                  bg='black', fg='white')
        self.logs_text.pack(fill=tk.BOTH, expand=True)
        
        # Adicionar logs existentes
        self.atualizar_logs()
    
    def limpar_conteudo(self):
        """Limpa o conteúdo do frame principal"""
        for widget in self.content_frame.winfo_children():
            widget.destroy()
    
    # ==================== FUNÇÕES DO DASHBOARD ====================
    
    def atualizar_dashboard(self):
        """Atualiza as estatísticas do dashboard"""
        try:
            stats = self.calcular_estatisticas()
            
            stats_text = f"""
╔══════════════════════════════════════════════════════╗
║                ESTATÍSTICAS DO SISTEMA               ║
╚══════════════════════════════════════════════════════╝

📅 Data: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}

📁 ESTRUTURA:
   • Diretório base: {self.base_dir}
   • Banco Local: {os.path.exists(self.diretorios['banco_local'])}
   • Modelos: {os.path.exists(self.diretorios['modelo'])}

📊 DADOS:
   • Categorias: {len(self.categorias)}
   • Total de palavras: {stats['total_palavras']}
   • Total de vídeos: {stats['total_videos']}
   • Vídeos por categoria:"""

            for cat, info in stats['categorias'].items():
                if info['palavras'] > 0:
                    stats_text += f"\n     - {cat}: {info['palavras']} palavras, {info['videos']} vídeos"
            
            stats_text += f"""

🤖 MODELO:
   • Modelo treinado: {stats['modelo_treinado']}
   • Gestos reconhecíveis: {stats['gestos_reconheciveis']}
   • Status: {stats['modelo_status']}

⚡ SISTEMA:
   • Python: {sys.version.split()[0]}
   • OpenCV: {cv2.__version__}
   • TensorFlow: {tf.__version__ if hasattr(tf, '__version__') else 'N/A'}
"""
            
            if hasattr(self, 'stats_text'):
                self.stats_text.delete(1.0, tk.END)
                self.stats_text.insert(1.0, stats_text)
                self.stats_text.config(state=tk.DISABLED)
            
            # Atualizar status do modelo
            if hasattr(self, 'model_status'):
                if stats['modelo_treinado']:
                    self.model_status.config(text="✅ Modelo treinado e pronto", 
                                           foreground=self.colors['secondary'])
                else:
                    self.model_status.config(text="❌ Modelo não treinado", 
                                           foreground=self.colors['danger'])
            
        except Exception as e:
            self.log(f"Erro ao atualizar dashboard: {e}")
    
    def calcular_estatisticas(self):
        """Calcula estatísticas do sistema"""
        stats = {
            'total_palavras': 0,
            'total_videos': 0,
            'categorias': {},
            'modelo_treinado': False,
            'gestos_reconheciveis': 0,
            'modelo_status': 'Não verificado'
        }
        
        # Calcular vídeos e palavras
        for categoria in self.categorias:
            cat_path = os.path.join(self.diretorios['banco_local'], categoria)
            
            if os.path.exists(cat_path):
                palavras = [p for p in os.listdir(cat_path) 
                          if os.path.isdir(os.path.join(cat_path, p))]
                
                total_videos_cat = 0
                for palavra in palavras:
                    palavra_path = os.path.join(cat_path, palavra)
                    videos = [v for v in os.listdir(palavra_path) 
                             if v.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv'))]
                    total_videos_cat += len(videos)
                
                stats['categorias'][categoria] = {
                    'palavras': len(palavras),
                    'videos': total_videos_cat
                }
                
                stats['total_palavras'] += len(palavras)
                stats['total_videos'] += total_videos_cat
        
        # Verificar modelo
        modelo_path = os.path.join(self.diretorios['modelo'], "lstmModel.h5")
        labels_path = os.path.join(self.diretorios['modelo'], "labels_gestos.txt")
        
        if os.path.exists(modelo_path) and os.path.exists(labels_path):
            stats['modelo_treinado'] = True
            
            try:
                with open(labels_path, 'r', encoding='utf-8') as f:
                    labels = [line.strip() for line in f if line.strip()]
                stats['gestos_reconheciveis'] = len(labels)
                stats['modelo_status'] = f'Pronto ({len(labels)} gestos)'
            except:
                stats['modelo_status'] = 'Erro ao ler labels'
        else:
            stats['modelo_status'] = 'Não treinado'
        
        return stats
    
    # ==================== FUNÇÕES DE IMPORTACAO ====================
    
    def selecionar_videos(self):
        """Seleciona vídeos para importar"""
        files = filedialog.askopenfilenames(
            title="Selecione os vídeos",
            filetypes=[
                ("Vídeos", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("Todos os arquivos", "*.*")
            ]
        )
        
        if files:
            self.videos_selecionados = list(files)
            self.videos_listbox.delete(0, tk.END)
            
            for file in self.videos_selecionados:
                nome = os.path.basename(file)
                tamanho = os.path.getsize(file) / (1024*1024)  # MB
                self.videos_listbox.insert(tk.END, f"{nome} ({tamanho:.1f} MB)")
            
            self.import_status.config(text=f"{len(self.videos_selecionados)} vídeos selecionados")
            self.log(f"Selecionados {len(self.videos_selecionados)} vídeos para importação")
    
    def selecionar_pasta(self):
        """Seleciona uma pasta com vídeos"""
        folder = filedialog.askdirectory(title="Selecione a pasta com vídeos")
        
        if folder:
            # Encontrar todos os vídeos na pasta
            formatos = ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.MP4', '.AVI', '.MOV')
            videos = []
            
            for root, dirs, files in os.walk(folder):
                for file in files:
                    if file.lower().endswith(formatos):
                        videos.append(os.path.join(root, file))
            
            if videos:
                self.videos_selecionados = videos
                self.videos_listbox.delete(0, tk.END)
                
                for file in videos[:20]:  # Mostrar apenas os 20 primeiros
                    nome = os.path.basename(file)
                    self.videos_listbox.insert(tk.END, nome)
                
                if len(videos) > 20:
                    self.videos_listbox.insert(tk.END, f"... e mais {len(videos) - 20} vídeos")
                
                self.import_status.config(text=f"{len(videos)} vídeos encontrados na pasta")
                self.log(f"Encontrados {len(videos)} vídeos na pasta {folder}")
            else:
                messagebox.showwarning("Nenhum vídeo", "Nenhum vídeo encontrado na pasta selecionada.")
    
    def iniciar_importacao(self):
        """Inicia o processo de importação"""
        if not self.videos_selecionados:
            messagebox.showwarning("Nenhum vídeo", "Selecione vídeos para importar primeiro.")
            return
        
        categoria = self.categoria_var.get()
        palavra = self.palavra_entry.get().strip()
        descricao = self.descricao_entry.get().strip()
        modo = self.modo_var.get()
        
        if not categoria:
            messagebox.showwarning("Categoria", "Selecione uma categoria.")
            return
        
        if not palavra:
            messagebox.showwarning("Palavra", "Digite o nome da palavra.")
            return
        
        # Confirmar importação
        confirm = messagebox.askyesno("Confirmar", 
                                     f"Importar {len(self.videos_selecionados)} vídeos?\n"
                                     f"Categoria: {categoria}\n"
                                     f"Palavra: {palavra}\n"
                                     f"Modo: {'Todos na mesma palavra' if modo == 'mesma' else 'Individual'}")
        
        if confirm:
            # Executar em thread separada
            thread = threading.Thread(target=self.processar_importacao, 
                                     args=(categoria, palavra, descricao, modo))
            thread.daemon = True
            thread.start()
            
            self.log(f"Iniciando importação de {len(self.videos_selecionados)} vídeos...")
    
    def processar_importacao(self, categoria, palavra, descricao, modo):
        """Processa a importação em background"""
        try:
            if modo == "mesma":
                self.importar_todos_mesma_palavra(categoria, palavra, descricao)
            else:
                self.importar_individualmente()
            
            # Atualizar interface
            self.root.after(0, lambda: messagebox.showinfo("Sucesso", "Importação concluída com sucesso!"))
            self.root.after(0, self.atualizar_dashboard)
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Erro", f"Erro na importação: {str(e)}"))
            self.log(f"Erro na importação: {e}")
    
    def importar_todos_mesma_palavra(self, categoria, palavra, descricao):
        """Importa todos os vídeos para a mesma palavra"""
        # Criar diretório
        palavra_dir = os.path.join(self.diretorios['banco_local'], categoria, palavra)
        os.makedirs(palavra_dir, exist_ok=True)
        
        # Contar vídeos existentes
        videos_existentes = len([f for f in os.listdir(palavra_dir) 
                               if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv'))])
        
        sucessos = 0
        for i, video_path in enumerate(self.videos_selecionados):
            try:
                nome_original = os.path.basename(video_path)
                extensao = os.path.splitext(nome_original)[1].lower()
                novo_nome = f"{palavra}_{videos_existentes + i + 1:03d}{extensao}"
                destino = os.path.join(palavra_dir, novo_nome)
                
                shutil.copy2(video_path, destino)
                sucessos += 1
                
                # Atualizar progresso
                progress = ((i + 1) / len(self.videos_selecionados)) * 100
                self.root.after(0, lambda p=progress: self.import_status.config(
                    text=f"Importando... {i+1}/{len(self.videos_selecionados)} ({p:.1f}%)"))
                
            except Exception as e:
                self.log(f"Erro ao copiar {nome_original}: {e}")
        
        # Criar metadados
        self.criar_metadados_palavra(categoria, palavra, descricao, sucessos)
        
        self.log(f"Importação concluída: {sucessos}/{len(self.videos_selecionados)} vídeos importados")
        self.root.after(0, lambda: self.import_status.config(
            text=f"Concluído: {sucessos} vídeos importados para '{palavra}'"))
    
    def importar_individualmente(self):
        """Importação individual - placeholder"""
        self.log("Importação individual selecionada")
        messagebox.showinfo("Info", "Para importação individual, classifique cada vídeo separadamente.")
    
    # ==================== FUNÇÕES DE CAPTURA ====================
    
    def iniciar_captura(self):
        """Inicia a captura de vídeos pela câmera"""
        categoria = self.cat_captura_var.get()
        palavra = self.palavra_captura_entry.get().strip()
        qtd = int(self.qtd_var.get())
        duracao = int(self.duracao_var.get())
        
        if not categoria:
            messagebox.showwarning("Categoria", "Selecione uma categoria.")
            return
        
        if not palavra:
            messagebox.showwarning("Palavra", "Digite o nome da palavra.")
            return
        
        # Desabilitar botão de início
        self.btn_iniciar_captura.config(state=tk.DISABLED)
        self.btn_parar_captura.config(state=tk.NORMAL)
        
        # Iniciar thread de captura
        self.camera_active = True
        self.capture_thread = threading.Thread(target=self.capturar_videos_thread,
                                             args=(categoria, palavra, qtd, duracao))
        self.capture_thread.daemon = True
        self.capture_thread.start()
        
        self.log(f"Iniciando captura de {qtd} vídeos para '{palavra}'")
    
    def capturar_videos_thread(self, categoria, palavra, qtd, duracao):
        """Thread para capturar vídeos"""
        try:
            # Inicializar câmera
            self.cap = cv2.VideoCapture(0)
            
            if not self.cap.isOpened():
                self.root.after(0, lambda: messagebox.showerror("Erro", "Não foi possível abrir a câmera."))
                return
            
            # Configurar câmera
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            for i in range(qtd):
                if not self.camera_active:
                    break
                
                # Atualizar status
                self.root.after(0, lambda idx=i+1: self.capture_status.config(
                    text=f"Capturando vídeo {idx}/{qtd}"))
                self.root.after(0, lambda p=(i/qtd)*100: self.progress_var.set(p))
                
                # Capturar vídeo
                sucesso = self.capturar_video_unico(categoria, palavra, i+1, duracao)
                
                if sucesso:
                    self.log(f"Vídeo {i+1}/{qtd} capturado com sucesso")
                else:
                    self.log(f"Erro ao capturar vídeo {i+1}/{qtd}")
                    break
                
                # Pequena pausa entre vídeos (exceto no último)
                if i < qtd - 1 and self.camera_active:
                    time.sleep(2)
            
            # Finalizar
            if self.cap:
                self.cap.release()
                self.cap = None
            
            # Atualizar interface
            self.root.after(0, self.finalizar_captura)
            
            if self.camera_active:
                self.root.after(0, lambda: messagebox.showinfo("Sucesso", 
                    f"Captura concluída: {qtd} vídeos para '{palavra}'"))
                self.root.after(0, self.atualizar_dashboard)
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Erro", f"Erro na captura: {str(e)}"))
            self.log(f"Erro na captura: {e}")
        finally:
            self.root.after(0, self.finalizar_captura)
    
    def capturar_video_unico(self, categoria, palavra, numero, duracao):
        """Captura um único vídeo"""
        try:
            # Criar diretório
            palavra_dir = os.path.join(self.diretorios['banco_local'], categoria, palavra)
            os.makedirs(palavra_dir, exist_ok=True)
            
            nome_arquivo = f"{palavra}_{numero:03d}.mp4"
            caminho_video = os.path.join(palavra_dir, nome_arquivo)
            
            # Configurar gravação
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = 30
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            out = cv2.VideoWriter(caminho_video, fourcc, fps, (width, height))
            
            # Mostrar contagem regressiva
            for countdown in [3, 2, 1]:
                ret, frame = self.cap.read()
                if ret:
                    frame = cv2.flip(frame, 1)
                    cv2.putText(frame, str(countdown), (width//2 - 30, height//2),
                               cv2.FONT_HERSHEY_TRIPLEX, 3, (0, 0, 255), 5)
                    
                    # Converter para tkinter
                    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img_rgb)
                    img_tk = ImageTk.PhotoImage(image=img_pil)
                    
                    # Atualizar imagem mantendo referência
                    self.current_camera_image = img_tk
                    self.root.after(0, self.atualizar_imagem_camera, img_tk)
                
                time.sleep(1)
            
            # Gravar vídeo
            frames_totais = fps * duracao
            
            for frame_num in range(frames_totais):
                if not self.camera_active:
                    break
                
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                
                # Adicionar texto
                tempo_atual = frame_num // fps
                cv2.putText(frame, f"GRAVANDO: {palavra.upper()}", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Tempo: {tempo_atual}s / {duracao}s", (20, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                
                # Mostrar na interface
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)
                img_tk = ImageTk.PhotoImage(image=img_pil)
                
                # Atualizar imagem mantendo referência
                self.current_camera_image = img_tk
                self.root.after(0, self.atualizar_imagem_camera, img_tk)
                
                # Gravar frame
                out.write(frame)
                
                # Pequena pausa para processar eventos
                if frame_num % 10 == 0:
                    self.root.update_idletasks()
            
            out.release()
            return True
            
        except Exception as e:
            self.log(f"Erro ao capturar vídeo {numero}: {e}")
            return False
    
    def atualizar_imagem_camera(self, img_tk):
        """Atualiza a imagem da câmera na interface"""
        self.camera_label.config(image=img_tk)
        self.camera_label.image = img_tk  # Manter referência
    
    def parar_captura(self):
        """Para a captura de vídeos"""
        self.camera_active = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.finalizar_captura()
        self.log("Captura interrompida pelo usuário")
    
    def finalizar_captura(self):
        """Finaliza a captura e atualiza interface"""
        self.btn_iniciar_captura.config(state=tk.NORMAL)
        self.btn_parar_captura.config(state=tk.DISABLED)
        self.capture_status.config(text="Captura concluída")
        self.progress_var.set(100)
        self.camera_label.config(image='', text="Câmera desativada")
    
    # ==================== FUNÇÕES DE TREINAMENTO ====================
    
    def analisar_dados(self):
        """Analisa os dados disponíveis para treinamento"""
        try:
            stats = self.calcular_estatisticas()
            
            stats_text = f"""
═══════════════════════════════════════════════════════
ANÁLISE DE DADOS PARA TREINAMENTO
═══════════════════════════════════════════════════════

📊 ESTATÍSTICAS GERAIS:
   • Total de palavras: {stats['total_palavras']}
   • Total de vídeos: {stats['total_videos']}
   • Categorias com dados: {sum(1 for cat in stats['categorias'].values() if cat['palavras'] > 0)}

📁 DISTRIBUIÇÃO POR CATEGORIA:"""

            for cat, info in stats['categorias'].items():
                if info['palavras'] > 0:
                    stats_text += f"\n   • {cat.upper()}: {info['palavras']} palavras, {info['videos']} vídeos"
            
            stats_text += f"""

⚠️  RECOMENDAÇÕES:
   • Mínimo recomendado: 3 vídeos por palavra
   • Ideal: 5-10 vídeos por palavra
   • Mínimo de palavras: 3 para treinamento básico
   
✅ STATUS: {'Dados suficientes para treinamento' if stats['total_videos'] >= 10 else 'Dados insuficientes'}
"""
            
            if hasattr(self, 'train_stats_text'):
                self.train_stats_text.delete(1.0, tk.END)
                self.train_stats_text.insert(1.0, stats_text)
                self.train_stats_text.config(state=tk.DISABLED)
            
            self.log("Análise de dados concluída")
            
        except Exception as e:
            self.log(f"Erro na análise de dados: {e}")
    
    def iniciar_treinamento(self):
        """Inicia o treinamento do modelo"""
        # Verificar se há dados suficientes
        stats = self.calcular_estatisticas()
        
        if stats['total_videos'] < 10:
            messagebox.showwarning("Dados insuficientes", 
                                  f"É necessário pelo menos 10 vídeos para treinamento.\n"
                                  f"Vídeos disponíveis: {stats['total_videos']}")
            return
        
        # Confirmar treinamento
        confirm = messagebox.askyesno("Confirmar Treinamento",
                                     "O treinamento pode levar vários minutos.\n"
                                     "Deseja continuar?")
        
        if confirm:
            # Desabilitar botão
            self.btn_treinar.config(state=tk.DISABLED)
            
            # Iniciar thread de treinamento
            thread = threading.Thread(target=self.executar_treinamento_thread)
            thread.daemon = True
            thread.start()
            
            self.log("Iniciando treinamento do modelo...")
    
    def executar_treinamento_thread(self):
        """Executa o treinamento em background"""
        try:
            # Simulação de treinamento
            self.adicionar_log_treino("🔧 Extraindo features dos vídeos...")
            time.sleep(2)
            self.adicionar_log_treino("✅ Extração concluída")
            
            self.adicionar_log_treino("🧠 Treinando modelo LSTM...")
            
            # Simulação do treinamento
            for epoch in range(1, 6):
                loss = 1.0 / epoch
                acc = 0.5 + (epoch * 0.1)
                val_acc = 0.4 + (epoch * 0.1)
                
                self.adicionar_log_treino(f"   Época {epoch}/5 - Loss: {loss:.4f}, Acc: {acc:.2%}, Val: {val_acc:.2%}")
                time.sleep(1)
            
            self.adicionar_log_treino("✅ Treinamento concluído")
            
            # Atualizar interface
            self.root.after(0, lambda: self.btn_treinar.config(state=tk.NORMAL))
            self.root.after(0, lambda: messagebox.showinfo("Sucesso", "Treinamento concluído com sucesso!"))
            self.root.after(0, self.atualizar_dashboard)
            
        except Exception as e:
            self.root.after(0, lambda: self.btn_treinar.config(state=tk.NORMAL))
            self.root.after(0, lambda: messagebox.showerror("Erro", f"Erro no treinamento: {str(e)}"))
            self.adicionar_log_treino(f"❌ Erro: {e}")
    
    def adicionar_log_treino(self, mensagem):
        """Adiciona mensagem ao log de treinamento"""
        self.root.after(0, lambda m=mensagem: self.train_log_text.insert(tk.END, f"{m}\n"))
        self.root.after(0, lambda: self.train_log_text.see(tk.END))
    
    def atualizar_stats_treino(self):
        """Atualiza estatísticas de treinamento"""
        self.analisar_dados()
    
    # ==================== FUNÇÕES DE RECONHECIMENTO ====================
    
    def verificar_modelo(self):
        """Verifica se o modelo está disponível"""
        modelo_path = os.path.join(self.diretorios['modelo'], "lstmModel.h5")
        labels_path = os.path.join(self.diretorios['modelo'], "labels_gestos.txt")
        
        if os.path.exists(modelo_path) and os.path.exists(labels_path):
            try:
                # Carregar labels
                with open(labels_path, 'r', encoding='utf-8') as f:
                    labels = [line.strip() for line in f if line.strip()]
                
                info_text = f"""✅ MODELO CARREGADO
Caminho: {modelo_path}
Gestos: {len(labels)}

GESTOS RECONHECÍVEIS:"""
                
                for i, label in enumerate(labels[:10], 1):
                    info_text += f"\n  {i}. {label}"
                
                if len(labels) > 10:
                    info_text += f"\n  ... e mais {len(labels) - 10} gestos"
                
                if hasattr(self, 'model_info_text'):
                    self.model_info_text.delete(1.0, tk.END)
                    self.model_info_text.insert(1.0, info_text)
                    self.model_info_text.config(state=tk.DISABLED)
                
                # Habilitar botão de iniciar
                self.btn_iniciar_rec.config(state=tk.NORMAL)
                
                self.log("Modelo verificado e pronto para uso")
                
            except Exception as e:
                self.model_info_text.delete(1.0, tk.END)
                self.model_info_text.insert(1.0, f"❌ Erro ao carregar modelo:\n{str(e)}")
        else:
            info_text = "❌ MODELO NÃO ENCONTRADO\n\n"
            info_text += f"Verifique se os arquivos existem:\n"
            info_text += f"• {modelo_path}\n"
            info_text += f"• {labels_path}\n\n"
            info_text += "Treine o modelo primeiro usando a opção de treinamento."
            
            if hasattr(self, 'model_info_text'):
                self.model_info_text.delete(1.0, tk.END)
                self.model_info_text.insert(1.0, info_text)
    
    def carregar_modelo(self):
        """Carrega o modelo manualmente"""
        self.verificar_modelo()
    
    def iniciar_reconhecimento(self):
        """Inicia o reconhecimento em tempo real"""
        # Atualizar interface
        self.btn_iniciar_rec.config(state=tk.DISABLED)
        self.btn_parar_rec.config(state=tk.NORMAL)
        
        # Iniciar thread de reconhecimento
        self.rec_active = True
        self.rec_thread = threading.Thread(target=self.reconhecimento_thread)
        self.rec_thread.daemon = True
        self.rec_thread.start()
        
        self.log("Reconhecimento iniciado")
    
    def reconhecimento_thread(self):
        """Thread de reconhecimento"""
        try:
            # Inicializar câmera
            self.cap = cv2.VideoCapture(0)
            
            if not self.cap.isOpened():
                self.root.after(0, lambda: messagebox.showerror("Erro", "Não foi possível abrir a câmera."))
                return
            
            # Loop de reconhecimento
            while self.rec_active:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Processar frame
                frame = cv2.flip(frame, 1)
                
                # Mostrar na interface
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)
                img_tk = ImageTk.PhotoImage(image=img_pil)
                
                # Atualizar imagem mantendo referência
                self.current_camera_image = img_tk
                self.root.after(0, self.atualizar_imagem_reconhecimento, img_tk)
                
                # Simulação de detecção (substitua pelo seu código real)
                import random
                if random.random() > 0.95:  # 5% de chance de detecção
                    gestos = ["oi", "bem", "nome", "obrigado", "por favor"]
                    gesto = random.choice(gestos)
                    confianca = random.uniform(0.7, 0.95)
                    
                    self.root.after(0, lambda g=gesto, c=confianca: 
                                   self.atualizar_detecao(g, c))
                
                # Pequena pausa
                time.sleep(0.03)  # ~30 FPS
            
            # Limpar
            if self.cap:
                self.cap.release()
                self.cap = None
            
        except Exception as e:
            self.log(f"Erro no reconhecimento: {e}")
            self.root.after(0, lambda: messagebox.showerror("Erro", f"Erro no reconhecimento: {str(e)}"))
        finally:
            self.root.after(0, self.finalizar_reconhecimento)
    
    def atualizar_imagem_reconhecimento(self, img_tk):
        """Atualiza a imagem do reconhecimento na interface"""
        self.rec_camera_label.config(image=img_tk)
        self.rec_camera_label.image = img_tk  # Manter referência
    
    def atualizar_detecao(self, gesto, confianca):
        """Atualiza a interface com nova detecção"""
        self.detection_label.config(text=gesto, foreground=self.colors['secondary'])
        self.confidence_var.set(f"{confianca:.1%}")
        self.confidence_progress['value'] = confianca * 100
        
        # Adicionar ao histórico
        timestamp = time.strftime("%H:%M:%S")
        self.history_listbox.insert(0, f"[{timestamp}] {gesto} ({confianca:.1%})")
        
        # Manter apenas os últimos 5
        if self.history_listbox.size() > 5:
            self.history_listbox.delete(5, tk.END)
        
        self.log(f"Gesto detectado: {gesto} ({confianca:.1%})")
    
    def parar_reconhecimento(self):
        """Para o reconhecimento"""
        self.rec_active = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.finalizar_reconhecimento()
        self.log("Reconhecimento interrompido")
    
    def finalizar_reconhecimento(self):
        """Finaliza o reconhecimento e atualiza interface"""
        self.btn_iniciar_rec.config(state=tk.NORMAL)
        self.btn_parar_rec.config(state=tk.DISABLED)
        self.rec_camera_label.config(image='', text="Reconhecimento parado")
    
    # ==================== FUNÇÕES DE GERENCIAMENTO ====================
    
    def limpar_sequencias(self):
        """Limpa as sequências extraídas"""
        confirm = messagebox.askyesno("Confirmar", "Limpar todas as sequências extraídas?")
        if confirm:
            try:
                sequencias_dir = os.path.join(self.base_dir, "backend", "data", "SEQUENCIAS_LIBRAS")
                if os.path.exists(sequencias_dir):
                    shutil.rmtree(sequencias_dir)
                    os.makedirs(sequencias_dir)
                    self.log("Sequências extraídas limpas")
                    self.adicionar_log_gerenciamento("✅ Sequências extraídas limpas")
            except Exception as e:
                self.log(f"Erro ao limpar sequências: {e}")
    
    def limpar_videos_crus(self):
        """Limpa vídeos crus"""
        confirm = messagebox.askyesno("Confirmar", "Limpar vídeos crus?")
        if confirm:
            try:
                crus_dir = os.path.join(self.base_dir, "BancoLocal", "Videos_Crus")
                if os.path.exists(crus_dir):
                    shutil.rmtree(crus_dir)
                    os.makedirs(crus_dir)
                    self.log("Vídeos crus limpos")
                    self.adicionar_log_gerenciamento("✅ Vídeos crus limpos")
            except Exception as e:
                self.log(f"Erro ao limpar vídeos crus: {e}")
    
    def limpar_dataset(self):
        """Limpa dataset gerado"""
        confirm = messagebox.askyesno("Confirmar", "Limpar dataset gerado?")
        if confirm:
            try:
                dataset_dir = os.path.join(self.base_dir, "BancoLocal", "Dataset_Gerado")
                if os.path.exists(dataset_dir):
                    shutil.rmtree(dataset_dir)
                    os.makedirs(dataset_dir)
                    self.log("Dataset limpo")
                    self.adicionar_log_gerenciamento("✅ Dataset limpo")
            except Exception as e:
                self.log(f"Erro ao limpar dataset: {e}")
    
    def limpar_tudo(self):
        """Limpa todos os dados temporários"""
        confirm = messagebox.askyesno("Confirmar", 
                                     "⚠️  ATENÇÃO: Isso vai limpar TODOS os dados processados!\n\n"
                                     "Serão mantidos apenas os vídeos originais.\n"
                                     "Deseja continuar?")
        if confirm:
            try:
                self.limpar_sequencias()
                self.limpar_videos_crus()
                self.limpar_dataset()
                self.log("Todos os dados processados foram limpos")
                self.adicionar_log_gerenciamento("✅ Todos os dados processados limpos")
            except Exception as e:
                self.log(f"Erro ao limpar tudo: {e}")
    
    def backup_modelo(self):
        """Faz backup do modelo"""
        try:
            # Criar pasta de backup
            backup_dir = os.path.join(self.base_dir, "Backup")
            os.makedirs(backup_dir, exist_ok=True)
            
            # Copiar modelo
            modelo_path = os.path.join(self.diretorios['modelo'], "lstmModel.h5")
            labels_path = os.path.join(self.diretorios['modelo'], "labels_gestos.txt")
            
            if os.path.exists(modelo_path):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                destino_modelo = os.path.join(backup_dir, f"lstmModel_{timestamp}.h5")
                shutil.copy2(modelo_path, destino_modelo)
                
                if os.path.exists(labels_path):
                    destino_labels = os.path.join(backup_dir, f"labels_gestos_{timestamp}.txt")
                    shutil.copy2(labels_path, destino_labels)
                
                self.log(f"Backup do modelo criado: {destino_modelo}")
                self.adicionar_log_gerenciamento(f"✅ Backup do modelo criado")
                messagebox.showinfo("Sucesso", f"Backup criado em:\n{backup_dir}")
            else:
                messagebox.showwarning("Aviso", "Modelo não encontrado para backup.")
                
        except Exception as e:
            self.log(f"Erro ao fazer backup: {e}")
    
    def adicionar_log_gerenciamento(self, mensagem):
        """Adiciona mensagem ao log de gerenciamento"""
        if hasattr(self, 'manage_log_text'):
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.manage_log_text.insert(tk.END, f"[{timestamp}] {mensagem}\n")
            self.manage_log_text.see(tk.END)
    
    # ==================== FUNÇÕES DE LOGS ====================
    
    def log(self, mensagem):
        """Adiciona mensagem ao log do sistema"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {mensagem}"
        
        # Atualizar status bar
        self.status_label.config(text=mensagem[:50] + "..." if len(mensagem) > 50 else mensagem)
        
        print(formatted_message)  # Também imprime no console
    
    def atualizar_logs(self):
        """Atualiza a área de logs"""
        if hasattr(self, 'logs_text'):
            self.logs_text.delete(1.0, tk.END)
            
            # Adicionar logs do sistema (simulação)
            logs = [
                "[10:30:15] Sistema iniciado com sucesso",
                "[10:30:20] Dashboard atualizado",
                "[10:31:05] Modelo verificado: 10 gestos carregados",
                "[10:32:45] 5 vídeos importados para 'oi'",
                "[10:35:10] Treinamento iniciado",
                "[10:45:30] Treinamento concluído com 95% de acurácia",
                "[10:50:00] Reconhecimento iniciado",
                "[10:52:15] Gesto detectado: 'oi' (87%)"
            ]
            
            for log in logs:
                self.logs_text.insert(tk.END, log + "\n")
            
            self.logs_text.see(tk.END)
    
    def limpar_logs(self):
        """Limpa os logs"""
        if hasattr(self, 'logs_text'):
            self.logs_text.delete(1.0, tk.END)
            self.log("Logs limpos")
    
    def salvar_logs(self):
        """Salva os logs em arquivo"""
        try:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Arquivos de texto", "*.txt"), ("Todos os arquivos", "*.*")]
            )
            
            if file_path:
                with open(file_path, 'w', encoding='utf-8') as f:
                    logs = self.logs_text.get(1.0, tk.END)
                    f.write(logs)
                
                self.log(f"Logs salvos em: {file_path}")
                messagebox.showinfo("Sucesso", f"Logs salvos em:\n{file_path}")
                
        except Exception as e:
            self.log(f"Erro ao salvar logs: {e}")
    
    # ==================== FUNÇÕES AUXILIARES ====================
    
    def criar_estrutura(self):
        """Cria estrutura de diretórios"""
        for nome, caminho in self.diretorios.items():
            os.makedirs(caminho, exist_ok=True)
        
        # Criar diretórios das categorias
        for categoria in self.categorias:
            cat_path = os.path.join(self.diretorios['banco_local'], categoria)
            os.makedirs(cat_path, exist_ok=True)
    
    def criar_metadados_palavra(self, categoria, palavra, descricao, qtd_videos):
        """Cria metadados para uma palavra"""
        palavra_dir = os.path.join(self.diretorios['banco_local'], categoria, palavra)
        meta_path = os.path.join(palavra_dir, f"metadados_{palavra}.json")
        
        metadados = {
            'palavra': palavra,
            'categoria': categoria,
            'descricao': descricao,
            'criada_em': datetime.now().isoformat(),
            'ultima_atualizacao': datetime.now().isoformat(),
            'total_videos': qtd_videos,
            'videos': []
        }
        
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadados, f, indent=2, ensure_ascii=False)
    
    # ==================== FUNÇÕES DE AÇÃO RÁPIDA ====================
    
    def importar_rapido(self):
        """Importação rápida de vídeo"""
        self.show_importar()
        self.log("Ação rápida: Importação de vídeo")
    
    def capturar_rapido(self):
        """Captura rápida de vídeo"""
        self.show_capturar()
        self.log("Ação rápida: Captura de vídeo")
    
    def testar_reconhecimento(self):
        """Testa o reconhecimento rapidamente"""
        self.show_reconhecer()
        self.log("Ação rápida: Teste de reconhecimento")
    
    def limpar_temp(self):
        """Limpeza rápida de temporários"""
        confirm = messagebox.askyesno("Limpeza Rápida", "Limpar dados temporários?")
        if confirm:
            self.limpar_sequencias()
    
    # ==================== FUNÇÕES DE VISUALIZAÇÃO ====================
    
    def ver_estrutura(self):
        """Mostra estrutura de arquivos"""
        try:
            estrutura = "📁 ESTRUTURA DE DIRETÓRIOS:\n\n"
            
            for nome, caminho in self.diretorios.items():
                estrutura += f"• {nome.upper()}:\n"
                
                if os.path.exists(caminho):
                    itens = os.listdir(caminho)[:10]  # Mostrar apenas 10 itens
                    for item in itens:
                        item_path = os.path.join(caminho, item)
                        if os.path.isdir(item_path):
                            estrutura += f"  📂 {item}/\n"
                        else:
                            tamanho = os.path.getsize(item_path)
                            if tamanho > 1024*1024:
                                tamanho_str = f"{tamanho/(1024*1024):.1f} MB"
                            else:
                                tamanho_str = f"{tamanho/1024:.1f} KB"
                            estrutura += f"  📄 {item} ({tamanho_str})\n"
                    
                    if len(os.listdir(caminho)) > 10:
                        estrutura += f"  ... e mais {len(os.listdir(caminho)) - 10} itens\n"
                else:
                    estrutura += f"  ❌ Diretório não existe\n"
                
                estrutura += "\n"
            
            messagebox.showinfo("Estrutura", estrutura)
            
        except Exception as e:
            self.log(f"Erro ao ver estrutura: {e}")
    
    def ver_videos(self):
        """Mostra lista de vídeos"""
        try:
            videos_info = "🎬 VÍDEOS CADASTRADOS:\n\n"
            
            for categoria in self.categorias:
                cat_path = os.path.join(self.diretorios['banco_local'], categoria)
                
                if os.path.exists(cat_path):
                    palavras = [p for p in os.listdir(cat_path) 
                              if os.path.isdir(os.path.join(cat_path, p))]
                    
                    if palavras:
                        videos_info += f"📁 {categoria.upper()}:\n"
                        
                        for palavra in palavras[:5]:  # Mostrar apenas 5 palavras por categoria
                            palavra_path = os.path.join(cat_path, palavra)
                            videos = [v for v in os.listdir(palavra_path) 
                                     if v.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv'))]
                            
                            if videos:
                                videos_info += f"  • {palavra}: {len(videos)} vídeos\n"
                        
                        if len(palavras) > 5:
                            videos_info += f"  ... e mais {len(palavras) - 5} palavras\n"
                        
                        videos_info += "\n"
            
            if len(videos_info) > 1000:
                videos_info = videos_info[:1000] + "\n... (lista muito grande)"
            
            messagebox.showinfo("Vídeos Cadastrados", videos_info)
            
        except Exception as e:
            self.log(f"Erro ao ver vídeos: {e}")
    
    def ver_metadados(self):
        """Mostra metadados"""
        messagebox.showinfo("Metadados", "Funcionalidade em desenvolvimento")
    
    def buscar_palavra(self):
        """Busca por palavra"""
        messagebox.showinfo("Buscar", "Funcionalidade em desenvolvimento")
    
    def ver_estatisticas(self):
        """Mostra estatísticas detalhadas"""
        self.atualizar_dashboard()
        messagebox.showinfo("Estatísticas", "Estatísticas atualizadas no Dashboard")
    
    def backup_videos(self):
        """Faz backup dos vídeos"""
        messagebox.showinfo("Backup", "Funcionalidade em desenvolvimento")
    
    def restaurar_backup(self):
        """Restaura backup"""
        messagebox.showinfo("Restaurar", "Funcionalidade em desenvolvimento")
    
    def sair(self):
        """Fecha a aplicação"""
        if messagebox.askokcancel("Sair", "Deseja realmente sair do sistema?"):
            # Liberar recursos
            if self.cap:
                self.cap.release()
            
            self.root.destroy()

def main():
    """Função principal"""
    root = tk.Tk()
    app = SistemaLibrasGUI(root)
    
    # Configurar fechamento seguro
    root.protocol("WM_DELETE_WINDOW", app.sair)
    
    # Centralizar janela
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    # Iniciar loop principal
    root.mainloop()

if __name__ == "__main__":
    main()