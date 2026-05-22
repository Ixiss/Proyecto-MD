import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.patheffects as pe
import networkx as nx
from dataclasses import dataclass, field
from typing import Optional
import math

#  MODELO DE DATOS  (Capa de Dominio)
@dataclass
class Edificio:
    """Representa un nodo/edificio dentro del campus universitario."""
    nombre: str
    x: float
    y: float
    descripcion: str = ""
    color: str = "#4A90D9"
    icono: str = "🏛"

    @property
    def posicion(self) -> tuple[float, float]:
        return (self.x, self.y)

    def distancia_a(self, otro: "Edificio") -> float:
        """Calcula la distancia euclidiana hacia otro edificio."""
        return math.sqrt((self.x - otro.x) ** 2 + (self.y - otro.y) ** 2)

    def __repr__(self) -> str:
        return f"Edificio('{self.nombre}', pos=({self.x}, {self.y}))"


@dataclass
class Ruta:
    """Representa una arista/conexión entre dos edificios del campus."""
    origen: str
    destino: str
    peso: float = 1.0
    tipo: str = "sendero"
    bidireccional: bool = True

    def __repr__(self) -> str:
        simbolo = "↔" if self.bidireccional else "→"
        return f"Ruta({self.origen} {simbolo} {self.destino}, w={self.peso})"

#  LÓGICA DEL GRAFO  (Capa de Servicio)
class MapaCampus:
    """
    Gestiona el grafo del campus universitario.
    Encapsula la construcción del grafo, posiciones manuales y
    algoritmos de búsqueda de caminos.
    """

    def __init__(self):
        self.grafo: nx.Graph = nx.Graph()
        self._edificios: dict[str, Edificio] = {}
        self._rutas: list[Ruta] = []
        self._inicializar_campus()

    # ── Construcción del campus ────────────────────────────────────────────

    def _inicializar_campus(self) -> None:
        """Carga todos los edificios y rutas del campus."""
        self._cargar_edificios()
        self._cargar_rutas()
        self._construir_grafo()

    def _cargar_edificios(self) -> None:
        """
        Define los edificios con coordenadas (x, y) calibradas
        manualmente a partir del boceto en cuadrícula.
        Origen (0,0) = esquina inferior-izquierda del boceto.
        Escala: ~1 unidad ≈ 1 celda de la cuadrícula.
        """
        edificios_data = [
            # nombre,                   x,    y,   descripción,                         color,      icono
            ("Edificio A",              5.0,  5.0, "Bloque central curvo principal",    "#E8B84B",  "🏛"),
            ("Edificio B",              1.5,  3.5, "Rectángulo izquierdo inferior",     "#5B8DD9",  "🏢"),
            ("Edificio C",              1.5,  6.5, "Rectángulo izquierdo superior",     "#5B8DD9",  "🏢"),
            ("Edificio A1",             7.5,  7.0, "Bloque con techo irregular",        "#E8B84B",  "🏗"),
            ("Edificio A2",             7.5,  3.5, "Bloque cuadrado con tragaluz",      "#E8B84B",  "🏗"),
            ("Cruz Superior",           6.5,  6.0, "Bloque alargado forma de cruz",     "#E07B54",  "✚"),
            ("Cruz Inferior",           6.5,  4.0, "Cruz pequeña más abajo",            "#E07B54",  "✚"),
            ("Bienestar 2",             3.5,  8.5, "Bloque alargado parte norte",       "#6BBF72",  "🏬"),
            ("Kioscos",                 6.5,  8.5, "Estructura en esquina norte",       "#6BBF72",  "🔲"),
            ("Bienestar 1",             2.5,  1.5, "Estructura horizontal sur",         "#9B7ED9",  "🏠"),
            ("Kiosco",                  6.5,  1.0, "Punto de encuentro sur",            "#E07B54",  "⛺"),
        ]

        for nombre, x, y, desc, color, icono in edificios_data:
            e = Edificio(nombre=nombre, x=x, y=y, descripcion=desc,
                         color=color, icono=icono)
            self._edificios[nombre] = e

    def _cargar_rutas(self) -> None:
        """Define las 16 aristas del grafo del campus."""
        aristas = [
            ("Edificio C",              "Edificio A"),
            ("Edificio B",              "Edificio A"),
            ("Edificio C",              "Edificio Sur"),
            ("Edificio B",              "Edificio Sur"),
            ("Edificio C",              "Bienestar 2"),
            ("Bienestar 2",             "Bloque L Norte"),
            ("Bloque L Norte",          "Edificio A1"),
            ("Edificio A",              "Edificio A1"),
            ("Edificio A",              "Cruz Superior"),
            ("Edificio A",              "Cruz Inferior"),
            ("Edificio A",              "Edificio A2"),
            ("Edificio A1",             "Cruz Superior"),
            ("Cruz Superior",           "Edificio A2"),
            ("Edificio A2",             "Cruz Inferior"),
            ("Cruz Inferior",           "Edificio Sur"),
            ("Edificio Sur",            "Kiosco"),
        ]
        for origen, destino in aristas:
            e1 = self._edificios[origen]
            e2 = self._edificios[destino]
            peso = round(e1.distancia_a(e2), 2)
            ruta = Ruta(origen=origen, destino=destino, peso=peso)
            self._rutas.append(ruta)

    def _construir_grafo(self) -> None:
        """Agrega nodos y aristas al grafo de NetworkX."""
        for nombre, edificio in self._edificios.items():
            self.grafo.add_node(nombre, **{
                "pos": edificio.posicion,
                "color": edificio.color,
                "descripcion": edificio.descripcion,
                "icono": edificio.icono,
            })
        for ruta in self._rutas:
            self.grafo.add_edge(ruta.origen, ruta.destino, weight=ruta.peso)

    # ── API pública ────────────────────────────────────────────────────────

    @property
    def posiciones(self) -> dict[str, tuple[float, float]]:
        return {n: e.posicion for n, e in self._edificios.items()}

    @property
    def colores_nodos(self) -> list[str]:
        return [self._edificios[n].color for n in self.grafo.nodes()]

    def obtener_edificio(self, nombre: str) -> Optional[Edificio]:
        return self._edificios.get(nombre)

    def camino_mas_corto(self, origen: str, destino: str) -> Optional[list[str]]:
        """Devuelve el camino más corto (Dijkstra) entre dos edificios."""
        try:
            return nx.shortest_path(self.grafo, origen, destino, weight="weight")
        except nx.NetworkXNoPath:
            return None

    def peso_camino(self, camino: list[str]) -> float:
        """Suma los pesos de las aristas a lo largo de un camino."""
        total = 0.0
        for i in range(len(camino) - 1):
            total += self.grafo[camino[i]][camino[i + 1]]["weight"]
        return round(total, 2)

    def info_grafo(self) -> dict:
        return {
            "nodos": self.grafo.number_of_nodes(),
            "aristas": self.grafo.number_of_edges(),
            "conexo": nx.is_connected(self.grafo),
            "diametro": nx.diameter(self.grafo) if nx.is_connected(self.grafo) else "∞",
            "densidad": round(nx.density(self.grafo), 4),
            "grado_promedio": round(
                sum(d for _, d in self.grafo.degree()) / self.grafo.number_of_nodes(), 2
            ),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  RENDERIZADOR DEL GRAFO  (Capa de Presentación – Matplotlib)
# ─────────────────────────────────────────────────────────────────────────────

class RenderizadorGrafo:
    """
    Responsable de dibujar el grafo en un Figure de Matplotlib.
    Separa la lógica de visualización del modelo de datos.
    """

    FONDO      = "#0F1117"
    COLOR_EDGE = "#334155"
    COLOR_EDGE_RESALTADO = "#F59E0B"
    COLOR_LABEL = "#E2E8F0"

    def __init__(self, mapa: MapaCampus):
        self.mapa = mapa
        self.fig: Optional[Figure] = None
        self.ax = None

    def crear_figura(self) -> Figure:
        self.fig = Figure(figsize=(10, 8), facecolor=self.FONDO)
        self.ax = self.fig.add_subplot(111, facecolor=self.FONDO)
        self._configurar_ejes()
        return self.fig

    def _configurar_ejes(self) -> None:
        self.ax.set_xlim(-0.5, 9.5)
        self.ax.set_ylim(-0.2, 10.2)
        self.ax.set_aspect("equal")
        self.ax.tick_params(colors="#334155")
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#1E293B")
        self.ax.set_facecolor(self.FONDO)

        # Cuadrícula sutil estilo papel milimetrado
        self.ax.grid(True, color="#1E293B", linewidth=0.5, linestyle="--", alpha=0.6)
        self.ax.set_xticks(range(10))
        self.ax.set_yticks(range(11))
        self.ax.tick_params(labelbottom=False, labelleft=False)

    def dibujar(self, camino_resaltado: Optional[list[str]] = None,
                nodo_seleccionado: Optional[str] = None) -> None:
        """Renderiza el grafo completo con opciones de resaltado."""
        self.ax.clear()
        self._configurar_ejes()

        G = self.mapa.grafo
        pos = self.mapa.posiciones

        # ── Aristas normales ──────────────────────────────────────────────
        aristas_resaltadas = set()
        if camino_resaltado and len(camino_resaltado) > 1:
            for i in range(len(camino_resaltado) - 1):
                aristas_resaltadas.add(
                    (camino_resaltado[i], camino_resaltado[i + 1])
                )

        aristas_normales = [
            (u, v) for u, v in G.edges()
            if (u, v) not in aristas_resaltadas
            and (v, u) not in aristas_resaltadas
        ]
        nx.draw_networkx_edges(
            G, pos, ax=self.ax,
            edgelist=aristas_normales,
            edge_color=self.COLOR_EDGE,
            width=2.0, alpha=0.7,
            style="solid",
        )

        # ── Aristas del camino ────────────────────────────────────────────
        if aristas_resaltadas:
            nx.draw_networkx_edges(
                G, pos, ax=self.ax,
                edgelist=list(aristas_resaltadas),
                edge_color=self.COLOR_EDGE_RESALTADO,
                width=4.5, alpha=1.0,
            )

        # ── Nodos ─────────────────────────────────────────────────────────
        colores = []
        tamanios = []
        for nodo in G.nodes():
            if nodo_seleccionado and nodo == nodo_seleccionado:
                colores.append("#FFFFFF")
                tamanios.append(700)
            elif camino_resaltado and nodo in camino_resaltado:
                colores.append(self.COLOR_EDGE_RESALTADO)
                tamanios.append(600)
            else:
                colores.append(self.mapa.obtener_edificio(nodo).color)
                tamanios.append(450)

        nx.draw_networkx_nodes(
            G, pos, ax=self.ax,
            node_color=colores,
            node_size=tamanios,
            linewidths=2,
            edgecolors="#1E293B",
        )

        # ── Etiquetas ─────────────────────────────────────────────────────
        etiquetas_cortas = {
            n: n.replace("Edificio ", "Ed. ")
              .replace("Bloque Rectangular Norte", "B. Rect. N")
              .replace("Bloque L Norte", "B. L Norte")
              .replace("Cruz Superior", "Cruz Sup.")
              .replace("Cruz Inferior", "Cruz Inf.")
            for n in G.nodes()
        }
        nx.draw_networkx_labels(
            G, pos, ax=self.ax,
            labels=etiquetas_cortas,
            font_color=self.COLOR_LABEL,
            font_size=7.5,
            font_family="monospace",
            font_weight="bold",
        )

        # ── Pesos en aristas ──────────────────────────────────────────────
        pesos = nx.get_edge_attributes(G, "weight")
        nx.draw_networkx_edge_labels(
            G, pos, ax=self.ax,
            edge_labels={k: f"{v:.1f}" for k, v in pesos.items()},
            font_color="#64748B",
            font_size=6,
            bbox=dict(boxstyle="round,pad=0.15", fc=self.FONDO, ec="none", alpha=0.7),
        )

        # ── Título y leyenda ──────────────────────────────────────────────
        self.ax.set_title(
            "CAMPUS UNIVERSITARIO  —  Mapa de Conectividad",
            color="#94A3B8", fontsize=11, fontfamily="monospace",
            pad=12, fontweight="bold",
        )
        self._dibujar_leyenda()
        self.fig.tight_layout(pad=1.5)

    def _dibujar_leyenda(self) -> None:
        parches = [
            mpatches.Patch(color="#E8B84B", label="Edificios A / Zonas centrales"),
            mpatches.Patch(color="#5B8DD9", label="Edificios B / C"),
            mpatches.Patch(color="#E07B54", label="Cruces / Kiosco"),
            mpatches.Patch(color="#6BBF72", label="Bloques Norte"),
            mpatches.Patch(color="#9B7ED9", label="Edificio Sur"),
            mpatches.Patch(color=self.COLOR_EDGE_RESALTADO, label="Camino óptimo"),
        ]
        legend = self.ax.legend(
            handles=parches, loc="upper right",
            facecolor="#1E293B", edgecolor="#334155",
            labelcolor="#CBD5E1", fontsize=7.5,
            framealpha=0.9, title="Leyenda",
            title_fontsize=8,
        )
        legend.get_title().set_color("#94A3B8")


# ─────────────────────────────────────────────────────────────────────────────
#  CONTROLADOR PRINCIPAL  (Capa de Aplicación – Tkinter)
# ─────────────────────────────────────────────────────────────────────────────

class AplicacionCampus:
    """
    Controlador central de la aplicación.
    Integra el modelo (MapaCampus), la vista (Tkinter) y
    el renderizador (RenderizadorGrafo).
    """

    # ── Paleta de colores de la UI ─────────────────────────────────────────
    BG_MAIN    = "#0F1117"
    BG_PANEL   = "#161B22"
    BG_CARD    = "#1C2333"
    BG_INPUT   = "#21262D"
    ACCENT     = "#F59E0B"
    ACCENT2    = "#3B82F6"
    TEXT_PRIME = "#F1F5F9"
    TEXT_SEC   = "#94A3B8"
    BORDER     = "#30363D"
    SUCCESS    = "#22C55E"
    ERROR      = "#EF4444"

    def __init__(self):
        self.mapa = MapaCampus()
        self.renderizador = RenderizadorGrafo(self.mapa)
        self.camino_actual: Optional[list[str]] = None

        self._construir_ventana()
        self._construir_ui()
        self._dibujar_inicial()

    # ── Construcción de ventana ────────────────────────────────────────────

    def _construir_ventana(self) -> None:
        self.root = tk.Tk()
        self.root.title("Campus Graph Viewer  ·  POO Project")
        self.root.geometry("1300x820")
        self.root.configure(bg=self.BG_MAIN)
        self.root.resizable(True, True)
        self.root.minsize(1000, 650)

        # Icono de ventana (texto fallback)
        try:
            self.root.iconbitmap("")
        except Exception:
            pass

    def _construir_ui(self) -> None:
        """Construye todos los widgets de la interfaz."""
        self._barra_superior()
        self._panel_principal()

    def _barra_superior(self) -> None:
        barra = tk.Frame(self.root, bg="#0A0E15", height=52)
        barra.pack(fill="x", side="top")
        barra.pack_propagate(False)

        tk.Label(
            barra, text="  ◈  CAMPUS UNIVERSITARIO",
            bg="#0A0E15", fg=self.ACCENT,
            font=("Courier New", 14, "bold"),
        ).pack(side="left", padx=16, pady=10)

        tk.Label(
            barra, text="Visualizador de Grafo Interactivo  ·  POO 2025",
            bg="#0A0E15", fg=self.TEXT_SEC,
            font=("Courier New", 9),
        ).pack(side="left", padx=4)

        # Badge de stats
        info = self.mapa.info_grafo()
        stats_txt = (
            f"  {info['nodos']} nodos  ·  {info['aristas']} aristas  ·  "
            f"Densidad {info['densidad']}  ·  "
            f"{'Conexo ✓' if info['conexo'] else 'No conexo ✗'}  "
        )
        tk.Label(
            barra, text=stats_txt,
            bg="#161B22", fg=self.TEXT_SEC,
            font=("Courier New", 8),
            relief="flat", padx=10,
        ).pack(side="right", padx=12, pady=8)

    def _panel_principal(self) -> None:
        contenedor = tk.Frame(self.root, bg=self.BG_MAIN)
        contenedor.pack(fill="both", expand=True, padx=0, pady=0)

        # Panel izquierdo de controles
        self._panel_controles(contenedor)

        # Panel derecho del grafo
        self._panel_grafo(contenedor)

    def _panel_controles(self, padre) -> None:
        panel = tk.Frame(padre, bg=self.BG_PANEL, width=280)
        panel.pack(side="left", fill="y", padx=0, pady=0)
        panel.pack_propagate(False)

        # Separador vertical decorativo
        sep = tk.Frame(panel, bg=self.ACCENT, width=2)
        sep.place(relx=1.0, rely=0, relheight=1.0, x=-2)

        # ── Sección: Información del Grafo ────────────────────────────────
        self._seccion_titulo(panel, "◆ INFORMACIÓN DEL GRAFO")
        self._tarjeta_info(panel)

        # ── Sección: Buscar Camino ─────────────────────────────────────────
        self._seccion_titulo(panel, "◆ CAMINO MÁS CORTO")
        self._form_camino(panel)

        # ── Sección: Detalles del Nodo ─────────────────────────────────────
        self._seccion_titulo(panel, "◆ DETALLE DE EDIFICIO")
        self._panel_detalle_nodo(panel)

        # ── Sección: Lista de Edificios ────────────────────────────────────
        self._seccion_titulo(panel, "◆ DIRECTORIO")
        self._lista_edificios(panel)

    def _seccion_titulo(self, padre, texto: str) -> None:
        frame = tk.Frame(padre, bg=self.BG_PANEL)
        frame.pack(fill="x", padx=12, pady=(14, 2))
        tk.Label(
            frame, text=texto,
            bg=self.BG_PANEL, fg=self.ACCENT,
            font=("Courier New", 8, "bold"),
        ).pack(side="left")
        tk.Frame(frame, bg=self.BORDER, height=1).pack(
            side="left", fill="x", expand=True, padx=(6, 0), pady=4
        )

    def _tarjeta_info(self, padre) -> None:
        info = self.mapa.info_grafo()
        card = tk.Frame(padre, bg=self.BG_CARD, relief="flat")
        card.pack(fill="x", padx=12, pady=4)

        datos = [
            ("Vértices",       str(info["nodos"])),
            ("Aristas",        str(info["aristas"])),
            ("Conexo",         "Sí ✓" if info["conexo"] else "No ✗"),
            ("Diámetro",       str(info["diametro"])),
            ("Densidad",       str(info["densidad"])),
            ("Grado promedio", str(info["grado_promedio"])),
        ]
        for etiq, valor in datos:
            fila = tk.Frame(card, bg=self.BG_CARD)
            fila.pack(fill="x", padx=10, pady=1)
            tk.Label(fila, text=etiq, bg=self.BG_CARD,
                     fg=self.TEXT_SEC, font=("Courier New", 8),
                     anchor="w").pack(side="left")
            tk.Label(fila, text=valor, bg=self.BG_CARD,
                     fg=self.TEXT_PRIME, font=("Courier New", 8, "bold"),
                     anchor="e").pack(side="right")

    def _form_camino(self, padre) -> None:
        frame = tk.Frame(padre, bg=self.BG_CARD)
        frame.pack(fill="x", padx=12, pady=4)

        nodos = sorted(self.mapa.grafo.nodes())
        estilo_cb = {"bg": self.BG_INPUT, "fg": self.TEXT_PRIME,
                     "font": ("Courier New", 8),
                     "relief": "flat", "highlightthickness": 1,
                     "highlightbackground": self.BORDER,
                     "highlightcolor": self.ACCENT}

        tk.Label(frame, text="Origen:", bg=self.BG_CARD,
                 fg=self.TEXT_SEC, font=("Courier New", 8)).pack(
            fill="x", padx=8, pady=(8, 1))

        self.var_origen = tk.StringVar(value=nodos[0])
        cb_origen = ttk.Combobox(frame, textvariable=self.var_origen,
                                  values=nodos, state="readonly",
                                  font=("Courier New", 8))
        self._estilo_combobox(cb_origen)
        cb_origen.pack(fill="x", padx=8, pady=1)

        tk.Label(frame, text="Destino:", bg=self.BG_CARD,
                 fg=self.TEXT_SEC, font=("Courier New", 8)).pack(
            fill="x", padx=8, pady=(6, 1))

        self.var_destino = tk.StringVar(value=nodos[-1])
        cb_destino = ttk.Combobox(frame, textvariable=self.var_destino,
                                   values=nodos, state="readonly",
                                   font=("Courier New", 8))
        self._estilo_combobox(cb_destino)
        cb_destino.pack(fill="x", padx=8, pady=1)

        # Botón Calcular
        btn_calc = tk.Button(
            frame, text="⚡  CALCULAR RUTA",
            bg=self.ACCENT, fg="#0F1117",
            font=("Courier New", 9, "bold"),
            relief="flat", cursor="hand2",
            padx=10, pady=6,
            command=self._calcular_camino,
            activebackground="#D97706",
            activeforeground="#0F1117",
        )
        btn_calc.pack(fill="x", padx=8, pady=8)

        # Botón limpiar
        btn_clear = tk.Button(
            frame, text="✕  LIMPIAR",
            bg=self.BG_INPUT, fg=self.TEXT_SEC,
            font=("Courier New", 8),
            relief="flat", cursor="hand2",
            padx=10, pady=4,
            command=self._limpiar_camino,
        )
        btn_clear.pack(fill="x", padx=8, pady=(0, 8))

        # Panel de resultado
        self.lbl_resultado = tk.Label(
            frame, text="",
            bg=self.BG_CARD, fg=self.SUCCESS,
            font=("Courier New", 7), wraplength=240,
            justify="left",
        )
        self.lbl_resultado.pack(fill="x", padx=8, pady=(0, 8))

    def _estilo_combobox(self, cb: ttk.Combobox) -> None:
        estilo = ttk.Style()
        estilo.theme_use("clam")
        estilo.configure(
            "TCombobox",
            fieldbackground=self.BG_INPUT,
            background=self.BG_INPUT,
            foreground=self.TEXT_PRIME,
            selectbackground=self.ACCENT,
            selectforeground="#0F1117",
            bordercolor=self.BORDER,
            arrowcolor=self.TEXT_SEC,
        )

    def _panel_detalle_nodo(self, padre) -> None:
        self.frame_detalle = tk.Frame(padre, bg=self.BG_CARD)
        self.frame_detalle.pack(fill="x", padx=12, pady=4)

        self.lbl_nombre_nodo = tk.Label(
            self.frame_detalle, text="Selecciona un edificio",
            bg=self.BG_CARD, fg=self.TEXT_SEC,
            font=("Courier New", 9, "bold"),
            wraplength=240, justify="left",
        )
        self.lbl_nombre_nodo.pack(fill="x", padx=10, pady=(8, 2))

        self.lbl_desc_nodo = tk.Label(
            self.frame_detalle, text="",
            bg=self.BG_CARD, fg=self.TEXT_SEC,
            font=("Courier New", 7),
            wraplength=240, justify="left",
        )
        self.lbl_desc_nodo.pack(fill="x", padx=10, pady=(0, 4))

        self.lbl_grado_nodo = tk.Label(
            self.frame_detalle, text="",
            bg=self.BG_CARD, fg=self.ACCENT2,
            font=("Courier New", 7),
        )
        self.lbl_grado_nodo.pack(fill="x", padx=10, pady=(0, 8))

    def _lista_edificios(self, padre) -> None:
        container = tk.Frame(padre, bg=self.BG_PANEL)
        container.pack(fill="both", expand=True, padx=12, pady=(4, 12))

        scrollbar = tk.Scrollbar(container, bg=self.BG_PANEL,
                                  troughcolor=self.BG_PANEL,
                                  activebackground=self.ACCENT)
        scrollbar.pack(side="right", fill="y")

        self.listbox = tk.Listbox(
            container,
            bg=self.BG_INPUT, fg=self.TEXT_PRIME,
            font=("Courier New", 8),
            selectbackground=self.ACCENT,
            selectforeground="#0F1117",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            yscrollcommand=scrollbar.set,
            activestyle="none",
            cursor="hand2",
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.listbox.yview)

        for nodo in sorted(self.mapa.grafo.nodes()):
            ed = self.mapa.obtener_edificio(nodo)
            self.listbox.insert("end", f"  {ed.icono}  {nodo}")

        self.listbox.bind("<<ListboxSelect>>", self._on_nodo_seleccionado)

    def _panel_grafo(self, padre) -> None:
        frame = tk.Frame(padre, bg=self.BG_MAIN)
        frame.pack(side="right", fill="both", expand=True)

        # Toolbar del grafo
        toolbar = tk.Frame(frame, bg=self.BG_PANEL, height=38)
        toolbar.pack(fill="x")

        for texto, cmd in [
            ("⟳  Reiniciar vista", self._reiniciar_vista),
            ("📊  Estadísticas", self._mostrar_estadisticas),
        ]:
            tk.Button(
                toolbar, text=texto,
                bg=self.BG_PANEL, fg=self.TEXT_SEC,
                font=("Courier New", 8),
                relief="flat", cursor="hand2",
                padx=12, pady=6,
                command=cmd,
                activebackground=self.BG_CARD,
                activeforeground=self.TEXT_PRIME,
            ).pack(side="left", padx=2, pady=4)

        self.lbl_camino_txt = tk.Label(
            toolbar, text="",
            bg=self.BG_PANEL, fg=self.ACCENT,
            font=("Courier New", 8, "bold"),
        )
        self.lbl_camino_txt.pack(side="right", padx=12)

        # Canvas de Matplotlib
        fig = self.renderizador.crear_figura()
        self.canvas = FigureCanvasTkAgg(fig, master=frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(bg=self.BG_MAIN, highlightthickness=0)
        self.canvas_widget.pack(fill="both", expand=True, padx=6, pady=6)

        # Click en el canvas
        self.canvas.mpl_connect("button_press_event", self._on_click_canvas)

    # ── Lógica de interacción ──────────────────────────────────────────────

    def _dibujar_inicial(self) -> None:
        self.renderizador.dibujar()
        self.canvas.draw()

    def _calcular_camino(self) -> None:
        origen = self.var_origen.get()
        destino = self.var_destino.get()

        if origen == destino:
            self.lbl_resultado.config(
                text="⚠  Origen y destino son iguales.", fg=self.ERROR)
            return

        camino = self.mapa.camino_mas_corto(origen, destino)
        if not camino:
            self.lbl_resultado.config(
                text="✗  No existe ruta entre estos edificios.", fg=self.ERROR)
            return

        self.camino_actual = camino
        peso = self.mapa.peso_camino(camino)
        ruta_str = " → ".join(
            n.replace("Edificio ", "").replace("Bloque Rectangular Norte", "B.R.Norte")
            for n in camino
        )
        self.lbl_resultado.config(
            text=f"✓ {len(camino)-1} saltos  ·  dist. {peso:.2f}\n{ruta_str}",
            fg=self.SUCCESS,
        )
        self.lbl_camino_txt.config(
            text=f"Ruta: {origen.split()[0]} → {destino.split()[0]}  ({len(camino)-1} saltos)"
        )

        self.renderizador.dibujar(camino_resaltado=camino)
        self.canvas.draw()

    def _limpiar_camino(self) -> None:
        self.camino_actual = None
        self.lbl_resultado.config(text="")
        self.lbl_camino_txt.config(text="")
        self.renderizador.dibujar()
        self.canvas.draw()

    def _reiniciar_vista(self) -> None:
        self._limpiar_camino()
        self.listbox.selection_clear(0, "end")
        self._actualizar_detalle(None)

    def _on_nodo_seleccionado(self, event) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        texto = self.listbox.get(sel[0])
        # Extrae el nombre (quita el icono y espacios)
        partes = texto.strip().split("  ")
        nombre = partes[-1] if len(partes) >= 2 else texto.strip()
        self._actualizar_detalle(nombre)
        self.renderizador.dibujar(
            camino_resaltado=self.camino_actual,
            nodo_seleccionado=nombre,
        )
        self.canvas.draw()

    def _on_click_canvas(self, event) -> None:
        """Detecta clicks en el canvas y selecciona el nodo más cercano."""
        if event.inaxes != self.renderizador.ax:
            return
        cx, cy = event.xdata, event.ydata
        if cx is None or cy is None:
            return

        nodo_cercano = None
        dist_min = float("inf")
        for nodo, (nx_, ny_) in self.mapa.posiciones.items():
            d = math.sqrt((cx - nx_) ** 2 + (cy - ny_) ** 2)
            if d < dist_min:
                dist_min = d
                nodo_cercano = nodo

        if nodo_cercano and dist_min < 0.7:
            self._actualizar_detalle(nodo_cercano)
            self.renderizador.dibujar(
                camino_resaltado=self.camino_actual,
                nodo_seleccionado=nodo_cercano,
            )
            self.canvas.draw()

    def _actualizar_detalle(self, nombre: Optional[str]) -> None:
        if not nombre:
            self.lbl_nombre_nodo.config(text="Selecciona un edificio",
                                         fg=self.TEXT_SEC)
            self.lbl_desc_nodo.config(text="")
            self.lbl_grado_nodo.config(text="")
            return

        ed = self.mapa.obtener_edificio(nombre)
        if not ed:
            return

        grado = self.mapa.grafo.degree(nombre)
        vecinos = list(self.mapa.grafo.neighbors(nombre))
        vecinos_str = ", ".join(
            v.replace("Edificio ", "").replace("Bloque Rectangular Norte", "B.R.N")
            for v in vecinos
        )

        self.lbl_nombre_nodo.config(
            text=f"{ed.icono}  {nombre}", fg=ed.color)
        self.lbl_desc_nodo.config(
            text=ed.descripcion, fg=self.TEXT_SEC)
        self.lbl_grado_nodo.config(
            text=f"Grado: {grado}  ·  Vecinos: {vecinos_str}",
            fg=self.ACCENT2,
        )

    def _mostrar_estadisticas(self) -> None:
        info = self.mapa.info_grafo()
        centralidad = nx.betweenness_centrality(self.mapa.grafo, weight="weight")
        top3 = sorted(centralidad.items(), key=lambda x: x[1], reverse=True)[:3]
        top_str = "\n".join(
            f"  {i+1}. {n.replace('Edificio ','')} ({v:.3f})"
            for i, (n, v) in enumerate(top3)
        )

        msg = (
            f"══════════════════════════════\n"
            f"  ESTADÍSTICAS DEL CAMPUS\n"
            f"══════════════════════════════\n"
            f"  Vértices:         {info['nodos']}\n"
            f"  Aristas:          {info['aristas']}\n"
            f"  Es conexo:        {'Sí' if info['conexo'] else 'No'}\n"
            f"  Diámetro:         {info['diametro']}\n"
            f"  Densidad:         {info['densidad']}\n"
            f"  Grado promedio:   {info['grado_promedio']}\n"
            f"\n  TOP 3 – Centralidad de intermediación:\n{top_str}\n"
        )
        messagebox.showinfo("Estadísticas del Grafo", msg)

    # ── Arranque ───────────────────────────────────────────────────────────

    def ejecutar(self) -> None:
        """Inicia el loop principal de la aplicación."""
        self.root.mainloop()


# ─────────────────────────────────────────────────────────────────────────────
#  PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = AplicacionCampus()
    app.ejecutar()