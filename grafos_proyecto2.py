import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import networkx as nx
from dataclasses import dataclass, field
from typing import Optional
import math

#  CAPA 1 — DOMINIO
@dataclass
class Edificio:
    """
    Representa un nodo/edificio dentro del campus universitario.
    Las coordenadas (x, y) están calibradas directamente sobre el boceto
    a mano en cuadrícula; NO las mueve ningún algoritmo de simulación física.
    """
    nombre:      str
    x:           float
    y:           float
    descripcion: str   = ""
    color:       str   = "#E8873A"
    icono:       str   = "🏛"
    categoria:   str   = "general"

    @property
    def posicion(self) -> tuple[float, float]:
        """Devuelve la posición fija (x, y) del edificio."""
        return (self.x, self.y)

    def distancia_euclidiana(self, otro: "Edificio") -> float:
        """Calcula la distancia euclídea hacia otro edificio."""
        return math.sqrt((self.x - otro.x) ** 2 + (self.y - otro.y) ** 2)

    def __str__(self) -> str:
        return f"{self.icono} {self.nombre} @ ({self.x}, {self.y})"

    def __repr__(self) -> str:
        return f"Edificio('{self.nombre}', x={self.x}, y={self.y})"


@dataclass
class Ruta:
    """
    Representa una arista/conexión entre dos edificios del campus.
    El peso se calcula automáticamente como distancia euclidiana.
    """
    origen:        str
    destino:       str
    peso:          float = field(default=1.0)
    tipo:          str   = "sendero"
    bidireccional: bool  = True

    def como_tupla(self) -> tuple[str, str]:
        return (self.origen, self.destino)

    def __repr__(self) -> str:
        flecha = "↔" if self.bidireccional else "→"
        return f"Ruta({self.origen} {flecha} {self.destino}, w={self.peso:.2f})"

#  CAPA 2 — SERVICIO (Lógica del Grafo)
class MapaCampus:
    """
    Gestiona el grafo completo del campus universitario.

    • Construye el grafo NetworkX con posiciones FIJAS (extraídas del
      boceto a mano sobre cuadrícula).
    • Expone algoritmos de caminos mínimos (Dijkstra) y métricas del grafo.
    • Las coordenadas provienen directamente del enunciado del proyecto:
        - Origen del sistema: esquina inferior-izquierda del boceto.
        - Escala: 1 unidad = 1 celda de la cuadrícula.
    """
    _DATOS_EDIFICIOS = [
        # (nombre,                     x,   y,   descripción,                         color,     icono,  categoria)
        ("Core", 13.0, 19.0, "Bloque alargado zona norte",        "#6BBF72", "🏬", "norte"),
        ("Kioscos",                  17.0, 19.0, "Estructura en L esquina norte",     "#6BBF72", "🔲", "norte"),
        ("Edificio C",                4.0, 16.0, "Rectángulo izquierdo superior",     "#5B8DD9", "🏢", "lateral"),
        ("Edificio B",                4.0, 10.0, "Rectángulo izquierdo inferior",     "#5B8DD9", "🏢", "lateral"),
        ("Edificio A",               10.0, 13.0, "Bloque central curvo principal",    "#E8873A", "🏛", "central"),
        ("Edificio A1",              17.0, 13.0, "Bloque con techo irregular",        "#E8873A", "🏗", "central"),
        ("Edificio A2",            16.0, 10.0, "Bloque alargado forma de cruz",     "#E07B54", "✚", "cruceta"),
        ("Edificio A3",              14.0,  8.0, "Bloque cuadrado con tragaluz",      "#E8873A", "🏗", "central"),
        ("Edificio A4",            11.0,  6.0, "Cruz pequeña zona inferior",        "#E07B54", "✚", "cruceta"),
        ("Edificio A5",                 8.0,  7.0, "Estructura horizontal sur",         "#9B7ED9", "🏠", "sur"),
        ("Punto Perro",               8.0, 16.0, "Rectángulo enfrente del Edificio C", "#F4A261", "🐾", "lateral"),
    ]

    # ── Aristas del grafo (16 rutas exactas del boceto) ────────────────────
    _DATOS_ARISTAS = [
        ("Edificio C",              "Edificio A"),
        ("Edificio B",              "Edificio A"),
        ("Punto Perro",              "Core"),
        ("Edificio B",              "Edificio A5"),
        ("Edificio C",              "Core"),
        ("Core",                    "Kioscos"),
        ("Kioscos",                 "Edificio A1"),
        ("Edificio A",              "Edificio A1"),
        ("Edificio A",              "Edificio A2"),
        ("Edificio A",              "Edificio A4"),
        ("Edificio A",              "Edificio A3"),
        ("Edificio A1",             "Edificio A2"),
        ("Edificio A2",             "Edificio A3"),
        ("Edificio A3",             "Edificio A4"),
        ("Edificio A4",             "Edificio A5"),
        ("Edificio C",              "Punto Perro"),
        ("Edificio C",              "Edificio B"),
        ("Core",                    "Edificio A"),
    ]

    def __init__(self) -> None:
        self.grafo: nx.Graph = nx.Graph()
        self._edificios: dict[str, Edificio] = {}
        self._rutas:     list[Ruta]          = []
        self._inicializar()

    # ── Construcción interna ───────────────────────────────────────────────

    def _inicializar(self) -> None:
        self._cargar_edificios()
        self._cargar_rutas()
        self._construir_grafo()

    def _cargar_edificios(self) -> None:
        for nombre, x, y, desc, color, icono, cat in self._DATOS_EDIFICIOS:
            e = Edificio(
                nombre=nombre, x=x, y=y,
                descripcion=desc, color=color,
                icono=icono, categoria=cat,
            )
            self._edificios[nombre] = e

    def _cargar_rutas(self) -> None:
        for origen, destino in self._DATOS_ARISTAS:
            e1 = self._edificios[origen]
            e2 = self._edificios[destino]
            peso = round(e1.distancia_euclidiana(e2), 2)
            self._rutas.append(Ruta(origen=origen, destino=destino, peso=peso))

    def _construir_grafo(self) -> None:
        for nombre, ed in self._edificios.items():
            self.grafo.add_node(nombre,
                pos=ed.posicion,
                color=ed.color,
                icono=ed.icono,
                descripcion=ed.descripcion,
                categoria=ed.categoria,
            )
        for ruta in self._rutas:
            self.grafo.add_edge(
                ruta.origen, ruta.destino,
                weight=ruta.peso,
                tipo=ruta.tipo,
            )

    #API pública 

    @property
    def posiciones(self) -> dict[str, tuple[float, float]]:
        """
        Diccionario {nombre: (x, y)} con coordenadas CONGELADAS del boceto.
        Se pasa directamente al parámetro `pos` de NetworkX para impedir
        cualquier redistribución por fuerza.
        """
        return {n: e.posicion for n, e in self._edificios.items()}

    @property
    def lista_nombres(self) -> list[str]:
        return sorted(self._edificios.keys())

    def obtener_edificio(self, nombre: str) -> Optional[Edificio]:
        return self._edificios.get(nombre)

    def camino_mas_corto(self, origen: str, destino: str) -> Optional[list[str]]:
        """Dijkstra con pesos de distancia euclidiana."""
        try:
            return nx.shortest_path(self.grafo, origen, destino, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def peso_camino(self, camino: list[str]) -> float:
        """Suma de pesos de aristas a lo largo del camino."""
        total = 0.0
        for i in range(len(camino) - 1):
            total += self.grafo[camino[i]][camino[i + 1]]["weight"]
        return round(total, 2)

    def todos_los_caminos(self, origen: str, destino: str) -> list[list[str]]:
        """Devuelve todos los caminos simples entre dos nodos (máx. 5)."""
        try:
            gen = nx.all_simple_paths(self.grafo, origen, destino, cutoff=8)
            return sorted(gen, key=len)[:5]
        except Exception:
            return []

    def centralidad_intermediacion(self) -> dict[str, float]:
        return nx.betweenness_centrality(self.grafo, weight="weight")

    def info_grafo(self) -> dict:
        connected = nx.is_connected(self.grafo)
        return {
            "nodos":          self.grafo.number_of_nodes(),
            "aristas":        self.grafo.number_of_edges(),
            "conexo":         connected,
            "diametro":       nx.diameter(self.grafo) if connected else "∞",
            "densidad":       round(nx.density(self.grafo), 4),
            "grado_promedio": round(
                sum(d for _, d in self.grafo.degree()) / self.grafo.number_of_nodes(), 2
            ),
        }

#  CAPA 3 — PRESENTACIÓN (Renderizador Matplotlib)
class RenderizadorGrafo:
    """
    Responsable exclusivamente de dibujar el grafo en un Figure de Matplotlib.
    Recibe el MapaCampus como dependencia inyectada.

    Las posiciones se pasan SIEMPRE mediante el parámetro `pos` de NetworkX,
    garantizando que los nodos permanezcan en las coordenadas del boceto.
    """

    #Paleta visual (inspirada en el campus de noche / dark mode premium) ─
    FONDO             = "#0D1117"
    FONDO_GRID        = "#0D1117"
    COLOR_EDGE        = "#2D3748"
    COLOR_EDGE_HL     = "#F59E0B"          # camino resaltado → ámbar
    COLOR_EDGE_TODOS  = "#38BDF8"          # todos los caminos → celeste
    COLOR_LABEL       = "#E2E8F0"
    COLOR_LABEL_HL    = "#FEF9C3"
    NARANJA_NODO      = "#E8873A"          # color base de nodos

    # Rangos del canvas (calibrados al rango de coordenadas del boceto)
    XLIM = (-1.0, 21.0)
    YLIM = (-0.5, 21.5)

    def __init__(self, mapa: MapaCampus) -> None:
        self.mapa = mapa
        self.fig:  Optional[Figure] = None
        self.ax    = None

    def crear_figura(self) -> Figure:
        self.fig = Figure(figsize=(11, 9), facecolor=self.FONDO, dpi=100)
        self.ax  = self.fig.add_subplot(111, facecolor=self.FONDO)
        self._configurar_ejes()
        return self.fig

    def _configurar_ejes(self) -> None:
        self.ax.set_xlim(*self.XLIM)
        self.ax.set_ylim(*self.YLIM)
        self.ax.set_aspect("equal")

        # Cuadrícula sutil estilo papel cuadriculado (referencia al boceto)
        self.ax.set_xticks(range(-1, 22))
        self.ax.set_yticks(range(-1, 22))
        self.ax.grid(True, color="#161B22", linewidth=0.4,
                     linestyle="-", alpha=0.8)
        self.ax.tick_params(labelbottom=False, labelleft=False,
                             length=0, color="#1E293B")
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#1E293B")

    def dibujar(
        self,
        camino_resaltado:  Optional[list[str]] = None,
        nodo_seleccionado: Optional[str]       = None,
        caminos_alternativos: Optional[list[list[str]]] = None,
    ) -> None:
        """
        Renderiza el grafo completo.
        Las posiciones se pasan explícitamente via `pos` →
        NINGÚN algoritmo de NetworkX mueve los nodos.
        """
        self.ax.clear()
        self._configurar_ejes()

        G   = self.mapa.grafo
        pos = self.mapa.posiciones   # ← coordenadas FIJAS del boceto

        # ── 1. Calcular conjuntos de aristas a colorear ────────────────────
        aristas_hl     = set()   # camino óptimo
        aristas_alt    = set()   # caminos alternativos

        if camino_resaltado and len(camino_resaltado) > 1:
            for i in range(len(camino_resaltado) - 1):
                aristas_hl.add((camino_resaltado[i], camino_resaltado[i + 1]))

        if caminos_alternativos:
            for camino in caminos_alternativos:
                for i in range(len(camino) - 1):
                    par = (camino[i], camino[i + 1])
                    if par not in aristas_hl and (par[1], par[0]) not in aristas_hl:
                        aristas_alt.add(par)

        aristas_normales = [
            (u, v) for u, v in G.edges()
            if (u, v) not in aristas_hl and (v, u) not in aristas_hl
            and (u, v) not in aristas_alt and (v, u) not in aristas_alt
        ]

        # ── 2. Dibujar aristas normales ────────────────────────────────────
        nx.draw_networkx_edges(
            G, pos, ax=self.ax,
            edgelist=aristas_normales,
            edge_color=self.COLOR_EDGE,
            width=2.2, alpha=0.75, style="solid",
        )

        # ── 3. Aristas de caminos alternativos (celeste, punteado) ─────────
        if aristas_alt:
            nx.draw_networkx_edges(
                G, pos, ax=self.ax,
                edgelist=list(aristas_alt),
                edge_color=self.COLOR_EDGE_TODOS,
                width=2.2, alpha=0.5, style="dashed",
            )

        #4. Aristas del camino óptimo (ámbar, grueso) ───────────────────
        if aristas_hl:
            nx.draw_networkx_edges(
                G, pos, ax=self.ax,
                edgelist=list(aristas_hl),
                edge_color=self.COLOR_EDGE_HL,
                width=5.5, alpha=1.0,
            )
            # Segundo trazo más delgado para efecto "glow"
            nx.draw_networkx_edges(
                G, pos, ax=self.ax,
                edgelist=list(aristas_hl),
                edge_color="#FBBF24",
                width=2.0, alpha=0.4,
            )

        #5. Nodos
        colores, tamanios, linewidths, edgecolors = [], [], [], []

        for nodo in G.nodes():
            ed = self.mapa.obtener_edificio(nodo)
            en_camino     = camino_resaltado     and nodo in camino_resaltado
            seleccionado  = nodo_seleccionado    and nodo == nodo_seleccionado

            if seleccionado:
                colores.append("#FFFFFF")
                tamanios.append(520)
                linewidths.append(3.5)
                edgecolors.append(self.COLOR_EDGE_HL)
            elif en_camino:
                colores.append(self.COLOR_EDGE_HL)
                tamanios.append(520)
                linewidths.append(2.5)
                edgecolors.append("#FEF9C3")
            else:
                colores.append(ed.color)
                tamanios.append(520)
                linewidths.append(1.5)
                edgecolors.append("#1A202C")

        nx.draw_networkx_nodes(
            G, pos, ax=self.ax,
            node_color=colores,
            node_size=tamanios,
            linewidths=linewidths,
            edgecolors=edgecolors,
        )

        #6. Etiquetas de nodos 
        etiquetas = {
            n: (
                n.replace("Bloque Rectangular Norte", "B.Rect.N")
                 .replace("Bloque L Norte", "B.L Norte")
                 .replace("Cruz Superior", "Cruz Sup.")
                 .replace("Cruz Inferior", "Cruz Inf.")
                 .replace("Edificio ", "Ed.")
                 .replace("Punto Perro", "Pto.Perro")
            )
            for n in G.nodes()
        }

        # Color diferenciado para nodos en camino
        for nodo, etiq in etiquetas.items():
            nx_p, ny_p = pos[nodo]
            en_camino  = camino_resaltado and nodo in camino_resaltado
            color_txt  = self.COLOR_LABEL_HL if en_camino else self.COLOR_LABEL
            fw         = "bold" if en_camino else "normal"

            self.ax.text(
                nx_p, ny_p - 1.2, etiq,
                ha="center", va="top",
                fontsize=7, fontfamily="monospace",
                color=color_txt, fontweight=fw,
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    fc="#0D1117", ec="none", alpha=0.75,
                ),
            )

        #7. Pesos en aristas 
        pesos = nx.get_edge_attributes(G, "weight")
        nx.draw_networkx_edge_labels(
            G, pos, ax=self.ax,
            edge_labels={k: f"{v:.1f}" for k, v in pesos.items()},
            font_color="#475569",
            font_size=6,
            bbox=dict(boxstyle="round,pad=0.15",
                      fc=self.FONDO, ec="none", alpha=0.8),
        )

        #8. Título y leyenda        
        self.ax.set_title(
            "CAMPUS UNIVERSIDAD DE LA SABANA  —  Mapa de Conectividad",
            color="#64748B", fontsize=10, fontfamily="monospace",
            pad=14, fontweight="bold",
        )
        self._dibujar_leyenda(bool(camino_resaltado), bool(caminos_alternativos))
        self.fig.tight_layout(pad=1.8)

    def _dibujar_leyenda(self, hay_camino: bool, hay_alt: bool) -> None:
        parches = [
            mpatches.Patch(color="#E8873A", label="Edificios A / Centrales"),
            mpatches.Patch(color="#5B8DD9", label="Edificios B / C"),
            mpatches.Patch(color="#E07B54", label="Cruces"),
            mpatches.Patch(color="#6BBF72", label="Bloques Norte"),
            mpatches.Patch(color="#9B7ED9", label="Edificio Sur"),
            mpatches.Patch(color="#F4A261", label="Punto Perro"),
        ]
        if hay_camino:
            parches.append(
                mpatches.Patch(color=self.COLOR_EDGE_HL, label="▶ Camino óptimo")
            )
        if hay_alt:
            parches.append(
                mpatches.Patch(color=self.COLOR_EDGE_TODOS, label="◌ Alternativas")
            )

        legend = self.ax.legend(
            handles=parches, loc="lower right",
            facecolor="#161B22", edgecolor="#2D3748",
            labelcolor="#CBD5E1", fontsize=7,
            framealpha=0.92, title="Leyenda",
            title_fontsize=8,
        )
        legend.get_title().set_color("#94A3B8")

#  CAPA 4 — APLICACIÓN (Controlador Tkinter)
class AplicacionCampus:
    """
    Controlador central de la aplicación: integra Modelo, Vista y Renderizador.

    Responsabilidades:
      • Construir y disponer todos los widgets de Tkinter.
      • Gestionar el estado de selección (nodo, camino actual).
      • Delegar la lógica de negocio a MapaCampus.
      • Delegar el dibujado a RenderizadorGrafo.
    """

    #Paleta UI 
    BG_ROOT   = "#070B0F"
    BG_TOPBAR = "#0A0E14"
    BG_PANEL  = "#0F1923"
    BG_CARD   = "#141E2A"
    BG_INPUT  = "#1A2535"
    BG_BTN    = "#E8873A"
    BG_BTN_H  = "#D4782B"

    NARANJA   = "#E8873A"
    CELESTE   = "#38BDF8"
    VERDE     = "#22C55E"
    ROJO      = "#EF4444"
    GRIS_1    = "#F1F5F9"
    GRIS_2    = "#94A3B8"
    GRIS_3    = "#475569"
    BORDE     = "#1E3048"

    FONT_MONO = "Courier New"
    FONT_SAN  = "Arial"

    def __init__(self) -> None:
        self.mapa           = MapaCampus()
        self.renderizador   = RenderizadorGrafo(self.mapa)
        self.camino_actual: Optional[list[str]] = None
        self.nodo_sel:      Optional[str]       = None
        self.mostrar_alt:   bool                = False

        self._construir_ventana()
        self._construir_ui()
        self._redibujar()

    #Ventana principal 
    def _construir_ventana(self) -> None:
        self.root = tk.Tk()
        self.root.title("Campus Graph Viewer  ·  Universidad de La Sabana  ·  POO")
        self.root.geometry("1380x860")
        self.root.configure(bg=self.BG_ROOT)
        self.root.resizable(True, True)
        self.root.minsize(1100, 680)

    #Construcción UI 
    def _construir_ui(self) -> None:
        self._topbar()
        contenedor = tk.Frame(self.root, bg=self.BG_ROOT)
        contenedor.pack(fill="both", expand=True)
        self._sidebar(contenedor)
        self._zona_grafo(contenedor)

    #Top bar 

    def _topbar(self) -> None:
        bar = tk.Frame(self.root, bg=self.BG_TOPBAR, height=56)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        # Logo / título
        tk.Label(
            bar, text="  ◈  CAMPUS GRAPH VIEWER",
            bg=self.BG_TOPBAR, fg=self.NARANJA,
            font=(self.FONT_MONO, 15, "bold"),
        ).pack(side="left", padx=16, pady=10)

        tk.Label(
            bar, text="Universidad de La Sabana  ·  Proyecto de Ingeniería  ·  POO + Grafos",
            bg=self.BG_TOPBAR, fg=self.GRIS_2,
            font=(self.FONT_MONO, 9),
        ).pack(side="left", padx=6)

        # Badge de stats del grafo
        info = self.mapa.info_grafo()
        badge_txt = (
            f"  {info['nodos']} vértices  ·  {info['aristas']} aristas  "
            f"·  densidad {info['densidad']}  ·  "
            f"{'conexo ✓' if info['conexo'] else 'no conexo ✗'}  "
        )
        tk.Label(
            bar, text=badge_txt,
            bg="#0A1220", fg=self.GRIS_2,
            font=(self.FONT_MONO, 8),
            padx=10,
        ).pack(side="right", padx=14, pady=10)

    #Sidebar izquierdo

    def _sidebar(self, padre) -> None:
        # Contenedor externo fijo (no hace scroll)
        outer = tk.Frame(padre, bg=self.BG_PANEL, width=295)
        outer.pack(side="left", fill="y")
        outer.pack_propagate(False)

        # Línea decorativa naranja derecha
        tk.Frame(outer, bg=self.NARANJA, width=2).place(
            relx=1.0, rely=0, relheight=1.0, x=-2
        )

        # Canvas que hace de viewport scrollable
        self._canvas_sidebar = tk.Canvas(
            outer, bg=self.BG_PANEL,
            highlightthickness=0, bd=0,
        )
        scrollbar = tk.Scrollbar(
            outer, orient="vertical",
            command=self._canvas_sidebar.yview,
            bg=self.BG_PANEL,
            troughcolor=self.BG_PANEL,
            activebackground=self.NARANJA,
        )
        self._canvas_sidebar.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self._canvas_sidebar.pack(side="left", fill="both", expand=True)

        # Frame interior que contiene todos los bloques
        self.panel = tk.Frame(self._canvas_sidebar, bg=self.BG_PANEL)
        self._canvas_win = self._canvas_sidebar.create_window(
            (0, 0), window=self.panel, anchor="nw"
        )

        # Actualizar región de scroll cuando cambia el tamaño del contenido
        def _on_frame_configure(e):
            self._canvas_sidebar.configure(
                scrollregion=self._canvas_sidebar.bbox("all")
            )
        self.panel.bind("<Configure>", _on_frame_configure)

        # Ajustar ancho del frame interior al canvas
        def _on_canvas_resize(e):
            self._canvas_sidebar.itemconfig(self._canvas_win, width=e.width)
        self._canvas_sidebar.bind("<Configure>", _on_canvas_resize)

        # Scroll con rueda del ratón (Windows/Mac y Linux)
        def _on_mousewheel(e):
            self._canvas_sidebar.yview_scroll(int(-1 * (e.delta / 120)), "units")
        self._canvas_sidebar.bind_all("<MouseWheel>", _on_mousewheel)
        self._canvas_sidebar.bind_all("<Button-4>", lambda e: self._canvas_sidebar.yview_scroll(-1, "units"))
        self._canvas_sidebar.bind_all("<Button-5>", lambda e: self._canvas_sidebar.yview_scroll(1, "units"))

        self._bloque_info()
        self._bloque_camino()
        self._bloque_detalle()
        self._bloque_directorio()

    def _sep(self, padre, texto: str) -> None:
        """Encabezado de sección con línea separadora."""
        f = tk.Frame(padre, bg=self.BG_PANEL)
        f.pack(fill="x", padx=12, pady=(14, 3))
        tk.Label(
            f, text=texto, bg=self.BG_PANEL, fg=self.NARANJA,
            font=(self.FONT_MONO, 11, "bold"),
        ).pack(side="left")
        tk.Frame(f, bg=self.BORDE, height=1).pack(
            side="left", fill="x", expand=True, padx=(6, 0), pady=5
        )

    def _bloque_info(self) -> None:
        self._sep(self.panel, "◆ INFORMACIÓN DEL GRAFO")
        info  = self.mapa.info_grafo()
        card  = tk.Frame(self.panel, bg=self.BG_CARD)
        card.pack(fill="x", padx=12, pady=3)

        filas = [
            ("Vértices",        str(info["nodos"])),
            ("Aristas",         str(info["aristas"])),
            ("Grafo conexo",    "Sí ✓" if info["conexo"] else "No ✗"),
            ("Diámetro",        str(info["diametro"])),
            ("Densidad",        str(info["densidad"])),
            ("Grado promedio",  str(info["grado_promedio"])),
        ]
        for etiq, val in filas:
            f = tk.Frame(card, bg=self.BG_CARD)
            f.pack(fill="x", padx=10, pady=1)
            tk.Label(f, text=etiq, bg=self.BG_CARD,
                     fg=self.GRIS_2, font=(self.FONT_MONO, 11),
                     anchor="w").pack(side="left")
            tk.Label(f, text=val, bg=self.BG_CARD,
                     fg=self.GRIS_1, font=(self.FONT_MONO, 11, "bold"),
                     anchor="e").pack(side="right")

    def _bloque_camino(self) -> None:
        self._sep(self.panel, "◆ CAMINO MÁS CORTO (Dijkstra)")
        card = tk.Frame(self.panel, bg=self.BG_CARD)
        card.pack(fill="x", padx=12, pady=3)

        nodos = self.mapa.lista_nombres

        # Combobox Origen
        tk.Label(card, text="Origen:", bg=self.BG_CARD,
                 fg=self.GRIS_2, font=(self.FONT_MONO, 11)).pack(
            fill="x", padx=10, pady=(8, 1))
        self.var_origen = tk.StringVar(value=nodos[0])
        self._combobox(card, self.var_origen, nodos)

        # Combobox Destino
        tk.Label(card, text="Destino:", bg=self.BG_CARD,
                 fg=self.GRIS_2, font=(self.FONT_MONO, 11)).pack(
            fill="x", padx=10, pady=(6, 1))
        self.var_destino = tk.StringVar(value=nodos[-1])
        self._combobox(card, self.var_destino, nodos)

        # Opciones
        f_opts = tk.Frame(card, bg=self.BG_CARD)
        f_opts.pack(fill="x", padx=10, pady=4)
        self.var_mostrar_alt = tk.BooleanVar(value=False)
        tk.Checkbutton(
            f_opts, text="Mostrar rutas alternativas",
            variable=self.var_mostrar_alt,
            bg=self.BG_CARD, fg=self.GRIS_2,
            selectcolor=self.BG_INPUT, activebackground=self.BG_CARD,
            font=(self.FONT_MONO, 11),
        ).pack(side="left")

        # Botón calcular
        tk.Button(
            card, text="⚡  CALCULAR RUTA",
            bg=self.NARANJA, fg="#040810",
            font=(self.FONT_MONO, 12, "bold"),
            relief="flat", cursor="hand2",
            padx=10, pady=8,
            command=self._calcular_camino,
            activebackground=self.BG_BTN_H,
            activeforeground="#040810",
        ).pack(fill="x", padx=10, pady=(2, 4))

        # Botón limpiar
        tk.Button(
            card, text="✕  LIMPIAR",
            bg=self.BG_INPUT, fg=self.GRIS_2,
            font=(self.FONT_MONO, 11),
            relief="flat", cursor="hand2",
            padx=10, pady=5,
            command=self._limpiar,
        ).pack(fill="x", padx=10, pady=(0, 4))

        # Resultado
        self.lbl_resultado = tk.Label(
            card, text="",
            bg=self.BG_CARD, fg=self.VERDE,
            font=(self.FONT_MONO, 11), wraplength=255,
            justify="left",
        )
        self.lbl_resultado.pack(fill="x", padx=10, pady=(0, 8))

    def _combobox(self, padre, var: tk.StringVar, valores: list[str]) -> ttk.Combobox:
        estilo = ttk.Style()
        estilo.theme_use("clam")
        estilo.configure("Campus.TCombobox",
            fieldbackground=self.BG_INPUT,
            background=self.BG_INPUT,
            foreground=self.GRIS_1,
            selectbackground=self.NARANJA,
            selectforeground="#040810",
            bordercolor=self.BORDE,
            arrowcolor=self.GRIS_2,
        )
        cb = ttk.Combobox(
            padre, textvariable=var,
            values=valores, state="readonly",
            font=(self.FONT_MONO, 11),
            style="Campus.TCombobox",
        )
        cb.pack(fill="x", padx=10, pady=1)
        return cb

    def _bloque_detalle(self) -> None:
        self._sep(self.panel, "◆ DETALLE DE EDIFICIO")
        self.card_detalle = tk.Frame(self.panel, bg=self.BG_CARD)
        self.card_detalle.pack(fill="x", padx=12, pady=3)

        self.lbl_nombre = tk.Label(
            self.card_detalle, text="Selecciona un edificio",
            bg=self.BG_CARD, fg=self.GRIS_2,
            font=(self.FONT_MONO, 12, "bold"),
            wraplength=255, justify="left",
        )
        self.lbl_nombre.pack(fill="x", padx=10, pady=(8, 2))

        self.lbl_desc = tk.Label(
            self.card_detalle, text="",
            bg=self.BG_CARD, fg=self.GRIS_3,
            font=(self.FONT_MONO, 11),
            wraplength=255, justify="left",
        )
        self.lbl_desc.pack(fill="x", padx=10, pady=(0, 3))

        self.lbl_grado = tk.Label(
            self.card_detalle, text="",
            bg=self.BG_CARD, fg=self.CELESTE,
            font=(self.FONT_MONO, 11),
            wraplength=255, justify="left",
        )
        self.lbl_grado.pack(fill="x", padx=10, pady=(0, 8))

    def _bloque_directorio(self) -> None:
        self._sep(self.panel, "◆ DIRECTORIO DE EDIFICIOS")
        cont = tk.Frame(self.panel, bg=self.BG_PANEL)
        cont.pack(fill="both", expand=True, padx=12, pady=(3, 12))

        sb = tk.Scrollbar(cont, bg=self.BG_PANEL,
                          troughcolor=self.BG_PANEL,
                          activebackground=self.NARANJA)
        sb.pack(side="right", fill="y")

        self.listbox = tk.Listbox(
            cont,
            bg=self.BG_INPUT, fg=self.GRIS_1,
            font=(self.FONT_MONO, 11),
            selectbackground=self.NARANJA,
            selectforeground="#040810",
            relief="flat", borderwidth=0,
            highlightthickness=0,
            activestyle="none", cursor="hand2",
            yscrollcommand=sb.set,
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self.listbox.yview)

        for nodo in self.mapa.lista_nombres:
            ed = self.mapa.obtener_edificio(nodo)
            self.listbox.insert("end", f"  {ed.icono}  {nodo}")

        self.listbox.bind("<<ListboxSelect>>", self._on_listbox_sel)

    # ── Zona del grafo ─────────────────────────────────────────────────────

    def _zona_grafo(self, padre) -> None:
        zona = tk.Frame(padre, bg=self.BG_ROOT)
        zona.pack(side="right", fill="both", expand=True)

        # Mini-toolbar
        toolbar = tk.Frame(zona, bg="#0A0E14", height=36)
        toolbar.pack(fill="x")
        toolbar.pack_propagate(False)

        for txt, cmd in [
            ("⟳  Reiniciar", self._limpiar),
            ("📊  Estadísticas", self._mostrar_estadisticas),
            ("🔍  Centralidad", self._mostrar_centralidad),
        ]:
            tk.Button(
                toolbar, text=txt,
                bg="#0A0E14", fg=self.GRIS_2,
                font=(self.FONT_MONO, 9),
                relief="flat", cursor="hand2",
                padx=10, pady=5,
                command=cmd,
                activebackground=self.BG_CARD,
                activeforeground=self.GRIS_1,
            ).pack(side="left", padx=2, pady=3)

        self.lbl_camino_top = tk.Label(
            toolbar, text="",
            bg="#0A0E14", fg=self.NARANJA,
            font=(self.FONT_MONO, 9, "bold"),
        )
        self.lbl_camino_top.pack(side="right", padx=14)

        # Canvas Matplotlib
        fig = self.renderizador.crear_figura()
        self.canvas = FigureCanvasTkAgg(fig, master=zona)
        wg = self.canvas.get_tk_widget()
        wg.configure(bg=self.BG_ROOT, highlightthickness=0)
        wg.pack(fill="both", expand=True, padx=4, pady=4)

        self.canvas.mpl_connect("button_press_event", self._on_click_canvas)

    #Lógica de interacción 

    def _redibujar(
        self,
        camino: Optional[list[str]] = None,
        nodo:   Optional[str]       = None,
        alt:    Optional[list[list[str]]] = None,
    ) -> None:
        self.renderizador.dibujar(
            camino_resaltado=camino,
            nodo_seleccionado=nodo,
            caminos_alternativos=alt,
        )
        self.canvas.draw()

    def _calcular_camino(self) -> None:
        origen  = self.var_origen.get()
        destino = self.var_destino.get()

        if origen == destino:
            self.lbl_resultado.config(
                text="⚠  Origen y destino son el mismo nodo.", fg=self.ROJO)
            return

        camino = self.mapa.camino_mas_corto(origen, destino)
        if not camino:
            self.lbl_resultado.config(
                text="✗  Sin ruta entre esos edificios.", fg=self.ROJO)
            return

        self.camino_actual = camino
        peso = self.mapa.peso_camino(camino)

        ruta_str = " → ".join(
            n.replace("Edificio ", "")
             .replace("Bloque Rectangular Norte", "B.RN")
             .replace("Kioscos", "K")
             for n in camino
        )

        self.lbl_resultado.config(
            text=f"✓  {len(camino)-1} saltos  ·  dist. {peso:.2f}\n{ruta_str}",
            fg=self.VERDE,
        )
        self.lbl_camino_top.config(
            text=f"Ruta: {origen[:10]} → {destino[:10]}  ({len(camino)-1} saltos)"
        )

        alt = None
        if self.var_mostrar_alt.get():
            todos = self.mapa.todos_los_caminos(origen, destino)
            alt   = [c for c in todos if c != camino]

        self._redibujar(camino=camino, nodo=self.nodo_sel, alt=alt)

    def _limpiar(self) -> None:
        self.camino_actual = None
        self.nodo_sel      = None
        self.lbl_resultado.config(text="")
        self.lbl_camino_top.config(text="")
        self.listbox.selection_clear(0, "end")
        self._actualizar_detalle(None)
        self._redibujar()

    def _on_listbox_sel(self, _event) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        txt    = self.listbox.get(sel[0])
        partes = txt.strip().split("  ")
        nombre = partes[-1] if len(partes) >= 2 else txt.strip()
        self.nodo_sel = nombre
        self._actualizar_detalle(nombre)
        self._redibujar(camino=self.camino_actual, nodo=nombre)

    def _on_click_canvas(self, event) -> None:
        """Selecciona el nodo más cercano al punto clickeado en el canvas."""
        if event.inaxes != self.renderizador.ax:
            return
        cx, cy = event.xdata, event.ydata
        if cx is None or cy is None:
            return

        nodo_min, dist_min = None, float("inf")
        for nodo, (nx_, ny_) in self.mapa.posiciones.items():
            d = math.sqrt((cx - nx_) ** 2 + (cy - ny_) ** 2)
            if d < dist_min:
                dist_min, nodo_min = d, nodo

        if nodo_min and dist_min < 1.4:
            self.nodo_sel = nodo_min
            self._actualizar_detalle(nodo_min)
            self._redibujar(camino=self.camino_actual, nodo=nodo_min)

    def _actualizar_detalle(self, nombre: Optional[str]) -> None:
        if not nombre:
            self.lbl_nombre.config(text="Selecciona un edificio", fg=self.GRIS_2)
            self.lbl_desc.config(text="")
            self.lbl_grado.config(text="")
            return

        ed     = self.mapa.obtener_edificio(nombre)
        grado  = self.mapa.grafo.degree(nombre)
        vecinos = ", ".join(
            v.replace("Edificio ", "")
             .replace("Bloque Rectangular Norte", "B.RN")
             .replace("Kioscos", "K")
            for v in self.mapa.grafo.neighbors(nombre)
        )

        self.lbl_nombre.config(text=f"{ed.icono}  {nombre}", fg=ed.color)
        self.lbl_desc.config(text=ed.descripcion)
        self.lbl_grado.config(
            text=f"Grado: {grado}  ·  Categoría: {ed.categoria}\nVecinos: {vecinos}"
        )

    def _mostrar_estadisticas(self) -> None:
        info = self.mapa.info_grafo()
        centralidad = self.mapa.centralidad_intermediacion()
        top3 = sorted(centralidad.items(), key=lambda x: x[1], reverse=True)[:3]
        top_str = "\n".join(
            f"  {i+1}. {n.replace('Edificio ', '')} → {v:.4f}"
            for i, (n, v) in enumerate(top3)
        )
        msg = (
            "══════════════════════════════\n"
            "   ESTADÍSTICAS DEL GRAFO\n"
            "══════════════════════════════\n"
            f"  Vértices:           {info['nodos']}\n"
            f"  Aristas:            {info['aristas']}\n"
            f"  Grafo conexo:       {'Sí' if info['conexo'] else 'No'}\n"
            f"  Diámetro:           {info['diametro']}\n"
            f"  Densidad:           {info['densidad']}\n"
            f"  Grado promedio:     {info['grado_promedio']}\n"
            f"\n  TOP 3 – Centralidad de Intermediación (Betweenness):\n{top_str}\n"
        )
        messagebox.showinfo("Estadísticas del Campus", msg)

    def _mostrar_centralidad(self) -> None:
        centralidad = self.mapa.centralidad_intermediacion()
        ranking = sorted(centralidad.items(), key=lambda x: x[1], reverse=True)
        lines = "\n".join(
            f"  {i+1:2d}. {n:<28s}  {v:.4f}"
            for i, (n, v) in enumerate(ranking)
        )
        msg = (
            "══════════════════════════════════\n"
            "  CENTRALIDAD DE INTERMEDIACIÓN\n"
            "  (Betweenness Centrality)\n"
            "══════════════════════════════════\n"
            + lines
            + "\n\nUn valor alto indica que el edificio\n"
              "actúa como puente crítico en la red."
        )
        messagebox.showinfo("Centralidad de Nodos", msg)

    #Arranque 
    def ejecutar(self) -> None:
        """Inicia el loop principal de la aplicación."""
        self.root.mainloop()

if __name__ == "__main__":
    app = AplicacionCampus()
    app.ejecutar()