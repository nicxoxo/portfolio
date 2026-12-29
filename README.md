# Portfolio de Nicolás Merayo

Web personal con aspecto de interfaz de terminal (TUI), en catalán, castellano e inglés. HTML, CSS y JavaScript sin framework ni compilación.

## Verla en local

Los informes se cargan con `fetch`, así que hace falta un servidor:

```bash
python3 -m http.server 8000
```

Después, abre <http://localhost:8000>.

## Estructura

| Ruta | Contenido |
| --- | --- |
| `index.html` | Toda la web: estilos, textos, portada dibujada en canvas y lógica |
| `informes/*.md` | Informes de los proyectos, que se leen dentro de la web |
| `informes/img/` | Figuras de los informes |
| `img/bento.png` | Bento de la ficha de Nori Shop, recortado y pixelado a partir de un render propio |
| `.nojekyll` | Evita que GitHub Pages procese los `.md` |

La tipografía (IBM Plex Mono) se carga de Google Fonts. `marked` y `KaTeX` se cargan de cdnjs solo al abrir un informe.

## Añadir un proyecto

1. En `index.html`, añade un objeto a la lista `PROJ` con sus textos en `es`, `ca` y `en`.
2. Si tiene informe, guárdalo en `informes/` y añade `md:{ca:'nombre.md'}` al proyecto. Se puede poner un archivo por idioma; si falta uno, se muestra el catalán.

El nombre y el subtítulo de la portada están dibujados letra a letra (`ABC`). Si cambias el subtítulo, comprueba que todas sus letras estén en esa lista.

## Autoría de los informes

- **Vivienda en Barcelona:** Sergi Palau Travé y Nicolás Merayo Martos.
- **Alertas de fallo de discos:** Nicolás Merayo Martos y Sergi Palau Travé. Datos de Backblaze Drive Stats.
- **Red neuronal en paralelo:** Sergi Palau Travé y Nicolás Merayo Martos. Los dígitos de la animación son de [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) (UCI, CC BY 4.0).
- **Forma y color:** Sergi Palau Travé, Oriol Figueras Ollé, Nicolás Merayo Martos y Miguel Arlindo Correia Salgueiro.
