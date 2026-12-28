"""Lee el RSS público de Letterboxd y guarda las últimas películas en peliculas.json.

Uso: python3 scripts/peliculas.py [archivo.xml]   (sin archivo, descarga el RSS)
"""
import datetime
import json
import pathlib
import sys
import urllib.request
import xml.etree.ElementTree as ET

USUARIO = "elnicxo"
CUANTAS = 4
DESTINO = pathlib.Path(__file__).resolve().parent.parent / "peliculas.json"
LB = "{https://letterboxd.com}"


def leer():
    if len(sys.argv) > 1:
        return pathlib.Path(sys.argv[1]).read_bytes()
    pet = urllib.request.Request(
        f"https://letterboxd.com/{USUARIO}/rss/",
        headers={"User-Agent": "portfolio-rss/1.0 (+https://github.com/nicxoxo/portfolio)"},
    )
    with urllib.request.urlopen(pet, timeout=30) as r:
        return r.read()


def linea(p):
    return "    " + json.dumps(p, ensure_ascii=False)


pelis = []
for item in ET.fromstring(leer()).iter("item"):
    fecha = item.findtext(LB + "watchedDate")
    if not fecha:  # listas y otras entradas que no son del diario
        continue
    nota, anio = item.findtext(LB + "memberRating"), item.findtext(LB + "filmYear")
    pelis.append({
        "titulo": item.findtext(LB + "filmTitle"),
        "anio": int(anio) if anio else None,
        "nota": float(nota) if nota else None,
        "fecha": fecha,
        "url": item.findtext("link"),
    })
pelis = sorted(pelis, key=lambda p: p["fecha"], reverse=True)[:CUANTAS]
if not pelis:
    sys.exit("El RSS no trae ninguna película: no se cambia nada.")

if DESTINO.exists() and json.loads(DESTINO.read_text("utf-8"))["peliculas"] == pelis:
    print("Sin cambios.")
else:
    hoy = datetime.date.today().isoformat()
    DESTINO.write_text(
        f'{{\n  "usuario": "{USUARIO}",\n  "actualizado": "{hoy}",\n  "peliculas": [\n'
        + ",\n".join(map(linea, pelis)) + "\n  ]\n}\n", "utf-8")
    print("Actualizado:", ", ".join(p["titulo"] for p in pelis))
