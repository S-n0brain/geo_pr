"""Интерактивная карта температур для урока математики (Streamlit + Folium).

Запуск:  streamlit run app.py

Архитектура: источник истины — список фигур в ``st.session_state``. Карта на
каждом перезапуске скрипта строится заново из этого списка, а клики по карте
обрабатываются в callback ``on_map_click`` ДО перезапуска, поэтому лишних
перерисовок нет. У каждого посетителя свой ``session_state``, то есть своя карта.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

import folium
import shapely
import streamlit as st
from branca.colormap import LinearColormap
from jinja2 import Template
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union
from streamlit_folium import st_folium

Point = tuple[float, float]  # (широта, долгота)

# --------------------------------------------------------------------------
# Настройки
# --------------------------------------------------------------------------
# Диапазон шкалы цвета фиксирован, чтобы одна и та же температура у всех
# учеников давала один и тот же цвет. Что выходит за диапазон, получает цвет
# ближайшего края шкалы.
T_MIN, T_MAX = -40.0, 40.0
INPUT_MIN, INPUT_MAX = -90.0, 60.0  # допустимые значения в поле ввода

# Расходящаяся палитра «синий -> жёлтый -> красный» (ColorBrewer RdYlBu).
# Она различима при дальтонизме и хорошо видна на светлой карте.
PALETTE = [
    "#313695", "#4575b4", "#74add1", "#abd9e9", "#ffffbf",
    "#fdae61", "#f46d43", "#d73027", "#a50026",
]
COLORMAP = LinearColormap(PALETTE, vmin=T_MIN, vmax=T_MAX)

MAP_CENTER: Point = (30.0, 10.0)
MAP_ZOOM = 2
MAP_HEIGHT = 640
MAP_KEY = "map"

# Подложка карты:
#   "countries" — границы стран из Natural Earth (общественное достояние).
#                 Подпись об авторстве не нужна, тайлы из интернета не
#                 загружаются, карта работает быстрее и без сети (кроме
#                 библиотеки Leaflet).
#   "osm"       — тайлы OpenStreetMap с улицами и городами. Лицензия ODbL
#                 требует показывать подпись «© OpenStreetMap», убрать её нельзя.
BASEMAP: Literal["countries", "osm"] = "countries"

# Файл лежит в папке static рядом с app.py и раздаётся Streamlit
# (нужна настройка enableStaticServing в .streamlit/config.toml).
# Браузер скачивает его один раз и кэширует, поэтому он не пересылается
# при каждом клике.
COUNTRIES_URL = "/app/static/countries.geojson"
WATER_COLOR = "#cfe3f1"
LAND_COLOR = "#f7f4ea"
BORDER_COLOR = "#8c8c8c"

MODE_MARKER = "Метка"
MODE_AREA = "Область"
MODE_MEASURE = "Среднее по зоне"

# Правила учёта областей в замере среднего.
RULE_TOUCH = "touch"  # область учитывается, если зона захватывает её хотя бы частично
RULE_INSIDE = "inside"  # область учитывается, только если она целиком внутри зоны
RULE_LABELS = {
    RULE_TOUCH: "Задетые хотя бы частично",
    RULE_INSIDE: "Только целиком внутри зоны",
}
EPS_SHARE = 1e-6  # доля площади, меньшую которой считаем нулём (касание границей)

OUTLINE = "#111111"  # цвет контуров и обводки: хорошо виден на любой подложке
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif"


class Shape(TypedDict):
    """Метка (одна точка), область (многоугольник) или замер среднего.

    Замер (``kind == "measure"``) хранит только контур и правило учёта
    областей; его температура не хранится (поле ``temp`` равно 0 и не
    используется), потому что среднее каждый раз считается заново.

    Используем TypedDict, а не dataclass: Streamlit выполняет скрипт заново
    при каждом действии и пересоздаёт классы, а простые словари от этого
    не страдают.
    """

    id: int
    kind: Literal["marker", "area", "measure"]
    points: list[Point]
    temp: float
    rule: NotRequired[str]  # только у замера: RULE_TOUCH или RULE_INSIDE


class Face(TypedDict):
    """Часть плоскости, на которой «покрытие» областями одинаково.

    ``members`` — id областей, накрывающих эту часть; ``temp`` — среднее
    арифметическое их температур.
    """

    geom: BaseGeometry  # в плоскости экрана (см. to_plane)
    members: tuple[int, ...]
    temp: float


class MeasureResult(TypedDict):
    """Итог замера: что вошло в среднее и что нет."""

    markers: list[tuple[int, float]]  # (id метки, температура)
    areas: list[tuple[int, float, float]]  # (id области, температура, доля площади в зоне)
    skipped: list[tuple[int, float, float]]  # задеты частично, но не учтены по правилу
    mean: float | None  # None, если в зоне нет данных


# --------------------------------------------------------------------------
# Цвет и текст
# --------------------------------------------------------------------------
def temp_color(temp: float) -> str:
    """Возвращает HEX-цвет для температуры.

    ``LinearColormap`` линейно интерполирует цвет между соседними узлами
    палитры; значение предварительно обрезается до [T_MIN, T_MAX].
    """
    clamped = max(T_MIN, min(T_MAX, temp))
    return COLORMAP.rgb_hex_str(clamped)


def text_color(background_hex: str) -> str:
    """Выбирает чёрный или белый текст с большим контрастом (формула WCAG)."""
    r, g, b = (int(background_hex[i:i + 2], 16) / 255 for i in (1, 3, 5))

    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
    contrast_with_black = (lum + 0.05) / 0.05
    contrast_with_white = 1.05 / (lum + 0.05)
    return "#000000" if contrast_with_black >= contrast_with_white else "#ffffff"


def format_temp(temp: float) -> str:
    """Форматирует температуру для подписи: «+25°», «−5.5°», «0°»."""
    value = round(temp, 1)
    if value == 0:
        return "0°"
    return f"{value:+g}°".replace("-", "−")


# --------------------------------------------------------------------------
# Геометрия
# --------------------------------------------------------------------------
def polygon_centroid(points: list[Point]) -> Point:
    """Центр масс многоугольника по формуле Гаусса (шагами по рёбрам).

    Считаем в градусах как на плоскости: для подписи этого достаточно.
    У сильно вогнутой области центр может оказаться вне её границ.
    """
    n = len(points)
    area2 = cx = cy = 0.0  # area2 = удвоенная площадь со знаком
    for i in range(n):
        y0, x0 = points[i]
        y1, x1 = points[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area2) < 1e-12:  # вырожденный случай: точки на одной прямой
        return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)
    return (cy / (3 * area2), cx / (3 * area2))


# --------------------------------------------------------------------------
# Геометрия зон: попадание меток и пересечение областей
# --------------------------------------------------------------------------
# Все расчёты ведутся в плоскости экрана карты (проекция Web Mercator), а не
# в «сырых» широте и долготе. Причина: Leaflet соединяет вершины контура
# прямыми линиями ЭКРАНА, а прямая на экране в градусах уже не прямая (середина
# отрезка между 10° и 70° с.ш. лежит не на 40°, а почти на 48°). Считая в той же
# плоскости, где рисуется контур, мы получаем: метка «внутри» ровно тогда, когда
# это видно на карте, а границы пересечений совпадают с нарисованными линиями.
MERCATOR_MAX_LAT = 85.0511


def to_plane(point: Point) -> tuple[float, float]:
    """(широта, долгота) -> (x, y) в плоскости карты; обе оси в градусах."""
    lat, lng = point
    lat = max(-MERCATOR_MAX_LAT, min(MERCATOR_MAX_LAT, lat))
    y = math.degrees(math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)))
    return (lng, y)


def from_plane(x: float, y: float) -> Point:
    """Обратное к ``to_plane`` преобразование: (x, y) -> (широта, долгота)."""
    lat = math.degrees(2 * math.atan(math.exp(math.radians(y))) - math.pi / 2)
    return (lat, x)


def zone_geometry(points: list[Point]) -> BaseGeometry:
    """Многоугольник по вершинам в плоскости карты; пустой, если вырожден.

    Пользователь может обвести контур с самопересечением («бантик»).
    ``make_valid`` разрезает такой контур на обычные части, поэтому дальше все
    операции работают с корректной геометрией.
    """
    if len(points) < 3:
        return shapely.Polygon()
    polygon = shapely.Polygon([to_plane(p) for p in points])
    geom = polygon if polygon.is_valid else shapely.make_valid(polygon)
    parts = [g for g in getattr(geom, "geoms", [geom])
             if g.geom_type in ("Polygon", "MultiPolygon")]
    return unary_union(parts) if parts else shapely.Polygon()


def inner_point(geom: BaseGeometry) -> Point:
    """Точка внутри фигуры для подписи: центр масс или, если он вне фигуры, любая внутренняя."""
    centre = geom.centroid
    spot = centre if geom.contains(centre) else geom.representative_point()
    return from_plane(spot.x, spot.y)


def overlap_faces(areas: list[Shape]) -> list[Face]:
    """Разбивает плоскость областей на части с одинаковым набором «накрывающих».

    Алгоритм: границы всех областей объединяются в одну сеть линий (в точках
    пересечения появляются узлы), ``polygonize`` собирает из неё замкнутые
    ячейки, а для каждой ячейки проверяется, какие области её накрывают
    (достаточно одной внутренней точки). Ячейка, накрытая k областями,
    получает среднее арифметическое их k температур.

    Возвращает ячейки, накрытые хотя бы одной областью. Если областей меньше
    двух, пересекаться нечему, и список пуст.
    """
    zones = {a["id"]: zone_geometry(a["points"]) for a in areas}
    zones = {i: g for i, g in zones.items() if not g.is_empty}
    if len(zones) < 2:
        return []
    temps = {a["id"]: a["temp"] for a in areas}
    network = unary_union([g.boundary for g in zones.values()])
    faces: list[Face] = []
    for cell in polygonize(network):
        probe = cell.representative_point()
        members = tuple(i for i, g in zones.items() if g.covers(probe))
        if members:
            mean = sum(temps[i] for i in members) / len(members)
            faces.append({"geom": cell, "members": members, "temp": mean})
    return faces


def area_label_point(area: Shape, faces: list[Face]) -> Point:
    """Где подписать область: в её самой большой части, не занятой пересечениями."""
    own = [f["geom"] for f in faces if f["members"] == (area["id"],)]
    if own:
        return inner_point(max(own, key=lambda g: g.area))
    return polygon_centroid(area["points"])


def measure_zone(zone: Shape, shapes: list[Shape]) -> MeasureResult:
    """Считает среднюю температуру внутри контура замера.

    Каждая метка внутри контура и каждая учтённая область дают ОДНО значение;
    среднее = сумма значений / количество значений. Метка учитывается, если
    лежит внутри контура или на его границе. Область учитывается по правилу
    замера (``rule``): целиком внутри либо хотя бы частично.
    """
    result: MeasureResult = {"markers": [], "areas": [], "skipped": [], "mean": None}
    region = zone_geometry(zone["points"])
    if region.is_empty:
        return result
    rule = zone.get("rule", RULE_TOUCH)
    values: list[float] = []
    for shape in shapes:
        if shape["kind"] == "marker":
            if region.covers(shapely.Point(to_plane(shape["points"][0]))):
                result["markers"].append((shape["id"], shape["temp"]))
                values.append(shape["temp"])
        elif shape["kind"] == "area":
            geom = zone_geometry(shape["points"])
            if geom.is_empty:
                continue
            share = region.intersection(geom).area / geom.area
            if share <= EPS_SHARE:
                continue
            item = (shape["id"], shape["temp"], min(share, 1.0))
            if share >= 1 - 1e-9 or rule == RULE_TOUCH:
                result["areas"].append(item)
                values.append(shape["temp"])
            else:
                result["skipped"].append(item)
    if values:
        result["mean"] = sum(values) / len(values)
    return result


def format_average(values: list[float], mean: float) -> str:
    """Показывает расчёт среднего: «(20 + 25 − 5) ÷ 3 = 13.3°»."""
    if len(values) > 8:  # длинную формулу не выписываем
        total = round(sum(values), 1)
        return f"сумма {total:g} ÷ {len(values)} = {round(mean, 1):g}°".replace("-", "−")
    parts: list[str] = []
    for i, value in enumerate(values):
        rounded = round(value, 1)
        if i == 0:
            parts.append(f"{rounded:g}")
        else:
            parts.append(("+ " if rounded >= 0 else "− ") + f"{abs(rounded):g}")
    text = f"({' '.join(parts)}) ÷ {len(values)} = {round(mean, 1):g}°"
    return text.replace("-", "−")


def join_ids(ids: tuple[int, ...] | list[int]) -> str:
    """«2», «2 и 3», «2, 3 и 5» — для подписей к пересечениям."""
    items = [str(i) for i in ids]
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" и {items[-1]}"


# --------------------------------------------------------------------------
# Состояние и действия (вызываются как callback до перезапуска скрипта)
# --------------------------------------------------------------------------
def init_state() -> None:
    """Создаёт пустое состояние при первом заходе ученика."""
    st.session_state.setdefault("shapes", [])  # list[Shape]
    st.session_state.setdefault("draft", [])  # вершины области в процессе
    st.session_state.setdefault("next_id", 1)
    # Начальные значения виджетов задаём здесь, а не через аргументы виджетов:
    # так ключи гарантированно существуют на любой версии Streamlit, ещё до
    # того, как виджеты нарисованы (их читают callback-функции и боковая панель).
    st.session_state.setdefault("mode", MODE_MARKER)
    st.session_state.setdefault("temp_input", 20.0)
    st.session_state.setdefault("average_overlaps", True)


def add_shape(kind: Literal["marker", "area", "measure"], points: list[Point],
              temp: float) -> None:
    """Добавляет метку, область или замер в состояние."""
    shape: Shape = {
        "id": st.session_state["next_id"],
        "kind": kind,
        "points": points,
        "temp": float(temp),
    }
    st.session_state["next_id"] += 1
    st.session_state["shapes"].append(shape)


def on_map_click() -> None:
    """Превращает клик по карте в метку или в очередную вершину области."""
    data = st.session_state.get(MAP_KEY) or {}
    click = data.get("last_clicked")
    if not click:
        return
    point: Point = (float(click["lat"]), float(click["lng"]))
    if st.session_state["mode"] == MODE_MARKER:
        add_shape("marker", [point], st.session_state["temp_input"])
    else:
        st.session_state["draft"].append(point)


def finish_area() -> None:
    """Завершает область: нужно минимум три вершины."""
    draft: list[Point] = st.session_state["draft"]
    if len(draft) >= 3:
        add_shape("area", list(draft), st.session_state["temp_input"])
        st.session_state["draft"] = []


def finish_measure() -> None:
    """Завершает контур замера среднего: нужно минимум три вершины.

    Вырожденный контур (все точки на одной линии) не принимается: у него нет
    внутренней части, и среднее считать не по чему.
    """
    draft: list[Point] = st.session_state["draft"]
    if len(draft) < 3:
        return
    if zone_geometry(draft).is_empty:
        st.session_state["notice"] = (
            "Контур получился «плоским»: все точки лежат на одной линии. "
            "Отметьте точки так, чтобы они охватывали участок карты."
        )
        return
    add_shape("measure", list(draft), 0.0)
    st.session_state["shapes"][-1]["rule"] = st.session_state.get(
        "measure_rule", RULE_TOUCH)
    st.session_state["draft"] = []


def undo_vertex() -> None:
    """Убирает последнюю вершину строящейся области."""
    if st.session_state["draft"]:
        st.session_state["draft"].pop()


def reset_draft() -> None:
    """Сбрасывает строящуюся область."""
    st.session_state["draft"] = []


def delete_shape(shape_id: int) -> None:
    """Удаляет метку или область по id."""
    st.session_state["shapes"] = [
        s for s in st.session_state["shapes"] if s["id"] != shape_id
    ]
    st.session_state.pop(f"temp_{shape_id}", None)


def update_temp(shape_id: int) -> None:
    """Меняет температуру существующей фигуры, цвет обновится сам."""
    new_value = st.session_state[f"temp_{shape_id}"]
    for shape in st.session_state["shapes"]:
        if shape["id"] == shape_id:
            shape["temp"] = float(new_value)


def clear_all() -> None:
    """Удаляет все метки и области."""
    for shape in st.session_state["shapes"]:
        st.session_state.pop(f"temp_{shape['id']}", None)
    st.session_state["shapes"] = []
    st.session_state["draft"] = []


# --------------------------------------------------------------------------
# Карта
# --------------------------------------------------------------------------
def pin_icon(temp: float) -> folium.DivIcon:
    """Метка-«булавка» с температурой.

    Размеры заданы в пикселях экрана, поэтому булавка выглядит одинаково при
    любом масштабе карты. Остриё внизу указывает на точное место.
    """
    bg = temp_color(temp)
    html = (
        '<div style="display:flex;flex-direction:column;align-items:center;">'
        f'<div style="background:{bg};color:{text_color(bg)};'
        f"border:2px solid {OUTLINE};border-radius:8px;padding:2px 8px;"
        f"font:700 16px/1.3 {FONT};white-space:nowrap;"
        'box-shadow:0 1px 4px rgba(0,0,0,.5);">'
        f"{format_temp(temp)}</div>"
        '<div style="width:0;height:0;border-left:7px solid transparent;'
        f'border-right:7px solid transparent;border-top:10px solid {OUTLINE};">'
        "</div></div>"
    )
    return folium.DivIcon(html=html, icon_size=(80, 40), icon_anchor=(40, 40))


def area_label_icon(temp: float) -> folium.DivIcon:
    """Плашка с температурой в центре области (размер тоже в пикселях)."""
    bg = temp_color(temp)
    html = (
        '<div style="display:flex;justify-content:center;">'
        f'<div style="background:{bg};color:{text_color(bg)};'
        f"border:2px solid {OUTLINE};border-radius:8px;padding:2px 8px;"
        f"font:700 16px/1.3 {FONT};white-space:nowrap;"
        'box-shadow:0 1px 4px rgba(0,0,0,.5);">'
        f"{format_temp(temp)}</div></div>"
    )
    return folium.DivIcon(html=html, icon_size=(80, 30), icon_anchor=(40, 15))


def overlap_label_icon(temp: float, bounds: tuple[float, float, float, float]
                       ) -> folium.DivIcon:
    """Плашка «ср. +5°» на пересечении областей; цвет — по среднему.

    ``bounds`` — рамка ячейки пересечения (юг, запад, север, восток) в градусах.
    Она записана в атрибуты плашки, чтобы скрипт ``HideCrowdedLabels`` мог
    спрятать плашку, когда сама ячейка на экране меньше неё.
    """
    south, west, north, east = bounds
    bg = temp_color(temp)
    html = (
        f'<div class="ov-label" data-s="{south}" data-w="{west}" '
        f'data-n="{north}" data-e="{east}" '
        'style="display:flex;justify-content:center;">'
        f'<div style="background:{bg};color:{text_color(bg)};'
        f"border:2px solid {OUTLINE};border-radius:8px;padding:2px 8px;"
        f"font:700 16px/1.3 {FONT};white-space:nowrap;"
        'box-shadow:0 1px 4px rgba(0,0,0,.5);">'
        f"ср. {format_temp(temp)}</div></div>"
    )
    return folium.DivIcon(html=html, icon_size=(120, 30), icon_anchor=(60, 15))


def measure_label_icon(mean: float | None, count: int) -> folium.DivIcon:
    """Белая плашка с пунктирной рамкой: результат замера среднего.

    Белый фон и пунктир отличают замер от цветных плашек температур:
    замер ничего не закрашивает, он только сообщает число.
    """
    if mean is None:
        body = "нет данных"
    else:
        body = (f"ср. {format_temp(mean)}"
                f'<div style="font:600 13px/1.2 {FONT};">значений: {count}</div>')
    html = (
        '<div style="display:flex;justify-content:center;">'
        f'<div style="background:#ffffff;color:#000000;text-align:center;'
        f"border:2px dashed {OUTLINE};border-radius:8px;padding:2px 10px;"
        f"font:700 16px/1.3 {FONT};white-space:nowrap;"
        f'box-shadow:0 1px 4px rgba(0,0,0,.5);">{body}</div></div>'
    )
    return folium.DivIcon(html=html, icon_size=(180, 54), icon_anchor=(90, 27))


class HideCrowdedLabels(folium.MacroElement):
    """Прячет плашки пересечений, которые не помещаются в свою ячейку.

    Размер плашки в пикселях постоянен, а ячейка при уменьшении масштаба
    сжимается, и плашки наползают друг на друга. Скрипт на каждом изменении
    масштаба и положения карты сравнивает размер ячейки на экране с размером
    плашки и скрывает те, что не влезают (значение всё равно видно в подсказке
    при наведении и в сводке под картой). Обработчик один на карту:
    при перерисовке слоя старый снимается, чтобы они не накапливались.
    """

    _template = Template(
        "{% macro script(this, kwargs) %}"
        "(function () {"
        " var map = {{ this._parent._parent.get_name() }};"
        " function declutter() {"
        "  map.getContainer().querySelectorAll('.ov-label').forEach(function (el) {"
        "   var a = map.latLngToContainerPoint([+el.dataset.s, +el.dataset.w]);"
        "   var b = map.latLngToContainerPoint([+el.dataset.n, +el.dataset.e]);"
        "   var fits = Math.abs(b.x - a.x) >= 110 && Math.abs(a.y - b.y) >= 36;"
        "   var host = el.closest('.leaflet-marker-icon') || el;"
        "   host.style.visibility = fits ? 'visible' : 'hidden';"
        "  });"
        " }"
        " if (window.__ovDeclutter) { map.off('zoomend moveend', window.__ovDeclutter); }"
        " window.__ovDeclutter = declutter;"
        " map.on('zoomend moveend', declutter);"
        " setTimeout(declutter, 0);"
        "})();"
        "{% endmacro %}"
    )


class HideLeafletPrefix(folium.MacroElement):
    """Убирает надпись «Leaflet» из нижнего правого угла карты.

    У Leaflet это префикс элемента атрибуции; лицензия библиотеки (BSD-2)
    не требует его показывать, а в документации предусмотрен вызов
    ``setPrefix(false)``.
    """

    _template = Template(
        "{% macro script(this, kwargs) %}"
        "{{ this._parent.get_name() }}.attributionControl.setPrefix(false);"
        "{% endmacro %}"
    )


def countries_layer() -> folium.GeoJson:
    """Слой со странами; данные подгружает браузер по ссылке COUNTRIES_URL.

    Folium при ``embed=False`` вставляет в код карты только ссылку, а не сам
    файл (1,6 МБ). Словарь-заглушка нужен лишь для создания объекта; поле
    ``name`` в нём требуется, чтобы Folium разрешил подсказку с этим полем.
    """
    static_ok = bool(st.get_option("server.enableStaticServing"))
    data = COUNTRIES_FILE_DATA() if not static_ok else {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"name": ""}, "geometry": None}
        ],
    }
    layer = folium.GeoJson(
        data,
        style_function=lambda _: {
            "fillColor": LAND_COLOR, "fillOpacity": 1.0,
            "color": BORDER_COLOR, "weight": 1,
        },
        tooltip=folium.GeoJsonTooltip(fields=["name"], aliases=[""], sticky=False),
    )
    if static_ok:  # ссылка вместо данных: браузер скачает и кэширует файл
        layer.embed = False
        layer.embed_link = COUNTRIES_URL
    return layer


@st.cache_resource(show_spinner=False)
def COUNTRIES_FILE_DATA() -> dict:
    """Читает границы стран с диска один раз на весь сервер.

    Нужен запасной путь, если раздача папки static не включена (например,
    ``config.toml`` лежит не в той папке): тогда данные встраиваются в карту.
    """
    path = Path(__file__).parent / "static" / "countries.geojson"
    return json.loads(path.read_text(encoding="utf-8"))


def build_base_map() -> folium.Map:
    """Неизменная основа карты.

    Важно, чтобы она была ОДИНАКОВОЙ при каждом запуске: тогда st_folium не
    перемонтирует карту и масштаб с положением не сбрасываются. Всё, что
    меняется (метки, области), передаётся отдельно через FeatureGroup.
    """
    options = dict(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM,
        min_zoom=2,
        max_bounds=True,  # нельзя уехать за край мира
        no_wrap=True,  # мир не повторяется по горизонтали
        double_click_zoom=False,  # двойной клик не должен ставить лишнюю точку
        control_scale=True,  # масштабная линейка
    )
    if BASEMAP == "osm":
        fmap = folium.Map(
            tiles="OpenStreetMap",
            attr='<a href="https://www.openstreetmap.org/copyright">'
                 "© OpenStreetMap</a>",
            **options,
        )
    else:
        fmap = folium.Map(tiles=None, max_zoom=9, **options)
        countries_layer().add_to(fmap)
        fmap.get_root().header.add_child(folium.Element(
            f"<style>.leaflet-container{{background:{WATER_COLOR};}}</style>"
        ))
    # Страны реагируют на наведение (подсказка с названием), но курсор над
    # ними не должен превращаться в «руку», как у кликабельных объектов.
    fmap.get_root().header.add_child(folium.Element(
        "<style>.leaflet-interactive{cursor:inherit !important;}</style>"
    ))
    fmap.add_child(HideLeafletPrefix())
    return fmap


def draw_areas_stacked(group: folium.FeatureGroup, areas: list[Shape]) -> None:
    """Области «как есть»: у каждой своя заливка и подпись (без усреднения)."""
    for shape in areas:
        temp = shape["temp"]
        folium.Polygon(
            locations=shape["points"],
            color=OUTLINE,  # контур постоянной толщины в пикселях
            weight=3,
            fill=True,
            fill_color=temp_color(temp),
            fill_opacity=0.55,  # подписи карты просвечивают сквозь заливку
            interactive=False,
        ).add_to(group)
        folium.Marker(
            location=polygon_centroid(shape["points"]),
            icon=area_label_icon(temp),
            interactive=False,
        ).add_to(group)


def draw_areas_averaged(group: folium.FeatureGroup, areas: list[Shape],
                        faces: list[Face]) -> None:
    """Области с усреднением на пересечениях.

    Заливается не область целиком, а каждая её «ячейка» по одному разу: ячейка
    вне пересечений берёт цвет своей области, ячейка пересечения берёт цвет
    средней температуры накрывающих её областей. Так заливки не накладываются
    друг на друга и цвет пересечения точно соответствует числу на плашке.
    Контуры областей рисуются поверх, они же прикрывают швы между ячейками
    (каждая граница ячейки лежит на контуре какой-нибудь области).
    """
    for face in faces:
        geom = face["geom"]
        hint = None
        if len(face["members"]) >= 2:  # подсказка при наведении на пересечение
            hint = (f"Области {join_ids(face['members'])}: "
                    f"среднее {format_temp(face['temp'])}")
        for part in getattr(geom, "geoms", [geom]):
            rings = [[from_plane(x, y) for x, y in part.exterior.coords]]
            rings += [[from_plane(x, y) for x, y in hole.coords]
                      for hole in part.interiors]
            folium.Polygon(
                locations=rings, stroke=False, fill=True,
                fill_color=temp_color(face["temp"]), fill_opacity=0.55,
                tooltip=hint,  # клики проходят сквозь ячейку к карте
            ).add_to(group)
    for area in areas:
        folium.Polygon(
            locations=area["points"], color=OUTLINE, weight=3, fill=False,
            interactive=False,
        ).add_to(group)
    for area in areas:
        folium.Marker(
            location=area_label_point(area, faces),
            icon=area_label_icon(area["temp"]), interactive=False,
        ).add_to(group)
    has_labels = False
    for face in faces:
        if len(face["members"]) >= 2 and face["geom"].area > 1e-6:
            min_x, min_y, max_x, max_y = face["geom"].bounds
            south, west = from_plane(min_x, min_y)
            north, east = from_plane(max_x, max_y)
            folium.Marker(
                location=inner_point(face["geom"]),
                icon=overlap_label_icon(face["temp"], (south, west, north, east)),
                interactive=False,
            ).add_to(group)
            has_labels = True
    if has_labels:
        HideCrowdedLabels().add_to(group)


def draw_measures(group: folium.FeatureGroup, shapes: list[Shape],
                  measures: dict[int, MeasureResult]) -> None:
    """Контуры замеров: белая «подложка» под чёрным пунктиром видна на любом фоне."""
    for shape in shapes:
        if shape["kind"] != "measure":
            continue
        folium.Polygon(  # лёгкая белая вуаль и широкая белая кайма
            locations=shape["points"], color="#ffffff", weight=7, fill=True,
            fill_color="#ffffff", fill_opacity=0.15, interactive=False,
        ).add_to(group)
        folium.Polygon(
            locations=shape["points"], color=OUTLINE, weight=3,
            dash_array="10 8", fill=False, interactive=False,
        ).add_to(group)
        result = measures[shape["id"]]
        region = zone_geometry(shape["points"])
        if not region.is_empty:
            count = len(result["markers"]) + len(result["areas"])
            folium.Marker(
                location=inner_point(region),
                icon=measure_label_icon(result["mean"], count),
                interactive=False,
                z_index_offset=1000,  # результат замера всегда поверх остальных плашек
            ).add_to(group)


def build_feature_group(
    shapes: list[Shape],
    draft: list[Point],
    faces: list[Face] | None = None,
    measures: dict[int, MeasureResult] | None = None,
) -> folium.FeatureGroup:
    """Собирает слой с метками, областями, замерами и строящимся контуром.

    ``interactive=False`` отключает реакцию объектов на мышь: клики проходят
    «сквозь» них к карте, и новую фигуру можно ставить поверх старой.

    ``faces`` — ячейки пересечений (см. ``overlap_faces``). Если среди них нет
    ни одной, накрытой двумя и более областями, области рисуются как раньше.
    """
    group = folium.FeatureGroup(name="shapes")

    areas = [s for s in shapes if s["kind"] == "area"]
    if faces and any(len(f["members"]) >= 2 for f in faces):
        draw_areas_averaged(group, areas, faces)
    else:
        draw_areas_stacked(group, areas)
    draw_measures(group, shapes, measures or {})

    for shape in shapes:
        if shape["kind"] == "marker":
            folium.Marker(
                location=shape["points"][0],
                icon=pin_icon(shape["temp"]),
                interactive=False,
            ).add_to(group)

    if len(draft) >= 3:
        folium.Polygon(
            locations=draft, color=OUTLINE, weight=3, dash_array="8 6",
            fill=True, fill_color="#ffffff", fill_opacity=0.25,
            interactive=False,
        ).add_to(group)
    elif len(draft) == 2:
        folium.PolyLine(
            locations=draft, color=OUTLINE, weight=3, dash_array="8 6",
            interactive=False,
        ).add_to(group)
    for vertex in draft:
        folium.CircleMarker(  # радиус в пикселях: размер не зависит от масштаба
            location=vertex, radius=7, color=OUTLINE, weight=3,
            fill=True, fill_color="#ffffff", fill_opacity=1.0,
            interactive=False,
        ).add_to(group)

    return group


def legend_html() -> str:
    """Шкала цвета с крупными подписями (обычный HTML, а не элемент карты)."""
    stops = ", ".join(
        f"{color} {i / (len(PALETTE) - 1) * 100:.0f}%"
        for i, color in enumerate(PALETTE)
    )
    return (
        '<div style="max-width:560px;">'
        '<div style="font-weight:700;font-size:16px;margin-bottom:4px;">'
        "Шкала температуры, °C</div>"
        f'<div style="height:22px;border:2px solid {OUTLINE};border-radius:6px;'
        f'background:linear-gradient(to right, {stops});"></div>'
        '<div style="display:flex;justify-content:space-between;'
        'font-weight:700;font-size:16px;margin-top:2px;">'
        f"<span>{format_temp(T_MIN)}</span><span>0°</span>"
        f"<span>{format_temp(T_MAX)}</span></div>"
        '<div style="font-size:14px;opacity:.8;">Всё холоднее '
        f"{format_temp(T_MIN)} и теплее {format_temp(T_MAX)} окрашивается "
        "в крайние цвета шкалы.</div></div>"
    )


def swatch_html(temp: float) -> str:
    """Цветной квадратик рядом с названием фигуры в списке."""
    return (
        '<span style="display:inline-block;width:18px;height:18px;'
        f"background:{temp_color(temp)};border:2px solid {OUTLINE};"
        'border-radius:4px;vertical-align:middle;margin-right:8px;"></span>'
    )


# --------------------------------------------------------------------------
# Интерфейс
# --------------------------------------------------------------------------
def render_sidebar() -> None:
    """Панель инструментов слева."""
    with st.sidebar:
        st.header("Инструменты")
        st.radio("Что ставим на карте", [MODE_MARKER, MODE_AREA, MODE_MEASURE],
                 key="mode", on_change=reset_draft)
        measuring = st.session_state["mode"] == MODE_MEASURE
        st.number_input(
            "Температура, °C", min_value=INPUT_MIN, max_value=INPUT_MAX,
            step=1.0, format="%.1f", key="temp_input", disabled=measuring,
        )
        st.caption(
            "В этом режиме температура не нужна: среднее считается по меткам "
            "и областям, которые уже есть на карте." if measuring
            else "После ввода числа нажмите Enter."
        )

        if st.session_state["mode"] == MODE_MARKER:
            st.write("Нажмите на карту, чтобы поставить метку с этой температурой.")
        elif st.session_state["mode"] == MODE_AREA:
            draft = st.session_state["draft"]
            st.write(
                "Кликайте по карте, отмечая углы области (нужно не менее трёх), "
                "затем нажмите «Завершить область»."
            )
            st.caption(f"Отмечено вершин: {len(draft)}")
            st.button("Завершить область", type="primary",
                      disabled=len(draft) < 3, on_click=finish_area)
            st.button("Убрать последнюю вершину", disabled=not draft,
                      on_click=undo_vertex)
            st.button("Сбросить контур", disabled=not draft, on_click=reset_draft)
        else:
            draft = st.session_state["draft"]
            st.write(
                "Обведите зону кликами по карте (нужно не менее трёх углов), "
                "затем нажмите «Посчитать среднее». Метки внутри контура "
                "учитываются всегда."
            )
            st.radio("Какие области учитывать", [RULE_TOUCH, RULE_INSIDE],
                     format_func=lambda rule: RULE_LABELS[rule], key="measure_rule",
                     help="Правило запоминается в замере при его создании.")
            st.caption(f"Отмечено вершин: {len(draft)}")
            st.button("Посчитать среднее", type="primary",
                      disabled=len(draft) < 3, on_click=finish_measure)
            st.button("Убрать последнюю вершину", disabled=not draft,
                      on_click=undo_vertex)
            st.button("Сбросить контур", disabled=not draft, on_click=reset_draft)

        st.divider()
        st.toggle(
            "Усреднять температуру на пересечениях областей",
            key="average_overlaps",
            help="Включено: там, где области накладываются, показывается среднее "
                 "их температур и цвет меняется. Выключено: области просто "
                 "накладываются друг на друга.",
        )
        with st.expander("Как это считается"):
            st.markdown(HELP_TEXT)

        st.divider()
        st.button("Удалить всё", on_click=clear_all,
                  disabled=not st.session_state["shapes"])


HELP_TEXT = """
**Метка и область.** Введите температуру и кликните по карте. Цвет показывает
температуру по шкале сверху.

**Среднее по зоне.** Обведите участок: приложение найдёт всё, что в него
попало, и посчитает среднее арифметическое:

> среднее = сумма температур ÷ количество значений

Каждая метка внутри контура даёт одно значение. Каждая учтённая область тоже
даёт одно значение (её температуру), независимо от размера. Какие области
учитывать, выбирается при создании замера. Замер «живой»: если изменить
температуру метки, поставить новую метку в зону или удалить её, число
пересчитается само. Сам замер ничего не закрашивает и не влияет на другие
значения, его можно удалить кнопкой «Удалить».

**Пересечения областей.** Где две и более областей накладываются, цвет
становится цветом **средней температуры только этих накладывающихся
областей**, а на плашке написано «ср.». Метки в этот расчёт не входят. Если
переключатель выключить, области будут просто лежать друг на друге.

**Про «внутри».** Попадание считается там, где контур виден на экране
(проекция карты). Контур можно обводить как угодно, даже с самопересечением.
"""


def measure_explanation(shape: Shape, result: MeasureResult) -> str:
    """Текст под замером: что вошло в среднее, что нет и как получилось число."""
    rule = RULE_LABELS[shape.get("rule", RULE_TOUCH)].lower()
    lines = [f"Правило для областей: {rule}."]
    markers = result["markers"]
    areas = result["areas"]
    if markers:
        lines.append("Метки: " + ", ".join(
            f"№{i} ({format_temp(t)})" for i, t in markers) + ".")
    if areas:
        lines.append("Области: " + ", ".join(
            f"№{i} ({format_temp(t)}, внутри {share:.0%} площади)"
            for i, t, share in areas) + ".")
    if result["skipped"]:
        lines.append("Не учтены по правилу (зона задевает их лишь частично): "
                     + ", ".join(f"область №{i} ({share:.0%} площади)"
                                 for i, _, share in result["skipped"])
                     + ". Чтобы учесть, создайте замер с правилом «задетые хотя бы частично».")
    if result["mean"] is None:
        lines.append("В зоне пока нет ни меток, ни областей. Поставьте метку "
                     "внутри контура: замер обновится сам.")
    else:
        values = [t for _, t in markers] + [t for _, t, _ in areas]
        lines.append("Расчёт: " + format_average(values, result["mean"]))
    return "  \n".join(lines)


def render_measure_row(shape: Shape, result: MeasureResult) -> None:
    """Строка списка для замера: результат, пояснение и удаление."""
    sid = shape["id"]
    count = len(result["markers"]) + len(result["areas"])
    c_name, c_res, c_del = st.columns([3, 3, 2], vertical_alignment="center")
    c_name.markdown(
        '<span style="display:inline-block;width:18px;height:18px;'
        f"background:#ffffff;border:2px dashed {OUTLINE};border-radius:4px;"
        f'vertical-align:middle;margin-right:8px;"></span>**Замер {sid}**',
        unsafe_allow_html=True,
    )
    if result["mean"] is None:
        c_res.markdown("**нет данных**")
    else:
        c_res.markdown(f"**среднее {format_temp(result['mean'])}**, значений: {count}")
    c_del.button("Удалить", key=f"del_{sid}", on_click=delete_shape, args=(sid,))
    st.caption(measure_explanation(shape, result))


def render_overlap_summary(faces: list[Face]) -> None:
    """Сводка под картой: какие области пересекаются и какое там среднее."""
    groups: dict[tuple[int, ...], float] = {}
    for face in faces:
        if len(face["members"]) >= 2:
            groups[face["members"]] = face["temp"]
    if not groups:
        return
    temps = {s["id"]: s["temp"] for s in st.session_state["shapes"]}
    st.subheader("Пересечения областей")
    st.caption("Там, где области накладываются, берётся среднее температур "
               "только накладывающихся областей.")
    for members in sorted(groups, key=lambda ids: (len(ids), ids)):
        mean = groups[members]
        calc = format_average([temps[i] for i in members], mean)
        st.markdown(
            f"{swatch_html(mean)}**Области {join_ids(members)}**, среднее: {calc}",
            unsafe_allow_html=True,
        )


def render_shape_list(measures: dict[int, MeasureResult]) -> None:
    """Список фигур под картой: правка температуры и удаление."""
    st.subheader("Метки, области и замеры")
    shapes: list[Shape] = st.session_state["shapes"]
    if not shapes:
        st.info("Пока ничего не добавлено. Выберите инструмент слева и "
                "кликните по карте.")
        return
    for shape in shapes:
        sid = shape["id"]
        if shape["kind"] == "measure":
            render_measure_row(shape, measures[sid])
            continue
        name = "Метка" if shape["kind"] == "marker" else "Область"
        c_name, c_temp, c_del = st.columns([3, 3, 2], vertical_alignment="center")
        c_name.markdown(f"{swatch_html(shape['temp'])}**{name} {sid}**",
                        unsafe_allow_html=True)
        c_temp.number_input(
            f"Температура: {name} {sid}", min_value=INPUT_MIN,
            max_value=INPUT_MAX, value=shape["temp"], step=1.0, format="%.1f",
            key=f"temp_{sid}", label_visibility="collapsed",
            on_change=update_temp, args=(sid,),
        )
        c_del.button("Удалить", key=f"del_{sid}", on_click=delete_shape,
                     args=(sid,))


def main() -> None:
    """Точка входа: собирает страницу."""
    st.set_page_config(page_title="Карта температур", layout="wide")
    init_state()
    render_sidebar()

    st.title("Карта температур")
    notice = st.session_state.pop("notice", None)  # сообщение от callback-функции
    if notice:
        st.warning(notice)
    st.markdown(legend_html(), unsafe_allow_html=True)

    shapes: list[Shape] = st.session_state["shapes"]
    areas = [s for s in shapes if s["kind"] == "area"]
    faces = overlap_faces(areas) if st.session_state["average_overlaps"] else []
    measures = {s["id"]: measure_zone(s, shapes)
                for s in shapes if s["kind"] == "measure"}
    group = build_feature_group(shapes, st.session_state["draft"], faces, measures)
    st_folium(
        build_base_map(),
        key=MAP_KEY,
        height=MAP_HEIGHT,
        use_container_width=True,
        feature_group_to_add=group,
        returned_objects=["last_clicked"],  # двигать карту можно без перезапусков
        on_change=on_map_click,
        wrap_longitude=True,
    )

    render_overlap_summary(faces)
    render_shape_list(measures)


main()
