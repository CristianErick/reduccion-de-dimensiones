"""Configuración global y diccionario oficial INEI de variables (ENAHO-Puno 2024)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ENAHO100 = BASE_DIR / "966-Modulo01" / "966-Modulo01" / "Enaho01-2024-100.csv"
DATA_SUMARIA = BASE_DIR / "966-Modulo34" / "966-Modulo34" / "Sumaria-2024.csv"

FIGURES_DIR = BASE_DIR / "figuras"
OUTPUTS_DIR = BASE_DIR / "outputs"

MERGE_KEYS = ["AÑO", "MES", "CONGLOME", "VIVIENDA", "HOGAR"]
TARGET_COL = "gasto_pc"
RANDOM_STATE = 42
N_BINS = 5
TEST_SIZE = 0.20

# Variables excluidas explícitamente en Fase 1 para evitar fuga de datos (data leakage) y sesgos
EXCLUDED_LEAKAGE_VARS = [
    ("GASHOG2D", "Gasto total anual del hogar (numerador directo del objetivo gasto_pc)"),
    ("GASHOG1D", "Gasto monetario anual del hogar (componente directo de GASHOG2D)"),
    ("GRU11HD–GRU81HD", "Montos absolutos de gasto por grupo de consumo (reemplazados por proporciones PCT_*)"),
    ("G05HD, IG06HD, SG23–SG42", "Subcomponentes monetarios directos que suman hacia GASHOG2D"),
    ("INGHOG1D, INGHOG2D", "Agregados totales de ingreso anual del hogar (alta colinealidad contable)"),
    ("FACTOR07", "Factor de expansión muestral anual (variable de ponderación, no atributo del hogar)"),
    ("AÑO, MES, CONGLOME, VIVIENDA, HOGAR, UBIGEO, CODCCPP, NOMCCPP", "Identificadores administrativos y geográficos de cruce"),
]

# Diccionario oficial de las 62 variables predictoras verificadas contra Diccionario2024.pdf y Sumaria-2024.pdf (INEI)
# Formato: nombre -> (bloque, descripción oficial en español, tipo_discretizacion)
VARIABLE_DICT = {
    # Bloque 1: Demografía y Geografía (10)
    "MIEPERHO": ("Demografía", "Total de miembros del hogar (excluye trabajadores del hogar)", "disc"),
    "TOTMIEHO": ("Demografía", "Total de personas en el hogar (incluye trabajadores y pensionistas)", "disc"),
    "PERCEPHO": ("Demografía", "Total de perceptores de ingresos del hogar", "disc"),
    "RATIO_DEP": ("Demografía", "Razón de dependencia económica (1 - PERCEPHO/MIEPERHO)", "cont"),
    "DOMINIO": ("Geografía", "Dominio geográfico (Sierra Sur / Selva)", "disc"),
    "ESTRATO": ("Geografía", "Estrato geográfico por tamaño poblacional / área urbano-rural (1–8)", "disc"),
    "ESTRSOCIAL": ("Geografía", "Estrato socioeconómico del hogar", "disc"),
    "ALTITUD": ("Geografía", "Altitud del conglomerado (m s.n.m.)", "cont"),
    "LATITUD": ("Geografía", "Latitud geográfica del conglomerado", "cont"),
    "LONGITUD": ("Geografía", "Longitud geográfica del conglomerado", "cont"),

    # Bloque 2: Vivienda e Infraestructura Física (12)
    "P101": ("Vivienda", "Tipo de vivienda (casa independiente, choza/cabaña, quinta, etc.)", "disc"),
    "P102": ("Vivienda", "Material predominante en las paredes exteriores (ladrillo, adobe, piedra, etc.)", "disc"),
    "P103": ("Vivienda", "Material predominante en los pisos (cemento, tierra, loseta, madera, etc.)", "disc"),
    "P103A": ("Vivienda", "Material predominante en los techos (concreto, tejas, calamina, paja, etc.)", "disc"),
    "P104": ("Vivienda", "Número total de habitaciones de la vivienda (sin baño, cocina ni pasadizos)", "disc"),
    "P104A": ("Vivienda", "Habitaciones usadas exclusivamente para dormir", "disc"),
    "HACINAMIENTO": ("Vivienda", "Índice de hacinamiento (MIEPERHO / dormitorios P104A)", "cont"),
    "P104B1": ("Vivienda", "¿La vivienda cuenta con licencia de construcción? (1=Sí, 2=No, 3=NS)", "disc"),
    "P104B2": ("Vivienda", "¿Construida con asistencia técnica de ingeniero civil o arquitecto?", "disc"),
    "P105A": ("Vivienda", "Régimen de tenencia de la vivienda (propia, alquilada, cedida, etc.)", "disc"),
    "P106A": ("Vivienda", "¿La vivienda cuenta con título de propiedad? (1=Sí, 2=No, 3=Trámite)", "disc"),
    "P107B1": ("Vivienda", "Crédito o préstamo en últimos 12 meses para compra de vivienda", "disc"),

    # Bloque 3: Servicios Básicos y Saneamiento (14)
    "P110": ("Servicios", "Procedencia principal del agua del hogar (red pública, pozo, manantial, etc.)", "disc"),
    "P110A": ("Servicios", "Nivel de cloro residual del agua (seguro, inadecuado, sin cloro)", "disc"),
    "P110D": ("Servicios", "Quién extrajo la muestra de agua (1=Funcionario, 2=Informante)", "disc"),
    "P110E": ("Servicios", "Recipiente/fuente de extracción de muestra de agua (grifo, cilindro, balde)", "disc"),
    "P111A": ("Servicios", "Conexión del baño o servicio higiénico (red pública, letrina, pozo, campo)", "disc"),
    "P1121": ("Servicios", "Tipo de alumbrado del hogar: electricidad", "disc"),
    "P1124": ("Servicios", "Tipo de alumbrado del hogar: vela", "disc"),
    "P1126": ("Servicios", "Tipo de alumbrado del hogar: otro (solar, batería, etc.)", "disc"),
    "P1131": ("Servicios", "Combustible para cocinar: electricidad", "disc"),
    "P1132": ("Servicios", "Combustible para cocinar: gas (balón GLP)", "disc"),
    "P1133": ("Servicios", "Combustible para cocinar: gas natural (tuberías)", "disc"),
    "P1135": ("Servicios", "Combustible para cocinar: carbón", "disc"),
    "P1136": ("Servicios", "Combustible para cocinar: leña", "disc"),
    "P1137": ("Servicios", "Combustible para cocinar: otro (residuos agrícolas, etc.)", "disc"),

    # Bloque 4: Equipamiento, TIC y NBI (11)
    "P1141": ("Equipamiento/TIC", "El hogar dispone de teléfono fijo", "disc"),
    "P1142": ("Equipamiento/TIC", "El hogar dispone de teléfono celular", "disc"),
    "P1143": ("Equipamiento/TIC", "El hogar dispone de conexión a TV por cable o satelital", "disc"),
    "P1144": ("Equipamiento/TIC", "El hogar dispone de conexión a Internet (fijo o móvil)", "disc"),
    "P1145": ("Equipamiento/TIC", "El hogar no tiene ningún servicio TIC (fijo, celular, cable ni Internet)", "disc"),
    "P1171$01": ("Equipamiento/TIC", "Registró gasto mensual por consumo de agua (sí/no)", "disc"),
    "P1171$02": ("Equipamiento/TIC", "Registró gasto mensual por consumo de electricidad (sí/no)", "disc"),
    "P1171$12": ("Equipamiento/TIC", "Registró gasto mensual por consumo de celular (sí/no)", "disc"),
    "NBI1": ("NBI", "NBI 1: Vivienda con características físicas inadecuadas", "disc"),
    "NBI2": ("NBI", "NBI 2: Vivienda con hacinamiento", "disc"),
    "NBI3": ("NBI", "NBI 3: Hogar en vivienda sin servicios higiénicos", "disc"),

    # Bloque 5: Ingresos y Estructura del Gasto (15)
    "INGNETHD": ("Ingresos/Gasto", "Ingreso neto anual de actividad principal dependiente (S/)", "cont"),
    "INGINDHD": ("Ingresos/Gasto", "Ingreso neto anual de actividad principal independiente (S/)", "cont"),
    "INGAUTHD": ("Ingresos/Gasto", "Ingreso anual por autoconsumo de actividad independiente (S/)", "cont"),
    "INGTRAHD": ("Ingresos/Gasto", "Ingreso anual por transferencias corrientes monetarias del país (S/)", "cont"),
    "INGTPRHD": ("Ingresos/Gasto", "Ingreso anual por transferencias corrientes privadas (S/)", "cont"),
    "INGTPUHD": ("Ingresos/Gasto", "Ingreso anual por transferencias corrientes públicas totales (S/)", "cont"),
    "INGMO2HD": ("Ingresos/Gasto", "Ingreso monetario neto total anual del hogar (S/)", "cont"),
    "PCT_ALIM": ("Ingresos/Gasto", "Proporción del gasto total destinada a alimentos", "cont"),
    "PCT_VEST": ("Ingresos/Gasto", "Proporción del gasto total destinada a vestido y calzado", "cont"),
    "PCT_VIV": ("Ingresos/Gasto", "Proporción del gasto total destinada a vivienda y energía", "cont"),
    "PCT_MUEB": ("Ingresos/Gasto", "Proporción del gasto total destinada a muebles y enseres", "cont"),
    "PCT_SALUD": ("Ingresos/Gasto", "Proporción del gasto total destinada a salud", "cont"),
    "PCT_TRANSP": ("Ingresos/Gasto", "Proporción del gasto total destinada a transporte y comunicaciones", "cont"),
    "PCT_ESPARC": ("Ingresos/Gasto", "Proporción del gasto total destinada a esparcimiento y cultura", "cont"),
    "PCT_OTROS": ("Ingresos/Gasto", "Proporción del gasto total destinada a otros bienes y servicios", "cont"),
}
