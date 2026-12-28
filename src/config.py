"""Configuración global y diccionario de variables del proyecto ENAHO-Puno 2024."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ENAHO100 = BASE_DIR / "966-Modulo01" / "966-Modulo01" / "Enaho01-2024-100.csv"
DATA_SUMARIA = BASE_DIR / "966-Modulo34" / "966-Modulo34" / "Sumaria-2024.csv"

FIGURES_DIR = BASE_DIR / "figures"
OUTPUTS_DIR = BASE_DIR / "outputs"

MERGE_KEYS = ["AÑO", "MES", "CONGLOME", "VIVIENDA", "HOGAR"]
TARGET_COL = "gasto_pc"
RANDOM_STATE = 42
N_BINS = 5
TEST_SIZE = 0.20

# Diccionario de variables predictoras (62 variables en 5 bloques temáticos)
# Formato: nombre -> (bloque, descripción, tipo_discretizacion)
# tipo_discretizacion: 'cont' (discretizar por cuantiles) o 'disc' (mantener categorías)
VARIABLE_DICT = {
    # Bloque 1: Demografía, Geografía y Composición del Hogar (10)
    "MIEPERHO": ("Demografía", "Número de miembros del hogar", "disc"),
    "TOTMIEHO": ("Demografía", "Total de miembros (incl. trabajadores)", "disc"),
    "PERCEPHO": ("Demografía", "Número de perceptores de ingresos", "disc"),
    "RATIO_DEP": ("Demografía", "Razón de dependencia (1 - PERCEPHO/MIEPERHO)", "cont"),
    "DOMINIO": ("Geografía", "Dominio geográfico (Sierra Sur / Selva)", "disc"),
    "ESTRATO": ("Geografía", "Estrato geográfico (tamaño poblacional)", "disc"),
    "ESTRSOCIAL": ("Geografía", "Estrato socioeconómico del hogar", "disc"),
    "ALTITUD": ("Geografía", "Altitud del conglomerado (m s.n.m.)", "cont"),
    "LATITUD": ("Geografía", "Latitud geográfica", "cont"),
    "LONGITUD": ("Geografía", "Longitud geográfica", "cont"),

    # Bloque 2: Vivienda e Infraestructura Física (12)
    "P101": ("Vivienda", "Tipo de vivienda", "disc"),
    "P102": ("Vivienda", "Material predominante en paredes exteriores", "disc"),
    "P103": ("Vivienda", "Material predominante en pisos", "disc"),
    "P103A": ("Vivienda", "Material predominante en techos", "disc"),
    "P104": ("Vivienda", "Número total de habitaciones", "disc"),
    "P104A": ("Vivienda", "Habitaciones exclusivas para dormir", "disc"),
    "HACINAMIENTO": ("Vivienda", "Índice de hacinamiento (miembros/dormitorios)", "cont"),
    "P104B1": ("Vivienda", "Dispone de espacio separado para cocinar", "disc"),
    "P104B2": ("Vivienda", "Cocina de uso exclusivo del hogar", "disc"),
    "P105A": ("Vivienda", "Régimen de tenencia de la vivienda", "disc"),
    "P106A": ("Vivienda", "Título de propiedad registrado", "disc"),
    "P107B1": ("Vivienda", "Crédito o préstamo para vivienda", "disc"),

    # Bloque 3: Servicios Básicos y Saneamiento (14)
    "P110": ("Servicios", "Fuente de abastecimiento de agua", "disc"),
    "P110A": ("Servicios", "Agua segura / tratamiento potable", "disc"),
    "P110D": ("Servicios", "Agua disponible todos los días", "disc"),
    "P110E": ("Servicios", "Horas diarias de servicio de agua", "disc"),
    "P111A": ("Servicios", "Tipo de servicio higiénico / desagüe", "disc"),
    "P1121": ("Servicios", "Alumbrado eléctrico por red pública", "disc"),
    "P1124": ("Servicios", "Alumbrado con vela", "disc"),
    "P1126": ("Servicios", "Alumbrado solar / generador / otro", "disc"),
    "P1131": ("Servicios", "Combustible cocina: electricidad", "disc"),
    "P1132": ("Servicios", "Combustible cocina: gas GLP", "disc"),
    "P1133": ("Servicios", "Combustible cocina: gas natural", "disc"),
    "P1135": ("Servicios", "Combustible cocina: carbón", "disc"),
    "P1136": ("Servicios", "Combustible cocina: leña", "disc"),
    "P1137": ("Servicios", "Combustible cocina: bosta o estiércol", "disc"),

    # Bloque 4: Equipamiento, TIC y NBI (11)
    "P1141": ("Equipamiento/TIC", "Dispone de teléfono fijo", "disc"),
    "P1142": ("Equipamiento/TIC", "Dispone de teléfono celular", "disc"),
    "P1143": ("Equipamiento/TIC", "Dispone de TV por cable", "disc"),
    "P1144": ("Equipamiento/TIC", "Dispone de conexión a Internet", "disc"),
    "P1145": ("Equipamiento/TIC", "Ningún servicio de comunicación", "disc"),
    "P1171$01": ("Equipamiento/TIC", "Pago por servicio de electricidad", "disc"),
    "P1171$02": ("Equipamiento/TIC", "Pago por servicio de agua potable", "disc"),
    "P1171$12": ("Equipamiento/TIC", "Pago por balón de gas GLP", "disc"),
    "NBI1": ("NBI", "NBI: Vivienda físicamente inadecuada", "disc"),
    "NBI2": ("NBI", "NBI: Vivienda con hacinamiento", "disc"),
    "NBI3": ("NBI", "NBI: Vivienda sin desagüe", "disc"),

    # Bloque 5: Ingresos y Estructura del Gasto (15)
    "INGNETHD": ("Ingresos/Gasto", "Ingreso neto dependiente monetario anual", "cont"),
    "INGINDHD": ("Ingresos/Gasto", "Ingreso neto independiente monetario anual", "cont"),
    "INGAUTHD": ("Ingresos/Gasto", "Ingreso por autoconsumo/autosuministro anual", "cont"),
    "INGTRAHD": ("Ingresos/Gasto", "Ingreso por transferencias corrientes anuales", "cont"),
    "INGTPRHD": ("Ingresos/Gasto", "Transferencias privadas recibidas", "cont"),
    "INGTPUHD": ("Ingresos/Gasto", "Transferencias públicas recibidas", "cont"),
    "INGMO2HD": ("Ingresos/Gasto", "Ingreso monetario neto total anual", "cont"),
    "PCT_ALIM": ("Ingresos/Gasto", "Proporción del gasto en alimentos", "cont"),
    "PCT_VEST": ("Ingresos/Gasto", "Proporción del gasto en vestido y calzado", "cont"),
    "PCT_VIV": ("Ingresos/Gasto", "Proporción del gasto en vivienda y energía", "cont"),
    "PCT_MUEB": ("Ingresos/Gasto", "Proporción del gasto en muebles y enseres", "cont"),
    "PCT_SALUD": ("Ingresos/Gasto", "Proporción del gasto en salud", "cont"),
    "PCT_TRANSP": ("Ingresos/Gasto", "Proporción del gasto en transporte y TIC", "cont"),
    "PCT_ESPARC": ("Ingresos/Gasto", "Proporción del gasto en esparcimiento/cultura", "cont"),
    "PCT_OTROS": ("Ingresos/Gasto", "Proporción del gasto en otros bienes/servicios", "cont"),
}
