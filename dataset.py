import numpy as np
import pandas as pd

np.random.seed(42)

def generar_arquetipo(n, nombre, params):
    data = {}
    for col, (media, std, vmin, vmax) in params.items():
        vals = np.random.normal(media, std, n)
        vals = np.clip(vals, vmin, vmax)
        if col in ['num_categorias_distintas', 'num_devoluciones_año', 'num_reviews_escritos', 'dias_desde_ultima_compra']:
            vals = np.round(vals).astype(int)
        data[col] = vals
    df = pd.DataFrame(data)
    df['_arquetipo_real'] = nombre  # Solo para documentación interna; NO usar en el modelo
    return df

# 4 arquetipos realistas con solapamiento parcial (ruido)
df_premium = generar_arquetipo(125, 'Cliente Premium', {
    'frecuencia_compras_mes': (8, 3, 0.5, 20),
    'ticket_promedio_usd': (310, 80, 5, 500),
    'dias_desde_ultima_compra': (12, 10, 1, 365),
    'num_categorias_distintas': (8, 2.5, 1, 15),
    'porcentaje_compras_con_descuento': (0.12, 0.1, 0.0, 1.0),
    'num_devoluciones_año': (1, 1, 0, 10),
    'horas_navegacion_semana': (10, 4, 0.5, 30),
    'num_reviews_escritos': (18, 9, 0, 50),
    'tasa_abandono_carrito': (0.15, 0.1, 0.0, 1.0),
})

df_ofertas = generar_arquetipo(130, 'Cazador de Ofertas', {
    'frecuencia_compras_mes': (3, 1.5, 0.5, 20),
    'ticket_promedio_usd': (45, 25, 5, 500),
    'dias_desde_ultima_compra': (45, 35, 1, 365),
    'num_categorias_distintas': (4, 2, 1, 15),
    'porcentaje_compras_con_descuento': (0.82, 0.12, 0.0, 1.0),
    'num_devoluciones_año': (2, 1.5, 0, 10),
    'horas_navegacion_semana': (14, 5, 0.5, 30),
    'num_reviews_escritos': (6, 4, 0, 50),
    'tasa_abandono_carrito': (0.55, 0.18, 0.0, 1.0),
})

df_indeciso = generar_arquetipo(125, 'Navegante Indeciso', {
    'frecuencia_compras_mes': (1.5, 1.0, 0.5, 20),
    'ticket_promedio_usd': (95, 45, 5, 500),
    'dias_desde_ultima_compra': (120, 60, 1, 365),
    'num_categorias_distintas': (3, 2, 1, 15),
    'porcentaje_compras_con_descuento': (0.45, 0.2, 0.0, 1.0),
    'num_devoluciones_año': (4, 2, 0, 10),
    'horas_navegacion_semana': (20, 5, 0.5, 30),
    'num_reviews_escritos': (2, 2, 0, 50),
    'tasa_abandono_carrito': (0.80, 0.12, 0.0, 1.0),
})

df_recurrente = generar_arquetipo(120, 'Comprador Recurrente', {
    'frecuencia_compras_mes': (12, 3.5, 0.5, 20),
    'ticket_promedio_usd': (120, 40, 5, 500),
    'dias_desde_ultima_compra': (8, 7, 1, 365),
    'num_categorias_distintas': (10, 2.5, 1, 15),
    'porcentaje_compras_con_descuento': (0.35, 0.18, 0.0, 1.0),
    'num_devoluciones_año': (2, 1.2, 0, 10),
    'horas_navegacion_semana': (16, 4.5, 0.5, 30),
    'num_reviews_escritos': (28, 10, 0, 50),
    'tasa_abandono_carrito': (0.25, 0.12, 0.0, 1.0),
})

# Añadir ~15 clientes anómalos extremos (útil para probar outliers y DBSCAN)
df_anomalos = generar_arquetipo(15, 'Anomalo', {
    'frecuencia_compras_mes': (19, 1, 0.5, 20),
    'ticket_promedio_usd': (480, 20, 5, 500),
    'dias_desde_ultima_compra': (340, 20, 1, 365),
    'num_categorias_distintas': (1, 0.5, 1, 15),
    'porcentaje_compras_con_descuento': (0.95, 0.05, 0.0, 1.0),
    'num_devoluciones_año': (9, 1, 0, 10),
    'horas_navegacion_semana': (29, 1, 0.5, 30),
    'num_reviews_escritos': (48, 2, 0, 50),
    'tasa_abandono_carrito': (0.95, 0.05, 0.0, 1.0),
})

df = pd.concat([df_premium, df_ofertas, df_indeciso, df_recurrente, df_anomalos], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.insert(0, 'cliente_id', [f'CLI_{i:04d}' for i in range(1, len(df) + 1)])

# Guardar dataset SIN la columna _arquetipo_real para el modelado
features = [c for c in df.columns if c not in ['cliente_id', '_arquetipo_real']]
df[['cliente_id'] + features].to_csv('clientes_ecommerce.csv', index=False)
