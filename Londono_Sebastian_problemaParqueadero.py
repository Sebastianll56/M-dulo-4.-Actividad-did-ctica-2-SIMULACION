import numpy as np
import matplotlib.pyplot as plt
import random
import heapq


# CONSTANTES Y CONFIGURACIÓN DEL SISTEMA (PARÁMETROS DE ENTRADA)

TIPOS_USUARIO = ['Rápido', 'Normal', 'Lento', 'Muy lento']

# Tiempos medios de servicio (exponenciales) para cada tipo de usuario (en minutos)
MEDIAS_SERVICIO = {
    'Rápido': 1.0,
    'Normal': 3.0,
    'Lento': 4.0,
    'Muy lento': 6.0
}

# Tiempos medios de llegada independientes por cada tipo de usuario (en minutos)
MEDIAS_LLEGADA = {
    'Rápido': 3.0,
    'Normal': 3.0,
    'Lento': 5.0,
    'Muy lento': 7.0
}

NUM_CAJEROS = 3          # Cantidad de cajeros independientes (Salidas)
TIEMPO_SIMULACION = 4000  # Duración total de cada corrida/réplica en minutos
NUM_REPLICAS = 30         # Cantidad de corridas solicitadas para el estado estable

# =============================================================================
# FUNCIÓN PRINCIPAL DE SIMULACIÓN POR EVENTOS DISCRETOS (DES)
# =============================================================================
def ejecutar_simulacion_mm1(tiempo_max, num_cajeros):
    """
    Simula el sistema de parqueaderos con filas independientes (Modelos M/M/1 en paralelo).
    Utiliza una cola de prioridad (heap) para gestionar los eventos de forma eficiente.
    """
    lista_eventos = []
    
    # 1. PROGRAMAR LAS PRIMERAS LLEGADAS (Inicialización del sistema)
    for tipo in TIPOS_USUARIO:
        primer_tiempo = random.expovariate(1.0 / MEDIAS_LLEGADA[tipo])
        heapq.heappush(lista_eventos, (primer_tiempo, 'LLEGADA', tipo))
    
    # 2. VARIABLES DE ESTADO DEL SISTEMA
    tiempo_actual = 0.0
    colas_cajeros = [[] for _ in range(num_cajeros)]  # Filas de espera para cada cajero
    cajeros_ocupados = [False] * num_cajeros          # Estado de ocupación (True=Ocupado)
    
    # 3. CONTENEDORES PARA RECOPILAR ESTADÍSTICAS
    tiempos_atencion_por_cajero = {i: [] for i in range(num_cajeros)}
    conteo_usuarios_atendidos = {tipo: 0 for tipo in TIPOS_USUARIO}
    registro_historico_esperas = []  # Almacena tuplas: (tiempo_reloj, tiempo_espera)

    # 4. BUCLE PRINCIPAL DE LA SIMULACIÓN
    while lista_eventos and tiempo_actual < tiempo_max:
        tiempo_evento, tipo_evento, info = heapq.heappop(lista_eventos)
        tiempo_actual = tiempo_evento  
        
        if tiempo_actual >= tiempo_max:
            break
            
        # --- MANEJO DE EVENTO: LLEGADA DE UN USUARIO ---
        if tipo_evento == 'LLEGADA':
            tipo_usuario = info
            conteo_usuarios_atendidos[tipo_usuario] += 1
            
            # Decisión de fila: El usuario elige un cajero al azar
            cajero_asignado = random.randint(0, num_cajeros - 1)
            tiempo_servicio_cliente = random.expovariate(1.0 / MEDIAS_SERVICIO[tipo_usuario])
            
            cliente = {
                'tipo': tipo_usuario,
                'tiempo_llegada': tiempo_actual,
                'tiempo_servicio': tiempo_servicio_cliente
            }
            
            if not cajeros_ocupados[cajero_asignado]:
                cajeros_ocupados[cajero_asignado] = True
                tiempos_atencion_por_cajero[cajero_asignado].append(tiempo_servicio_cliente)
                registro_historico_esperas.append((tiempo_actual, 0.0))
                
                tiempo_salida = tiempo_actual + tiempo_servicio_cliente
                heapq.heappush(lista_eventos, (tiempo_salida, 'SALIDA', cajero_asignado))
            else:
                colas_cajeros[cajero_asignado].append(cliente)
                
            siguiente_llegada = tiempo_actual + random.expovariate(1.0 / MEDIAS_LLEGADA[tipo_usuario])
            heapq.heappush(lista_eventos, (siguiente_llegada, 'LLEGADA', tipo_usuario))
            
        # --- MANEJO DE EVENTO: SALIDA DE UN USUARIO ---
        elif tipo_evento == 'SALIDA':
            cajero_id = info
            
            if colas_cajeros[cajero_id]:
                proximo_cliente = colas_cajeros[cajero_id].pop(0)
                tiempo_espera = tiempo_actual - proximo_cliente['tiempo_llegada']
                registro_historico_esperas.append((tiempo_actual, tiempo_espera))
                
                t_serv = proximo_cliente['tiempo_servicio']
                tiempos_atencion_por_cajero[cajero_id].append(t_serv)
                
                tiempo_salida = tiempo_actual + t_serv
                heapq.heappush(lista_eventos, (tiempo_salida, 'SALIDA', cajero_id))
            else:
                cajeros_ocupados[cajero_id] = False

    return tiempos_atencion_por_cajero, conteo_usuarios_atendidos, registro_historico_esperas

# =============================================================================
# EJECUCIÓN MULTI-RÉPLICA 
# =============================================================================
print(">> Ejecutando simulaciones en paralelo para análisis estocástico...")

promedios_espera_por_replica = []
historico_cajeros_total = []
historico_conteos_total = []
registro_esperas_para_grafico_e = []

for i in range(NUM_REPLICAS):
    stats_cajeros, conteos_usuarios, reg_esperas = ejecutar_simulacion_mm1(TIEMPO_SIMULACION, NUM_CAJEROS)
    historico_cajeros_total.append(stats_cajeros)
    historico_conteos_total.append(conteos_usuarios)
    registro_esperas_para_grafico_e.append(reg_esperas)
    
    if reg_esperas:
        promedios_espera_por_replica.append(np.mean([e[1] for e in reg_esperas]))
    else:
        promedios_espera_por_replica.append(0.0)

# Cálculo de la media móvil acumulada para la primera gráfica
medias_acumuladas = np.cumsum(promedios_espera_por_replica) / (np.arange(NUM_REPLICAS) + 1)

# =============================================================================
# IMPRESIÓN DE RESULTADOS EN CONSOLA (PUNTOS A Y B)
# =============================================================================
tiempos_consolidados_cajero = {i: [] for i in range(NUM_CAJEROS)}
for replica in historico_cajeros_total:
    for c in range(NUM_CAJEROS):
        tiempos_consolidados_cajero[c].extend(replica[c])

print("\n=======================================================================")
print("             RESULTADOS DE LA SIMULACIÓN DE PARQUEADEROS               ")
print("=======================================================================")
print("\n>>> PUNTO A: TIEMPO PROMEDIO DE ATENCIÓN POR CAJERO")
for c in range(NUM_CAJEROS):
    media_atencion = np.mean(tiempos_consolidados_cajero[c]) if tiempos_consolidados_cajero[c] else 0
    print(f"  * Cajero #{c + 1}: {media_atencion:.3f} minutos")

print("\n>>> PUNTO B: PROMEDIO DE USUARIOS ATENDIDOS POR CORRIDA")
for tipo in TIPOS_USUARIO:
    media_usuarios = np.mean([r[tipo] for r in historico_conteos_total])
    print(f"  * Tipo [{tipo}]: {media_usuarios:.1f} usuarios por corrida")

# =============================================================================
# CONSOLIDACIÓN Y PROCESAMIENTO DE GRÁFICAS (PUNTO E - ESTADO TRANSITORIO)
# =============================================================================
datos_ejemplo = registro_esperas_para_grafico_e[0]
tiempos_x = [e[0] for e in datos_ejemplo]
esperas_y = [e[1] for e in datos_ejemplo]

# Ventana para suavizar curvas
ventana_suavizado = 120
esperas_suavizadas = np.convolve(esperas_y, np.ones(ventana_suavizado)/ventana_suavizado, mode='valid')
tiempos_suavizados = tiempos_x[:len(esperas_suavizadas)]

# Punto de truncamiento del estado transitorio (500 minutos)
LIMITE_TRANSITORIO = 500.0

esperas_filtradas = [e[1] for e in datos_ejemplo if e[0] > LIMITE_TRANSITORIO]
tiempos_filtrados = [e[0] for e in datos_ejemplo if e[0] > LIMITE_TRANSITORIO]

esperas_suavizadas_post = np.convolve(esperas_filtradas, np.ones(ventana_suavizado)/ventana_suavizado, mode='valid')
tiempos_suavizados_post = tiempos_filtrados[:len(esperas_suavizadas_post)]

# =============================================================================
# GENERACIÓN DEL DASHBOARD UNIFICADO (TODAS LAS GRÁFICAS EN UNA SOLA VENTANA)
# =============================================================================
# Creamos una figura grande que contendrá un lienzo con dimensiones distribuidas
fig = plt.figure(figsize=(14, 10))

# --- GRÁFICA SUPERIOR: Estabilidad del Estado Estable (Réplicas) ---
# Usamos la sintaxis (2, 2, (1, 2)) para indicar que ocupe las dos columnas de la fila 1
ax1 = plt.subplot(2, 2, (1, 2))
ax1.plot(medias_acumuladas, marker='o', linewidth=2, color='darkcyan', label='Media Móvil Acumulada')
ax1.set_title('Identificación del Estado Estable entre Réplicas (Estabilidad Global)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Número de Corridas / Réplicas Simuladas', fontsize=10)
ax1.set_ylabel('Tiempo de Espera Promedio Acumulado (min)', fontsize=10)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend()

# --- GRÁFICA INFERIOR IZQUIERDA: Serie de tiempo con estado transitorio (Antes) ---
ax2 = plt.subplot(2, 2, 3)
ax2.plot(tiempos_suavizados, esperas_suavizadas, color='firebrick', linewidth=1.5, label='Curva con Transitorio')
ax2.axvline(x=LIMITE_TRANSITORIO, color='black', linestyle='--', linewidth=2, label=f'Corte Truncamiento ({LIMITE_TRANSITORIO} min)')
ax2.set_title('Antes: Con Estado Transitorio Inicial', fontsize=11, fontweight='bold')
ax2.set_xlabel('Tiempo de la Simulación (minutos)')
ax2.set_ylabel('Tiempo de Espera Promedio en Ventana (min)')
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend()

# --- GRÁFICA INFERIOR DERECHA: Serie de tiempo sin estado transitorio (Después) ---
ax3 = plt.subplot(2, 2, 4)
ax3.plot(tiempos_suavizados_post, esperas_suavizadas_post, color='royalblue', linewidth=1.5, label='Estado Estable Puro')
ax3.set_title('Después: Estado Estable (Truncado)', fontsize=11, fontweight='bold')
ax3.set_xlabel('Tiempo de la Simulación (minutos)')
ax3.set_ylabel('Tiempo de Espera Promedio en Ventana (min)')
ax3.grid(True, linestyle=':', alpha=0.6)
ax3.legend()

# Ajustar los espacios entre las tres gráficas para evitar superposiciones de texto
plt.tight_layout()

# Desplegar la pestaña unificada en pantalla
plt.show()