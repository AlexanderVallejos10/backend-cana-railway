# ============================================================================
# BACKEND SIMPLIFICADO PARA RAILWAY - SIN BASE DE DATOS
# API REST para clasificación de enfermedades en caña de azúcar
# ============================================================================

"""
Versión simplificada para Railway.app (gratis)
- Sin PostgreSQL (para evitar configuración compleja)
- Solo endpoints de clasificación
- Perfecto para desarrollo y demos
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from datetime import datetime
import os
import io
from PIL import Image
import numpy as np
from ultralytics import YOLO

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

app = FastAPI(
    title="API Detección de Enfermedades - Caña de Azúcar",
    description="Sistema de diagnóstico de 5 enfermedades mediante visión artificial",
    version="2.0.0"
)

# CORS - Permitir peticiones desde la app móvil
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, especificar dominios exactos
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# CARGAR MODELO YOLO
# ============================================================================

# La ruta del modelo puede venir de variable de entorno o usar la por defecto
MODEL_PATH = os.getenv("MODEL_PATH", "models/modelo_enfermedades_cana.onnx")

print("🤖 Cargando modelo YOLO...")
print(f"📁 Ruta del modelo: {MODEL_PATH}")

try:
    model = YOLO(MODEL_PATH, task='classify')
    print("✅ Modelo cargado exitosamente")
except Exception as e:
    print(f"❌ Error al cargar modelo: {e}")
    print("⚠️  La API funcionará pero no podrá clasificar imágenes")
    model = None

# ============================================================================
# INFORMACIÓN DETALLADA DE ENFERMEDADES
# ============================================================================

DISEASE_INFO = {
    'healthy': {
        'name_es': 'Planta Saludable',
        'name_en': 'Healthy',
        'emoji': '🌱',
        'severity': 0,
        'color': '#4CAF50',  # Verde
        'diagnosis': 'No se detectan signos de enfermedad',
        'symptoms': 'Hojas verdes, sin manchas ni decoloraciones',
        'action': 'Continuar con manejo actual',
        'treatment': 'No requiere tratamiento',
        'prevention': 'Mantener buenas prácticas agrícolas',
        'urgency': 'none',
        'contagious': False
    },
    'mosaic': {
        'name_es': 'Mosaico',
        'name_en': 'Mosaic',
        'emoji': '🦠',
        'severity': 3,
        'color': '#FF9800',  # Naranja
        'diagnosis': 'Infección viral - Virus del Mosaico de la Caña',
        'symptoms': 'Patrón de manchas claras y oscuras, hojas moteadas, crecimiento reducido',
        'action': 'Eliminar plantas infectadas inmediatamente',
        'treatment': 'No hay cura viral. Remover y quemar plantas afectadas. Control de vectores',
        'prevention': 'Usar variedades resistentes, controlar insectos vectores (áfidos)',
        'urgency': 'high',
        'contagious': True,
        'yield_loss': '30-50%'
    },
    'redrot': {
        'name_es': 'Podredumbre Roja',
        'name_en': 'Red Rot',
        'emoji': '🔴',
        'severity': 4,
        'color': '#F44336',  # Rojo
        'diagnosis': 'Infección fúngica grave - Colletotrichum falcatum',
        'symptoms': 'Coloración rojiza interna del tallo, marchitamiento, hojas secas',
        'action': 'Tratamiento fungicida urgente. Mejorar drenaje',
        'treatment': 'Fungicidas sistémicos: Carbendazim (0.1%), Propiconazol, Mancozeb',
        'prevention': 'Rotación de cultivos, drenaje adecuado, semilla certificada, variedades resistentes',
        'urgency': 'critical',
        'contagious': True,
        'yield_loss': '30-50%'
    },
    'rust': {
        'name_es': 'Óxido (Roya)',
        'name_en': 'Rust',
        'emoji': '🟤',
        'severity': 2,
        'color': '#795548',  # Marrón
        'diagnosis': 'Infección fúngica - Puccinia spp. (Roya de la caña)',
        'symptoms': 'Pústulas marrones/naranjas en hojas, manchas oxidadas',
        'action': 'Aplicar fungicida preventivo',
        'treatment': 'Fungicidas: Azufre, Tebuconazole, Propiconazole. Aplicación foliar',
        'prevention': 'Evitar exceso de humedad, mejorar circulación de aire, variedades tolerantes',
        'urgency': 'medium',
        'contagious': True,
        'yield_loss': '10-25%'
    },
    'yellow': {
        'name_es': 'Amarillamiento',
        'name_en': 'Yellow',
        'emoji': '🟡',
        'severity': 3,
        'color': '#FFEB3B',  # Amarillo
        'diagnosis': 'Enfermedad viral (YLD) o deficiencia nutricional',
        'symptoms': 'Amarillamiento generalizado de hojas, crecimiento atrofiado',
        'action': 'Análisis de suelo y diagnóstico diferencial urgente',
        'treatment': 'Si es viral: control de vectores. Si es nutricional: fertilización NPK balanceada',
        'prevention': 'Fertilización balanceada, control de áfidos, uso de material sano',
        'urgency': 'high',
        'contagious': True,
        'yield_loss': '20-40%'
    }
}

# ============================================================================
# MODELOS DE RESPUESTA (Pydantic)
# ============================================================================

class PredictionResponse(BaseModel):
    """Respuesta de clasificación individual"""
    success: bool
    disease_class: str
    disease_name_es: str
    disease_name_en: str
    emoji: str
    confidence: float
    severity: int
    color: str
    diagnosis: str
    symptoms: str
    treatment: str
    action: str
    prevention: str
    urgency: str
    contagious: bool
    timestamp: str

class BatchAnalysisResponse(BaseModel):
    """Respuesta de análisis por lotes"""
    success: bool
    total_images: int
    average_confidence: float
    predominant_disease: str
    disease_distribution: dict
    infected_percentage: float
    action_required: bool
    recommendations: List[str]

# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Preprocesa la imagen para el modelo YOLO
    
    Args:
        image_bytes: Bytes de la imagen
        
    Returns:
        Array numpy con la imagen en RGB
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convertir a RGB si es necesario
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return np.array(image)
    
    except Exception as e:
        raise HTTPException(
            status_code=400, 
            detail=f"Error procesando imagen: {str(e)}"
        )

def classify_image(image: np.ndarray) -> dict:
    """
    Clasifica una imagen usando el modelo YOLO
    
    Args:
        image: Array numpy con la imagen
        
    Returns:
        Diccionario con el resultado de la clasificación
    """
    
    if model is None:
        raise HTTPException(
            status_code=500, 
            detail="Modelo no disponible. Verificar que el archivo .onnx esté en models/"
        )
    
    try:
        # Ejecutar predicción
        results = model.predict(image, verbose=False)
        probs = results[0].probs
        
        # Clase predicha
        class_name = results[0].names[probs.top1]
        confidence = float(probs.top1conf.item())
        
        # Top 3 predicciones
        top3_indices = probs.top5[:3]
        top3 = [
            {
                'class': results[0].names[i],
                'name_es': DISEASE_INFO.get(results[0].names[i], {}).get('name_es', 'Desconocido'),
                'confidence': float(probs.data[i].item())
            }
            for i in top3_indices
        ]
        
        # Obtener información de la enfermedad
        info = DISEASE_INFO.get(class_name, DISEASE_INFO['healthy'])
        
        return {
            'disease_class': class_name,
            'disease_name_es': info['name_es'],
            'disease_name_en': info['name_en'],
            'emoji': info['emoji'],
            'confidence': confidence,
            'severity': info['severity'],
            'color': info['color'],
            'diagnosis': info['diagnosis'],
            'symptoms': info['symptoms'],
            'treatment': info['treatment'],
            'action': info['action'],
            'prevention': info['prevention'],
            'urgency': info['urgency'],
            'contagious': info.get('contagious', False),
            'top3': top3
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error en clasificación: {str(e)}"
        )

# ============================================================================
# ENDPOINTS DE LA API
# ============================================================================

@app.get("/")
async def root():
    """
    Endpoint raíz - Información básica de la API
    """
    return {
        "message": "API de Detección de Enfermedades en Caña de Azúcar",
        "version": "2.0.0",
        "diseases": list(DISEASE_INFO.keys()),
        "model_loaded": model is not None,
        "endpoints": {
            "GET /": "Información de la API",
            "GET /diseases": "Información de todas las enfermedades",
            "POST /predict": "Clasificar una imagen",
            "POST /predict/batch": "Clasificar múltiples imágenes",
            "GET /health": "Estado del servidor"
        }
    }

@app.get("/health")
async def health_check():
    """
    Health check - Verifica que el servidor esté funcionando
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat()
    }

@app.get("/diseases")
async def get_diseases_info():
    """
    Retorna información detallada de todas las enfermedades
    """
    return {
        "success": True,
        "diseases": DISEASE_INFO
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_single(file: UploadFile = File(...)):
    """
    Clasifica una imagen individual
    
    Args:
        file: Archivo de imagen (JPG, PNG, etc.)
        
    Returns:
        PredictionResponse con el diagnóstico completo
    """
    
    # Verificar que sea una imagen
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400, 
            detail="El archivo debe ser una imagen (JPG, PNG, etc.)"
        )
    
    # Leer y procesar imagen
    image_bytes = await file.read()
    image = preprocess_image(image_bytes)
    
    # Clasificar
    prediction = classify_image(image)
    
    # Retornar respuesta
    return PredictionResponse(
        success=True,
        timestamp=datetime.utcnow().isoformat(),
        **prediction
    )

@app.post("/predict/batch", response_model=BatchAnalysisResponse)
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    Analiza múltiples imágenes de un sector
    
    Útil para analizar varias hojas de un mismo campo
    y obtener estadísticas agregadas
    
    Args:
        files: Lista de archivos de imagen
        
    Returns:
        BatchAnalysisResponse con análisis agregado
    """
    
    results = []
    
    # Procesar cada imagen
    for file in files:
        if not file.content_type or not file.content_type.startswith('image/'):
            continue
        
        try:
            image_bytes = await file.read()
            image = preprocess_image(image_bytes)
            prediction = classify_image(image)
            results.append(prediction)
        except Exception as e:
            print(f"Error procesando {file.filename}: {e}")
            continue
    
    if not results:
        raise HTTPException(
            status_code=400, 
            detail="No se pudieron procesar las imágenes"
        )
    
    # Análisis agregado
    total = len(results)
    avg_confidence = sum(r['confidence'] for r in results) / total
    
    # Distribución de enfermedades
    disease_counts = {}
    for r in results:
        cls = r['disease_class']
        disease_counts[cls] = disease_counts.get(cls, 0) + 1
    
    # Enfermedad predominante
    predominant = max(disease_counts, key=disease_counts.get)
    
    # Porcentaje infectado
    healthy_count = disease_counts.get('healthy', 0)
    infected_count = total - healthy_count
    infected_percentage = (infected_count / total) * 100
    
    # Generar recomendaciones
    recommendations = []
    
    if infected_percentage > 50:
        recommendations.append(
            "⚠️ ALERTA: Más del 50% de las plantas muestran signos de enfermedad"
        )
    
    if predominant != 'healthy':
        info = DISEASE_INFO[predominant]
        recommendations.append(f"🔴 Enfermedad predominante: {info['name_es']}")
        recommendations.append(f"💊 Acción recomendada: {info['action']}")
        
        if info.get('contagious'):
            recommendations.append(
                "⚠️ Esta enfermedad es contagiosa - Aislar área afectada"
            )
    
    # Recomendaciones por enfermedad con alta incidencia
    for disease, count in disease_counts.items():
        if disease != 'healthy' and count > total * 0.2:
            info = DISEASE_INFO[disease]
            recommendations.append(
                f"📋 {info['name_es']}: {info['treatment']}"
            )
    
    if infected_percentage > 30:
        recommendations.append("📊 Se recomienda análisis de suelo completo")
        recommendations.append("🌾 Considerar rotación de cultivos para próxima temporada")
    
    return BatchAnalysisResponse(
        success=True,
        total_images=total,
        average_confidence=avg_confidence,
        predominant_disease=DISEASE_INFO[predominant]['name_es'],
        disease_distribution=disease_counts,
        infected_percentage=infected_percentage,
        action_required=infected_percentage > 20,
        recommendations=recommendations
    )

# ============================================================================
# INICIAR SERVIDOR
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    # Crear directorio para uploads si no existe
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # Obtener puerto de variable de entorno (Railway usa esto)
    port = int(os.environ.get("PORT", 8000))
    
    print(f"\n{'='*70}")
    print(f"🚀 Iniciando servidor en puerto {port}")
    print(f"{'='*70}\n")
    
    # Iniciar servidor
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=port,
        reload=False  # Desactivar reload en producción
    )