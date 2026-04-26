# Redes Neuronales y Transformers para PLN

## 📚 Guía Completa de NLP con BERT

Este proyecto contiene un ejemplo completo y detallado de cómo usar redes neuronales y la arquitectura Transformer para tareas de Procesamiento del Lenguaje Natural (NLP), específicamente clasificación de sentimientos.

---

## 🎯 Objetivo

Clasificar opiniones de películas del dataset IMDB como **positivas** o **negativas** usando BERT (Bidirectional Encoder Representations from Transformers).

---

## 🧠 Fundamentos Teóricos

### 1. Redes Neuronales para NLP

Las redes neuronales para procesamiento de lenguaje natural aprenden representaciones vectoriales (embeddings) de texto. El flujo básico es:

```
Texto → Tokenización → Embeddings → Red Neuronal → Predicción
```

#### Componentes fundamentales:

| Componente | Descripción |
|------------|-------------|
| **Tokenización** | Dividir texto en subpalabras/tokens reconocibles |
| **Embeddings** | Representación vectorial densa de palabras (cada palabra → vector de números) |
| **Capas ocultas** | Transforman representaciones mediante pesos aprendibles |
| **Función de activación** | Introduce no-linearidad (ReLU, GELU, Softmax) |

### 2. La Arquitectura Transformer

Los Transformers (Vaswani et al., 2017) revolucionaron NLP mediante el mecanismo de **Self-Attention**:

> **Self-Attention** = permite que cada palabra "mire" a todas las demás palabras de la oración, capturando relaciones contextuales.

#### Arquitectura completos:

```
Input → Embedding → Positional Encoding → [Encoder Block]×N → Output
                                      ↓
                        Multi-Head Attention → Add & Norm → Feed Forward → Add & Norm
```

### 3. ¿Qué es BERT?

**BERT** (Bidirectional Encoder Representations from Transformers) es un modelo pre-entrenado por Google que:

- ✅ Fue entrenado en grandes cantidades de texto (Wikipedia, BookCorpus)
- ✅ Aprende representación bidireccional contexto izquierdo Y derecho
- ✅ Puede ser fine-tuned para tareas específicas

---

## 📊 Parámetros de BERT

### Modelo: bert-base-uncased

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `hidden_size` | 768 | Dimensión de los embeddings de salida |
| `hidden_layers` | 12 | Número de capas Encoder (Transformer blocks) |
| `attention_heads` | 12 | Número de cabezas de atención por capa |
| `intermediate_size` | 3072 | Tamaño de la Feed-Forward Network oculta (4 × hidden_size) |
| `max_position_embeddings` | 512 | Longitud máxima de secuencia que acepta |
| `vocab_size` | 30,522 | Tamaño del vocabulario |
| `hidden_dropout` | 0.1 | Dropout regularization |
| `attention_dropout` | 0.1 | Dropout en atención |
| **Total parámetros** | ~110M | Parámetros totales del modelo |

### Cálculo de parámetros:

```
Embedding Layer:
- Token embeddings: vocab_size × hidden_size = 30,522 × 768 ≈ 23M
- Position embeddings: max_pos × hidden_size = 512 × 768 ≈ 0.4M

Cada Encoder Layer (×12):
- Multi-Head Attention: 4 × (hidden_size²) = 4 × 768² ≈ 2.3M
- Feed Forward: 2 × hidden_size × intermediate = 2 × 768 × 3072 ≈ 4.7M

Total ≈ 110M parámetros
```

---

## 🚀 Instalación

### Requisitos previos

```bash
# Python 3.8+
python --version

# PyTorch instalado (verificar)
python -c "import torch; print(torch.__version__)"
```

### Instalar dependencias

```bash
# Opción 1: Instalación básica
pip install transformers torch datasets evaluate scikit-learn

# Opción 2: Con extras para desarrollo
pip install transformers[torch] datasets evaluate scikit-learn jupyter black
```

---

## 💻 Uso del Proyecto

### Ejecución completa

```bash
# Entrenar modelo (dataset completo, 3 épocas)
python app.py

# Entrenamiento con parámetros personalizados
python app.py --epochs 5 --batch_size 32 --learning_rate 3e-5
```

### Usar modelo pre-entrenado para inferencia

```python
from app import BERTSentimentClassifier

# Inicializar clasificador
classifier = BERTSentimentClassifier()

# Predicción
result = classifier.predict("This movie was absolutely amazing!")
print(result)
# {'sentiment': 'POSITIVE', 'confidence': 0.98}

result = classifier.predict("Terrible film, waste of time.")
print(result)
# {'sentiment': 'NEGATIVE', 'confidence': 0.95}
```

---

## 📁 Estructura del Proyecto

```
proyecto/
├── README.md              # Este archivo
├── app.py                 # Aplicación principal
└── requirements.txt      # Dependencias (opcional)
```

---

## 🔑 Parámetros Clave Explicados

### 1. Parámetros del Tokenizer

```python
tokenizer(
    text,                           # Texto de entrada
    padding="max_length",           # Relleno: 'max_length' | 'longest' | False
    truncation=True,               # Recortar si excede max_length
    max_length=512,                # Longitud máxima (BERT = 512 tokens)
    return_tensors="pt",            # Formato: 'pt' (PyTorch) | 'tf' (TensorFlow)
)
)
# Retorna:
# {
#     'input_ids': [101, 2023, 3185, ...],     # IDs numéricos de tokens
#     'token_type_ids': [0, 0, 0, ...],      # Segmentos (sentence A=0, B=1)
#     'attention_mask': [1, 1, 1, ...],      # Qué tokens atender (1=sí, 0=no)
# }
```

#### Tokens especiales de BERT:

| Token | ID | Descripción |
|-------|-----|-------------|
| `[CLS]` | 101 | Start of sequence (Classification) |
| `[SEP]` | 102 | End of sentence / Separator |
| `[PAD]` | 0 | Padding (ignorado por atención) |
| `[UNK]` | 100 | Token desconocido |
| `[MASK]` | 103 | Para masked LM |

### 2. Parámetros de Entrenamiento (Hiperparámetros)

| Parámetro | Valor típico | ¿Por qué? |
|----------|--------------|-----------|
| `learning_rate` | 2e-5 a 5e-5 | Muy pequeño para no dañar conocimiento pre-entrenado |
| `per_device_train_batch_size` | 8-32 | Ajustar según memoria GPU |
| `per_device_eval_batch_size` | 8-32 | Similar al training |
| `num_train_epochs` | 2-4 | Suficiente con dataset pequeño |
| `weight_decay` | 0.01 a 0.1 | Regularización L2 |
| `warmup_steps` | 10% del total | Learning rate gradual inicial |
| `gradient_accumulation_steps` | 1-4 | Simular batch mayor |
| `max_grad_norm` | 1.0 | Evitar gradientes exploten |
| `fp16` | True | Mixed precision (50% memoria, más rápido) |

#### ¿Por qué learning rate tan pequeño?

> Cuando haces **fine-tuning** de BERT, el modelo ya sabe lenguaje. Un learning rate alto destruiría el conocimiento pre-entrenado ("catastrophic forgetting").

### 3. Parámetros del Modelo (Fine-tuning)

```python
# Cargar modelo pre-entrenado con cabeza de clasificación
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2,                    # Clases de salida (binario=2)
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1},
    problem_type="single_label_classification",
)
```

---

## 📈 Variantes de BERT

| Modelo | Parámetros | Mejora | Uso recomendado |
|--------|-----------|--------|----------------|
| **bert-base-uncased** | 110M | Estándar | General |
| **bert-large-uncased** | 340M | +10% accuracy | Dataset grande |
| **DistilBERT** | 66M | 60% más rápido | Producción |
| **RoBERTa** | 125M | Mejor generalización | Estado del arte |
| **ALBERT** | 12M | Parámetros compartidos | Dispositivo limitado |
| **DeBERTa-v3** | 140M | Mejor aún | Benchmarking |

---

## 🔄 Flujo Completo de Ejecución

```
┌────────────────────────────────────────────────────────────────────────┐
│                        FLUJO COMPLETO                                   │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│  "This movie was amazing!"                                             │
│         │                                                              │
│         ▼                                                              │
│  ┌─────────────────────────────────────────┐                           │
│  │ 1. TOKENIZACIÓN                         │                           │
│  │    "this movie was amazing"            │                           │
│  │    → [CLS] this movie was amazing [SEP]│                           │
│  └─────────────┬───────────────────────────┘                           │
│                │                                                        │
│                ▼                                                        │
│  ┌─────────────────────────────────────────┐                           │
│  │ 2. CONVERSIÓN A IDs                     │                           │
│  │    input_ids: [101, 2023, 3185, 2001,  │                           │
│  │               6426, 999, 102]          │                           │
│  │    attention_mask: [1,1,1,1,1,1,1]     │                           │
│  └─────────────┬───────────────────────────┘                           │
│                │                                                        │
│                ▼                                                        │
│  ┌─────────────────────────────────────────┐                           │
│  │ 3. BERT ENCODER (×12 capas)              │                           │
│  │    - Multi-Head Attention               │                           │
│  │    - Add & LayerNorm                    │                           │
│  │    - Feed Forward                       │                           │
│  │    - Add & LayerNorm                    │                           │
│  │    → [CLS] token final = 768-dim        │                           │
│  └─────────────┬───────────────────────────┘                           │
│                │                                                        │
│                ▼                                                        │
│  ┌─────────────────────────────────────────┐                           │
│  │ 4. CAPA DE CLASIFICACIÓN                 │                           │
│  │    Linear(768 → 2) + Softmax            │                           │
│  └─────────────┬───────────────────────────┘                           │
│                │                                                        │
│                ▼                                                        │
│  resultado: {'POSITIVE': 0.94, 'NEGATIVE': 0.06}                       │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 📝 Ejemplo de Salida

```
=== Configuración ===
Modelo: bert-base-uncased
Dataset: IMDB Movie Reviews
Learning Rate: 2e-5
Batch Size: 16
Épocas: 3

=== Entrenamiento ===
Epoch 1: accuracy=0.87, f1=0.87, loss=0.31
Epoch 2: accuracy=0.91, f1=0.91, loss=0.22
Epoch 3: accuracy=0.93, f1=0.93, loss=0.18

=== Evaluación ===
accuracy: 0.932
precision: 0.93
recall: 0.93
f1: 0.93

=== Inferencia ===
"This movie was amazing!" → POSITIVE (conf: 0.94)
"Terrible waste of time" → NEGATIVE (conf: 0.97)
```

---

## 📚 Referencias

1. **Vaswani et al. (2017)** - "Attention Is All You Need"
2. **Devlin et al. (2018)** - "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
3. **Hugging Face Transformers**: https://huggingface.co/transformers

---

## 📄 Licencia

MIT License - Feel free to use!