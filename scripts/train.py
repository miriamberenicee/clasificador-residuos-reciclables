import csv
import hashlib
import json
import os
import re
import random
import time
import zipfile
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

ROOT = Path.cwd()
DATA = ROOT / "dataset"
OUT = ROOT / "evidencias"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

CLASSES = {
    "botella": ["plastic beverage bottle", "PET bottle", "plastic bottles recycling"],
    "lata": ["aluminium beverage can", "aluminum drink can", "metal beverage can recycling"],
    "carton": ["cardboard box", "corrugated cardboard", "cardboard recycling"]
}
TARGET = int(os.environ.get("IMAGES_PER_CLASS", "24"))
HEADERS = {"User-Agent": "CETI-RecyclingClassifier/1.0 (academic project)"}
records = []
seen_hashes = set()

def metadata_value(meta, key):
    value = (meta.get(key) or {}).get("value", "")
    value = re.sub(r"<[^>]+>", " ", str(value))
    return " ".join(value.replace("<br />", " ").split())

def search_commons(term):
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {term}",
        "gsrnamespace": 6,
        "gsrlimit": 100,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 512,
        "format": "json"
    }
    response = requests.get("https://commons.wikimedia.org/w/api.php",
                            params=params, headers=HEADERS, timeout=40)
    response.raise_for_status()
    return list(response.json().get("query", {}).get("pages", {}).values())

def collect_class(label, terms):
    folder = DATA / label
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for term in terms:
        if count >= TARGET:
            break
        try:
            pages = search_commons(term)
        except Exception as exc:
            print(f"Search error ({term}): {exc}")
            continue
        for page in pages:
            if count >= TARGET:
                break
            info = (page.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata") or {}
            url = info.get("thumburl") or info.get("url")
            license_name = metadata_value(meta, "LicenseShortName") or "No indicada"
            if not url or license_name == "No indicada":
                continue
            try:
                response = requests.get(url, headers=HEADERS, timeout=35)
                response.raise_for_status()
                digest = hashlib.sha256(response.content).hexdigest()
                if digest in seen_hashes:
                    continue
                image = ImageOps.exif_transpose(Image.open(BytesIO(response.content))).convert("RGB")
                if min(image.size) < 100:
                    continue
                image.thumbnail((512, 512))
                filename = f"{label}_{count + 1:03d}.jpg"
                image.save(folder / filename, "JPEG", quality=88, optimize=True)
                seen_hashes.add(digest)
                records.append({
                    "clase": label,
                    "archivo": filename,
                    "pagina_fuente": info.get("descriptionurl", ""),
                    "autor": metadata_value(meta, "Artist") or "No indicado en metadatos",
                    "licencia": license_name,
                    "url_licencia": metadata_value(meta, "LicenseUrl")
                })
                count += 1
                time.sleep(0.08)
            except Exception:
                continue
    print(f"{label}: {count} imágenes")
    return count

counts = {label: collect_class(label, terms) for label, terms in CLASSES.items()}
if min(counts.values()) < 12:
    raise RuntimeError(f"No se consiguieron suficientes imágenes por clase: {counts}. Vuelve a ejecutar o revisa la conexión.")

credit_file = OUT / "creditos_dataset.csv"
with credit_file.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["clase", "archivo", "pagina_fuente", "autor", "licencia", "url_licencia"])
    writer.writeheader()
    writer.writerows(records)

print("Dataset:", counts)
IMG_SIZE = (224, 224)
BATCH = 16
train_ds = tf.keras.utils.image_dataset_from_directory(
    str(DATA), validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int"
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    str(DATA), validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int"
)
class_names = train_ds.class_names
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(400, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.06),
    tf.keras.layers.RandomZoom(0.08)
])
base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet"
)
base.trainable = False
inputs = tf.keras.Input(shape=(224, 224, 3))
x = augmentation(inputs)
x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.25)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
]
history = model.fit(train_ds, validation_data=val_ds, epochs=6, callbacks=callbacks, verbose=1)

y_true, y_pred = [], []
for images, labels in val_ds:
    probs = model.predict(images, verbose=0)
    y_true.extend(labels.numpy().tolist())
    y_pred.extend(np.argmax(probs, axis=1).tolist())

cm = confusion_matrix(y_true, y_pred)
val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
report = classification_report(y_true, y_pred, target_names=class_names,
                               output_dict=True, zero_division=0)
print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["accuracy"], label="Entrenamiento")
axes[0].plot(history.history["val_accuracy"], label="Validación")
axes[0].set_title("Exactitud")
axes[0].set_xlabel("Época")
axes[0].legend()
axes[1].plot(history.history["loss"], label="Entrenamiento")
axes[1].plot(history.history["val_loss"], label="Validación")
axes[1].set_title("Pérdida")
axes[1].set_xlabel("Época")
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / "grafica_entrenamiento.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 6))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Matriz de confusión - validación")
fig.tight_layout()
fig.savefig(OUT / "matriz_confusion.png", dpi=160)
plt.close(fig)

model.save(OUT / "clasificador_residuos.keras")
metrics = {
    "val_loss": float(val_loss),
    "val_accuracy": float(val_accuracy),
    "total_imagenes": int(sum(counts.values())),
    "imagenes_por_clase": counts,
    "clases": class_names,
    "epocas_completadas": len(history.history["loss"]),
    "reporte_clasificacion": report,
    "matriz_confusion": cm.tolist(),
    "semilla": SEED,
    "nota": "Métricas calculadas sobre partición de validación; resultados dependen de imágenes obtenidas en la ejecución."
}
(OUT / "metricas.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

# Prueba externa con cinco imágenes distintas al dataset de entrenamiento.
# La referencia se asigna solo cuando el título de Wikimedia contiene el término de la clase.
# No se reutilizan archivos con el mismo hash SHA-256 del dataset de entrenamiento.
test_specs = [
    ("botella", ["PET plastic bottle", "plastic water bottle", "plastic beverage bottle"], {"bottle", "bottles"}, {"machine", "machines", "bales", "bale", "lid", "lids", "cap", "caps", "opener"}),
    ("botella", ["clear plastic bottle", "single plastic bottle", "water bottle PET"], {"bottle", "bottles"}, {"machine", "machines", "bales", "bale", "lid", "lids", "cap", "caps", "opener"}),
    ("lata", ["aluminum beverage can", "aluminium soda can", "metal drink can"], {"can", "cans"}, set()),
    ("lata", ["aluminum soda can", "beverage can metal", "aluminium drink can"], {"can", "cans"}, set()),
    ("carton", ["corrugated cardboard box", "cardboard shipping box", "cardboard recycling"], {"cardboard", "carton", "corrugated"}, set())
]
test_dir = OUT / "pruebas_externas"
test_dir.mkdir(parents=True, exist_ok=True)
test_records = []
test_hashes = set()
test_number = 0

for expected_label, search_terms, required_title_words, excluded_title_words in test_specs:
    selected = None
    for search_term in search_terms:
        if selected is not None:
            break
        for page in search_commons(search_term):
            page_title = page.get("title", "")
            title_words = set(re.findall(r"[a-z]+", page_title.lower()))
            if not (title_words & required_title_words) or (title_words & excluded_title_words):
                continue

            info = (page.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata") or {}
            image_url = info.get("thumburl") or info.get("url")
            license_name = metadata_value(meta, "LicenseShortName") or "No indicada"
            if not image_url or license_name == "No indicada":
                continue
            try:
                response = requests.get(image_url, headers=HEADERS, timeout=35)
                response.raise_for_status()
                digest = hashlib.sha256(response.content).hexdigest()
                if digest in seen_hashes or digest in test_hashes:
                    continue
                image = ImageOps.exif_transpose(
                    Image.open(BytesIO(response.content))
                ).convert("RGB")
                if min(image.size) < 100:
                    continue
                image.thumbnail((512, 512))
                test_number += 1
                filename = f"prueba_{test_number:02d}_{expected_label}.jpg"
                image.save(test_dir / filename, "JPEG", quality=90)
                test_hashes.add(digest)
                selected = {
                    "archivo": filename,
                    "titulo_archivo": page_title,
                    "clase_referencia_por_busqueda": expected_label,
                    "termino_busqueda": search_term,
                    "pagina_fuente": info.get("descriptionurl", ""),
                    "autor": metadata_value(meta, "Artist") or "No indicado en metadatos",
                    "licencia": license_name,
                    "url_licencia": metadata_value(meta, "LicenseUrl")
                }
                break
            except Exception:
                continue
        if selected is not None:
            break

    if selected is None:
        raise RuntimeError(
            f"No se encontró una imagen externa con título verificable para la clase {expected_label}."
        )
    test_records.append(selected)

predictions = []
for item in test_records:
    img = tf.keras.utils.load_img(test_dir / item["archivo"], target_size=IMG_SIZE)
    arr = tf.keras.utils.img_to_array(img)
    probabilities = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    pred_index = int(np.argmax(probabilities))
    predicted_label = class_names[pred_index]
    predictions.append({
        "archivo": item["archivo"],
        "titulo_archivo": item["titulo_archivo"],
        "clase_referencia_por_titulo_y_busqueda": item["clase_referencia_por_busqueda"],
        "prediccion": predicted_label,
        "confianza": float(probabilities[pred_index]),
        "coincide_con_categoria_referida": predicted_label == item["clase_referencia_por_busqueda"]
    })

if len(predictions) != 5:
    raise RuntimeError(f"Se esperaban cinco imágenes externas; se obtuvieron {len(predictions)}.")

with (OUT / "creditos_prueba_externa.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["archivo", "titulo_archivo", "clase_referencia_por_busqueda",
                    "termino_busqueda", "pagina_fuente", "autor", "licencia", "url_licencia"]
    )
    writer.writeheader()
    writer.writerows(test_records)

(OUT / "predicciones_prueba_externa.json").write_text(
    json.dumps({
        "numero_imagenes": len(predictions),
        "predicciones": predictions,
        "coincidencias_con_categoria_referida": sum(
            p["coincide_con_categoria_referida"] for p in predictions
        ),
        "nota": (
            "Las cinco imágenes son externas al dataset de entrenamiento y se excluyeron "
            "duplicados SHA-256 exactos. La categoría de referencia se filtró mediante términos "
            "presentes en el título del archivo y la consulta de Wikimedia Commons. No es una "
            "anotación humana certificada ni debe interpretarse como una medición general de exactitud."
        )
    }, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

fig, axes = plt.subplots(1, 5, figsize=(16, 4))
for axis, item in zip(axes, predictions):
    axis.imshow(Image.open(test_dir / item["archivo"]))
    axis.set_title(
        f"Ref: {item['clase_referencia_por_titulo_y_busqueda']}\n"
        f"Pred: {item['prediccion']} ({item['confianza']*100:.1f}%)",
        fontsize=8
    )
    axis.axis("off")
fig.tight_layout()
fig.savefig(OUT / "prueba_externa_5_imagenes.png", dpi=160)
plt.close(fig)

with zipfile.ZipFile(OUT / "pruebas_externas.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(test_dir.glob("*.jpg")):
        archive.write(path, path.name)
    archive.write(OUT / "creditos_prueba_externa.csv", "creditos_prueba_externa.csv")
    archive.write(OUT / "predicciones_prueba_externa.json", "predicciones_prueba_externa.json")

print("Prueba externa de cinco imágenes:")
for item in predictions:
    print(
        item["archivo"],
        "| titulo:", item["titulo_archivo"],
        "| referencia:", item["clase_referencia_por_titulo_y_busqueda"],
        "| predicción:", item["prediccion"],
        "| confianza:", f"{item['confianza']*100:.1f}%"
    )
print(
    "Coincidencias con categoría referida:",
    sum(p["coincide_con_categoria_referida"] for p in predictions), "/ 5"
)

summary = f"""# Resultados del entrenamiento

- Total de imágenes: {sum(counts.values())}
- Distribución: {json.dumps(counts, ensure_ascii=False)}
- Épocas completadas: {len(history.history['loss'])}
- Exactitud de validación: {val_accuracy * 100:.2f} %
- Pérdida de validación: {val_loss:.4f}
- Imágenes externas probadas: {len(predictions)}
- Coincidencias con las categorías referidas por título y búsqueda: {sum(p["coincide_con_categoria_referida"] for p in predictions)} de 5 (referencias no verificadas manualmente).

Las métricas principales se calculan sobre el conjunto reservado para validación y pueden cambiar en ejecuciones futuras.
La prueba externa utiliza imágenes no incluidas en entrenamiento, excluyendo duplicados SHA-256 exactos. Sus etiquetas de referencia derivan de las consultas a Wikimedia y requieren inspección visual.
Consulta creditos_dataset.csv y creditos_prueba_externa.csv para las páginas de origen, autores y licencias comunicadas por Wikimedia Commons. Las imágenes externas se filtraron por palabras clave del título y se excluyeron duplicados exactos.
"""
(OUT / "RESUMEN_ENTRENAMIENTO.md").write_text(summary, encoding="utf-8")

zip_path = OUT / "dataset_residuos.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for image_path in DATA.rglob("*.jpg"):
        archive.write(image_path, image_path.relative_to(DATA))

print(summary)
print("Archivos:", [p.name for p in OUT.iterdir()])
