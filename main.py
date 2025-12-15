import sys
import cv2
import os
import time
from deepface import DeepFace


# ==============================
# Verificación de dependencias
# ==============================
required_packages = {
    "deepface": "deepface",
    "opencv-python": "cv2",
    "tensorflow": "tensorflow",
    "numpy": "numpy",
    "pandas": "pandas",
    "mtcnn": "mtcnn"
}

missing = []

for pkg_name, import_name in required_packages.items():
    try:
        __import__(import_name)
    except ImportError:
        missing.append(pkg_name)

if missing:
    print(" Faltan las siguientes dependencias:")
    for m in missing:
        print(f"   - {m}")
    print("\nInstálalas ejecutando:")
    print("pip install -r requirements.txt")
    sys.exit(1)

print("Todas las dependencias necesarias están instaladas")


def verificar_camara():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print(" No se pudo acceder a la cámara")
        sys.exit(1)
    cam.release()
    print(" Cámara detectada")


# ==============================
# Captura automática
# ==============================
def capturar_rostro(nombre_archivo, delay=2):
    cam = cv2.VideoCapture(0)
    print("Captura automática en progreso...")
    time.sleep(delay)

    ret, frame = cam.read()
    if ret:
        cv2.imwrite(nombre_archivo, frame)
        print(f"Imagen guardada en {nombre_archivo}")
    else:
        print("Error al capturar imagen")

    cam.release()
    cv2.destroyAllWindows()


# ==============================
# Verificación facial
# ==============================
def verificar_rostro(img_actual, img_registrada):
    try:
        return DeepFace.verify(
            img1_path=img_actual,
            img2_path=img_registrada,
            enforce_detection=True
        )
    except Exception as e:
        print(" Error en verificación facial:", e)
        return {"verified": False}


def main():
    verificar_camara()
    os.makedirs("faces_db", exist_ok=True)

    usuario = input(" Ingrese su usuario: ").strip().lower()
    if not usuario:
        print(" Usuario inválido")
        return

    user_path = f"faces_db/{usuario}"
    os.makedirs(user_path, exist_ok=True)

    rostro_registrado = f"{user_path}/rostro.jpg"
    rostro_actual = f"{user_path}/temp.jpg"

    # Registro automático
    if not os.path.exists(rostro_registrado):
        print(f"Registro facial para '{usuario}'")
        capturar_rostro(rostro_registrado)
        print("Usuario registrado, vuelva a ejecutar para iniciar sesión")
        return

    # Login biométrico
    print(f"Verificando identidad de '{usuario}'")
    capturar_rostro(rostro_actual)

    resultado = verificar_rostro(rostro_actual, rostro_registrado)

    if resultado["verified"]:
        print(f"Bienvenido {usuario}")
        os.replace(rostro_actual, rostro_registrado)
    else:
        print("Acceso denegado")
        if os.path.exists(rostro_actual):
            os.remove(rostro_actual)


if __name__ == "__main__":
    main()
