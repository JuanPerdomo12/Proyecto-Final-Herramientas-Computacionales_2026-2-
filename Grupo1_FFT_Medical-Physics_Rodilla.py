#Permite a python navegar y crear carpetas, ademas de listar y crear rutas 
import os
#Trabajar con archivos XML
import xml.etree.ElementTree as ET
#Trabaja con archivos HDF5
import h5py #Se debe instalar con pip install h5py
import matplotlib.pyplot as plt
import numpy as np

#lee el archivo y crea una carpeta para las imagenes
ruta_archivo = "52c2fd53-d233-4444-8bfd-7c454240d314.h5" #Para poder correrlo se debe bajar el archivo de la pagina mridata.org, especificamente del siguiente enlace: http://mridata.org/list?project=Stanford%20Fullysampled%203D%20FSE%20Knees dado el UUID del archivo
carpeta_salida = "Cortes_rodilla"

#funcion que permite buscar dentro del arbol XML
def buscar_valor_xml(root, ruta_etiquetas):
  #Punto de partida, la raiz del XML
  actual = root
  #reocorre la lista de etiquetas
  for etiqueta in ruta_etiquetas:
    encontrado = None
    #buscado dentro de actual 
    for elem in actual.iter():
      #comprueba si el nombre de la etiqueta coincide
      if elem.tag.endswith("}" + etiqueta) or elem.tag == etiqueta:
        #si la encuentra, la guarda y deja de buscar en ese nivel
        encontrado = elem
        break
    #si falta alguna etiqueta, regresa none
    if encontrado is None:
      return None
    #avanza al nodo encontrado 
    actual = encontrado
  #devuelve el texto contenido dentro de esa ultima etiqueta
  return actual.text

#abre el archivo .h5 de rodilla y lo cierra al terminar el bloque
with h5py.File(ruta_archivo, "r") as f:
  # Extraer el texto XML de forma segura
  #lee dataset/xml como cadena de texto y toma [0] primer elemento
  xml_raw = f["dataset/xml"].asstr()[0]
  #convierte el texto XML en un objeto navegable
  root = ET.fromstring(xml_raw)

  #convierten a entero el tamaño de la matriz en el encodedSpace
  enc_x = int(buscar_valor_xml(root, ["encodedSpace", "matrixSize", "x"]))
  enc_y = int(buscar_valor_xml(root, ["encodedSpace", "matrixSize", "y"]))
  #leen el tamaño de la matriz de reconstrucción
  rec_x_txt = buscar_valor_xml(root, ["reconSpace", "matrixSize", "x"])
  rec_y_txt = buscar_valor_xml(root, ["reconSpace", "matrixSize", "y"])
  #Usan los valores anteriores si existen y si no existen toman los de enc_
  rec_x = int(rec_x_txt) if rec_x_txt else enc_x
  rec_y = int(rec_y_txt) if rec_y_txt else enc_y

  #accede al conjunto de datos con todas las lecturas de señal  
  acqs = f["dataset/data"]
  #cuenta cuantas hay 
  total_acqs = len(acqs)
  #extrae la cabecera de cada adquisicion 
  heads = acqs["head"]

  #halla el numero maximo de canales usados
  num_canales = int(np.max(heads["active_channels"]))
  #obtiene la cantidad de cortes
  max_slice = int(np.max(heads["idx"]["slice"])) + 1
  #calcula el número maximo de pasos de codificacion de e1
  max_e1 = int(np.max(heads["idx"]["kspace_encode_step_1"])) + 1
  #asegura que el alto de la matriz del espacio-k cubra tanto enc_y como max_e1
  dim_y = max(enc_y, max_e1)
  #arreglo de ceros complejo
  kspace = np.zeros((max_slice, num_canales, dim_y, enc_x), dtype=np.complex64)


  print("Espacio-k")

  #recorre cada adquisicion
  for i in range(total_acqs):
    h = heads[i]
    #revisa si esta encendido el bit 18 flags, si lo esta salta la adquisicion
    if h["flags"] & (1 << 18):
      continue

    #lee el paso en y, el indice de corte y cuantas muestras tiene esa linea 
    e1 = h["idx"]["kspace_encode_step_1"]
    sl = h["idx"]["slice"]
    n_samples = h["number_of_samples"]
    #descarta adquisiciones incompletas 
    if h["active_channels"] != num_canales or n_samples == 0:
      continue
    #obtiene los datos en crudo de la adquisicion i, vector (real0,ima0,real1,ima1...)
    raw_floats = acqs[i]["data"]
    #indices pares reales,impares imaginarios, para formar numeros complejos 
    complex_data = raw_floats[0::2] + 1j * raw_floats[1::2]
    complex_data = complex_data.reshape((num_canales, n_samples))
    #posicion central, verifica que los indices esten dentro de los limites del arreglo 
    start_x = (enc_x - n_samples) // 2
    if start_x >= 0 and e1 < dim_y and sl < max_slice:
      #la line compleja en su corte, en la fila e1 centrada en x
      kspace[sl, :, e1, start_x : start_x + n_samples] = complex_data

print("Transformada Inversa de Fourier")
#aplica la trasnformada usando fft
img_canales = np.fft.ifftshift(kspace, axes=(-2, -1))
img_canales = np.fft.ifft2(img_canales, axes=(-2, -1))
img_canales = np.fft.fftshift(img_canales, axes=(-2, -1))
#Raiz de la suma de cuadrados
img_rss = np.sqrt(np.sum(np.abs(img_canales) ** 2, axis=1))

#calcula cuanto sobra en x y y en comparacion a la matriz reconstruida
crop_x = (enc_x - rec_x) // 2
crop_y = (dim_y - rec_y) // 2
#tamaños grandes los recorta, quedandose con la parte central
if crop_x > 0:
  img_rss = img_rss[:, :, crop_x : crop_x + rec_x]
if crop_y > 0:
  img_rss = img_rss[:, crop_y : crop_y + rec_y]

os.makedirs(carpeta_salida, exist_ok=True)
print(f"Guardando {max_slice} cortes en la carpeta '{carpeta_salida}/'...")

#percentil numero 99.5 para limite del brillo
vmax_global = np.percentile(img_rss, 99.5)

guardados = 0
#recorre cada corte, si esta en cero no lo guarda.
for s in range(max_slice):
  corte = img_rss[s]
  if np.max(corte) == 0:
    continue

  ruta_img = os.path.join(carpeta_salida, f"corte_{s:03d}.png")
  #imagen en escala de grises
  plt.imsave(ruta_img, corte, cmap="gray", vmin=0, vmax=vmax_global)
  guardados += 1

print(f"Se guardaron {guardados} imágenes en '{carpeta_salida}/'.")