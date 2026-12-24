<h1 align="center">Reconstrucción de una partida de ajedrez a partir de una foto</h1>

<p align="center">
  <b>Ignasi Fernández Bilbeny y Samantha Wroblewski</b><br>
  Processament d'Imatge i Vídeo, UPC, curso 2026–27
</p>

<p align="center">
  <a href="Informe_ESCACS_Wroblewski_Fernandez.pdf">Informe en PDF</a> |
  <a href="Presentacion_ESCACS_Wroblewski_Fernandez.pdf">Presentación en PDF</a>
</p>

> [!IMPORTANT]
> **Cómo ver los notebooks**
>
> Algunos notebooks pesan demasiado para el visor web de GitHub y puede que no se muestren. Para verlos hay que descargar el repositorio (**Code → Download ZIP** o `git clone`) y abrirlos de una de estas formas:
>
> - **En local**, con Jupyter o con un editor compatible, como VS Code.
> - **En Google Colab**, con una cuenta de Google, desde **Archivo → Subir cuaderno**.
>
> Los notebooks están pensados solo para consulta. Se entregan ya ejecutados y conservan las salidas de cada celda. No se pueden volver a ejecutar tal como están, porque necesitan la base de datos de imágenes, que no está incluida en el repositorio.

---

## 1. Qué hace el sistema

En este proyecto hemos construido un sistema que, a partir de una foto de un tablero, devuelve una matriz de 8×8 con la pieza que hay en cada casilla. Un detector busca las piezas en la foto entera. Por otro lado, el tablero se localiza con técnicas clásicas y se calcula la homografía. Después una CNN clasifica cada pieza y la homografía la coloca en su casilla.

<p align="center">
  <img src="img/sistema1.png" width="31%" alt="Sistema, imagen 1">
  <img src="img/sistema2.png" width="31%" alt="Sistema, imagen 2">
  <img src="img/sistema3.png" width="31%" alt="Sistema, imagen 3">
</p>
<p align="center"><sub><b>Figura 1.</b> Una foto de test. Piezas detectadas y tablero localizado, tablero rectificado con la base de cada pieza, y matriz final. El asterisco marca las piezas que caen cerca del borde de una casilla.</sub></p>

Trabajamos con el conjunto *Chess Pieces* v2 de Roboflow, con 2.077 fotos de 20 partidas. Lo dividimos por partidas (14 para train, 3 para validación y 3 para test) porque las fotos de una misma partida se parecen mucho. Si las hubiéramos mezclado, el test habría salido mejor de lo que toca. También buscamos fotos repetidas entre los tres grupos y no encontramos ninguna. Tomamos todas las decisiones con validación y dejamos el test para el final.

Las fotos originales tienen unos 3.000 píxeles de lado. Para buscar el tablero y las piezas las redujimos a 640×640, y después pasamos las coordenadas otra vez a la foto original. Los recortes para la CNN los sacamos de la original, para no perder detalle. El tablero rectificado mide 512×512, así que cada casilla son 64 píxeles.

## 2. Cómo lo hemos hecho

Para localizar el tablero empezamos con lo que parecía más directo, que era aplicar Canny y Hough y quedarnos con las rectas más exteriores. No funcionó en ninguna de las 20 fotos de validación que revisamos, porque la mesa y el suelo también tienen bordes rectos. Entonces nos fijamos en el color. El tablero es blanco y negro y la mesa es de madera, así que en los canales Cb y Cr se separan bien. Hicimos esa separación con Otsu y acertamos 17 de 20. Los reflejos de la mesa quedaban a medio camino entre los dos grupos, y por eso pasamos a K-means con tres clases. También añadimos una apertura para cortar las zonas por donde el tablero se unía con el fondo. Con los dos cambios llegamos a 19 de 20.

Con la máscara limpia, Hough ya encontraba los cuatro lados. Hicimos una primera homografía y buscamos con Sobel las nueve líneas de la cuadrícula para dejar fuera el marco de letras y números.

<p align="center">
  <img src="img/tablero1.png" width="23.5%" alt="Localización del tablero, paso 1">
  <img src="img/tablero2.png" width="23.5%" alt="Localización del tablero, paso 2">
  <img src="img/tablero3.png" width="23.5%" alt="Localización del tablero, paso 3">
  <img src="img/tablero4.png" width="23.5%" alt="Localización del tablero, paso 4">
</p>
<p align="center"><sub><b>Figura 2.</b> Localización del tablero. Píxeles con poco color, máscara después de la morfología, contorno exterior y zona de juego, y tablero rectificado.</sub></p>

Como detector de piezas elegimos Faster R-CNN porque es la red del Lab 8, sin la parte de máscaras, y es la que mejor entendíamos. Partimos de los pesos de COCO y la reentrenamos con una sola clase, «pieza». La comparamos con dos detectores one-stage, RetinaNet y YOLOv11n, que están pensados para trabajar en tiempo real (tabla 1). RetinaNet cometía más errores. YOLO iba casi igual de bien y era bastante más rápido, pero en una partida las piezas no cambian de sitio tan deprisa y aquí el tiempo real no hacía falta. Con Faster R-CNN teníamos suficiente, aunque tardara más (47 ms por foto). Además se dejaba menos piezas en validación (5 frente a 9), y una pieza que no se detecta ya no se puede recuperar después. En muchas fotos hay piezas capturadas encima de la mesa que no están anotadas. El detector les da poca confianza, y las descartamos con un mínimo de 0,90 elegido en validación.

<p align="center"><sub><b>Tabla 1.</b> Comparación de detectores en validación, con 7.330 piezas y confianza mínima de 0,50.</sub></p>

<div align="center">

| Detector | Falsos positivos | Piezas perdidas | AP@0,5 | F1 | ms por foto |
|:---|---:|---:|---:|---:|---:|
| **Faster R-CNN (elegido)** | **17** | **5** | **0,9996** | **0,9985** | **46,6** |
| RetinaNet | 182 | 52 | 0,9977 | 0,9842 | 31,8 |
| YOLOv11n | 7 | 9 | 0,9995 | 0,9989 | 12,7 |

</div>

Para saber qué pieza es cada una usamos una CNN entrenada desde cero, con tres bloques de convolución, ReLU y max pooling, y dos capas densas. Elegimos una red muy similar a la del ejercicio 2.6 de la colección, que también tiene una entrada de 64×64 en color y tres convoluciones de 3×3 que doblan los filtros. Las dos siguen la misma idea que LeNet y que la red que salió en el parcial. La nuestra tiene el doble de filtros (32, 64 y 128) porque no distingue 4 clases sino 12, los seis tipos de pieza en los dos colores, y algunas se parecen mucho.

Las clases están muy desequilibradas. Los peones son la mitad de las piezas y las damas solo un 5 %. Una red que fallara todas las damas aún tendría cerca de un 95 % de accuracy, y por eso elegimos el modelo con el macro-F1. Hace la media del F1 de cada clase, así que las damas cuentan tanto como los peones.

El macro-F1 sirve para elegir el modelo, pero no cambia lo que aprende la red. En train también es muy importante tener en cuenta el desequilibrio. Nosotros entrenamos con cross-entropy, donde cada recorte pesa igual y los peones dominan. Lo adecuado habría sido probar también la focal loss, que es la que usa RetinaNet. Baja el peso de los ejemplos que la red ya acierta con seguridad, que aquí serían sobre todo peones, y permite dar más peso a las clases con pocas piezas.

Probamos también data augmentation. Redujo el sobreajuste, pero en validación quedó prácticamente igual (62 errores frente a 59 de 7.330) y nos quedamos con el modelo sin ella.

Para colocar cada pieza en su casilla probamos primero con el centro de cada caja, pero la homografía solo es correcta en el plano del tablero y el centro de una pieza alta está por encima. Muchas acababan en la casilla de detrás. Por eso usamos el punto medio de la base de la caja, que es donde la pieza toca el tablero. Las piezas que quedan fuera del tablero se descartan.

## 3. Comentario sobre el recorte cuadrado

En la presentación, Pablo nos comentó que en los recortes de la CNN se pueden colar otras piezas, y que podríamos haber rellenado con píxeles negros. Nos pareció una buena observación y queremos dejar constancia de ella en el informe.

Lo que hicimos nosotros fue coger un cuadrado centrado en la caja, con el lado mayor más un 10 %, y reducirlo a 64×64. Las cajas son más altas que anchas y así la pieza no se deforma. Los lados se llenan con lo que hay en la foto, sin tapar nada. De media, la mitad del recorte queda fuera de la caja, y ahí es donde aparecen las piezas vecinas. Solo hay píxeles negros cuando el cuadrado se sale de la foto. En la prueba con data augmentation también los había, porque al girar o desplazar el recorte quedan huecos y `RandomAffine` los rellena con negro, pero ese modelo no es el que elegimos.

<table align="center">
  <tr>
    <td align="center" width="20%"><img src="img/vecina_real.png" alt="Lo que hicimos"></td>
    <td align="center" width="20%"><img src="img/vecina_negro.png" alt="Con relleno negro"></td>
    <td align="center" width="20%"><img src="img/tapada_real.png" alt="Pieza tapada por otra"></td>
    <td align="center" width="20%"><img src="img/tapada_negro.png" alt="Con relleno negro"></td>
    <td align="center" width="20%"><img src="img/aug.png" alt="Data augmentation"></td>
  </tr>
  <tr>
    <td align="center"><sub>(a) Lo que hicimos</sub></td>
    <td align="center"><sub>(b) Con relleno negro</sub></td>
    <td align="center"><sub>(c) Pieza tapada por otra</sub></td>
    <td align="center"><sub>(d) Con relleno negro</sub></td>
    <td align="center"><sub>(e) Data augmentation</sub></td>
  </tr>
</table>
<p align="center"><sub><b>Figura 3.</b> Los recortes (a) y (c) son como los que usamos. Los (b) y (d) son los mismos con relleno negro, que no llegamos a probar. En (b) desaparece la pieza de al lado, pero en (d) no, porque está dentro de la caja. En (e) se ven los bordes negros de la data augmentation.</sub></p>

Lo que podríamos haber probado es recortar solo la caja y rellenar los lados con negro, para que la red no viera a las vecinas. Habría que tener en cuenta que el negro se parece al color de las piezas negras. Otra opción era rellenar con el color medio de train, que después de normalizar vale cero. Para saber si alguna mejora nuestro recorte tendríamos que haber entrenado la misma CNN con cada relleno y compararlas en validación.

## 4. Resultados en test

<p align="center"><sub><b>Tabla 2.</b> Resultados en test, con 316 fotos y 6.277 piezas. Una caja se cuenta como correcta si su IoU con la anotada es de 0,5 o más.</sub></p>

<div align="center">

|   | Precisión | Recall | F1 | Accuracy | Macro-F1 |
|:---|---:|---:|---:|---:|---:|
| Detector | 0,9994 | 0,9989 | 0,9991 |  |  |
| Detector y filtro del tablero | 0,9995 | 0,9683 | 0,9837 |  |  |
| CNN con las cajas anotadas |  |  |  | 0,9890 | 0,9789 |
| CNN con las cajas del detector |  |  |  | 0,9849 | 0,9681 |
| **Sistema completo (tipo y color correctos)** | **0,9845** | **0,9538** | **0,9689** |  |  |

</div>

El detector y la CNN funcionaron bien por separado. Lo que más baja al juntarlo todo es el recall, y la bajada viene del filtro del tablero (tabla 2). La CNN pierde un poco con las cajas del detector, que no encuadran las piezas igual que las anotadas con las que la entrenamos. En la matriz de confusión (figura 4) se ve que casi todo está en la diagonal y que el color casi nunca falla.

<p align="center">
  <img src="img/confusion.png" width="50%" alt="Matriz de confusión 1">
</p>
<p align="center"><sub><b>Figura 4.</b> Matriz de confusión de la CNN en test con las cajas anotadas.</sub></p>

El sistema da la matriz de 8×8 en 306 de las 316 fotos. El conjunto de datos no dice en qué casilla está cada pieza, así que no hay un porcentaje de casillas correctas y validamos las matrices visualmente, como pedía el guion. Solo en 5 fotos el sistema puso dos piezas en la misma casilla, y en ese caso se queda la que tiene más confianza.

## 5. Errores y qué hemos aprendido

La mayoría de los errores vienen de la localización del tablero. En 10 de las 316 fotos el sistema no lo encontró. En el caso que analizamos, un reflejo une el tablero con el borde de la imagen y, al quitar lo que toca el borde, se borra todo. En otras fotos Hough elige una recta equivocada, el contorno sale más pequeño y perdemos piezas que estaban bien detectadas. Así se pierden 192 piezas, más que por cualquier otro motivo. En la figura 5 hay un ejemplo de cada caso. En la revisión de 20 fotos de test, 18 estaban bien, y mirando solo esa etapa parecía casi resuelta. Con esto aprendimos que hay que evaluar el sistema entero, porque un fallo pequeño al principio afecta a todo lo que viene después.

<p align="center">
  <img src="img/error1.png" width="23.5%" alt="Fallo del tablero 1">
  <img src="img/error2.png" width="23.5%" alt="Fallo del tablero 2">
  <img src="img/error3.png" width="23.5%" alt="Fallo del tablero 3">
  <img src="img/error4.png" width="23.5%" alt="Fallo del tablero 4">
</p>
<p align="center"><sub><b>Figura 5.</b> Fallos del tablero en test. En las tres primeras imágenes el contorno está mal, la cuadrícula no coincide con las casillas y la matriz sale mal. En la última el reflejo impide encontrar el tablero.</sub></p>

El filtro que descarta lo que cae fuera del tablero tampoco ayudó como esperábamos. Lo pusimos para quitar las piezas capturadas que detectara el sistema. Con la confianza mínima de 0,90 el detector ya casi no daba ninguna, y el filtro acabó quitando sobre todo piezas buenas, las que quedaban fuera de un contorno mal calculado.

La CNN se equivocó en 92 piezas con las cajas del detector, y en 90 de ellas el color estaba bien. Lo que le cuesta es la forma. Confunde sobre todo rey y dama, que solo se diferencian en la parte de arriba. También falla cuando una pieza tapa a otra, porque clasifica la que más se ve. El relleno negro ayudaría con las vecinas, pero no en este caso.

El detector solo se dejó 7 piezas, todas detrás de otras más altas. Es el límite de usar una sola foto.

La principal limitación es que todas las fotos son del mismo tablero y la misma mesa. La separación por color aprovecha que la mesa es de madera, y con una mesa blanca o gris habría que buscar otra cosa.

A partir de estos errores, las mejoras que proponemos son, por orden:

1. Comprobar que las nueve líneas encajan en el tablero rectificado y avisar si no es así, en vez de dar una matriz mala.
1. Usar watershed para separar el tablero de los reflejos.
1. Entrenar la CNN con focal loss, con los distintos rellenos y con recortes de las cajas del detector.
1. Aprovechar que solo hay un rey de cada color para corregir confusiones con la dama.

El código está en este repositorio, con un notebook por etapa:

| Etapa | Notebook |
|:---:|:---|
| 1 | [Datos y particiones](01_datos_particiones.ipynb) |
| 2 | [Clasificación de piezas con la CNN](02_cnn_clasificacion.ipynb) |
| 3 | [Localización del tablero](03_tablero_localizacion.ipynb) |
| 4 | [Detector de piezas](04_detector_piezas.ipynb) |
| 5 | [Integración del sistema](05_integracion.ipynb) |

La partición se genera en el primero (semilla 42). Datos de [Roboflow Universe](https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2) con licencia CC BY 4.0. Pesos iniciales de los detectores entrenados con COCO, de torchvision y Ultralytics. Hemos usado herramientas de IA como apoyo en el código y en la redacción.

## 6. Cómo hemos trabajado y conclusión

Nuestra forma de trabajar ha sido completamente conjunta. No nos repartimos las etapas. Quedábamos en la sala de estudio y avanzábamos poco a poco, entendiendo lo que íbamos haciendo. Primero pensábamos qué métodos de teoría podían servir para cada parte y después intentábamos aplicarlos al proyecto. Para acabar de escribir el código nos ayudamos de herramientas de inteligencia artificial. Lo más importante para nosotros era no avanzar hasta haber entendido todo el código que nos habían generado.

A veces tocaba hacer una especie de ingeniería inversa con lo que nos proponía la IA, para saber qué hacía y por qué. Eso también hizo que dejáramos fuera muchas cosas, porque no las entendíamos. Otras veces nos replanteábamos cómo habíamos enfocado una parte y cambiábamos el método por otro que entendíamos mejor con lo aprendido en clase.

Estamos seguros de que el sistema podría haber mejorado mucho con más implementaciones y más experimentos. Como se ha podido ver, no son los métodos más nuevos ni el estado del arte. Preferimos quedarnos con lo que podíamos comprender y, sobre todo, entender el porqué de lo que estábamos haciendo.

Ha sido un trabajo muy completo y hemos aprendido mucho, porque nos ha hecho tocar casi todo lo que hemos visto en teoría. En la etapa 3 usamos la visión por computador más clásica, con color, morfología, Hough y homografías, y fue la parte que más nos costó. Ahí no teníamos ninguna anotación del tablero, y nos dimos cuenta de que no todo se tiene que resolver con una red. En las otras etapas trabajamos con deep learning. También aprendimos a tratar una base de datos en formato COCO, que se usa mucho. En la etapa 5 tocó juntarlo todo, y ahí vimos que cada parte arrastra los fallos de las anteriores. Durante el curso habíamos visto cada tema por separado, y aquí tuvimos que decidir nosotros cuál usar y por qué.
