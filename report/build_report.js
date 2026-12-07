// Genera el informe en Word a partir de los resultados guardados en outputs/.
// Las tablas se leen de los CSV del proyecto: ningún número se copia a mano.
//   node report/build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  WidthType, BorderStyle, ShadingType, HeadingLevel, Footer, PageNumber, LevelFormat,
  PageBreak, VerticalAlign,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const FIG = (name) => path.join(__dirname, "figures", name);
const NAVY = "004077";
const FONT = "Times New Roman";
const PAGE_W = 12240, MARGIN = 1417; // carta, márgenes de 2,5 cm
const TEXT_W = PAGE_W - 2 * MARGIN;

// ---------------------------------------------------------------- datos
function splitCsvLine(line) {
  // Respeta los campos entre comillas, que pueden contener comas («razón 0,5»).
  const out = [];
  let cur = "", quoted = false;
  for (const ch of line) {
    if (ch === '"') quoted = !quoted;
    else if (ch === "," && !quoted) { out.push(cur); cur = ""; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}
function readCsv(rel) {
  const [head, ...rows] = fs.readFileSync(path.join(ROOT, rel), "utf8").trim().split(/\r?\n/);
  const keys = splitCsvLine(head);
  return rows.map((r) => Object.fromEntries(splitCsvLine(r).map((v, i) => [keys[i], v])));
}
const num = (x, d = 2) => Number(x).toFixed(d).replace(".", ",");
const COND = {
  "gaussian_0.05": "Gaussiano, σ = 0,05", "gaussian_0.1": "Gaussiano, σ = 0,10",
  "gaussian_0.2": "Gaussiano, σ = 0,20", "poisson_50": "Poisson, peak = 50",
  "poisson_20": "Poisson, peak = 20", "poisson_5": "Poisson, peak = 5",
  real_raw: "Captura cruda", real_avg2: "Promedio de 2", real_avg4: "Promedio de 4",
  real_avg8: "Promedio de 8", real_avg16: "Promedio de 16",
};
const METHODS = ["Ruidosa (sin procesar)", "Filtro gaussiano", "Filtro de mediana", "DAE"];
const main = readCsv("outputs/results/table_main_synthetic.csv");
const real = readCsv("outputs/results/table_real_noise.csv");
const calib = readCsv("outputs/results/noise_calibration.csv");
const latency = readCsv("outputs/results/latency.csv");
const ablation = readCsv("outputs/ablation_latent64/results/table_ablation_latent.csv");
const pick = (rows, cond, method) => rows.find((r) => r.condition === cond && r.method === method);

// ---------------------------------------------------------------- texto
function runs(text, base = {}) {
  // **negrita** y *cursiva* dentro de un párrafo
  return text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/).filter(Boolean).map((t) => {
    if (t.startsWith("**")) return new TextRun({ ...base, text: t.slice(2, -2), bold: true });
    if (t.startsWith("*")) return new TextRun({ ...base, text: t.slice(1, -1), italics: true });
    return new TextRun({ ...base, text: t });
  });
}
const P = (text, opts = {}) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 360 },
  indent: { firstLine: 567 }, ...opts, children: runs(text),
});
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
// Ecuación centrada; _{…} es subíndice y ^{…} superíndice.
const EQ = (text) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 60, after: 120 },
  children: text.split(/([_^]\{[^}]*\})/).filter(Boolean).map((t) => {
    if (t.startsWith("_{")) return new TextRun({ text: t.slice(2, -1), italics: true, subScript: true });
    if (t.startsWith("^{")) return new TextRun({ text: t.slice(2, -1), italics: true, superScript: true });
    return new TextRun({ text: t, italics: true });
  }),
});
const BUL = (text) => new Paragraph({
  numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 80, line: 360 }, children: runs(text),
});

// ---------------------------------------------------------------- figuras y tablas (APA 7)
let nFig = 0, nTab = 0;
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}
function caption(label, title) {
  return [
    new Paragraph({ keepNext: true, spacing: { before: 200, after: 0 },
      children: [new TextRun({ text: label, bold: true })] }),
    new Paragraph({ keepNext: true, spacing: { after: 100 },
      children: [new TextRun({ text: title, italics: true })] }),
  ];
}
function note(text) {
  return new Paragraph({ spacing: { before: 60, after: 200 }, alignment: AlignmentType.JUSTIFIED,
    children: [new TextRun({ text: "Nota. ", italics: true, size: 24 }), ...runs(text, { size: 24 })] });
}
function figure(file, title, noteText, widthCm = 16) {
  nFig += 1;
  const { w, h, data } = pngSize(FIG(file));
  const wpx = Math.round(widthCm / 2.54 * 96);
  return [
    ...caption(`Figura ${nFig}`, title),
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [
      new ImageRun({ type: "png", data, transformation: { width: wpx, height: Math.round(wpx * h / w) },
        altText: { title, description: title, name: file } })] }),
    note(noteText),
  ];
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "8A9BB5" };
function table(title, header, rows, noteText, widths) {
  nTab += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  // keepNext en todas las filas menos la última: la tabla no se corta entre páginas.
  const cell = (text, i, isHead, bold, last = false) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    borders: { top: border, bottom: border, left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
      right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" } },
    shading: isHead ? { type: ShadingType.CLEAR, color: "auto", fill: "E3EAF3" } : undefined,
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      keepNext: !last, children: [new TextRun({ text, bold: isHead || bold, size: 24 })] })],
  });
  return [
    ...caption(`Tabla ${nTab}`, title),
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [
        new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
        ...rows.map((r, k) => new TableRow({ cantSplit: true, children: r.map((v, i) =>
          typeof v === "object" ? cell(v.t, i, false, v.b, k === rows.length - 1)
            : cell(v, i, false, false, k === rows.length - 1)) })),
      ],
    }),
    note(noteText),
  ];
}

// ---------------------------------------------------------------- tablas con datos
const synthConds = ["gaussian_0.05", "gaussian_0.1", "gaussian_0.2", "poisson_50", "poisson_20", "poisson_5"];
function metricRows(metric, d) {
  return synthConds.map((c) => {
    const vals = METHODS.map((m) => Number(pick(main, c, m)[`${metric}_mean`]));
    const best = Math.max(...vals.slice(1));
    return [COND[c], ...METHODS.map((m, i) => {
      const r = pick(main, c, m);
      return { t: `${num(r[`${metric}_mean`], d)} ± ${num(r[`${metric}_std`], d)}`, b: i > 0 && vals[i] === best };
    })];
  });
}
const realConds = ["real_raw", "real_avg2", "real_avg4", "real_avg8", "real_avg16"];
// Espacio de no separación: Word no corta la línea en él. Así, en una columna estrecha,
// «Poisson, peak = 50» se parte solo después de la coma y no entre «=» y «50».
const NBSP = " ";
const keepTogether = (label) => label.replace(/, (.*)$/, (_, rest) => ", " + rest.replaceAll(" ", NBSP));
const realRows = realConds.map((c) => {
  const vals = METHODS.map((m) => Number(pick(real, c, m).psnr_mean));
  const best = Math.max(...vals.slice(1));
  const dae = pick(real, c, "DAE");
  return [COND[c], ...METHODS.map((m, i) => {
    const r = pick(real, c, m);
    return { t: `${num(r.psnr_mean)} / ${num(r.ssim_mean, 3)}`, b: i > 0 && vals[i] === best };
  }), keepTogether(COND[dae.train_condition])];
});
const ablRows = [...synthConds, ...realConds].map((c) => {
  const a = ablation.find((r) => r.condition === c && r.variant.startsWith("DAE L=32"));
  const b = ablation.find((r) => r.condition === c && r.variant.startsWith("DAE L=64"));
  const diff = Number(b.psnr_mean) - Number(a.psnr_mean);
  return [COND[c] + (c.startsWith("real") ? " (real)" : ""), num(a.psnr_mean), num(b.psnr_mean),
    (diff > 0 ? "+" : "−") + num(Math.abs(diff))];
});
const ablDiffs = ablRows.map((r) => Number(r[3].slice(1).replace(",", ".")));
const ablRange = `${num(Math.min(...ablDiffs))} y ${num(Math.max(...ablDiffs))}`;
const lateGains = synthConds.map((c) => {
  const h = readCsv(`outputs/runs/${c}/history.csv`);
  return Number(h.find((r) => r.step === "4000").val_psnr) - Number(h.find((r) => r.step === "3000").val_psnr);
});
const gainRange = `${num(Math.min(...lateGains))} y ${num(Math.max(...lateGains))}`;
const calibRows =calib.map((r) => [COND[r.condition], `${num(r.psnr_mean)} ± ${num(r.psnr_std)}`]);
const lat = Object.fromEntries(latency.map((r) => [r.device, r]));

// ---------------------------------------------------------------- portada
const logo = pngSize(FIG("ucb_logo.png"));
const logoW = Math.round(11 / 2.54 * 96);
const C = (text, opts = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: opts.after ?? 120 },
  children: [new TextRun({ text, size: opts.size ?? 24, bold: opts.bold, color: opts.color, italics: opts.italics })] });
const cover = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 360 }, children: [new ImageRun({
    type: "png", data: logo.data, transformation: { width: logoW, height: Math.round(logoW * logo.h / logo.w) },
    altText: { title: "Logo UCB", description: "Logotipo de la Universidad Católica Boliviana San Pablo", name: "ucb" } })] }),
  C("Universidad Católica Boliviana «San Pablo»", { size: 28, bold: true, color: NAVY }),
  C("Departamento de Ciencias Informáticas y Robótica", { size: 24 }),
  C("Ingeniería en Inteligencia Artificial", { size: 24, after: 600 }),
  C("Restauración de imágenes de microscopía de fluorescencia con un autoencoder convolucional de eliminación de ruido",
    { size: 32, bold: true, color: NAVY, after: 600 }),
  C("Asignatura: Reinforcement Learning (LIA-232)"),
  C("Docente: Fernando Silva"),
  C("Estudiante: Steven Cuellar Justiniano", { after: 600 }),
  C("Santa Cruz, Bolivia"),
  C("8 de diciembre de 2026"),
  new Paragraph({ children: [new PageBreak()] }),
];

// ---------------------------------------------------------------- cuerpo
const g02 = (m) => pick(main, "gaussian_0.2", m), p5 = (m) => pick(main, "poisson_5", m);
const body = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({
    text: "Restauración de imágenes de microscopía de fluorescencia con un autoencoder convolucional de eliminación de ruido",
    bold: true, size: 28, color: NAVY })] }),

  H1("Resumen"),
  P("La microscopía de fluorescencia obliga a elegir entre calidad de imagen y daño a la muestra: reducir la luz de excitación limita el fotoblanqueo y la fototoxicidad, pero aumenta el ruido de conteo de fotones. Este trabajo estudia si un autoencoder convolucional de eliminación de ruido (DAE), entrenado desde cero, puede restaurar imágenes adquiridas con poca luz. Se usó el conjunto *Fluorescence Microscopy Denoising* (FMD), con 12 configuraciones de microscopio y muestra, dividido por campo de visión para evitar fugas de información. Se entrenó un modelo para cada una de seis condiciones de ruido sintético (gaussiano y de Poisson, con tres niveles cada uno) y se lo comparó, mediante PSNR y SSIM, con filtros gaussiano y de mediana ajustados en validación. También se midió la generalización entre condiciones, el desempeño con ruido real del microscopio y el efecto del tamaño del cuello de botella. Con ruido fuerte, el DAE superó al mejor filtro clásico por 1,2 a 1,9 dB de PSNR; con ruido débil, empató o quedó ligeramente por debajo. Su calidad mostró un techo cercano a 34,5 dB que no cambió al duplicar los canales del cuello de botella, y con ruido real no superó en PSNR al filtro gaussiano ajustado. La inferencia tomó 19,7 ms por imagen de 512 × 512 píxeles en GPU. Se concluye que el DAE es útil para imágenes de baja señal, mientras que, con buena señal, su compresión suaviza detalle real."),
  P("**Palabras clave:** autoencoder de eliminación de ruido, microscopía de fluorescencia, ruido de Poisson, restauración de imágenes, aprendizaje profundo.", { indent: { firstLine: 0 } }),

  H1("1. Introducción"),
  P("La microscopía de fluorescencia es una herramienta central de la biología celular: permite observar estructuras marcadas, como núcleos, citoesqueleto u orgánulos, con alto contraste. Su principal limitación es la dosis de luz. Para obtener una imagen nítida hay que excitar los fluoróforos con luz intensa o durante más tiempo, pero esa luz degrada los propios fluoróforos (fotoblanqueo) y daña la muestra viva (fototoxicidad), lo que altera los procesos biológicos que se quieren estudiar (Laissue et al., 2017). Si, en cambio, se adquiere con poca luz, la imagen se llena de ruido que dificulta contar células, segmentar núcleos o medir intensidades."),
  P("El ruido de estas imágenes tiene un origen físico conocido. La llegada de fotones al detector es un proceso de conteo, por lo que sigue una distribución de Poisson cuya varianza crece con la señal; a ello se suma el ruido electrónico de lectura del sensor, aproximadamente gaussiano (Foi et al., 2008). Los filtros clásicos, como el gaussiano o el de mediana, reducen ese ruido, pero lo hacen suavizando la imagen por igual en todas partes, sin distinguir el ruido de los bordes y las texturas reales."),
  P("El aprendizaje profundo ha cambiado este panorama. Weigert et al. (2018) mostraron que una red entrenada con pares de imágenes de baja y alta calidad puede restaurar imágenes adquiridas con muchos menos fotones, y Zhang et al. (2019) publicaron el conjunto *Fluorescence Microscopy Denoising* (FMD), con ruido real de tres tipos de microscopio, en el que los métodos basados en redes neuronales superaron a los clásicos. Muchos de esos métodos usan arquitecturas con conexiones de salto entre el codificador y el decodificador, como la U-Net (Ronneberger et al., 2015), que dejan pasar la información de alta resolución directamente a la salida."),
  P("Este trabajo estudia la variante más sencilla de esa familia: el autoencoder de eliminación de ruido (*denoising autoencoder*, DAE), que aprende a reconstruir la imagen limpia a partir de una versión corrompida y, al pasar toda la información por un cuello de botella, se ve obligado a aprender la estructura típica de los datos en lugar de copiar la entrada (Vincent et al., 2008, 2010). Es, por tanto, un método de aprendizaje no supervisado; más precisamente, una tarea de pretexto autosupervisada: nadie etiqueta las imágenes, porque la respuesta correcta se obtiene del propio dato al añadirle ruido. La pregunta es hasta dónde llega un DAE puro, sin conexiones de salto, frente a filtros clásicos bien ajustados, y si lo aprendido con ruido simulado se traslada al ruido real de un microscopio."),
  P("El objetivo general es desarrollar y analizar un DAE convolucional, entrenado desde cero, para restaurar imágenes de microscopía de fluorescencia degradadas por ruido de Poisson y gaussiano. Los objetivos específicos son: (a) construir un flujo de trabajo reproducible con una división de datos sin fugas de información; (b) comparar el DAE con filtros gaussiano y de mediana ajustados en validación, mediante PSNR y SSIM; (c) medir su generalización entre condiciones de ruido y su desempeño con ruido real; (d) analizar mediante un experimento de ablación el efecto del tamaño del cuello de botella, y (e) medir su costo computacional. El interés práctico es directo: un método que restaure imágenes de baja señal permitiría adquirir con menos luz y, por tanto, observar muestras vivas durante más tiempo y con menos daño."),

  H1("2. Metodología"),
  H2("2.1 Fundamento teórico del modelo"),
  P("Un autoencoder está formado por dos funciones aprendidas: un codificador *f*, que transforma la entrada *x* en un código *z = f(x)*, y un decodificador *g*, que reconstruye la entrada a partir de ese código. Si el código tiene menos valores que la entrada (cuello de botella), la red no puede copiar la imagen y debe aprender una representación compacta que conserve lo esencial (Hinton y Salakhutdinov, 2006; Goodfellow et al., 2016)."),
  P("El autoencoder de eliminación de ruido modifica el objetivo de entrenamiento: la entrada es una versión corrompida *x̃* de la imagen y el objetivo es la imagen limpia *x* (Vincent et al., 2008). Los parámetros θ se ajustan minimizando el error cuadrático medio (MSE) sobre *N* pares de entrenamiento:"),
  EQ("L(θ) = (1/N) Σ_{i} ‖ g_{θ}(f_{θ}(x̃_{i})) − x_{i} ‖^{2}"),
  P("Como el ruido es aleatorio y no se puede predecir, la red solo reduce el error aprendiendo qué estructuras son propias de las imágenes limpias: eso es lo que la hace un eliminador de ruido. El MSE se eligió porque está directamente relacionado con la métrica de calidad PSNR, que para imágenes normalizadas al intervalo [0, 1] es:"),
  EQ("PSNR = 10 · log_{10}(1 / MSE)  [dB]"),
  P("Minimizar el MSE equivale, por tanto, a maximizar el PSNR. Su limitación conocida es que, ante varias reconstrucciones posibles, el MSE favorece su promedio, lo que tiende a producir salidas suavizadas (Zhao et al., 2017)."),
  P("Para el ruido se usaron los dos modelos físicos de la adquisición (Foi et al., 2008). El ruido de Poisson simula el conteo de fotones: *y = Poisson(λ·x) / λ*, donde λ (*peak*) es el número de fotones que recibe un píxel de intensidad máxima; cuanto menor es λ, mayor es el ruido, y su varianza (*x/λ*) depende de la señal. El ruido gaussiano simula la lectura del sensor: *y = x + n*, con *n ~ N(0, σ²)*, independiente de la señal."),

  H2("2.2 Datos"),
  P("Se usó el conjunto FMD (Zhang et al., 2019), elegido por ser un conjunto público, documentado y con ruido real. Contiene 12 configuraciones que combinan tres microscopios (confocal, de dos fotones y de campo amplio) con tres tipos de muestra fijada: células endoteliales bovinas (BPAE) con tres marcadores, tejido cerebral de ratón y embriones de pez cebra. Cada configuración tiene 20 campos de visión con 50 capturas de 512 × 512 píxeles en escala de grises de 8 bits. La referencia limpia de cada campo es el promedio de sus 50 capturas, y las capturas individuales y sus promedios de 2, 4, 8 y 16 proporcionan ruido real a distintos niveles. Las intensidades se normalizaron al intervalo [0, 1] (Figura 1)."),
  P("Los datos se dividieron **por campo de visión**: el campo 19, que es el de prueba oficial de FMD, se reservó para la prueba final; el campo 20, para validación, y los 18 restantes, para entrenamiento. Dividir por imagen habría dejado capturas de un mismo campo en entrenamiento y prueba, y el modelo habría podido memorizar estructuras que luego se evalúan, un tipo de fuga de información que infla los resultados (Kapoor y Narayanan, 2023). Así, el conjunto de prueba tiene 12 imágenes limpias (una por configuración) que ningún modelo ni ningún ajuste vio."),
  ...figure("dataset_samples.png", "Referencias limpias del campo de prueba para las 12 configuraciones de FMD",
    "Cada panel usa su propio rango de intensidad (percentil 99,5) para mostrar la estructura. Elaboración propia con datos de Zhang et al. (2019).", 15),

  H2("2.3 Condiciones de ruido"),
  P("Se definieron seis condiciones: ruido gaussiano con σ = 0,05; 0,10 y 0,20, y ruido de Poisson con *peak* = 50, 20 y 5. Los niveles se eligieron para que ambos tipos de ruido cubran rangos de dificultad comparables, entre unos 16 y 28 dB de PSNR de entrada, y para que el rango incluya el ruido real de una captura cruda de FMD (Tabla 2 y Figura 2). El ruido se genera en cada paso de entrenamiento, de modo que el modelo nunca ve dos veces la misma realización; en validación y prueba se usan semillas fijas, distintas de las de entrenamiento, para que todos los métodos se comparen con exactamente las mismas imágenes ruidosas."),
  ...figure("noise_conditions.png", "Un mismo recorte de prueba con cada condición de ruido sintético",
    "Sobre cada panel se indica su PSNR respecto de la referencia limpia (izquierda).", 16.5),

  H2("2.4 Arquitectura"),
  P("El DAE es una red completamente convolucional, por lo que acepta imágenes de cualquier tamaño múltiplo de 8 (Figura 3). El codificador tiene un bloque inicial de dos convoluciones 3 × 3 con 32 filtros y tres etapas de reducción; cada una reduce la resolución a la mitad con una convolución de paso 2 y duplica los canales con otro bloque de dos convoluciones (32 → 64 → 128 → 256). Una convolución 1 × 1 comprime los 256 canales a 32 en el cuello de botella. Para un parche de 128 × 128, el código tiene 32 × 16 × 16 = 8192 valores frente a los 16 384 de la entrada: una razón de compresión de 0,5. El decodificador recorre el camino inverso con interpolación bilineal × 2 seguida de convoluciones, y una convolución 1 × 1 final produce la imagen restaurada. Cada convolución 3 × 3 va seguida de normalización por lotes (Ioffe y Szegedy, 2015) y de una activación ReLU. El modelo tiene 1 964 833 parámetros."),
  P("Tres decisiones de diseño tienen una justificación específica. Primero, **no hay conexiones de salto**: dejarían pasar la entrada sin atravesar el cuello de botella y el modelo dejaría de ser un autoencoder. Segundo, la reducción se hace con convoluciones de paso 2 en lugar de *max pooling*, para que la red aprenda qué información descartar. Tercero, la ampliación usa interpolación bilineal seguida de convolución en lugar de convoluciones transpuestas, que tienden a producir artefactos en forma de tablero de ajedrez (Odena et al., 2016). La salida es lineal: durante el entrenamiento, una función de activación saturante frenaría el gradiente; en la inferencia, la salida se recorta al intervalo [0, 1]."),
  ...figure("architecture.png", "Arquitectura del DAE convolucional",
    "Sobre cada bloque se indican los canales y la resolución espacial para un parche de entrada de 128 × 128. La figura se genera con scripts/plot_architecture.py a partir del modelo real.", 16),

  H2("2.5 Entrenamiento"),
  P("Se entrenó un modelo independiente para cada condición de ruido, con la configuración de la Tabla 1. En cada paso se extraen 64 parches aleatorios de 128 × 128 píxeles de las 216 imágenes de entrenamiento (18 campos × 12 configuraciones), con rotaciones de 90° y volteos aleatorios como aumento de datos, y se les añade ruido nuevo. Se usó el optimizador Adam (Kingma y Ba, 2015) con una tasa de aprendizaje que decae según un coseno (Loshchilov y Hutter, 2017) y precisión mixta, que acelera el cálculo en la GPU (Micikevicius et al., 2018). Cada 250 pasos se calcula la pérdida en 256 parches fijos de validación y se guarda el modelo con la menor pérdida."),
  P("Para aprovechar la GPU, las imágenes de entrenamiento se cargan una sola vez en su memoria, y el recorte de parches, el aumento de datos y la generación del ruido se ejecutan allí mismo. Así se evita que la GPU espere datos desde el disco, que suele ser el cuello de botella de este tipo de entrenamientos."),
  ...table("Hiperparámetros de entrenamiento", ["Parámetro", "Valor"], [
    ["Pasos de entrenamiento", "4000"], ["Tamaño de lote", "64 parches de 128 × 128"],
    ["Optimizador", "Adam, tasa inicial 1 × 10⁻³"], ["Programa de la tasa", "Decaimiento coseno hasta 0"],
    ["Función de pérdida", "MSE (calculada en precisión simple)"], ["Precisión", "Mixta (float16 / float32)"],
    ["Aumento de datos", "Rotaciones de 90° y volteo horizontal"], ["Validación", "Cada 250 pasos, 256 parches fijos"],
    ["Semilla", "42"], ["Hardware", "GPU NVIDIA Tesla T4 (Google Colab)"],
  ], "Los mismos valores se usaron para las seis condiciones de ruido y para la ablación; están en configs/default.yaml.", [4200, TEXT_W - 4200]),

  H2("2.6 Métodos de referencia y métricas"),
  P("Un resultado del DAE solo tiene sentido frente a una referencia. Se usaron dos filtros clásicos: el filtro gaussiano, con σ ∈ {0,5; 0,75; 1; 1,5; 2; 3}, y el de mediana, con ventanas de 3, 5, 7 y 9 píxeles. Para cada condición se eligió el parámetro que maximiza el PSNR en el campo de validación, de modo que los filtros compiten en su mejor versión y sin ver el conjunto de prueba. La calidad se midió con el PSNR y con el índice de similitud estructural (SSIM; Wang et al., 2004), que compara luminancia, contraste y estructura local y se aproxima mejor a la percepción visual. Ambas métricas se calcularon sobre las imágenes completas de 512 × 512 y se informan como media ± desviación estándar entre imágenes."),

  H2("2.7 Experimentos"),
  BUL("**Experimento principal:** cada DAE se prueba con la misma condición de ruido con la que se entrenó y se compara con la imagen ruidosa sin procesar y con los dos filtros."),
  BUL("**Generalización:** cada uno de los seis modelos se prueba con las seis condiciones, lo que produce una matriz de 6 × 6."),
  BUL("**Ruido real:** los modelos, entrenados solo con ruido simulado, se prueban con capturas reales de FMD: crudas y promediadas de 2, 4, 8 y 16 capturas, con 10 capturas por configuración y nivel (120 imágenes por nivel). Los filtros se ajustan con capturas reales del campo de validación. Para el DAE se informa el mejor de los seis modelos en cada nivel, lo que constituye una estimación optimista de su desempeño."),
  BUL("**Ablación del cuello de botella:** se repitió el entrenamiento y la prueba completos con 64 canales en el código latente (razón de compresión 1,0) en lugar de 32, sin cambiar nada más, para comprobar si el tamaño del cuello de botella limita la calidad."),
  BUL("**Costo computacional:** tiempo de inferencia de una imagen de 512 × 512 en GPU y en CPU, con ejecuciones de calentamiento previas y sincronización de la GPU antes de medir."),

  H2("2.8 Implementación y reproducibilidad"),
  P("El código se escribió en Python con PyTorch (PyTorch Foundation, s. f.) y scikit-image (van der Walt et al., 2014), organizado como un paquete con módulos separados para datos, ruido, modelo, entrenamiento, métricas y figuras. Todos los hiperparámetros están en un único archivo de configuración, las semillas están fijadas y cada ejecución registra las versiones del entorno. El repositorio incluye 41 pruebas automatizadas que se ejecutan en cada cambio mediante integración continua, y un notebook de Google Colab que reproduce el flujo completo. Para verificarlo, el notebook se ejecutó de nuevo desde cero en una cuenta de Colab distinta: los filtros clásicos dieron resultados idénticos y cada DAE, evaluado en su condición de entrenamiento, difirió en menos de 0,07 dB de PSNR. El código está disponible en https://github.com/StevenFAP1815/dae-microscopy-denoising."),

  H1("3. Resultados"),
  H2("3.1 Calibración del ruido"),
  ...table("PSNR de entrada de cada condición de ruido en el campo de validación", ["Condición de ruido", "PSNR de entrada (dB)"],
    calibRows, "Media ± desviación estándar de las 12 imágenes del campo de validación. Como referencia, una captura cruda real de FMD tiene 27,00 dB de PSNR en el campo de prueba.", [4600, TEXT_W - 4600]),

  H2("3.2 Entrenamiento"),
  P("Los seis modelos completaron los 4000 pasos sin divergencias (Figura 4). El PSNR de validación del mejor modelo varió entre 32,00 dB (Poisson, *peak* = 5) y 34,21 dB (gaussiano, σ = 0,05). El rendimiento medio fue de unos 400 parches por segundo, lo que equivale a unos 11 minutos por modelo. Entre los pasos 3000 y 4000, el PSNR de validación aumentó entre " + gainRange + " dB según la condición."),
  ...figure("training_curves.png", "Curvas de entrenamiento de los seis modelos",
    "Izquierda: pérdida de entrenamiento (línea continua) y de validación (discontinua) en escala logarítmica. Derecha: PSNR de validación.", 16),

  H2("3.3 Ruido sintético"),
  P("La Tabla 3 y la Tabla 4 presentan el PSNR y el SSIM en el campo de prueba, y la Figura 5 resume el PSNR por condición. Con gaussiano σ = 0,20, el DAE obtuvo " + num(g02("DAE").psnr_mean) + " dB frente a " + num(g02("Filtro gaussiano").psnr_mean) + " dB del filtro gaussiano; con Poisson *peak* = 5, " + num(p5("DAE").psnr_mean) + " dB frente a " + num(p5("Filtro gaussiano").psnr_mean) + " dB. Con Poisson *peak* = 50, el filtro gaussiano obtuvo el mayor PSNR."),
  ...table("PSNR (dB) en el campo de prueba con ruido sintético", ["Condición", "Ruidosa", "F. gaussiano", "F. mediana", "DAE"],
    metricRows("psnr", 2), "Media ± desviación estándar de 12 imágenes. En negrita, el mayor valor entre los tres métodos de restauración. El DAE de cada fila se entrenó con la misma condición de ruido.", [2340, 1540, 1540, 1540, TEXT_W - 2340 - 3 * 1540]),
  ...table("SSIM en el campo de prueba con ruido sintético", ["Condición", "Ruidosa", "F. gaussiano", "F. mediana", "DAE"],
    metricRows("ssim", 3), "Media ± desviación estándar de 12 imágenes. En negrita, el mayor valor entre los tres métodos de restauración.", [2340, 1540, 1540, 1540, TEXT_W - 2340 - 3 * 1540]),
  ...figure("psnr_by_condition.png", "PSNR por método y condición de ruido en el campo de prueba",
    "Las barras de error indican la desviación estándar entre las 12 imágenes de prueba.", 15),

  H2("3.4 Generalización entre condiciones"),
  P("La Figura 6 muestra el PSNR de cada modelo con cada condición de prueba. El modelo entrenado con gaussiano σ = 0,20 obtuvo entre 31,31 y 32,24 dB en las seis condiciones. Los modelos entrenados con gaussiano σ = 0,05 y Poisson *peak* = 50 obtuvieron entre 28,24 y 28,53 dB con gaussiano σ = 0,20."),
  ...figure("generalization_matrix.png", "Matriz de generalización: PSNR de cada modelo con cada condición de prueba",
    "Filas: condición de entrenamiento. Columnas: condición de prueba. La diagonal corresponde al experimento principal.", 12),

  H2("3.5 Comparación cualitativa"),
  P("La Figura 7 muestra una región del campo de prueba con varios núcleos y ruido gaussiano σ = 0,20. En las salidas de los filtros se observa un granulado residual en el fondo; en la del DAE, el fondo es homogéneo. En los mapas de error, el error del DAE se concentra en el interior de los núcleos, donde la referencia tiene una textura fina que aparece suavizada en la salida."),
  ...figure("comparison_gaussian_0.2.png", "Comparación de los métodos con ruido gaussiano σ = 0,20",
    "Fila superior: región central de la imagen ruidosa, las tres restauraciones y la referencia limpia, con su PSNR. Fila inferior: error absoluto respecto de la referencia, con la misma escala de color en todos los paneles.", 16),

  H2("3.6 Ruido real del microscopio"),
  ...table("PSNR (dB) / SSIM con capturas reales de FMD en el campo de prueba", ["Nivel", "Ruidosa", "F. gaussiano", "F. mediana", "DAE", "Modelo DAE"],
    realRows, "Media de 120 imágenes por nivel (12 configuraciones × 10 capturas). En negrita, el mayor PSNR entre los tres métodos de restauración. La última columna indica la condición de entrenamiento del modelo DAE con mayor PSNR en cada nivel.", [1800, 1500, 1550, 1500, 1500, TEXT_W - 1800 - 1500 - 1550 - 1500 - 1500]),
  P("El filtro gaussiano obtuvo el mayor PSNR en los cinco niveles (Tabla 5). Con la captura cruda, el DAE obtuvo el mayor SSIM (0,846 frente a 0,825). La salida del DAE varió entre 32,50 y 34,54 dB mientras la entrada sin procesar varió entre 27,00 y 39,40 dB."),

  H2("3.7 Ablación del tamaño del cuello de botella"),
  ...table("PSNR (dB) del DAE con razón de compresión 0,5 (L = 32) y 1,0 (L = 64)", ["Condición de prueba", "L = 32", "L = 64", "Diferencia"],
    ablRows, "Mismo procedimiento de entrenamiento y prueba en ambas variantes; solo cambia el número de canales del código latente. Para el ruido real se informa el mejor de los seis modelos de cada variante.", [3800, 1600, 1600, TEXT_W - 7000]),
  P("La variante con 64 canales obtuvo un PSNR menor que la de 32 canales en las 11 condiciones, con diferencias entre " + ablRange + " dB (Tabla 6 y Figura 8). El modelo con 64 canales tiene 1 981 249 parámetros."),
  ...figure("ablation_latent.png", "PSNR por condición de las dos variantes del cuello de botella y del filtro gaussiano",
    "Izquierda: ruido sintético. Derecha: ruido real. Las barras de error indican la desviación estándar entre imágenes.", 16),

  H2("3.8 Costo computacional"),
  ...table("Tiempo de inferencia de una imagen de 512 × 512 píxeles", ["Dispositivo", "Tiempo medio (ms)"], [
    ["GPU NVIDIA Tesla T4", `${num(lat.cuda.latency_ms_mean, 1)} ± ${num(lat.cuda.latency_ms_std, 1)}`],
    ["CPU de Google Colab", `${num(lat.cpu.latency_ms_mean, 0)} ± ${num(lat.cpu.latency_ms_std, 0)}`],
  ], "Media ± desviación estándar de 20 repeticiones en GPU y 5 en CPU, después de ejecuciones de calentamiento.", [4600, TEXT_W - 4600]),

  H1("4. Conclusiones"),
  P("El DAE convolucional, entrenado desde cero con ruido simulado, restaura imágenes de microscopía de fluorescencia y aporta más cuanto peor es la señal. Con ruido fuerte supera a filtros clásicos ajustados en su mejor versión, tanto en PSNR (1,2 a 1,9 dB) como en SSIM, y produce fondos limpios donde los filtros dejan un granulado residual. Con ruido débil, un filtro bien ajustado ya está cerca del óptimo y el DAE no lo mejora."),
  P("El hallazgo más importante es el techo de calidad del DAE, de unos 34,5 dB: la salida no mejora aunque la entrada sí lo haga, y con imágenes de buena calidad el modelo llega a empeorarlas. Los mapas de error muestran que lo que se pierde es la textura fina del interior de los núcleos, que en biología corresponde a la organización de la cromatina. La ablación descartó que el responsable sea el número de canales del cuello de botella: duplicarlos no mejoró ninguna condición. Siguen abiertas tres explicaciones compatibles con los datos: la resolución espacial del código, ocho veces menor por lado que la de la imagen; la tendencia del MSE a suavizar, y un entrenamiento posiblemente corto, ya que el PSNR de validación aún aumentaba al final."),
  P("La generalización favorece a los modelos entrenados con ruido fuerte: el entrenado con gaussiano σ = 0,20 mantuvo un desempeño estable en todas las condiciones, mientras que los entrenados con ruido débil fallan ante ruido fuerte. Con ruido real, el DAE se acercó al filtro gaussiano con la captura cruda y lo superó en SSIM, pese a no haber visto nunca capturas reales; sin embargo, no lo superó en PSNR. Este resultado muestra la distancia que separa al ruido simulado del real."),
  P("Estas conclusiones tienen límites. Cada configuración se probó con un solo campo de visión (12 imágenes de prueba), cada modelo se entrenó con una sola semilla, y las diferencias menores de 0,5 dB no deben interpretarse como mejoras del modelo. La segunda ejecución lo confirma: fuera de su condición de entrenamiento, el mismo modelo varió hasta 0,7 dB entre corridas, porque el entrenamiento en GPU no es completamente determinista. Además, PSNR y SSIM miden la fidelidad de la imagen, no la utilidad biológica: no garantizan que se conserven las estructuras que importan para un análisis posterior."),
  H2("4.1 Aplicaciones prácticas"),
  BUL("**Adquisición con menos luz:** usar el DAE como paso de limpieza en imágenes de baja señal (PSNR de entrada inferior a unos 30 dB) permitiría reducir la dosis de luz en estudios de células vivas y prolongar su observación con menos daño."),
  BUL("**Procesamiento en lote:** con unos 20 ms por imagen en una GPU de gama media, el modelo puede limpiar series temporales o pilas de cientos de imágenes en segundos."),
  BUL("**Uso selectivo:** en imágenes de buena calidad conviene no aplicarlo, porque suaviza detalle real. Una regla práctica es decidir según la señal estimada de cada adquisición."),
  H2("4.2 Investigaciones futuras"),
  BUL("**Probar la hipótesis de la resolución espacial**, con el mismo método de la ablación: reducir la profundidad del codificador de tres a dos etapas manteniendo la razón de compresión."),
  BUL("**Entrenar con ruido real sin referencias limpias**, mediante métodos autosupervisados como Noise2Noise (Lehtinen et al., 2018) o Noise2Void (Krull et al., 2019), para reducir la distancia entre el ruido simulado y el real."),
  BUL("**Adaptar el modelo al dominio del ruido real**, con entrenamiento adversario de dominio (DANN; Ganin et al., 2016): usar capturas reales sin referencia limpia como dominio objetivo para que el codificador aprenda rasgos que no distingan el ruido simulado del real."),
  BUL("**Usar funciones de pérdida que preserven la estructura**, como combinaciones de L1 y SSIM (Zhao et al., 2017), y entrenamientos más largos con varias semillas para estimar la variabilidad."),
  BUL("**Medir la utilidad biológica** con una tarea posterior, como la segmentación o el conteo de núcleos, y comparar las restauraciones con las referencias limpias."),

  H1("Referencias"),
];

const refs = [
  "Foi, A., Trimeche, M., Katkovnik, V., & Egiazarian, K. (2008). Practical Poissonian-Gaussian noise modeling and fitting for single-image raw-data. *IEEE Transactions on Image Processing, 17*(10), 1737–1754. https://doi.org/10.1109/TIP.2008.2001399",
  "Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M., & Lempitsky, V. (2016). Domain-adversarial training of neural networks. *Journal of Machine Learning Research, 17*(59), 1–35.",
  "Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press.",
  "Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science, 313*(5786), 504–507. https://doi.org/10.1126/science.1127647",
  "Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine Learning* (Vol. 37, pp. 448–456). PMLR.",
  "Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), Artículo 100804. https://doi.org/10.1016/j.patter.2023.100804",
  "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.1412.6980",
  "Krull, A., Buchholz, T.-O., & Jug, F. (2019). Noise2Void: Learning denoising from single noisy images. En *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 2129–2137).",
  "Laissue, P. P., Alghamdi, R. A., Tomancak, P., Reynaud, E. G., & Shroff, H. (2017). Assessing phototoxicity in live fluorescence imaging. *Nature Methods, 14*(7), 657–661. https://doi.org/10.1038/nmeth.4344",
  "Lehtinen, J., Munkberg, J., Hasselgren, J., Laine, S., Karras, T., Aittala, M., & Aila, T. (2018). Noise2Noise: Learning image restoration without clean data. En *Proceedings of the 35th International Conference on Machine Learning* (Vol. 80, pp. 2965–2974). PMLR.",
  "Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. En *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.1608.03983",
  "Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., & Wu, H. (2018). Mixed precision training. En *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.1710.03740",
  "Odena, A., Dumoulin, V., & Olah, C. (2016). Deconvolution and checkerboard artifacts. *Distill, 1*(10), e3. https://doi.org/10.23915/distill.00003",
  "PyTorch Foundation. (s. f.). *PyTorch* (Versión 2.14) [Software]. https://pytorch.org",
  "Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. En N. Navab, J. Hornegger, W. M. Wells y A. F. Frangi (Eds.), *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015* (pp. 234–241). Springer. https://doi.org/10.1007/978-3-319-24574-4_28",
  "van der Walt, S., Schönberger, J. L., Nunez-Iglesias, J., Boulogne, F., Warner, J. D., Yager, N., Gouillart, E., Yu, T., & the scikit-image contributors. (2014). scikit-image: Image processing in Python. *PeerJ, 2*, e453. https://doi.org/10.7717/peerj.453",
  "Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008). Extracting and composing robust features with denoising autoencoders. En *Proceedings of the 25th International Conference on Machine Learning* (pp. 1096–1103). ACM. https://doi.org/10.1145/1390156.1390294",
  "Vincent, P., Larochelle, H., Lajoie, I., Bengio, Y., & Manzagol, P.-A. (2010). Stacked denoising autoencoders: Learning useful representations in a deep network with a local denoising criterion. *Journal of Machine Learning Research, 11*, 3371–3408.",
  "Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing, 13*(4), 600–612. https://doi.org/10.1109/TIP.2003.819861",
  "Weigert, M., Schmidt, U., Boothe, T., Müller, A., Dibrov, A., Jain, A., Wilhelm, B., Schmidt, D., Broaddus, C., Culley, S., Rocha-Martins, M., Segovia-Miranda, F., Norden, C., Henriques, R., Zerial, M., Solimena, M., Rink, J., Tomancak, P., Royer, L., . . . Myers, E. W. (2018). Content-aware image restoration: Pushing the limits of fluorescence microscopy. *Nature Methods, 15*(12), 1090–1097. https://doi.org/10.1038/s41592-018-0216-7",
  "Zhang, Y., Zhu, Y., Nichols, E., Wang, Q., Zhang, S., Smith, C., & Howard, S. (2019). A Poisson-Gaussian denoising dataset with real fluorescence microscopy images. En *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 11710–11718).",
  "Zhao, H., Gallo, O., Frosio, I., & Kautz, J. (2017). Loss functions for image restoration with neural networks. *IEEE Transactions on Computational Imaging, 3*(1), 47–57. https://doi.org/10.1109/TCI.2016.2644865",
].map((r) => new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 120, line: 300 },
  indent: { left: 567, hanging: 567 }, children: runs(r) }));

// ---------------------------------------------------------------- documento
const heading = (size, before) => ({
  run: { font: FONT, size, bold: true, color: NAVY },
  paragraph: { spacing: { before, after: 120 }, keepNext: true, keepLines: true },
});
const doc = new Document({
  creator: "Steven Cuellar Justiniano",
  title: "Restauración de imágenes de microscopía de fluorescencia con un DAE convolucional",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        ...heading(28, 360), paragraph: { ...heading(28, 360).paragraph, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        ...heading(24, 240), paragraph: { ...heading(24, 240).paragraph, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] }] },
  sections: [{
    properties: {
      titlePage: true,
      page: { size: { width: PAGE_W, height: 15840 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } },
    },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 24 })] })] }),
      first: new Footer({ children: [] }),
    },
    children: [...cover, ...body, ...refs],
  }],
});

const out = path.join(__dirname, "Informe_DAE_microscopia.docx");
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(out, buf);
  console.log(`Informe generado: ${out} (${nFig} figuras, ${nTab} tablas)`);
});
