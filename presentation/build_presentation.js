// Genera la presentación autocontenida a partir de slides.src.html.
// Sustituye cada src="../report/figures/X.png" por la imagen en base64 (data URI), de modo que
// el HTML final funcione sin conexión y sin depender de la estructura de carpetas.
//
//   node presentation/build_presentation.js
const fs = require("fs");
const path = require("path");

const here = __dirname;
const srcPath = path.join(here, "slides.src.html");
const outPath = path.join(here, "Presentacion_DAE_microscopia.html");

let html = fs.readFileSync(srcPath, "utf8");
let count = 0;
html = html.replace(/src="(\.\.\/report\/figures\/[^"]+\.png)"/g, (_, rel) => {
  const file = path.resolve(here, rel);
  if (!fs.existsSync(file)) throw new Error(`Falta la figura: ${file}`);
  count += 1;
  return `src="data:image/png;base64,${fs.readFileSync(file).toString("base64")}"`;
});
html = html.replace(/<!-- Fuente de la presentación\.[\s\S]*?-->\n/, "");

fs.writeFileSync(outPath, html, "utf8");
const mb = (fs.statSync(outPath).size / 1e6).toFixed(1);
console.log(`Presentación generada: ${outPath} (${count} imágenes, ${mb} MB)`);
