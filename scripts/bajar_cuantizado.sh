#!/bin/bash
# Descarga la cuantización de H3 UltraLite publicada por JMD Learning (release «cuantizado-v1») y el DiT desde
# Hugging Face. Se puede volver a correr: lo que ya está completo se salta y lo cortado sigue donde quedó.
#   ./scripts/bajar_cuantizado.sh
set -euo pipefail
cd "$(dirname "$0")/.."
R="https://github.com/davrv93/h3-ultralite/releases/download/cuantizado-v1"
M=models
mkdir -p "$M/text" "$M/.partes"

bajar() {  # bajar <archivo del release> <destino>
  [ -s "$2" ] && { echo "  ya está: $2"; return; }
  echo "  bajando $1"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$2.parcial" "$R/$1"
  mv "$2.parcial" "$2"
}

echo "1/3 Cuantización de JMD Learning (lector de texto en 8 bits, ClipProj, decodificadores de video en 8 bits y de audio)"
bajar partes.txt "$M/.partes/partes.txt"
bajar SHA256SUMS "$M/SHA256SUMS"
while read -r destino archivos; do
  [ -z "$destino" ] && continue
  if [ -s "$M/$destino" ]; then echo "  ya está: $destino"; continue; fi
  for a in $archivos; do bajar "$a" "$M/.partes/$a"; done
  mkdir -p "$(dirname "$M/$destino")"
  (cd "$M/.partes" && cat $archivos) > "$M/$destino.parcial" && mv "$M/$destino.parcial" "$M/$destino"
  (cd "$M/.partes" && rm -f $archivos)
done < "$M/.partes/partes.txt"

echo "2/3 Verificando (SHA-256)"
(cd "$M" && shasum -a 256 -c SHA256SUMS)

echo "3/3 DiT turbo Q3_K_M (8,1 GB) desde Hugging Face (ChrisColeTech/minimax-h3-turbo-GGUF)"
for try in $(seq 1 50); do
  .venv/bin/python -m h3ul.fetch dit && break
  echo "  reintento $try en 30 s"; sleep 30
done
echo "Listo. Abre el estudio con:  .venv/bin/python -m h3ul.server --port 8790   →  http://127.0.0.1:8790"
