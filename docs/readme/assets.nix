# Only public US Reports sources and browser dependencies enter the store.
# The publisher separately verifies the recognizer and language model.
{ pkgs, interface, wasm }:
let
  opinion = volume: page: hash: pkgs.fetchurl {
    url = "https://tile.loc.gov/storage-services/service/ll/usrep/usrep${volume}/usrep${volume}${page}/usrep${volume}${page}.pdf";
    inherit hash;
  };
  brown = opinion "347" "483" "sha256-cCEHSWHP/a/d2sB8JcayHGponR/xGJZvW1O7OkgWPsE=";
  miranda = opinion "384" "436" "sha256-MedmaFO4ty8nk9pQaBRVL8rukfvbStFi+GaaDiQZ4ZM=";
  pdfjs = pkgs.fetchurl {
    url = "https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-6.5.438.tgz";
    hash = "sha256-dGGu/NJ8TvDddvnKV2DwlGbraz+TRDJnDBITLns9b6o=";
  };
in pkgs.runCommand "ocrz-demo" {
  nativeBuildInputs = [ pkgs.poppler-utils pkgs.nodejs ];
} ''
  mkdir "$out"
  for name in miranda brown; do
    case "$name" in
      miranda) pdf=${miranda} ;;
      brown) pdf=${brown} ;;
    esac
    pdftoppm -q -f 1 -l 2 -scale-to 1900 -gray "$pdf" "$name"
    node ${./raster-pdf.mjs} "$name"-*.pgm > "$out/$name.pdf"
    test "$(pdfinfo "$out/$name.pdf" | awk '/^Pages:/ {print $2}')" = 2
    test -z "$(pdftotext "$out/$name.pdf" - | tr -d '[:space:]')"
  done
  tar xf ${pdfjs} package/build/pdf.min.mjs package/build/pdf.worker.min.mjs package/LICENSE
  cp package/build/*.mjs "$out/"
  cp package/LICENSE "$out/pdfjs-license"
  cp ${interface}/elm.min.js ${interface}/elm-notices ${wasm}/ocrz.wasm "$out/"
''
