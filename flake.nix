{
  description = "ocrz: optical character recognition engine in Zig";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        pname = "ocrz";
        version = "0.1.0";
        zigPkg = pkgs.zig;
        darwinUnset = pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isDarwin "unset NIX_CFLAGS_COMPILE NIX_LDFLAGS";
        fontDir = "${pkgs.liberation_ttf}/share/fonts/truetype";
        # Zig dependency tree (build.zig.zon) fetched once as a fixed-output
        # derivation; set to pkgs.lib.fakeHash and rebuild to refresh.
        zigDepsHash = "sha256-npRrT6PTDQuIJvXlAuEMcqLp1CQcuSOEebkrUuATv8s=";
        zigDeps = pkgs.stdenv.mkDerivation {
          pname = "${pname}-zig-deps";
          inherit version;
          src = ./.;
          nativeBuildInputs = [ zigPkg pkgs.git pkgs.cacert ];
          outputHashMode = "recursive";
          outputHashAlgo = "sha256";
          outputHash = zigDepsHash;
          dontConfigure = true;
          dontFixup = true;
          buildPhase = ''
            export HOME=$TMPDIR
            export ZIG_GLOBAL_CACHE_DIR=$TMPDIR/zig-cache
            export SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt
            zig build --fetch=all
          '';
          installPhase = ''
            mkdir -p $out
            cp -r $TMPDIR/zig-cache/p $out/p
          '';
        };
        useZigDeps = ''
          export ZIG_GLOBAL_CACHE_DIR=$TMPDIR/zig-cache
          mkdir -p $ZIG_GLOBAL_CACHE_DIR
          cp -r ${zigDeps}/p $ZIG_GLOBAL_CACHE_DIR/p
          chmod -R u+w $ZIG_GLOBAL_CACHE_DIR
          export OCRZ_TEST_FONT_DIR=${fontDir}
        '';
      in {
        packages.interface = import ./docs/readme/default.nix { inherit pkgs; };
        packages.demo = import ./docs/readme/assets.nix {
          inherit pkgs;
          inherit (self.packages.${system}) interface;
          inherit (self.checks.${system}) wasm;
        };
        packages.default = pkgs.stdenv.mkDerivation {
          inherit pname version;
          src = ./.;
          nativeBuildInputs = [ zigPkg ];
          dontConfigure = true;
          dontFixup = true;
          dontInstall = true;
          buildPhase = ''
            export HOME=$TMPDIR
            ${useZigDeps}
            ${darwinUnset}
            zig build -Doptimize=ReleaseFast --prefix $out
          '';
        };

        checks = {
          interface = self.packages.${system}.demo;
          elm = import ./docs/readme/checks.nix { inherit pkgs; };
          build = self.packages.${system}.default;
          # Tests run ReleaseSafe so runtime safety checks (overflow, bounds,
          # illegal casts) stay compiled in; the shipped artifact is ReleaseFast.
          test = pkgs.stdenv.mkDerivation {
            pname = "${pname}-test";
            inherit version;
            src = ./.;
            nativeBuildInputs = [ zigPkg ];
            dontConfigure = true;
            dontFixup = true;
            buildPhase = ''
              export HOME=$TMPDIR
              ${useZigDeps}
              ${darwinUnset}
              timeout 600 zig build test -Doptimize=ReleaseSafe || { echo "Tests failed"; exit 1; }
            '';
            installPhase = ''
              mkdir -p $out
              echo "tests passed" > $out/result
            '';
          };
          wasm = pkgs.stdenv.mkDerivation {
            pname = "${pname}-wasm";
            inherit version;
            src = ./.;
            nativeBuildInputs = [ zigPkg pkgs.nodejs ];
            dontConfigure = true;
            dontFixup = true;
            buildPhase = ''
              export HOME=$TMPDIR
              ${useZigDeps}
              zig build wasm
              node tests/wasm/wasm_test.mjs zig-out/wasm/ocrz.wasm
            '';
            installPhase = ''
              mkdir -p $out
              cp zig-out/wasm/ocrz.wasm $out/
            '';
          };
        };

        # Fonts for synthetic training data: OFL-1.1, Apache-2.0 or Bitstream Vera
        # (DejaVu) licensed, pinned by flake.lock. The trainer splits them into
        # training and held-out sets by file-name hash.

        # Tesseract's best-accuracy LSTM models (Apache-2.0), the comparison baseline,
        # pinned to one tessdata_best commit: English, German, French, Spanish, Latin,
        # German Fraktur (deu_latf) and the Fraktur and Latin script models, so each
        # evaluation set is read with the model that fits it.
        packages.tessdata-best = let
          commit = "e12c65a915945e4c28e237a9b52bc4a8f39a0cec";
          model = lang: hash: pkgs.fetchurl {
            url = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/${commit}/${lang}.traineddata";
            inherit hash;
          };
        in pkgs.runCommandLocal "tessdata-best" { } ''
          mkdir -p $out
          cp ${model "eng" "sha256-goCu0Hgv4nJXpo6hD+fvMkyg+Nhb0v0UXRwrVgvLZro="} $out/eng.traineddata
          cp ${model "deu" "sha256-hAczHWqgIp3JJ2hcAaeTj8WmQdGpUk90g4zaxZnw0G4="} $out/deu.traineddata
          cp ${model "fra" "sha256-kHdD2YkVyRo5Bt+/bki5dZg0Zpj+U6qnl+GgZP/KyRM="} $out/fra.traineddata
          cp ${model "spa" "sha256-4sH/2tizDybEXUAXqRg9On+app5ZkYvk+IsSb6yZqyw="} $out/spa.traineddata
          cp ${model "lat" "sha256-YAVN0yrAPr2bT4fQZlvUkaf/4NPumc65Gu+vNItl6U8="} $out/lat.traineddata
          cp ${model "deu_latf" "sha256-QpuMM9N+GkgjorsIKmRP8T4lL3NbeUXgilGNIt3MRZ4="} $out/deu_latf.traineddata
          mkdir -p $out/script
          cp ${model "script/Fraktur" "sha256-Kahnol8bAKXpgnNWWCUVYZ1RAmiLwdFAFXiceJQRFu4="} $out/script/Fraktur.traineddata
          cp ${model "script/Latin" "sha256-z3IWmYv382Pxjj3vBMxrKK6VTSpaO9rQn3Q8nTU47zU="} $out/script/Latin.traineddata
        '';

        packages.training-fonts = pkgs.symlinkJoin {
          name = "ocrz-training-fonts";
          paths = with pkgs; [
            liberation_ttf dejavu_fonts eb-garamond courier-prime libertine crimson
            source-serif source-sans source-code-pro ibm-plex roboto roboto-slab
            open-sans lato merriweather fira fira-code inconsolata cantarell-fonts
            junicode cm_unicode alegreya alegreya-sans vollkorn overpass montserrat
            raleway oldstandard libre-baskerville libre-caslon libre-bodoni cormorant
            gentium andika anonymousPro
            # Fraktur (OFL): German newspapers and books into the 20th century.
            (google-fonts.override { fonts = [ "UnifrakturMaguntia" "UnifrakturCook" ]; })
          ];
        };

        devShells.default = pkgs.mkShell {
          OCRZ_TEST_FONT_DIR = fontDir;
          # harfbuzz.dev carries hb-subset, which pins variable-font instances (tools/instance-fonts).
          # ghostscript renders PDF pages without their text (tools/pdf-lines: OCR layer or drawn text).
          # imagemagick converts ground-truth page images to PGM (tools/holdout-add-pages).
          packages = [ zigPkg pkgs.tesseract pkgs.poppler-utils pkgs.jq pkgs.gawk pkgs.luajit pkgs.unzip pkgs.zip pkgs.hyperfine pkgs.nodejs pkgs.llvmPackages_21.llvm pkgs.harfbuzz.dev pkgs.ghostscript pkgs.imagemagick ];
          # One Zig local cache per checkout (tools/zig-cache-dir): an inherited
          # ZIG_LOCAL_CACHE_DIR shared by worktrees serves one checkout's build
          # to another.
          shellHook = ''
            if top=$(git rev-parse --show-toplevel 2> /dev/null) && [ -x "$top/tools/zig-cache-dir" ]; then
              export ZIG_LOCAL_CACHE_DIR="$("$top/tools/zig-cache-dir" "''${ZIG_LOCAL_CACHE_DIR:-}" "$top")"
            fi
          '';
        };
      });
}
