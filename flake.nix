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

        devShells.default = pkgs.mkShell {
          OCRZ_TEST_FONT_DIR = fontDir;
          packages = [ zigPkg pkgs.tesseract pkgs.hyperfine pkgs.nodejs ];
        };
      });
}
