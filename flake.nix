# Installed as flake.nix on the generated gh-pages branch. Check the actual
# distribution in isolation, without access to the checkout or model cache.
{
  description = "Verify the published ocrz browser application";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  inputs.flake-utils.url = "github:numtide/flake-utils";
  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let pkgs = import nixpkgs { inherit system; };
      in {
        checks.site = pkgs.runCommand "ocrz-site-check" {
          nativeBuildInputs = [ pkgs.nodejs pkgs.poppler-utils pkgs.imagemagick ];
        } ''
          cd ${./.}
          node verify-site.mjs
          test "$(identify -format '%wx%h' preview.png)" = 1200x630
          test "$(identify -format '%wx%h' icon.png)" = 180x180
          touch "$out"
        '';
      });
}
