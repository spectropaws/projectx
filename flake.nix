{
  description = "A development shell for my project";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    
    # 1. Add flake-utils as an input
    flake-utils.url = "github:numtide/flake-utils";
  };

  # 2. Add flake-utils to the function arguments
  outputs = { self, nixpkgs, flake-utils }:

    # 3. Use `flake-utils.lib.eachDefaultSystem` (instead of forEachDefaultSystem)
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        nixMerger = pkgs.callPackage ./nix-merger.nix {};
      in
      {
        packages.nixMerger = nixMerger;

        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            # Python environment
            python313
            python313Packages.pip
            python313Packages.setuptools
            python313Packages.httpx

            # LLM / LangChain stack
            python313Packages.llama-cpp-python
            python313Packages.langchain
            python313Packages.langchain-community
            python313Packages.openai
            python313Packages.pydantic
            python313Packages.pydantic-core
            python313Packages.pydantic-settings
            
            # Vector/ML stack
            python313Packages.numpy
            python313Packages.sentence-transformers
            python313Packages.faiss
            
            # GUI
            python313Packages.pyqt6
            python313Packages.pyside6

            # Nix tools
            nix-eval-jobs

            # Your custom package
            nixMerger
          ];
          
          shellHook = ''
            echo "✅ Shell ready with nix-merger available."
          '';
        };
      }
    );
}
