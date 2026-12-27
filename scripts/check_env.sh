#!/bin/zsh
# Read-only readiness check. Starts no cloud session and prints no tokens.
export PATH="$HOME/.local/bin:$PATH"
fail=0
check() { if eval "$2" </dev/null >/dev/null 2>&1; then echo "OK    $1"; else echo "TODO  $1 -> $3"; fail=1; fi }
check "uv"                "command -v uv"                          "install uv"
check "Python 3.12"       "uv python find 3.12"                    "uv python install 3.12"
check "kaggle CLI"        "command -v kaggle"                      "uv tool install kaggle"
check "colab CLI"         "command -v colab"                       "uv tool install google-colab-cli"
check "hf CLI"            "command -v hf"                          "uv tool install huggingface_hub"
check "Kaggle sign-in"    "kaggle quota"                           "kaggle auth login"
check "Colab sign-in"     "security find-generic-password -s google-colab-cli -a oauth_token" "colab sessions"
check "Hugging Face"      "hf auth whoami | grep -vqi 'not logged in'" "hf auth login"
check "GitHub"            "gh auth status --active"                "gh auth login"
exit $fail
