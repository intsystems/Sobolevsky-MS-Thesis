#!/bin/sh
set -eu
app_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
python="$app_dir/.venv-editor/bin/python"
if [ ! -x "$python" ]; then
    echo "Set up the Hierarchize Python environment first. See 'Set up Hierarchize' in the repository README." >&2
    exit 1
fi
exec "$python" "$app_dir/outline_editor.py" "$@"
